"""Matched native GFlowNet configuration search on a game-separated development season."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from ai.constants import action_dim
from ai.motion_preset import parameters
from ai.research_policy import ResearchPF
from ai.train import train_bagged_model
from ai.tuning_metrics import _write_atomic
from common.dirs import output_dir
from data.constants import motion_rows, motion_steps


@dataclass(frozen=True)
class Setting:
    width: int = 24
    sde_width: int = 16
    heads: int = 4
    teammate_lags: tuple = (3, 6)
    opponent_lags: tuple = (3, 6)
    dropout: float = .1
    lr: float = .001
    window_weight: float = .3
    balance_weight: float = .5
    energy_weight: float = .25
    energy_stride: int = 6
    role_cadence: int | None = None


short = Setting()
SETTINGS = {
    "short": short,
    "old_lags": replace(short, teammate_lags=(5, 10), opponent_lags=(10, 20), energy_weight=0.),
    "width16": replace(short, width=16, sde_width=12, heads=2),
    "width32": replace(short, width=32, sde_width=24),
    "width48": replace(short, width=48, sde_width=32),
    "heads2": replace(short, heads=2),
    "deep_sde": replace(short, sde_width=32),
    "mixed_lags": replace(short, teammate_lags=(3, 6), opponent_lags=(6, 12)),
    "three_lags": replace(short, teammate_lags=(3, 6, 9), opponent_lags=(3, 6, 12)),
    "no_energy": replace(short, energy_weight=0.),
    "energy3": replace(short, energy_stride=3, role_cadence=3),
    "energy10": replace(short, energy_stride=10, role_cadence=10),
    "energy_heavy": replace(short, energy_weight=.8),
    "low_balance": replace(short, balance_weight=.15),
    "high_balance": replace(short, balance_weight=1.),
    "strong_window": replace(short, window_weight=.7),
    "low_lr": replace(short, lr=.0005),
    "high_lr": replace(short, lr=.0018),
    "small_fast": replace(short, width=16, sde_width=12, heads=2, lr=.0016, dropout=.05, energy_stride=3),
    "wide_slow": replace(short, width=32, sde_width=24, lr=.00065, opponent_lags=(6, 12), dropout=.05),
    "four_offsets": replace(short, teammate_lags=(3, 4, 5, 6), opponent_lags=(3, 4, 5, 6)),
    "six_offsets": replace(short, teammate_lags=(1, 2, 3, 4, 5, 6), opponent_lags=(1, 2, 3, 4, 5, 6)),
}
BATCH = 4
SCREEN_SEED = 31
TRAIN_SEEDS = (31, 53, 79)
VALIDATION_DRAWS = (8063, 4)
CONFIRMATION_DRAWS = (9209, 8)
CADENCE_CHECK = {f"role_cadence{n}": replace(short, role_cadence=n) for n in (3, 6, 10)}
STRENGTH_CHECK = {"role_strength2": 2., "role_strength8": 8.}
BALANCE_CHECK = {f"balance{n}": replace(short, balance_weight=float(n)) for n in (8, 64)}
ALL_SETTINGS = SETTINGS | CADENCE_CHECK | {k: short for k in STRENGTH_CHECK} | BALANCE_CHECK
EPOCH_RULE = dict(increment=3, relative_gain=.01, competitiveness=.01)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def training_data(inputs):
    rows = read_json(inputs / "records.json")
    games = {r["game"] for r in rows if r["split"] == "train"}
    evaluation = {r["game"] for r in rows if r["split"] != "train"}
    frame = pd.read_parquet(inputs / "train.parquet")
    ids = {r["id"] for r in rows if r["split"] == "train"}
    if (len({r["id"] for r in rows}) != len(rows) or games & evaluation
            or set(frame.index.get_level_values(0)) != ids):
        raise ValueError("Training IDs and full-game splits must match the season manifest.")
    expected = np.arange(1, motion_rows + 1)
    if (not ids or len(ids) % BATCH or not frame.index.is_unique
            or any(not np.array_equal(group.index.get_level_values(1), expected)
                   for _, group in frame.groupby(level=0, sort=False))):
        raise ValueError("Expected complete configured windows and whole training batches.")
    return frame, len(ids)


def trial_dir(out, arm, name, epochs, seed):
    return out / arm / f"{name}_e{epochs}_s{seed}"


def fit(options):
    directory = trial_dir(options.output, options.arm, options.setting, options.epochs, options.seed)
    directory.mkdir(parents=True, exist_ok=True)
    setting = ALL_SETTINGS[options.setting]
    is_role = options.arm == "role"
    frozen = read_json(options.reward_file) if is_role else None
    if options.setting in STRENGTH_CHECK:
        if not is_role:
            raise ValueError("Strength applies only to the fitted role reward.")
        frozen["strength"] = STRENGTH_CHECK[options.setting]
    frame, count = training_data(options.inputs)
    expected_steps = options.epochs * count // BATCH
    spec = dict(arm=options.arm, name=options.setting, settings=asdict(setting), seed=options.seed,
                epochs=options.epochs, batch_size=BATCH, horizon=motion_steps,
                inputs_sha256=digest(options.inputs / "train.parquet"),
                reward_sha256=digest(options.reward_file) if is_role else None)
    if options.setting in STRENGTH_CHECK:
        spec["role_strength_override"] = frozen["strength"]
    spec = json.loads(json.dumps(spec))
    model_file = directory / "model.pt"
    receipt = directory / "fit.json"
    if receipt.is_file() and model_file.is_file():
        stored = read_json(receipt)
        if stored["spec"] != spec or stored["checkpoint_sha256"] != digest(model_file):
            raise ValueError(f"Cached trial differs from requested inputs in {directory}")
        return
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    device = torch.device(options.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.78)
        torch.cuda.reset_peak_memory_stats()
    base = parameters(width=setting.width, sde_width=setting.sde_width, heads=setting.heads,
                      teammate_lags=setting.teammate_lags, opponent_lags=setting.opponent_lags,
                      dropout=setting.dropout)
    hp = base | dict(device=device, motion_scale=[.001] * action_dim, physical_balance=True, reward_kind=options.arm,
                     window_weight=setting.window_weight, balance_weight=setting.balance_weight,
                     energy_weight=setting.energy_weight, energy_stride=setting.energy_stride,
                     all_role_irl=frozen, role_cadence=setting.role_cadence if is_role else None,
                     activation_checkpointing=options.checkpoint_activations)
    started = time.perf_counter()
    results, uid = train_bagged_model(bag_count=1, validation_ratio=0., df_m=frame, pf_cls=ResearchPF,
        pb_cls=ResearchPF, pf_args=hp | {"backwards": False}, pb_args=hp | {"backwards": True},
        bs=BATCH, lr=setting.lr, wdr=1e-5, ne=options.epochs, random=False, write_model=True,
        runner_device=device, cfg_dict=spec)
    logz, policy, _ = results[0]
    if policy.get_step() != expected_steps or not np.isfinite(logz):
        raise RuntimeError(f"Incomplete native training run: {policy.get_step()} updates, logZ={logz}")
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise RuntimeError("Nonfinite trained parameters")
    source = Path(output_dir) / uid / "model_1.pt"
    tmp = directory / "checkpoint.tmp"
    shutil.move(source, tmp)
    tmp.replace(model_file)
    info = dict(spec=spec, checkpoint_sha256=digest(model_file), training_plays=count,
                updates=policy.get_step(), forward_parameters=sum(p.numel() for p in policy.parameters()),
                train_seconds=time.perf_counter()-started, fixed_logZ=float(logz),
                checkpoint_activations=options.checkpoint_activations,
                resolved_lags={k: [int(lag[-4:]) for lag in v] for k, v in policy.encoder.player_keys_d.items()},
                training_device=str(device), torch_version=str(torch.__version__))
    if device.type == "cuda":
        info.update(allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                    device_name=torch.cuda.get_device_name(device))
    _write_atomic(receipt, info)


def run_fit(options, arm, name, epochs, seed):
    directory = trial_dir(options.output, arm, name, epochs, seed)
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "fit", str(options.inputs),
               str(options.reward_file), str(options.output), "--device", options.device,
               "--arm", arm, "--setting", name, "--epochs", str(epochs), "--seed", str(seed)]
    if (directory / "fit.json").exists():
        # Cache metadata must still match inputs/settings and the actual saved weights.
        old = read_json(directory / "fit.json")
        spec = old["spec"]
        matches = (spec["settings"] == json.loads(json.dumps(asdict(ALL_SETTINGS[name]))) and
                   spec["arm"] == arm and spec["name"] == name and spec["seed"] == seed and
                   spec["epochs"] == epochs and spec["horizon"] == motion_steps and
                   spec["inputs_sha256"] == digest(options.inputs / "train.parquet") and
                   spec["reward_sha256"] == (digest(options.reward_file) if arm == "role" else None))
        if name in STRENGTH_CHECK:
            matches = matches and spec.get("role_strength_override") == STRENGTH_CHECK[name]
        if not matches or old["checkpoint_sha256"] != digest(directory / "model.pt"):
            raise ValueError(f"Incompatible cached fit in {directory}")
        return directory
    print(f"Training {arm} {name}, {epochs} epoch(s), seed {seed}", flush=True)
    log = directory / "train.log"
    # Larger activation graphs can exceed device capacity. Retry exactly the same
    # fit with PyTorch activation recomputation, keeping batch size and data fixed.
    for retry in (False, True):
        with log.open("a" if retry else "w", encoding="utf-8") as f:
            result = subprocess.run(command + (["--checkpoint-activations"] if retry else []),
                                    stdout=f, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            break
        output = log.read_text(encoding="utf-8", errors="replace")
        if retry or "out of memory" not in output.lower():
            raise RuntimeError(f"Failed native fit at {directory}\n{output[-3200:]}")
    return directory


def evaluate(options, directory, sample):
    draw_seed, draws = sample
    output = directory / f"val_{draw_seed}_{draws}.json"
    receipt = read_json(directory / "fit.json")
    inputs = {name: digest(options.inputs / name) for name in ("starts.npz", "references.npz", "records.json")}
    if output.exists():
        saved = read_json(output)
        if (saved.get("checkpoint_sha256") == receipt["checkpoint_sha256"] and
                saved.get("input_hashes") == inputs and saved["seed"] == draw_seed and saved["draws"] == draws):
            return saved
    args = [sys.executable, str(Path(__file__).parent / "ai/tuning_metrics.py"), str(directory / "model.pt"),
            str(options.inputs), str(output), "--seed", str(draw_seed), "--draws", str(draws)]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + env.get("PYTHONPATH", "")
    with output.with_suffix(".log").open("w", encoding="utf-8") as f:
        subprocess.run(args, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
    metrics = read_json(output)
    metrics["input_hashes"] = inputs
    metrics["checkpoint_sha256"] = receipt["checkpoint_sha256"]
    _write_atomic(output, metrics)
    print(f"Validation {directory.parent.name} {directory.name}: path={metrics['path_energy']:.4f} "
          f"role={metrics['role_energy']:.4f} ({draws} draws)", flush=True)
    return metrics


def search_arm(options, arm, worker):
    def stage(candidates, sampling):
        pending = {}
        for name, epochs, seed in candidates:
            directory = run_fit(options, arm, name, epochs, seed)
            pending[name, epochs, seed] = worker.submit(evaluate, options, directory, sampling)
        return {key: task.result() for key, task in pending.items()}

    def primary_score(name, epochs):
        return stage([(name, epochs, SCREEN_SEED)], VALIDATION_DRAWS)[name, epochs, SCREEN_SEED]["path_energy"]

    screen_results = stage([(n, 1, SCREEN_SEED) for n in SETTINGS], VALIDATION_DRAWS)
    screen = {name: value["path_energy"] for (name, _, _), value in screen_results.items()}
    promoted = sorted(screen, key=screen.get)[:3]
    _write_atomic(options.output / arm / "promotion.json", dict(promoted=promoted, screen=screen))
    longer = stage([(n, 3, SCREEN_SEED) for n in promoted], VALIDATION_DRAWS)
    candidates = {(n, 1): screen[n] for n in promoted}
    candidates.update({(n, e): sr["path_energy"] for (n, e, _), sr in longer.items()})
    best = min(promoted, key=lambda name: candidates[name, 3])
    epoch = 3
    value = candidates[best, epoch]
    gain = 1 - value / candidates[best, 1]
    eligible = (value <= (1 + EPOCH_RULE["competitiveness"]) * min(screen.values())
                and gain >= EPOCH_RULE["relative_gain"])
    while eligible and gain >= EPOCH_RULE["relative_gain"]:
        epoch += EPOCH_RULE["increment"]
        next_value = primary_score(best, epoch)
        gain, value = 1 - next_value / value, next_value
        candidates[best, epoch] = value

    finalists = sorted(candidates, key=candidates.get)[:2]
    confirmation = stage([(n, e, s) for n, e in finalists for s in TRAIN_SEEDS], CONFIRMATION_DRAWS)
    rows = []
    for name, epochs in finalists:
        per_seed = {s: {k: confirmation[name, epochs, s][k] for k in
                       ("path_energy", "role_energy", "endpoint_error", "draw_spread")} for s in TRAIN_SEEDS}
        rows.append(dict(name=name, epochs=epochs, per_seed=per_seed,
                         mean_path=float(np.mean([x["path_energy"] for x in per_seed.values()]))))
    winner = min(rows, key=lambda item: item["mean_path"])
    result = dict(arm=arm, name=winner["name"], epochs=winner["epochs"], primary_seed=SCREEN_SEED,
        finalists=rows, screen=screen, promoted=promoted,
        epoch_scores=[dict(name=n, epochs=e, path=v) for (n, e), v in candidates.items()],
        extension_start=best, extension_eligible=eligible, last_relative_improvement=gain)
    _write_atomic(options.output / arm / "locked.json", result)
    return result


def search(options):
    options.output = options.output.resolve()
    options.inputs = options.inputs.resolve()
    options.reward_file = options.reward_file.resolve()
    options.output.mkdir(parents=True, exist_ok=True)
    design = dict(settings={k: asdict(v) for k, v in SETTINGS.items()}, arms=["yardage", "role"],
        screen_seed=SCREEN_SEED, screen_epochs=1, promote_n=3, promote_epochs=3,
        confirm_n=2, confirm_seeds=TRAIN_SEEDS, screen_sampling=VALIDATION_DRAWS,
        confirm_sampling=CONFIRMATION_DRAWS, criterion="whole validation path energy", batch=BATCH,
        epoch_extension=EPOCH_RULE, eligibility="best 3-epoch configuration gains at least 1% over its "
            "1-epoch score and falls within 1% of the best 1-epoch score. Continue each 3-epoch increment "
            "while path energy improves by at least 1%. Each longer run starts from the same seed.",
        crossover="after selection, fit both winners' configurations with each reward at seed 31",
        cadence_diagnostic="compare all fitted role cadences at fixed CRPS stride 6 (excluded from selection)")
    _write_atomic(options.output / "design.json", design)
    locked = {}
    with ThreadPoolExecutor(max_workers=1) as evaluator:
        locked["yardage"] = search_arm(options, "yardage", evaluator)
        if not options.reward_file.exists():
            print("Yardage search complete. Waiting for frozen role reward.", flush=True)
        while not options.reward_file.exists():
            time.sleep(20)
        locked["role"] = search_arm(options, "role", evaluator)
    cells = {}
    for model, result in locked.items():
        cells[model] = {}
        for arm in locked:
            folder = run_fit(options, arm, result["name"], result["epochs"], SCREEN_SEED)
            evaluate(options, folder, CONFIRMATION_DRAWS)
            cells[model][arm] = str((folder / "model.pt").relative_to(options.output))
    _write_atomic(options.output / "locked.json", dict(winners=locked, crossover=cells))
    default_cadence = read_json(options.reward_file)["default_cadence"]
    diagnostic = {}
    for cadence in (3, 6, 10):
        name = "short" if cadence == default_cadence else f"role_cadence{cadence}"
        folder = run_fit(options, "role", name, 1, SCREEN_SEED)
        score = evaluate(options, folder, CONFIRMATION_DRAWS)
        diagnostic[cadence] = {k: score[k] for k in ("path_energy", "role_energy", "endpoint_error", "draw_spread")}
    _write_atomic(options.output / "role_cadence_comparison.json", diagnostic)


def sensitivity(options):
    """Measure reward leverage after primary selection and the fixed-cadence controls."""
    from ai.all_role_reward import AllRoleReward
    from ai.constants import state_dim
    from data.constants import reward_threshold
    from data.play_gfn import PlayEnv, PlayPreprocessor

    if not (options.output / "role_cadence_comparison.json").is_file():
        print("Waiting for the primary search and cadence diagnostics.", flush=True)
    while not (options.output / "role_cadence_comparison.json").is_file():
        time.sleep(15)
    if not (options.output / "locked.json").is_file():
        raise ValueError("Primary winners must be locked before the sensitivity checks.")
    torch.set_num_threads(2)
    payload = read_json(options.reward_file)
    if payload["strength"] != .5:
        raise ValueError("The reference fit must use the registered strength 0.5.")
    frame, count = training_data(options.inputs)
    env = PlayEnv(dfs=[frame], preprocessor=PlayPreprocessor(output_dim=state_dim))
    metric_names = ("path_energy", "role_energy", "endpoint_error", "draw_spread")

    def score_trial(arm, name):
        folder = run_fit(options, arm, name, 1, SCREEN_SEED)
        score = evaluate(options, folder, CONFIRMATION_DRAWS)
        fit_info = read_json(folder / "fit.json")
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        hp = checkpoint["hyperparameters"]
        if hp["energy_stride"] != short.energy_stride or hp["balance_weight"] != ALL_SETTINGS[name].balance_weight:
            raise ValueError("Checkpoint has different energy stride or balance weight.")
        if arm == "role":
            expected_payload = payload | {"strength": STRENGTH_CHECK.get(name, payload["strength"])}
            if hp["all_role_irl"] != expected_payload or hp["role_cadence"] is not None:
                raise ValueError("Checkpoint has different role coefficients, calibration, strength or cadence.")
        return dict(**{k: score[k] for k in metric_names}, n_plays=score["n_plays"],
            fixed_logZ=fit_info["fixed_logZ"], balance_weight=hp["balance_weight"],
            updates=fit_info["updates"], checkpoint_sha256=fit_info["checkpoint_sha256"],
            receipt=str((folder / "fit.json").relative_to(options.output)),
            validation=str((folder / f"val_{CONFIRMATION_DRAWS[0]}_{CONFIRMATION_DRAWS[1]}.json").relative_to(options.output)))

    protocol = dict(in_primary_selection=False, setting="short", training_seed=SCREEN_SEED, epochs=1,
        training_plays=count, validation_seed=CONFIRMATION_DRAWS[0], draws=CONFIRMATION_DRAWS[1],
        role_cadence=payload["default_cadence"], energy_stride=short.energy_stride)
    strengths = {}
    for name in ("short", *STRENGTH_CHECK):
        strength = float(STRENGTH_CHECK.get(name, payload["strength"]))
        reward = AllRoleReward.from_dict(payload | {"strength": strength})
        # Replay the observed-state geometry and terminal reward dtype used during fitting.
        terminal = torch.tensor([reward.score_native(c.states.tensor, observed=c.motion_observed)[0]
                                 for c in env.containers], dtype=env.containers[0].rewards.dtype)
        clipped = terminal.clamp(0., reward_threshold)
        if not torch.isfinite(clipped.log()).all():
            raise ValueError("One or more training terminal rewards are nonpositive.")
        logz = float(np.log(terminal.double().sum().item() + 1e-12))
        metrics = score_trial("role", name)
        if not np.isclose(logz, metrics["fixed_logZ"], atol=1e-6, rtol=0):
            raise ValueError("Replayed training terminal rewards do not match the checkpoint log partition.")
        strengths[str(strength)] = metrics | dict(strength=strength, recomputed_logZ=logz,
            clipped_rewards=int((terminal != clipped).sum()), underflows=int((terminal == 0).sum()),
            training_reward_min=float(clipped.min()), training_reward_max=float(clipped.max()),
            training_log_reward_min=float(clipped.log().min()), training_log_reward_max=float(clipped.log().max()))
    _write_atomic(options.output / "strength_sensitivity.json", dict(protocol=protocol, trials=strengths))
    balance = {}
    for arm in ("yardage", "role"):
        balance[arm] = {}
        for name in ("short", *BALANCE_CHECK):
            metrics = score_trial(arm, name)
            balance[arm][str(metrics["balance_weight"])] = metrics
    _write_atomic(options.output / "balance_sensitivity.json",
                  dict(protocol=protocol | {"role_strength": payload["strength"]}, trials=balance))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "search", "sensitivity"))
    p.add_argument("inputs", type=Path)
    p.add_argument("reward_file", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--arm", default="yardage", choices=("yardage", "role"))
    p.add_argument("--setting", default="short", choices=ALL_SETTINGS)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=SCREEN_SEED)
    p.add_argument("--checkpoint-activations", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.command == "fit":
        fit(args)
    elif args.command == "sensitivity":
        sensitivity(args)
    else:
        search(args)
