"""Run the 2018 validation-only hyperparameter and terminal-reward comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from ai.constants import action_dim
from ai.motion_preset import parameters
from ai.breakpoints import interior_steps
from ai.research_policy import ResearchPF
from ai.role_tuning import role_profiles
from ai.train import train_bagged_model
from common.dirs import output_dir
from data.constants import motion_rows, motion_steps


# Learning rate, coefficient on ten-frame signed error, coefficient on physical TB.
SETTINGS = {
    "reference": (.001, .30, .15), "lr_low": (.0005, .30, .15),
    "lr_high": (.002, .30, .15), "window_low": (.001, .10, .15),
    "window_high": (.001, .70, .15), "balance_low": (.001, .30, .04),
    "balance_high": (.001, .30, .50), "slow_strong_window": (.0006, .65, .08),
}


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train_candidate(frame, spec, directory, device):
    checkpoint = directory / "model.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["hyperparameters"]["trajectory_length"] != motion_rows:
            raise ValueError(f"Cached model in {directory} uses a different Max Window. Use a new output directory.")
        return checkpoint
    seed = spec["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    lr, window, balance = SETTINGS[spec["setting"]]
    hp = parameters() | dict(device=device, motion_scale=[.001] * action_dim, physical_balance=True,
                             reward_kind=spec["reward"], role_profile=spec["profile"],
                             window_weight=window, balance_weight=balance)
    with (directory / "train.log").open("w", buffering=1) as output, redirect_stdout(output):
        _, uid = train_bagged_model(
            bag_count=1, validation_ratio=0., df_m=frame, pf_cls=ResearchPF, pb_cls=ResearchPF,
            pf_args=hp | {"backwards": False}, pb_args=hp | {"backwards": True},
            bs=4, lr=lr, wdr=1e-5, ne=1, random=False, write_model=True, runner_device=device,
            cfg_dict=dict(**spec, lr=lr, window_weight=window, balance_weight=balance, horizon=motion_steps))
    source = Path(output_dir) / uid / "model_1.pt"
    tmp = checkpoint.with_suffix(".partial")
    shutil.copyfile(source, tmp)
    tmp.replace(checkpoint)
    return checkpoint


def score_candidate(checkpoint, inputs, directory, *, seed=8063, draws=4, name="validation", breakpoints=3):
    suffix = "" if breakpoints == 3 else f"_bp{breakpoints}"
    scorefile = directory / f"{name}{suffix}.json"
    cached = json.loads(scorefile.read_text()) if scorefile.exists() else {}
    if (cached.get("breakpoints", {}).get("count") != breakpoints or
            cached.get("draws") != draws or cached.get("seed") != seed):
        command = [sys.executable, "-m", "ai.tuning_metrics",
                   str(checkpoint), str(inputs), str(scorefile), "--draws", str(draws), "--seed", str(seed),
                   "--breakpoints", str(breakpoints)]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + env.get("PYTHONPATH", "")
        with (directory / f"{name}.log").open("w") as output:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True, env=env)
    return json.loads(scorefile.read_text())


def run(options):
    interior_steps(motion_steps, options.breakpoints)
    inputs, out = options.inputs.resolve(), options.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((inputs / "records.json").read_text())
    train_ids = {r["id"] for r in records if r["split"] == "train"}
    frame = pd.read_parquet(inputs / "train.parquet")
    if set(frame.index.get_level_values(0)) != train_ids:
        raise ValueError("Training rows must exactly match the fitted games")
    if not frame.groupby(level=0).size().eq(motion_rows).all():
        raise ValueError(f"Rebuild the training inputs for the configured {motion_steps}-step Max Window.")
    device = torch.device(options.device)
    torch.set_num_threads(2)
    results = {}
    specs = {}
    with ThreadPoolExecutor(max_workers=1) as evaluations:
        def stage(candidates):
            pending = {}
            for key, setting, reward, profile, seed in candidates:
                target = out / key
                target.mkdir(exist_ok=True)
                spec = dict(setting=setting, reward=reward, profile=profile, seed=seed)
                if (target / "spec.json").exists() and json.loads((target / "spec.json").read_text()) != spec:
                    raise ValueError(f"Configuration mismatch in {target}")
                atomic_json(target / "spec.json", spec)
                specs[key] = spec
                print(f"Fit {key}", flush=True)
                ck = train_candidate(frame, spec, target, device)
                pending[key] = evaluations.submit(score_candidate, ck, inputs, target, breakpoints=options.breakpoints)
            for key, job in pending.items():
                results[key] = job.result()
            atomic_json(out / "results.json", dict(configs=specs, metrics=results))

        stage([(name, name, "yardage", None, 31) for name in SETTINGS])
        best_hp = min(SETTINGS, key=lambda k: results[k]["path_energy"])
        print(f"Validation path selection: {best_hp}", flush=True)
        profiles = [None, *role_profiles()]
        stage([(f"role_{p or 'original'}", best_hp, "role", p, 31) for p in profiles])
        # Require the role candidate's path energy to stay within 2% of the
        # matched yardage fit before ranking its role geometry energy.
        limit = 1.02 * results[best_hp]["path_energy"]
        eligible = [key for key in results if key.startswith("role_") and results[key]["path_energy"] <= limit]
        strongest = min(eligible, key=lambda k: results[k]["role_energy"]) if eligible else None
        # Repeat shortlisted comparisons under two fresh initialization seeds.
        # The fallback gives a direct measurement even if no role model qualifies.
        alternatives = [key for key in results if key.startswith("role_") and key != "role_original"]
        qualified_alternatives = [key for key in alternatives if key in eligible]
        candidate = min(qualified_alternatives or alternatives, key=lambda k: results[k]["role_energy"])
        finalists = list(dict.fromkeys(["reference", best_hp, "role_original", candidate]))
        stage([(f"{name}_seed{seed}", specs[name]["setting"], specs[name]["reward"],
                specs[name]["profile"], seed) for seed in (53, 79) for name in finalists])
        confirmation = {}
        for name in finalists:
            for key in (name, f"{name}_seed53", f"{name}_seed79"):
                directory = out / key
                confirmation[key] = score_candidate(directory / "model.pt", inputs, directory,
                                                    seed=9209, draws=8, name="confirmation", breakpoints=options.breakpoints)
        atomic_json(out / "confirmation.json", confirmation)
        atomic_json(out / "selection.json", dict(hp=best_hp, role=strongest, alternative=candidate,
                                                 path_limit=limit, finalists=finalists,
                                                 validation_seed=8063, validation_draws=4, training_seeds=[31, 53, 79],
                                                 confirmation_seed=9209, confirmation_draws=8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--breakpoints", type=int, default=3, help="Number of evenly spaced interior frames to score")
    run(parser.parse_args())
