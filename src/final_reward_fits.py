"""Refit the locked native configurations sequentially on a verified, train-only input folder."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ai.constants import state_dim
from ai.motion_sampling import load_policy
from ai.motion_training import prepare_training
from ai.research_policy import ResearchPF
from ai.tuning_metrics import _write_atomic
from data.play_gfn import PlayEnv, PlayPreprocessor
from data.verify_final_cohorts import digest
from paired_reward_search import BATCH, SCREEN_SEED, training_data, trial_dir


RESEARCH = Path(__file__).resolve().parents[1] / "research"
# Git text checkouts can differ by line ending. Pin the normalized history.
LOCKED_SEARCH_SHA256 = "984fd39d48275c09115a28daf30d5bafa108ae4b6543dcdbe4b4f483a6b219b6"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parameters_only(reward):
    cadence = str(reward["default_cadence"])
    keys = ("median", "scale", "neutral", "weights")
    params = {k: reward[k] for k in ("version", "feature_names", "steps", "strength", "default_cadence")}
    params["cadences"] = {cadence: {k: reward["cadences"][cadence][k] for k in keys}}
    return params


def verify_trained(file, receipt, frame, params):
    """Replay input statistics and the partition without changing the saved policies."""
    before = digest(file)
    saved = torch.load(file, map_location="cpu", weights_only=False)
    forward = load_policy(file)
    hp = saved["hyperparameters"] | dict(device=torch.device("cpu"), backwards=True)
    backward = ResearchPF(**hp)
    backward.load_state_dict(saved["pb"], strict=True)
    spec = receipt["spec"]
    if (before != receipt["checkpoint_sha256"] or json.loads(json.dumps(saved["config"])) != spec
            or saved["hyperparameters"].get("all_role_irl") != params
            or forward.reward_kind != spec["arm"] or receipt["updates"] != spec["epochs"] * frame.index.get_level_values(0).nunique() // BATCH):
        raise ValueError("Saved model, reward, update count or training receipt differs.")
    for policy in (forward, backward):
        if policy.get_step() != receipt["updates"] or not all(torch.isfinite(v).all() for v in policy.state_dict().values()):
            raise ValueError("Incomplete or nonfinite trained policy.")
    env = PlayEnv([frame], PlayPreprocessor(state_dim))
    trained_scale = forward.motion_scale.clone()
    forward.motion_scale.zero_()
    prepare_training(env, None, forward, backward)
    torch.testing.assert_close(forward.motion_scale, trained_scale)
    actual, expected = forward.formation_context, saved["formation_context"]
    if actual.keys() != expected.keys() or actual["columns"] != expected["columns"]:
        raise ValueError("Formation columns differ from the training-only recomputation.")
    for key in actual:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-7)
    total = sum(c.rewards[c.is_terminal.bool()].sum().item() for c in env.containers)
    if not np.isclose(np.log(total+1e-12), saved["log_z"], atol=2e-6, rtol=0):
        raise ValueError("Recomputed training reward partition differs.")
    if digest(file) != before:
        raise ValueError("Saved checkpoint changed during verification.")


def run(data, receipt_path, reward_path, proposer_receipt, output, device, repeat_role_fit):
    output = output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    if any((output / name).exists() for name in ("yardage.pt", "role.pt", "fit-receipts.json", "trials")):
        raise ValueError("Final fitting requires a fresh output directory.")
    verified = read(receipt_path)
    input_hashes = verified["season2018"]["inputs_sha256"]
    if any(digest(data / k) != v for k, v in input_hashes.items()):
        raise ValueError("2018 inputs changed after source verification.")
    reward = read(reward_path)
    proposal = read(proposer_receipt)
    lineage = reward["proposal_provenance"]
    if (lineage["mode"] != "strict_external" or lineage["receipt_sha256"] != digest(proposer_receipt)
            or lineage["external_inputs_sha256"] != verified["external"]["inputs_sha256"]
            or lineage["checkpoint_sha256"] != proposal["checkpoint_sha256"]
            or proposal["config"]["training_parquet_sha256"] != verified["external"]["inputs_sha256"]["train.parquet"]
            or verified["shared_plays"] or verified["shared_games"]):
        raise ValueError("Role reward does not trace to the verified external proposal.")
    selected_file = RESEARCH / "paired-reward/search.json"
    if sha256(selected_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != LOCKED_SEARCH_SHA256:
        raise ValueError("Historical selection has changed since the final configurations were locked.")
    selection = read(selected_file)["selection"]["winners"]
    records = [r for r in read(data/"records.json") if r["split"] == "train"]
    params = parameters_only(reward)
    repeated = read(repeat_role_fit)
    if (reward_path.resolve() == repeat_role_fit.resolve() or parameters_only(repeated) != params
            or repeated["proposal_provenance"]["checkpoint_sha256"] != lineage["checkpoint_sha256"]):
        raise ValueError("Independent reward fit must reproduce the selected coefficients and calibration.")
    torch.set_num_threads(2)
    report = dict(selection_sha256=digest(selected_file), verified_inputs_sha256=digest(receipt_path),
                  strict_role_fit_sha256=digest(reward_path), repeated_role_fit_sha256=digest(repeat_role_fit),
                  selected_role_parameters_reproduced=True, seed=SCREEN_SEED, fits={})
    with TemporaryDirectory(dir=output) as temporary:
        private = Path(temporary)
        shutil.copyfile(data/"train.parquet", private/"train.parquet")
        _write_atomic(private/"records.json", records)
        frame, count = training_data(private)
        if count != verified["season2018"]["complete_train_trajectories_verified"]:
            raise ValueError("Training count differs from verified cohort.")
        reward_file = private/"role-parameters.json"
        for arm in ("yardage", "role"):
            if arm == "role":
                _write_atomic(reward_file, params)
            setting, epochs = selection[arm]["name"], selection[arm]["epochs"]
            start = datetime.now(timezone.utc).isoformat()
            cmd = [sys.executable, "-u", str(Path(__file__).with_name("paired_reward_search.py")),
                   "fit", str(private), str(reward_file), str(output/"trials"), "--device", device,
                   "--arm", arm, "--setting", setting, "--epochs", str(epochs), "--seed", str(SCREEN_SEED)]
            print(f"Starting {arm} final fit", flush=True)
            with (output/f"{arm}.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            finish = datetime.now(timezone.utc).isoformat()
            trial = trial_dir(output/"trials", arm, setting, epochs, SCREEN_SEED)
            fit = read(trial/"fit.json")
            if fit["spec"]["arm"] != arm or fit["spec"]["reward_sha256"] != (digest(reward_file) if arm == "role" else None):
                raise ValueError("Trial consumed different reward parameters than requested.")
            verify_trained(trial/"model.pt", fit, frame, params if arm == "role" else None)
            shutil.copyfile(trial/"model.pt", output/f"{arm}.pt")
            report["fits"][arm] = dict(started_utc=start, finished_utc=finish, receipt=fit,
                       postfit_checks=["forward and backward weights and updates", "train-only motion scale",
                                       "train-only formation transform", "train-only reward partition", "unchanged bytes"])
            print(f"Verified {arm}: {fit['updates']} updates on {count} plays", flush=True)
    _write_atomic(output/"fit-receipts.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "verified_inputs", "reward", "proposer_receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--repeat-role-fit", type=Path, required=True,
                        help="Second, independently executed fit on the same external windows and proposal.")
    args = parser.parse_args()
    run(args.data, args.verified_inputs, args.reward, args.proposer_receipt, args.output, args.device, args.repeat_role_fit)
