"""Train the fixed native yardage proposer on the 2017/2019 reward-fit games."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import torch

from data.constants import motion_rows, motion_steps


EXTERNAL_MANIFEST = Path(__file__).resolve().parents[1] / "research" / "patriots-irl-splits.json"
PROPOSAL_RECIPE = dict(setting="reference", reward="yardage", profile=None, seed=31)
PROVENANCE_VERSION = "external-native-yardage-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_plays(records):
    return {row["id"]: row["game"] for row in records if row["split"] == "train"}


def fit(inputs, directory, device, verified_inputs):
    """Fit without scoring development or audit plays, and bind its inputs to the checkpoint."""
    from tune_season import SETTINGS, atomic_json, train_candidate

    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "model.pt").exists():
        raise ValueError("Use a fresh directory for the external proposal fit.")
    expected_files = json.loads(verified_inputs.read_text())["external"]["inputs_sha256"]
    for name in ("records.json", "train.parquet"):
        if digest(inputs / name) != expected_files[name]:
            raise ValueError("External proposal inputs differ from the verified raw reconstruction.")
    records = json.loads((inputs / "records.json").read_text())
    manifest = json.loads(EXTERNAL_MANIFEST.read_text())
    plays = training_plays(records)
    if any(row.get("anchor") != "last_at_or_before_snap" for row in records):
        raise ValueError("Rebuild external inputs using the strict snap cutoff.")
    if set(plays) != set(manifest["train"]) or any(
        not game.startswith(("2017_", "2019_")) for game in plays.values()
    ):
        raise ValueError("Proposal training must use the frozen external train plays.")
    if set(plays.values()) & {row["game"] for row in records if row["split"] != "train"}:
        raise ValueError("A proposal training game appears in external development or audit.")
    parquet = inputs / "train.parquet"
    frame = pd.read_parquet(parquet)
    sizes = frame.groupby(level=0).size()
    if set(sizes.index) != set(plays) or not sizes.eq(motion_rows).all():
        raise ValueError("Proposal training parquet differs from the frozen external train plays.")
    spec = dict(**PROPOSAL_RECIPE, provenance_version=PROVENANCE_VERSION,
                training_parquet_sha256=digest(parquet), training_plays=plays)
    torch.set_num_threads(2)
    checkpoint = train_candidate(frame, spec, directory, device)
    lr, window, balance = SETTINGS[PROPOSAL_RECIPE["setting"]]
    config = dict(**spec, lr=lr, window_weight=window, balance_weight=balance, horizon=motion_steps)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["config"] != config:
        raise ValueError("External proposal checkpoint did not retain its training provenance.")
    updates = int(saved["pf"]["global_step"].item())
    if (updates != math.ceil(len(plays) / 4) or int(saved["pb"]["global_step"].item()) != updates
            or not math.isfinite(saved["log_z"])):
        raise ValueError("The external proposal training run did not complete.")
    if not all(torch.isfinite(value).all() for policy in ("pf", "pb") for value in saved[policy].values()):
        raise ValueError("The external proposal checkpoint has nonfinite parameters.")
    atomic_json(directory / "provenance.json", dict(config=config, checkpoint_sha256=digest(checkpoint),
                                                    batch_size=4, epochs=1, updates=updates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("raw", type=Path)
    prepare.add_argument("inputs", type=Path)
    train = subparsers.add_parser("fit")
    train.add_argument("inputs", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--device", default="cpu")
    train.add_argument("--verified-inputs", type=Path, required=True, help="Raw reconstruction receipt.")
    args = parser.parse_args()
    if args.command == "prepare":
        from data.season_windows import build

        build(args.raw, EXTERNAL_MANIFEST, args.inputs, seasons=(2017, 2019), snap_cutoff=True)
    else:
        fit(args.inputs, args.output, torch.device(args.device), args.verified_inputs)


if __name__ == "__main__":
    main()
