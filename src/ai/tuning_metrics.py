"""Compare stochastic motion checkpoints on the validation games."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from ai.constants import player_state_slice
from ai.breakpoints import breakpoint_scores, interior_steps
from ai.motion_sampling import load_policy, sample
from ai.role_reward import (COHORT_ROLES, DB, DL, FEATURES, GROUPS, LINE_FEATURES, OL,
                            RECEIVER_FEATURES, SCALE_FLOORS, TE, WR, features, role_checkpoint_steps)
from common.constants import all_players, team_players
from data.constants import field_scale


_BATCH = 4
_THREADS = 2


def _observed_role_features(roles, observed):
    """Require every relevant player at each frame the native feature uses."""
    offense = np.arange(all_players) >= team_players
    linemen = offense & (roles == OL)
    receivers = offense & np.isin(roles, (WR, TE))
    line = ~offense & (roles == DL)
    backs = ~offense & (roles == DB)
    checkpoints, early, late = role_checkpoint_steps(len(observed) - 1)

    def complete(frames, players):
        return bool(len(frames) and observed[np.ix_(frames, players)].all())

    return np.array([
        complete(early, linemen | line),
        complete(late, linemen | line),
        bool(len(late) and complete([early[-1], late[-1]], linemen | line)),
        complete(early, receivers | backs),
        complete(late, receivers | backs),
        complete(checkpoints, linemen),
        complete(checkpoints, receivers),
        complete(checkpoints, backs),
    ])


def _calibrate(paths, roles, observed):
    values = features(paths, roles)
    usable = np.stack([_observed_role_features(r, m) for r, m in zip(roles, observed)])
    counts = (usable & np.isfinite(values)).sum(axis=0)
    scales = np.full(len(FEATURES), np.nan)
    for j, count in enumerate(counts):
        if count >= 4:
            lo, hi = np.quantile(values[usable[:, j] & np.isfinite(values[:, j]), j], [.25, .75])
            scales[j] = max((hi - lo) / 1.349, SCALE_FLOORS[j])
    return scales, counts


def _mean(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _trajectory_metrics(paths, truth, observed, pairs):
    # Frame zero is supplied to the sampler. Use only measured future positions.
    future_mask = observed[1:]
    target_distance = np.linalg.norm(paths[:, 1:, :, :] - truth[None, 1:], axis=-1)
    pair_distance = np.linalg.norm(paths[pairs[0]] - paths[pairs[1]], axis=-1)
    target_rms = np.sqrt(np.mean(target_distance[:, future_mask] ** 2, axis=1))
    pair_rms = np.sqrt(np.mean(pair_distance[:, 1:][:, future_mask] ** 2, axis=1))
    endpoint = target_distance[:, -1, observed[-1]]
    return {
        "path_energy": float(target_rms.mean() - .5 * pair_rms.mean()),
        "endpoint_error": float(endpoint.mean()) if endpoint.size else None,
        "draw_spread": float(pair_distance[:, -1].mean()),
    }


def _role_metrics(paths, truth, roles, observed, scales, pairs):
    target = features(truth, roles)[0]
    draws = features(paths, roles)
    usable = np.isfinite(target) & np.isfinite(scales) & _observed_role_features(roles, observed)
    groups = [np.flatnonzero(usable[group]) + group.start for group in GROUPS]
    groups = [columns for columns in groups if columns.size]

    def distance(delta):
        squared = [(delta[:, columns] / scales[columns]) ** 2 for columns in groups]
        return np.sqrt(np.mean([x.mean(axis=1) for x in squared], axis=0))

    energy = None
    if groups:
        energy = float(distance(draws - target).mean() -
                       .5 * distance(draws[pairs[0]] - draws[pairs[1]]).mean())
    result = {"role_energy": energy}
    for label, names in (("ol_dl_gap", LINE_FEATURES[:2]), ("wr_te_db_gap", RECEIVER_FEATURES)):
        columns = [FEATURES.index(name) for name in names]
        columns = np.array(columns)[usable[columns]]
        result[f"{label}_observed_yards"] = float(target[columns].mean()) if columns.size else None
        result[f"{label}_generated_yards"] = float(draws[:, columns].mean()) if columns.size else None
    return result


def _aggregate(plays):
    return {
        **{metric: _mean([play[metric] for play in plays]) for metric in plays[0]},
        "n_plays": len(plays),
        "n_role_plays": sum(play["role_energy"] is not None for play in plays),
        "n_endpoint_plays": sum(play["endpoint_error"] is not None for play in plays),
    }


def evaluate_checkpoint(checkpoint: Path, inputs: Path, *, seed=8063, draws=4, device="cpu", breakpoints=3):
    """Return JSON-compatible scores with matched sampling over the validation games."""
    if draws < 2:
        raise ValueError("The energy score needs at least two draws.")
    records = json.loads((inputs / "records.json").read_text(encoding="utf-8"))
    ids = [record["id"] for record in records]
    train = [i for i, record in enumerate(records) if record["split"] == "train"]
    validation = [i for i, record in enumerate(records) if record["split"] == "val"]
    games = sorted({records[i]["game"] for i in validation})
    if not train or not validation:
        raise ValueError("Expected both training and validation records.")
    if set(games) & {record["game"] for record in records if record["split"] != "val"}:
        raise ValueError("Validation games overlap another split.")
    with np.load(inputs / "starts.npz") as starts, np.load(inputs / "references.npz") as references:
        if starts["ids"].tolist() != ids or ("ids" in references and references["ids"].tolist() != ids):
            raise ValueError("Prepared archive IDs do not match the record order.")
        all_anchors = starts["anchors"]
        anchors = all_anchors[validation]
        role_names = starts["roles"]
        role_codes = {name: code for code, name in enumerate(COHORT_ROLES)}
        train_roles = np.vectorize(role_codes.__getitem__)(role_names[train])
        validation_roles = np.vectorize(role_codes.__getitem__)(role_names[validation])
        truth, observed = references["truth"], references["observed"]
        if len(truth) != len(ids) or observed.shape != truth.shape[:-1]:
            raise ValueError("Prepared reference arrays do not match the record count or tracking shape.")
        interior_steps(truth.shape[1] - 1, breakpoints)
        # Older prepared reference archives rely on the original record order.
        # Verify the frame-zero positions against the corresponding snap states.
        scored = train + validation
        if not np.allclose(all_anchors[scored, :, player_state_slice("position")] * field_scale,
                           truth[scored, 0]):
            raise ValueError("Prepared reference positions do not match the snap states.")
        scales, scale_counts = _calibrate(truth[train], train_roles, observed[train])
        truth, observed = truth[validation], observed[validation]
    if not observed[:, 1:].any(axis=(1, 2)).all():
        raise ValueError("A validation play has no measured future positions.")

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_THREADS)
    try:
        model = load_policy(checkpoint, device)
        prediction = sample(model, anchors, draws=draws, seed=seed, batch=_BATCH)
    finally:
        torch.set_num_threads(previous_threads)
    if prediction.shape != (len(validation), draws, *truth.shape[1:]) or not np.isfinite(prediction).all():
        raise ValueError("Sampling returned incomplete or non-finite validation paths.")

    pairs = np.triu_indices(draws, k=1)
    plays = []
    for paths, target, roles, measured in zip(prediction, truth, validation_roles, observed):
        plays.append(_trajectory_metrics(paths, target, measured, pairs) |
                     _role_metrics(paths, target, roles, measured, scales, pairs))
    return {
        **_aggregate(plays),
        "breakpoints": breakpoint_scores(prediction, truth, observed, breakpoints),
        "by_game": {
            game: _aggregate([play for i, play in zip(validation, plays) if records[i]["game"] == game])
            for game in games
        },
        "split": "val",
        "checkpoint": str(checkpoint),
        "seed": seed,
        "draws": draws,
        "sampling_batch": _BATCH,
        "torch_threads": _THREADS,
        "training_plays": len(train),
        "role_calibration": {
            name: {"scale": float(scale) if np.isfinite(scale) else None, "n_plays": int(count)}
            for name, scale, count in zip(FEATURES, scales, scale_counts)
        },
        "definitions": {
            "aggregation": "Equal weight per play, overall and within each game.",
            "energy": "Mean draw-to-target distance minus half the mean distance between distinct draws.",
            "path_energy": "Energy score in yards using RMS Euclidean distance over measured future player-frames.",
            "role_energy": "Energy score on native role features using the square root of equally weighted group mean squared standardized differences. Scales are training IQR/1.349 with native floors.",
            "role_observations": "A role feature is eligible only if all involved players are measured at every frame it uses. The same feature selection is applied to draws.",
            "endpoint_error": "Mean draw-to-target distance over measured players at the terminal step, in yards.",
            "draw_spread": "Mean endpoint distance between distinct draws over all players, in yards.",
            "role_gaps": "Mean nearest-opponent gap in yards across eligible features. Early samples cover the first second and late samples cover the remaining steps through the end. Receiver gaps include WR and TE.",
        },
    }


def _write_atomic(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as file:
        temp_path = Path(file.name)
        try:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            file.close()
            temp_path.unlink()
            raise
    try:
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=8063)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--breakpoints", type=int, default=3, help="Number of evenly spaced interior steps")
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.inputs, seed=args.seed, draws=args.draws,
                                 device=args.device, breakpoints=args.breakpoints)
    _write_atomic(args.output, result)
