"""Compare frozen football policies on the same held-out snaps and innovations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ai.breakpoints import breakpoint_scores
from ai.all_role_reward import AllRoleReward, MEASURES, ROLE_NAMES, measurements
from ai.constants import player_state_slice, x_axis, y_axis
from ai.motion_sampling import load_policy, sample
from ai.role_reward import COHORT_ROLES
from ai.tuning_metrics import _aggregate, _calibrate, _role_metrics, _trajectory_metrics, _write_atomic
from common.constants import defense_slots, offense_slots
from data.constants import field_scale
from data.verify_final_cohorts import digest


def _movement(draws, truth, valid, pairs):
    """All arguments refer to the same measured players within this snap."""
    result = _trajectory_metrics(draws, truth, valid, pairs)
    visible = valid[-1] & valid[0]
    if visible.any():
        targets = truth[-1, visible] - truth[0, visible]
        generated = draws[:, -1, visible] - draws[:, 0, visible]
        result.update(tracked_abs_downfield=float(np.abs(targets[:, x_axis]).mean()),
                      tracked_abs_lateral=float(np.abs(targets[:, y_axis]).mean()),
                      generated_abs_downfield=float(np.abs(generated[..., x_axis]).mean()),
                      generated_abs_lateral=float(np.abs(generated[..., y_axis]).mean()))
    return result


def _means(rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    result = {"n_plays": len(rows)}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def endpoint_coverage(draws, truth, observed):
    """Fraction of recorded endpoint coordinates inside the sampled min-to-max range."""
    visible = observed[-1]
    result = dict(endpoint_coverage_downfield=None, endpoint_coverage_lateral=None)
    if visible.any():
        ends = draws[:, -1, visible]
        actual = truth[-1, visible]
        covered = (ends.min(axis=0) <= actual) & (actual <= ends.max(axis=0))
        result.update(zip(result, covered.mean(axis=0).tolist()))
    return result


def club_motion(draws, truth, valid):
    groups = {"defense": defense_slots, "offense": offense_slots}
    result = {}
    for side, slots in groups.items():
        selected = valid[0, slots] & valid[-1, slots]
        if selected.any():
            real = (truth[-1, slots] - truth[0, slots])[selected].mean(axis=0)
            virtual = (draws[:, -1, slots] - draws[:, 0, slots])[:, selected].mean(axis=1)
            for axis, dimension in enumerate(("downfield", "lateral")):
                result[f"{side}_tracked_center_abs_{dimension}"] = float(abs(real[axis]))
                result[f"{side}_generated_center_abs_{dimension}"] = float(abs(virtual[:, axis]).mean())
    return result


def role_geometry_energy(draws, truth, roles, observed, scale, cadence):
    """One equal vote per present role, with metrics on the common measured support."""
    features = measurements(np.concatenate([truth[None], draws]), roles, observed, cadence) / scale
    grouped = features.reshape(len(features), len(ROLE_NAMES), len(MEASURES))
    a, b = np.triu_indices(len(draws), k=1)
    target_sq, spread_sq, per_role = [], [], {}
    for i, role in enumerate(ROLE_NAMES):
        valid = np.isfinite(grouped[:, i]).all(axis=0)
        if valid.any():
            values = grouped[:, i][:, valid]
            target = ((values[1:] - values[0])**2).mean(axis=-1)
            spread = ((values[1:][a] - values[1:][b])**2).mean(axis=-1)
            per_role[role] = float(np.sqrt(target).mean() - .5 * np.sqrt(spread).mean())
            target_sq.append(target)
            spread_sq.append(spread)
    overall = None if not target_sq else float(np.sqrt(np.mean(target_sq, axis=0)).mean() -
                                                .5 * np.sqrt(np.mean(spread_sq, axis=0)).mean())
    return overall, per_role


def paired_metric(left, right, games, metric):
    """Compare the same measurable plays for each policy, overall and within game."""
    values = [(game, a[metric] - b[metric]) for a, b, game in zip(left, right, games, strict=True)
              if a[metric] is not None and b[metric] is not None]
    differences = np.array([v for _, v in values], dtype=float)
    by_game, counts = {}, {}
    for game in np.unique(games):
        deltas = [v for g, v in values if g == game]
        by_game[str(game)] = float(np.mean(deltas)) if deltas else None
        counts[str(game)] = len(deltas)
    return dict(mean=float(differences.mean()) if len(differences) else None, n_paired=len(differences),
                plays_lower=int((differences < 0).sum()), plays_higher=int((differences > 0).sum()),
                by_game=by_game, n_paired_by_game=counts)


def compare(inputs, policy_files, output, *, draws=16, seed=12091, batch=4, viewer=None, display=(),
            geometry_fit=None, geometry_cadence=6, velocity_controls=False, verified_inputs=None):
    if draws < 2:
        raise ValueError("Comparisons require at least two draws")
    input_hashes = {name: digest(inputs / name) for name in ("records.json", "starts.npz", "references.npz")}
    if verified_inputs:
        verified = json.loads(verified_inputs.read_text())["season2018"]["inputs_sha256"]
        if any(verified.get(name) != value for name, value in input_hashes.items()):
            raise ValueError("Comparison inputs differ from the verified 2018 cohort.")
    rows = json.loads((inputs / "records.json").read_text())
    games = np.array([r["game"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    if any(len(np.unique(splits[games == g])) != 1 for g in np.unique(games)):
        raise ValueError("A game occurs in multiple splits")
    train, test = (np.flatnonzero(splits == s) for s in ("train", "test"))
    if not len(train) or not len(test):
        raise ValueError("Both the fitting split and a game-disjoint test split are required")
    with np.load(inputs / "starts.npz") as starts, np.load(inputs / "references.npz") as refs:
        ids = starts["ids"]
        if ids.tolist() != [r["id"] for r in rows] or ("ids" in refs and not np.array_equal(ids, refs["ids"])):
            raise ValueError("Start and tracking IDs differ")
        roles = np.vectorize(COHORT_ROLES.index)(starts["roles"])
        truth, measured = refs["truth"], refs["observed"]
        scales, _ = _calibrate(truth[train], roles[train], measured[train])
        anchors, origins = starts["anchors"][test], starts["origin"][test]
        truth, measured, roles = truth[test], measured[test], roles[test]
    np.testing.assert_allclose(anchors[..., player_state_slice("position")] * field_scale, truth[:, 0], atol=3e-5)
    test_games = games[test]
    pairs = np.triu_indices(draws, k=1)
    horizon = truth.shape[1] - 1
    calibration = None
    if geometry_fit:
        calibration = AllRoleReward.from_dict(json.loads(geometry_fit.read_text()), cadence=geometry_cadence)
        if calibration.steps != horizon:
            raise ValueError(f"Role geometry calibration uses {calibration.steps} transitions, but references use {horizon}.")
    reports, played, details = {}, {}, {}
    models = {label: (path, None) for label, path in policy_files.items()}
    if velocity_controls:
        for label, control in (("Constant velocity", "constant"), ("Velocity with fitted noise", "noise")):
            if label in models:
                raise ValueError(f"Reserved control label: {label}")
            models[label] = (next(iter(policy_files.values())), control)
    torch.set_num_threads(2)
    for label, (file, control) in models.items():
        print(f"Scoring {label}", flush=True)
        if control == "constant":
            frames = np.arange(truth.shape[1], dtype=anchors.dtype)[None, :, None, None]
            trajectory = (anchors[:, None, :, player_state_slice("position")]
                          + frames * anchors[:, None, :, player_state_slice("velocity")]) * field_scale
            paths = np.broadcast_to(trajectory[:, None], (len(test), draws, *truth.shape[1:]))
        else:
            paths = sample(load_policy(file), anchors, draws=draws, seed=seed, batch=batch,
                           action_seed=seed + 1000003, prior_only=control == "noise")
        if paths.shape != (len(test), draws, *truth.shape[1:]) or not np.isfinite(paths).all():
            raise ValueError("Unexpected model output on reserved starts")
        scores, teams = [], []
        by_role = {r: [] for r in COHORT_ROLES}
        for samples_i, truth_i, roles_i, mask_i in zip(paths, truth, roles, measured, strict=True):
            if not mask_i[1:].any():
                raise ValueError("Missing observed future for an evaluation play")
            scores.append(_trajectory_metrics(samples_i, truth_i, mask_i, pairs) |
                          endpoint_coverage(samples_i, truth_i, mask_i) |
                          _role_metrics(samples_i, truth_i, roles_i, mask_i, scales, pairs))
            teams.append(club_motion(samples_i, truth_i, mask_i))
            per_role = {}
            if calibration:
                energy, per_role = role_geometry_energy(samples_i, truth_i, roles_i, mask_i,
                                                        calibration.scale, calibration.cadence)
                scores[-1]["all_role_geometry_energy"] = energy
            for code, role in enumerate(COHORT_ROLES):
                member = roles_i == code
                if member.any() and mask_i[1:, member].any():
                    by_role[role].append(_movement(samples_i[:, :, member], truth_i[:, member],
                                                   mask_i[:, member], pairs))
                    if role in per_role:
                        by_role[role][-1]["geometry_energy"] = per_role[role]
        reports[label] = dict(checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                             overall=_aggregate(scores), by_role={k: _means(v) for k, v in by_role.items()},
                             team_motion=_means(teams),
                             checkpoints=breakpoint_scores(paths, truth, measured, min(5, horizon - 1)),
                             by_game={str(g): _aggregate([s for s, game in zip(scores, test_games) if game == g])
                                      for g in np.unique(test_games)})
        if control == "constant":
            reports[label].pop("checkpoint_sha256")
        elif control == "noise":
            reports[label]["training_scale_source_sha256"] = reports[label].pop("checkpoint_sha256")
        details[label] = scores
        if viewer and label in display:
            played[label] = paths
    contrasts = {}
    for i, label in enumerate(models):
        for other in list(models)[:i]:
            metrics = ["path_energy", "role_energy", "endpoint_error"]
            if calibration:
                metrics.append("all_role_geometry_energy")
            contrasts[f"{label} minus {other}"] = {
                metric: paired_metric(details[label], details[other], test_games, metric) for metric in metrics}
    _write_atomic(output, dict(split="test", train_plays=len(train), test_plays=len(test), draws=draws,
                               inputs_sha256=input_hashes, verified_inputs_sha256=digest(verified_inputs) if verified_inputs else None,
                               horizon=horizon, all_role_geometry_cadence=calibration.cadence if calibration else None,
                               all_role_scale_sha256=hashlib.sha256(geometry_fit.read_bytes()).hexdigest() if geometry_fit else None,
                               draw_seed=seed, action_seed=seed + 1000003, batch=batch,
                               endpoint_range_nominal=(draws-1)/(draws+1),
                               scores=reports, paired_differences=contrasts))
    if viewer:
        from visualization.motion_web import export_motion_html
        export_motion_html(viewer, truth, played, origins, ids[test], roles, test_games)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", nargs=2, metavar=("LABEL", "CHECKPOINT"), action="append", required=True)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=12091)
    parser.add_argument("--geometry-fit", type=Path, help="Frozen pretraining scales for equal-role scoring")
    parser.add_argument("--verified-inputs", type=Path, help="Require the raw-verified 2018 starts, futures and manifest.")
    parser.add_argument("--geometry-cadence", type=int, default=6, help="Scoring stride in loaded fit (default: 6 frames)")
    parser.add_argument("--velocity-controls", action="store_true",
                        help="Include constant velocity and random acceleration using the first policy's training scale")
    parser.add_argument("--viewer", type=Path)
    parser.add_argument("--display", nargs="+", default=[])
    args = parser.parse_args()
    policies = {name: Path(path) for name, path in args.policy}
    if len(policies) != len(args.policy) or set(args.display) - policies.keys():
        parser.error("Supply unique policy names and select viewer labels from those names")
    compare(args.inputs, policies, args.output, draws=args.draws, seed=args.seed, viewer=args.viewer,
            display=args.display or list(policies), geometry_fit=args.geometry_fit,
            geometry_cadence=args.geometry_cadence, velocity_controls=args.velocity_controls, verified_inputs=args.verified_inputs)
