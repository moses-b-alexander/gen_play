"""Fit three terminal-reward weights by contrasting tracking with same-snap GFlowNet draws."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

from ai.motion_sampling import load_policy, sample
from ai.role_reward import COHORT_ROLES, ROLE_GROUPS, RolePathReward, WeightedRoleReward
from ai.tuning_metrics import _observed_role_features, _write_atomic


def summarize(scores):
    margin = scores[:, :1] - scores[:, 1:]
    return dict(plays=len(scores),
                choice_loss=float((logsumexp(scores, axis=1) - scores[:, 0]).mean()),
                beats_draw_fraction=float(((margin > 0) + .5 * (margin == 0)).mean()))


def matched_penalties(calibration, truth, predictions, roles, observed):
    # Use the recorded measurement mask for all alternatives from this snap.
    return np.stack([
        calibration.group_penalties(np.concatenate([target[None], draws_i]), role, _observed_role_features(role, mask))
        for target, draws_i, role, mask in zip(truth, predictions, roles, observed, strict=True)
    ])


def rank_comparison(calibration, penalties, weights):
    prior = np.full(len(ROLE_GROUPS), 1 / len(ROLE_GROUPS))
    return {name: summarize(WeightedRoleReward(calibration.median, calibration.scale, w).log_reward(penalties))
            for name, w in (("equal", prior), ("fitted", weights))}


def fit(inputs, checkpoint, *, per_game=4, draws=4, seed=7213):
    if per_game < 1 or draws < 2:
        raise ValueError("Select at least one start per training game and two draws per start")
    rows = json.loads((inputs / "records.json").read_text())
    games = np.array([row["game"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    if any(len(set(splits[games == game])) != 1 for game in set(games)):
        raise ValueError("Games must belong to exactly one split")
    train = np.flatnonzero(splits == "train")
    validation = np.flatnonzero(splits == "val")
    rng = np.random.default_rng(71)
    sampled = []
    for game in np.unique(games[train]):
        members = train[games[train] == game]
        sampled.extend(rng.choice(members, min(per_game, len(members)), replace=False))
    indices = np.r_[np.sort(sampled), validation]
    with np.load(inputs / "starts.npz") as starts, np.load(inputs / "references.npz") as ref:
        ids = starts["ids"]
        if ids.tolist() != [r["id"] for r in rows] or ("ids" in ref and not np.array_equal(ref["ids"], ids)):
            raise ValueError("Start and reference IDs must match the record order")
        truth = ref["truth"]
        observed = ref["observed"][indices]
        roles = np.vectorize(COHORT_ROLES.index)(starts["roles"])
        calibration = RolePathReward.fit(truth[train], roles[train])
        anchors = starts["anchors"][indices]
        truth, roles = truth[indices], roles[indices]
    model = load_policy(checkpoint, "cpu")
    predictions = sample(model, anchors, draws=draws, seed=seed, batch=4)
    if predictions.shape != (len(indices), draws, *truth.shape[1:]) or not np.isfinite(predictions).all():
        raise ValueError("Expected finite, matching same-snap candidate trajectories")
    np.testing.assert_allclose(predictions[:, :, 0], np.broadcast_to(truth[:, None, 0], predictions[:, :, 0].shape), atol=3e-5)
    penalties = matched_penalties(calibration, truth, predictions, roles, observed)
    # Match the observed feature support within each snap; never reward filled-in tracking.
    eligible = np.isfinite(penalties).any(axis=-1).all(axis=1)
    fit_rows = eligible & (splits[indices] == "train")
    val_rows = eligible & (splits[indices] == "val")
    if not fit_rows.any() or not val_rows.any():
        raise ValueError("Need measurable comparisons on both training and validation starts")
    baseline = np.full(len(ROLE_GROUPS), 1 / len(ROLE_GROUPS))
    def logits(w, data):
        # The optimizer may temporarily evaluate weights just outside the simplex.
        available = np.isfinite(data) @ w
        return -.5 * (np.nan_to_num(data) @ w) / available

    def loss(w):
        s = logits(w, penalties[fit_rows])
        return (logsumexp(s, axis=1) - s[:, 0]).mean() + .25 * np.square(w - baseline).sum()

    solution = minimize(loss, baseline, method="SLSQP", bounds=[(.05, 1.)] * len(baseline),
                        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1.)], options=dict(ftol=1e-12))
    if not solution.success:
        raise RuntimeError(solution.message)
    def evaluate(mask):
        return rank_comparison(calibration, penalties[mask], solution.x)

    return dict(group_weights=dict(zip(ROLE_GROUPS, solution.x.tolist())), strength=.5,
                calibration_plays=len(train), steps=truth.shape[1] - 1, sampled_training_starts=len(sampled),
                sampling_seed=seed, start_selection_seed=71, per_training_game=per_game, draws=draws,
                min_group_weight=.05, shrinkage=.25,
                proposal_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                training=evaluate(fit_rows), validation=evaluate(val_rows),
                validation_by_game={str(game): evaluate(val_rows & (games[indices] == game))
                                    for game in np.unique(games[indices][val_rows])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-game", type=int, default=4)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7213)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = fit(args.inputs, args.checkpoint, per_game=args.per_game, draws=args.draws, seed=args.seed)
    _write_atomic(args.output, result)
    print(json.dumps(result, indent=2))
