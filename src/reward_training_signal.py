"""Measure how changing the terminal reward changes the physical TB residual on training paths."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch.utils.data import default_collate

from ai.all_role_reward import AllRoleReward
from ai.constants import formation_slice, state_dim
from ai.motion_training import MotionBalance, POSITION, ROLE, TRUE_LENGTH
from ai.motion_training import personnel, prepare_training, transform_formation
from ai.research_policy import ResearchPF
from ai.role_reward import NATIVE_TO_COHORT, ROLE_GROUPS, RolePathReward, WeightedRoleReward
from ai.tuning_metrics import _observed_role_features, _write_atomic
from data.constants import field_scale, reward_threshold
from data.datasets import OfflineTrajectoryDataset
from data.play_gfn import PlayEnv, PlayPreprocessor
from data.utils import build_trajectories_from_batch


def describe(values):
    quantiles = np.quantile(values, [0, .25, .5, .75, 1])
    keys = ("min", "p25", "median", "p75", "max", "sd", "rms")
    return dict(zip(keys, map(float, [*quantiles, values.std(), np.sqrt(np.mean(values**2))])))


def load_policies(checkpoint, env):
    policies = []
    for backwards, key in ((False, "pf"), (True, "pb")):
        hp = checkpoint["hyperparameters"] | {"device": torch.device("cpu"), "backwards": backwards}
        policy = ResearchPF(**hp).eval()
        policy.load_state_dict(checkpoint[key], strict=True)
        policy.encoder.checkpoints = False
        policies.append(policy)
    pf, pb = policies
    if pf.reward_kind != "yardage" or not pf.physical_balance:
        raise ValueError("Expected a physical-balance yardage checkpoint.")
    scales = [policy.motion_scale.clone() for policy in policies]
    prepare_training(env, None, pf, pb)
    # Preparation constructs recorded transitions. Restore the checkpoint's own
    # fitted scale and formation encoding for every policy evaluation.
    for policy, scale in zip(policies, scales):
        policy.motion_scale.copy_(scale)
        policy.formation_context = checkpoint["formation_context"]
    starts = torch.stack([item.states.tensor[1] for item in env.containers])
    for item, formation in zip(env.containers, transform_formation(personnel(starts), pf.formation_context)):
        item.states.tensor[1:-1, :, formation_slice] = torch.as_tensor(formation, dtype=item.states.tensor.dtype)
    return pf, pb


def recorded_rewards(env, all_role, pilot_payload):
    states = torch.stack([item.states.tensor for item in env.containers])
    visible = torch.stack([item.motion_observed for item in env.containers])
    if visible.shape != states.shape[:3]:
        raise ValueError("Expected player-level observation flags for every state.")
    physical = states[:, 1:-1]
    paths = physical[..., POSITION].numpy() * field_scale
    roles = NATIVE_TO_COHORT[physical[:, 0, :, ROLE].argmax(-1).numpy()]
    native = RolePathReward.fit(paths, roles)
    pilot_weights = np.array([pilot_payload["group_weights"][group] for group in ROLE_GROUPS])
    pilot = WeightedRoleReward(native.median, native.scale, pilot_weights)
    pilot_values = []
    for path, role, mask in zip(paths, roles, visible[:, 1:-1].numpy()):
        penalties = pilot.group_penalties(path, role, _observed_role_features(role, mask))
        pilot_values.append(np.exp(pilot.log_reward(penalties))[0])
    uniform = replace(all_role, weights=np.full_like(all_role.weights, 1. / len(all_role.weights)))
    rewards = dict(
        yardage=np.array([item.rewards[item.is_terminal.bool()].sum().item() for item in env.containers]),
        all_role=all_role.score_native(states, visible), uniform_all_role=uniform.score_native(states, visible),
        pilot=np.array(pilot_values),
    )
    # Native terminal tensors store rewards in single precision.
    return ({key: values.astype("float32").astype(float) for key, values in rewards.items()},
            int((visible[:, 1:-2] & visible[:, 2:-1]).sum()))


@torch.inference_mode()
def physical_gaps(model, dataset, batch, seed):
    """Evaluate the masked log-PF minus log-PB once, shared by all reward arms."""
    order = np.random.default_rng(seed).permutation(len(dataset))
    if len(order) % batch:
        raise ValueError("Use a batch size that evenly divides the fitting cohort for a common Huber threshold.")
    gaps = np.empty(len(order))
    for indices in order.reshape(-1, batch):
        examples = default_collate([dataset[int(i)] for i in indices])
        trajectories = build_trajectories_from_batch(examples, torch.device("cpu"))
        states = trajectories.states.tensor
        if not (states[1, :, 0, TRUE_LENGTH] == states.shape[0]).all():
            raise ValueError("This diagnostic requires equal, complete native windows.")
        threshold = states.shape[0] * states.shape[1] + 1
        gaps[indices] = (model.get_scores(trajectories, True, 0.) + trajectories.log_rewards).numpy()
    return gaps, threshold


def compare(key, reference, slopes, rewards):
    difference = slopes[key] - slopes[reference]
    n = max(1, len(difference) // 4)
    top = [set(np.argsort(-rewards[arm], kind="stable")[:n]) for arm in (key, reference)]
    return dict(rms=float(np.sqrt(np.mean(difference**2))),
                relative_rms=float(np.linalg.norm(difference) / np.linalg.norm(slopes[reference])),
                same_slope=int((difference == 0).sum()), reversed_sign=int((slopes[key]*slopes[reference] < 0).sum()),
                reward_rank_spearman=float(spearmanr(rewards[key], rewards[reference]).statistic),
                top_quartile_overlap=len(top[0] & top[1]))


def forward_gradients(model, dataset, rewards, log_z, batch, batches, seed):
    """Pair full native training gradients at fixed state, data, and random draws."""
    if batches < 1 or batches * batch > len(dataset):
        raise ValueError("The requested diagnostic batches must fit within the training cohort.")
    model.train()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    parameters = [value for value in model.pf.parameters() if value.requires_grad]
    order = np.random.default_rng(seed).permutation(len(dataset))[:batches * batch]

    def evaluate(examples, indices, key, draw_seed):
        # Restoring buffers also resets training-mode spectral normalization.
        model.load_state_dict(initial)
        model.zero_grad(set_to_none=True)
        model.logZ = torch.tensor(log_z[key])
        torch.manual_seed(draw_seed)
        np.random.seed(draw_seed)
        random.seed(draw_seed)
        paired = list(examples)
        paired[2] = torch.as_tensor(rewards[key][indices], dtype=examples[2].dtype)
        trajectory = build_trajectories_from_batch(paired, torch.device("cpu"))
        loss = model.loss(trajectory, False)
        loss.backward()
        # Include zeros for inactive parameters so both vectors use identical order.
        gradient = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().ravel()
                              for p in parameters]).double()
        if not torch.isfinite(gradient).all() or not torch.isfinite(loss):
            raise ValueError("Nonfinite training gradient or loss.")
        return gradient, loss.item()

    rows = []
    first_repeat = None
    for i, indices in enumerate(order.reshape(batches, batch)):
        examples = default_collate([dataset[int(idx)] for idx in indices])
        draw_seed = seed + i + 1
        yardage, yardage_loss = evaluate(examples, indices, "yardage", draw_seed)
        role, role_loss = evaluate(examples, indices, "all_role", draw_seed)
        if i == 0:
            repeat, _ = evaluate(examples, indices, "yardage", draw_seed)
            first_repeat = float((repeat - yardage).abs().max())
            torch.testing.assert_close(repeat, yardage, atol=0, rtol=0)
        norm_y, norm_r = float(yardage.norm()), float(role.norm())
        difference = float((role - yardage).norm())
        rows.append(dict(batch=i+1, stochastic_seed=draw_seed, yardage_loss=yardage_loss, role_loss=role_loss,
                         yardage_norm=norm_y, role_norm=norm_r, difference_norm=difference,
                         relative_difference=difference/norm_y, cosine=float(torch.dot(yardage, role))/(norm_y*norm_r)))
    root_sum_squares = lambda key: np.linalg.norm([row[key] for row in rows])
    return dict(training_plays=len(dataset), sampled_plays=len(order), batch_size=batch, batches=batches, seed=seed,
                number_of_forward_parameters=sum(p.numel() for p in parameters),
                all_role_vs_yardage_relative_rms=float(root_sum_squares("difference_norm") / root_sum_squares("yardage_norm")),
                median_cosine=float(np.median([row["cosine"] for row in rows])),
                first_yardage_replay_max_abs_gradient_change=first_repeat, per_batch=rows,
                method="Training mode, both policies at the saved step; same batch, model and RNG state for each arm. "
                       "Differentiate the full native objective once per arm with independent graphs and compare "
                       "all forward parameters before clipping or any optimizer step.")


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    frame = pd.read_parquet(args.inputs / "train.parquet")
    ids = set(frame.index.get_level_values(0))
    training = [row for row in json.loads((args.inputs / "records.json").read_text()) if row["split"] == "train"]
    if ids != {row["id"] for row in training} or not ids:
        raise ValueError("Training rows must match the manifest's complete fitting cohort.")
    env = PlayEnv([frame], PlayPreprocessor(state_dim))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    pf, pb = load_policies(checkpoint, env)
    all_role = AllRoleReward.from_dict(json.loads(args.irl.read_text()))
    rewards, transitions = recorded_rewards(env, all_role, json.loads(args.pilot.read_text()))
    log_z = {k: float(np.float32(np.log(v.sum()+1e-12))) for k, v in rewards.items()}
    np.testing.assert_allclose(log_z["yardage"], float(checkpoint["log_z"]), atol=2e-6)
    model = MotionBalance(pf, pb, logZ=torch.tensor(log_z["yardage"]))
    gap, threshold = physical_gaps(model, OfflineTrajectoryDataset(env.containers), args.batch, args.seed)
    log_reward = {k: np.log(v.clip(max=reward_threshold)) for k, v in rewards.items()}
    offsets = {k: log_z[k]-v for k, v in log_reward.items()}
    residuals = {k: gap+v for k, v in offsets.items()}
    slopes = {k: np.clip(v, -threshold, threshold) for k, v in residuals.items()}
    report = dict(training_plays=len(ids), games=len({row["game"] for row in training}), batch=args.batch,
                  policy_step=pf.get_step(), seed=args.seed, huber_threshold=threshold,
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  irl_sha256=hashlib.sha256(args.irl.read_bytes()).hexdigest(), cadence=all_role.cadence,
                  measured_physical_transitions=transitions, physical_log_probability_gap=describe(gap), rewards={})
    for k, r in rewards.items():
        report["rewards"][k] = dict(log_z=log_z[k], reward=describe(r), log_reward=describe(log_reward[k]),
                                    reward_iqr=float(np.subtract(*np.quantile(r, [.75, .25]))),
                                    effective_offset=describe(offsets[k]), residual=describe(residuals[k]),
                                    slope=describe(slopes[k]), saturated=int((abs(residuals[k]) >= threshold).sum()),
                                    vs_yardage=compare(k, "yardage", slopes, rewards))
    report["all_role_vs_alternatives"] = {k: compare("all_role", k, slopes, rewards) for k in rewards if k != "all_role"}
    report["interpretation"] = (
        "Each derivative is with respect to the fixed sum of masked log PF minus log PB per complete training trajectory, "
        f"before the common TB loss multiplier, optimizer clipping and network Jacobians. All {len(ids)} train-only plays "
        "have identical normalized lengths. This evaluates one yardage-trained checkpoint under matched random innovations; "
        "it does not measure parameter gradient norms or retraining effects. Pilot centers/scales follow native 2018 fit "
        "and group scoring applies the observation mask. Uniform all-role has the same frozen external calibration, masks "
        "and strength as fitted all-role. Top quartile uses stable array order for any tied rewards."
    )
    _write_atomic(args.output, report)
    if args.gradients:
        # Use the saved training checkpointing convention for this backward pass.
        for policy in (pf, pb):
            policy.encoder.checkpoints = checkpoint["hyperparameters"].get("activation_checkpointing", True)
        direct = forward_gradients(model, OfflineTrajectoryDataset(env.containers), rewards, log_z,
                                   args.batch, args.gradient_batches, args.seed)
        for key in ("checkpoint_sha256", "irl_sha256", "policy_step", "cadence"):
            direct[key] = report[key]
        _write_atomic(args.gradients, direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Prepared 2018 season directory")
    parser.add_argument("checkpoint", type=Path, help="Frozen physical-balance yardage checkpoint")
    parser.add_argument("irl", type=Path, help="Frozen all-role IRL JSON")
    parser.add_argument("pilot", type=Path, help="Three-group pilot coefficient JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2784)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--gradients", type=Path, help="Optional output for paired pre-clipping forward gradients")
    parser.add_argument("--gradient-batches", type=int, default=8)
    run(parser.parse_args())
