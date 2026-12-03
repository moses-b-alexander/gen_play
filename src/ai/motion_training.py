"""Native GFlowNet training adapter for complete research windows."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import torch

from ai.constants import action_dim, formation_slice, player_state_slice, state_dim, state_index
from ai.role_reward import NATIVE_TO_COHORT, RolePathReward
from common.constants import all_players, fps
from data.constants import field_scale, km_num_clusters, motion_frames, motion_rows, motion_steps
from gflownet.base import TBGFlowNet
from gflownet.prob_calculations import get_trajectory_pfs_and_pbs


PERSONNEL_COLUMNS = [state_index[f"player_position_{role}"] for role in ("rb", "wr", "te", "ol", "db", "lb", "dl")]
POST_SNAP = state_index["player_post_snap"]
TRUE_LENGTH = state_index["play_true_length"]
POSITION = player_state_slice("position")
VELOCITY = player_state_slice("velocity")
ROLE = player_state_slice("role")


def personnel(starts):
    """Count RB, WR, TE, OL, DB, LB and DL from observed native player roles."""
    return starts[..., PERSONNEL_COLUMNS].sum(-2).detach().cpu().numpy()


def fit_formation(counts):
    active = np.flatnonzero(counts.var(axis=0) > 0)
    payload = {"version": 1, "columns": active.tolist()}
    if len(active):
        scaler = StandardScaler().fit(counts[:, active])
        features = scaler.transform(counts[:, active])
        model = KMeans(n_clusters=min(km_num_clusters, len(np.unique(features, axis=0))),
                       n_init="auto", random_state=1).fit(features)
        payload.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                       centers=model.cluster_centers_.tolist())
    return payload


def transform_formation(counts, payload):
    """Use the checkpoint's fitted personnel transform, independently of the query cohort."""
    if payload.get("version") != 1:
        raise ValueError("Unknown GFlowNet formation transform version")
    cols = payload["columns"]
    if not cols:
        return np.zeros((len(counts), formation_slice.stop - formation_slice.start))
    scaled = (counts[:, cols] - np.asarray(payload["mean"])) / np.asarray(payload["scale"])
    distances = np.linalg.norm(scaled[:, None, :] - np.asarray(payload["centers"])[None, :, :], axis=-1)
    logits = -distances / distances.mean(axis=1, keepdims=True).clip(min=1e-8)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return np.column_stack([distances.min(axis=1), -(weights * np.log(weights + 1e-6)).sum(axis=1)])


def prepare_training(env, validation, forward, backward, fit_containers=None):
    fitting = env.containers if fit_containers is None else fit_containers
    fitted = torch.stack([c.states.tensor for c in fitting])
    physical_states = fitted[:, 1:-1]
    if fitted.shape[1:] != (motion_rows, all_players, state_dim) or not (physical_states[..., POST_SNAP] == 1).all():
        raise ValueError(f"Research training requires {motion_frames} observed post-snap frames per play plus source and sink")
    positions = physical_states[..., POSITION]
    moves = positions[:, 1:] - positions[:, :-1]
    if forward.center == "velocity":
        moves -= physical_states[:, :-1, :, VELOCITY]
    masks = [getattr(container, "motion_observed", None) for container in fitting]
    if any(mask is not None for mask in masks):
        observed = torch.stack([
            mask if mask is not None else torch.ones_like(fitted[0, ..., POST_SNAP], dtype=torch.bool)
            for mask in masks
        ])[:, 1:-1]
        valid_moves = observed[:, :-1] & observed[:, 1:]
        if forward.center == "velocity":
            # At the anchor the incoming velocity comes from pre-snap tracking.
            valid_moves[:, 1:] &= observed[:, :-2]
        scale = (
            moves.square().masked_fill(~valid_moves[..., None], 0).sum((0, 1, 2))
            / valid_moves.sum().clamp_min(1)
        ).sqrt()
    else:
        scale = moves.square().mean((0, 1, 2)).sqrt()
    scale = scale.clamp_min(1e-6)
    for policy in (forward, backward):
        policy.motion_scale.copy_(scale)
    starts = physical_states[:, 0]
    formation_context = fit_formation(personnel(starts))
    forward.formation_context = formation_context
    backward.formation_context = formation_context
    reward = None
    frozen_role = getattr(forward, "all_role_irl", None)
    if forward.reward_kind == "role":
        roles = NATIVE_TO_COHORT[starts[..., ROLE].argmax(-1).cpu().numpy()]
        training_paths = positions.cpu().numpy() * field_scale
        role_profile = getattr(forward, "role_profile", None)
        coefficients = getattr(forward, "role_coefficients", None)
        if frozen_role is not None:
            from ai.all_role_reward import AllRoleReward
            reward = AllRoleReward.from_dict(frozen_role, cadence=forward.role_cadence)
            if reward.steps != motion_steps:
                raise ValueError(
                    f"All-role reward uses {reward.steps} transitions, but this run uses {motion_steps}. "
                    "Use a calibration fitted for this Max Window."
                )
        elif coefficients is not None:
            from ai.role_reward import ROLE_GROUPS, WeightedRoleReward
            native = RolePathReward.fit(training_paths, roles)
            reward = WeightedRoleReward(native.median, native.scale, np.array([coefficients[k] for k in ROLE_GROUPS]),
                                        calibrated_steps=native.calibrated_steps)
        elif role_profile is None:
            reward = RolePathReward.fit(training_paths, roles)
        else:
            from ai.role_tuning import TunedRolePathReward
            reward = TunedRolePathReward.fit(training_paths, roles, role_profile)
    cohorts = [fitting]
    if validation is not None and validation.containers:
        cohorts.append(validation.containers)
    for containers in cohorts:
        starts = torch.stack([c.states.tensor[1] for c in containers])
        formation = transform_formation(personnel(starts), formation_context)
        for i, container in enumerate(containers):
            states, actions = container.states.tensor, container.actions.tensor
            physical_states = states[1:-1]
            if states.shape != (motion_rows, all_players, state_dim) or not (physical_states[..., POST_SNAP] == 1).all():
                raise ValueError(f"Incomplete {motion_steps}-transition window")
            physical_states[..., formation_slice] = states.new_tensor(formation[i])
            physical_states[..., TRUE_LENGTH] = motion_rows
            positions = physical_states[..., POSITION]
            actions.zero_()
            actions[0] = physical_states[0, :, VELOCITY]
            actions[1:motion_frames] = positions[1:] - positions[:-1]
            if reward is not None:
                if frozen_role is not None:
                    values = reward.score_native(states, observed=getattr(container, "motion_observed", None))
                else:
                    values = reward.score_native(states)
                container.rewards[container.is_terminal.bool()] = float(values[0])


class MotionBalance(TBGFlowNet):
    def get_scores(self, trajectories, inference, fill_value):
        motion_observed = trajectories.motion_observed
        if not self.pf.physical_balance and motion_observed is None:
            return super().get_scores(trajectories, inference, fill_value)
        forward, backward = get_trajectory_pfs_and_pbs(
            self.pf, self.pb, trajectories, inference, fill_value)
        observed = trajectories.states.tensor[..., 0, TRUE_LENGTH] > 1
        physical_move = (observed[:-1] & observed[1:])[..., None].to(forward.device)
        if motion_observed is not None:
            physical_move = physical_move & motion_observed[:-1] & motion_observed[1:]
        return (forward - backward).masked_fill(~physical_move, 0).sum((0, 2)) - trajectories.log_rewards

    def loss(self, trajectories, inference):
        output = []
        self.pf.parameter_observer = output.append
        try:
            balance = super().loss(trajectories, inference)
        finally:
            self.pf.parameter_observer = None
        batch = trajectories.states.tensor.shape[1]
        mean, sigma = output.pop().reshape(2, motion_frames, batch, all_players, action_dim)[:, :motion_steps].unbind(0)
        target = trajectories.actions.tensor[1:motion_frames].to(mean.device)
        likelihood_terms = .5 * ((target - mean) / sigma).square() + torch.log(sigma / self.pf.motion_scale)
        valid = None
        if trajectories.motion_observed is not None:
            observed = trajectories.motion_observed[1:motion_frames + 1].to(mean.device)
            valid = (observed[:-1] & observed[1:])[..., None]
        likelihood = self.mean_observed(likelihood_terms, valid)
        loss = likelihood + self.pf.balance_weight * balance / ((batch * motion_rows + 1) * motion_steps * all_players)
        if self.pf.window_weight:
            # Sum signed one-step errors on overlapping ten-frame recorded histories.
            # The same observed velocity is subtracted from each side of each acceleration target.
            errors = (mean - target) / self.pf.motion_scale
            window_steps = min(fps // 3, motion_steps)
            window_error = errors.unfold(0, window_steps, 1).sum(-1)
            valid_windows = None if valid is None else valid.unfold(0, window_steps, 1).all(-1)
            loss = loss + self.pf.window_weight * self.mean_observed(window_error.square(), valid_windows) / (2 * window_steps)
        if getattr(self.pf, "energy_weight", 0.):
            loss = loss + self.pf.energy_weight * self.displacement_energy(
                mean, sigma, target, valid, self.pf.motion_scale, self.pf.energy_stride)
        return loss

    @classmethod
    def displacement_energy(cls, mean, sigma, target, valid, scale, stride):
        """Marginal Gaussian CRPS for displacements over nonoverlapping teacher-forced intervals."""
        # Accumulate independent action innovations conditional on the recorded history.
        # A shorter final interval uses its own duration for scale normalization.
        total = mean.new_zeros(())
        count = mean.new_zeros(())
        for start in range(0, len(mean), stride):
            end = min(start + stride, len(mean))
            delta = (mean[start:end] - target[start:end]).sum(0)
            std = sigma[start:end].square().sum(0).sqrt()
            z = delta / std
            crps = (delta * torch.erf(z * 2**-.5) + std *
                    ((2 / np.pi)**.5 * torch.exp(-.5 * z.square()) - np.pi**-.5))
            terms = crps / (scale * (end - start)**.5)
            if valid is None:
                total = total + terms.sum()
                count = count + terms.numel()
            else:
                visible = valid[start:end].all(0).expand_as(terms)
                total = total + terms.masked_fill(~visible, 0).sum()
                count = count + visible.sum()
        return total / count.clamp_min(1)

    @staticmethod
    def mean_observed(values, valid):
        if valid is None:
            return values.mean()
        valid = valid.expand_as(values)
        return values.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
