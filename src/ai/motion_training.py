"""Native GFlowNet training adapter for complete 60-transition research windows."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import torch

from ai.role_reward import NATIVE_TO_COHORT, RolePathReward
from gflownet.base import TBGFlowNet
from gflownet.prob_calculations import get_trajectory_pfs_and_pbs


def personnel(starts):
    """Count RB, WR, TE, OL, DB, LB and DL from observed native player roles."""
    return starts[..., [36, 38, 37, 34, 30, 32, 31]].sum(-2).detach().cpu().numpy()


def fit_formation(counts):
    active = np.flatnonzero(counts.var(axis=0) > 0)
    payload = {"version": 1, "columns": active.tolist()}
    if len(active):
        scaler = StandardScaler().fit(counts[:, active])
        features = scaler.transform(counts[:, active])
        model = KMeans(n_clusters=min(16, len(np.unique(features, axis=0))),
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
        return np.zeros((len(counts), 2))
    scaled = (counts[:, cols] - np.asarray(payload["mean"])) / np.asarray(payload["scale"])
    distances = np.linalg.norm(scaled[:, None, :] - np.asarray(payload["centers"])[None, :, :], axis=-1)
    logits = -distances / distances.mean(axis=1, keepdims=True).clip(min=1e-8)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return np.column_stack([distances.min(axis=1), -(weights * np.log(weights + 1e-6)).sum(axis=1)])


def prepare_training(env, validation, forward, backward, fit_containers=None):
    fitting = env.containers if fit_containers is None else fit_containers
    fitted = torch.stack([c.states.tensor for c in fitting])
    if fitted.shape[1:] != (63, 22, 48) or not (fitted[:, 1:62, :, 40] == 1).all():
        raise ValueError("Research training requires 61 observed post-snap frames per play plus source and sink")
    moves = fitted[:, 2:62, :, 43:45] - fitted[:, 1:61, :, 43:45]
    if forward.center == "velocity":
        moves -= fitted[:, 1:61, :, 41:43]
    scale = moves.square().mean((0, 1, 2)).sqrt().clamp_min(1e-6)
    for policy in (forward, backward):
        policy.motion_scale.copy_(scale)
    formation_context = fit_formation(personnel(fitted[:, 1]))
    forward.formation_context = formation_context
    backward.formation_context = formation_context
    reward = None
    if forward.reward_kind == "role":
        roles = NATIVE_TO_COHORT[fitted[:, 1, :, 30:39].argmax(-1).cpu().numpy()]
        reward = RolePathReward.fit(fitted[:, 1:62, :, 43:45].cpu().numpy() * [100., 80/3], roles)
    for cohort in (env, validation):
        if cohort is None:
            continue
        starts = torch.stack([c.states.tensor[1] for c in cohort.containers])
        formation = transform_formation(personnel(starts), formation_context)
        for i, container in enumerate(cohort.containers):
            states, actions = container.states.tensor, container.actions.tensor
            if states.shape != (63, 22, 48) or not (states[1:62, :, 40] == 1).all():
                raise ValueError("Incomplete 60-transition window")
            states[1:62, :, 9:11] = states.new_tensor(formation[i])
            states[1:62, :, 27] = 63
            actions.zero_()
            actions[0] = states[1, :, 41:43]
            actions[1:61] = states[2:62, :, 43:45] - states[1:61, :, 43:45]
            if reward is not None:
                container.rewards[container.is_terminal.bool()] = float(reward.score_native(states)[0])
        if reward is not None:
            total = sum(c.rewards[c.is_terminal.bool()].sum().item() for c in cohort.containers)
            cohort.log_z = np.float32(np.log(total))


class MotionBalance(TBGFlowNet):
    def get_scores(self, trajectories, inference, fill_value):
        if not self.pf.physical_balance:
            return super().get_scores(trajectories, inference, fill_value)
        forward, backward = get_trajectory_pfs_and_pbs(
            self.pf, self.pb, trajectories, inference, fill_value)
        observed = trajectories.states.tensor[..., 0, 27] > 1
        physical_move = (observed[:-1] & observed[1:]).to(forward.device)
        return ((forward - backward) * physical_move[..., None]).sum((0, 2)) - trajectories.log_rewards

    def loss(self, trajectories, inference):
        output = []
        self.pf.parameter_observer = output.append
        try:
            balance = super().loss(trajectories, inference)
        finally:
            self.pf.parameter_observer = None
        batch = trajectories.states.tensor.shape[1]
        mean, sigma = output.pop().reshape(2, 61, batch, 22, 2)[:, :60].unbind(0)
        target = trajectories.actions.tensor[1:61].to(mean.device)
        likelihood = (.5 * ((target - mean) / sigma).square() + torch.log(sigma / self.pf.motion_scale)).mean()
        loss = likelihood + self.pf.balance_weight * balance / ((batch * 63 + 1) * 60 * 22)
        if self.pf.window_weight:
            # Sum signed one-step errors on overlapping ten-frame recorded histories.
            # The same observed velocity is subtracted from each side of each acceleration target.
            errors = (mean - target) / self.pf.motion_scale
            ten_frame_error = errors.unfold(0, 10, 1).sum(-1)
            loss = loss + self.pf.window_weight * ten_frame_error.square().mean() / 20
        return loss
