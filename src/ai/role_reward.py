"""Positive, train-calibrated terminal rewards for native TB trajectories."""
from dataclasses import dataclass, field

import numpy as np

from ai.constants import action_dim, player_state_slice, state_dim, state_index
from common.constants import all_players, fps, team_players
from data.constants import field_scale, native_role_names


# These are the analysis cohort's role codes. Native one-hot columns use another order.
COHORT_ROLES = ("QB", "WR", "TE", "RB", "OL", "DB", "LB", "DL", "NA")
QB, WR, TE, RB, OL, DB, LB, DL, NA = range(len(COHORT_ROLES))
NATIVE_TO_COHORT = np.array([COHORT_ROLES.index(role) for role in native_role_names])
POST_SNAP = state_index["player_post_snap"]
POSITION = player_state_slice("position")
ROLE = player_state_slice("role")
LINE_FEATURES = ("OL_DL_gap_early", "OL_DL_gap_late", "OL_same_DL")
RECEIVER_FEATURES = ("WR_TE_DB_gap_early", "WR_TE_DB_gap_late")
TRAVEL_FEATURES = ("OL_travel", "WR_TE_travel", "DB_travel")
FEATURES = LINE_FEATURES + RECEIVER_FEATURES + TRAVEL_FEATURES
ROLE_GROUPS = ("blocking", "receiver_spacing", "travel")
GROUPS = tuple(slice(FEATURES.index(group[0]), FEATURES.index(group[-1]) + 1)
               for group in (LINE_FEATURES, RECEIVER_FEATURES, TRAVEL_FEATURES))
SCALE_FLOORS = np.array([.10 if name == "OL_same_DL" else .25 for name in FEATURES])


def role_checkpoint_steps(steps):
    """Sample every third of a second and include the actual terminal step."""
    checkpoints = np.arange(0, steps, fps // 3)
    checkpoints = np.append(checkpoints, steps)
    early = checkpoints[(checkpoints > 0) & (checkpoints <= fps)]
    late = checkpoints[checkpoints > fps]
    return checkpoints, early, late


def _geometry(path, roles):
    if path.ndim != 3 or path.shape[1:] != (all_players, action_dim) or len(path) < 2:
        raise ValueError(f"Expected at least two path frames in yards for {all_players} players.")
    if not np.isfinite(path).all() or not np.isin(roles, np.arange(len(COHORT_ROLES))).all():
        raise ValueError("Expected finite coordinates and known role codes.")
    # The source orders defense first. Side masks also exclude any malformed cross-team label.
    offense = np.arange(all_players) >= team_players
    linemen = offense & (roles == OL)
    receivers = offense & np.isin(roles, (WR, TE))
    line = ~offense & (roles == DL)
    backs = ~offense & (roles == DB)
    output = np.full(len(FEATURES), np.nan)
    checkpoints, early, late = role_checkpoint_steps(len(path) - 1)
    early_count = len(early)
    sampled = path[checkpoints[1:]]
    for source, target, group in ((linemen, line, LINE_FEATURES), (receivers, backs, RECEIVER_FEATURES)):
        if source.any() and target.any():
            relative = sampled[:, source, None] - sampled[:, None, target]
            distance = np.linalg.norm(relative, axis=-1)
            gaps = distance.min(axis=-1)
            output[FEATURES.index(group[0])] = gaps[:early_count].mean()
            if len(late):
                output[FEATURES.index(group[1])] = gaps[early_count:].mean()
            if group == LINE_FEATURES and len(late):
                nearest = distance.argmin(axis=-1)
                output[FEATURES.index("OL_same_DL")] = (nearest[early_count - 1] == nearest[-1]).mean()
    # A stationary player could maintain realistic spacing by staying motionless.
    travel = np.linalg.norm(np.diff(path[checkpoints], axis=0), axis=-1).sum(axis=0)
    for name, mask in zip(TRAVEL_FEATURES, (linemen, receivers, backs)):
        if mask.any():
            output[FEATURES.index(name)] = travel[mask].mean()
    return output


def features(paths_yards, roles):
    paths = np.asarray(paths_yards, dtype=float)
    if paths.ndim == 3:
        paths = paths[None]
    roles = np.broadcast_to(roles, (len(paths), all_players))
    return np.stack([_geometry(x, r) for x, r in zip(paths, roles)])


@dataclass
class RolePathReward:
    median: np.ndarray
    scale: np.ndarray
    calibrated_steps: int | None = field(default=None, kw_only=True)

    @classmethod
    def fit(cls, training_paths_yards, roles):
        values = features(training_paths_yards, roles)
        if len(values) < 4:
            raise ValueError("Reward calibration requires at least four tracked training plays.")
        # The interquartile range is estimated independently for each feature.
        # A floor in its own units handles discrete nearest-opponent retention.
        median = np.full(len(FEATURES), np.nan)
        scale = np.ones(len(FEATURES))
        for j in range(len(FEATURES)):
            valid = values[np.isfinite(values[:, j]), j]
            if len(valid) >= 4:
                lo, median[j], hi = np.quantile(valid, [.25, .5, .75])
                scale[j] = max((hi - lo) / 1.349, SCALE_FLOORS[j])
        return cls(median, scale, calibrated_steps=np.shape(training_paths_yards)[-3] - 1)

    def _check_horizon(self, paths_yards):
        if self.calibrated_steps is not None and np.shape(paths_yards)[-3] != self.calibrated_steps + 1:
            raise ValueError(f"Role reward was calibrated on {self.calibrated_steps} post-snap steps.")

    def group_penalties(self, paths_yards, roles, usable=None):
        self._check_horizon(paths_yards)
        values = features(paths_yards, roles)
        z = np.abs((values - self.median) / self.scale)
        # Huber with unit transition, capped to keep unusual real plays trainable.
        penalties = np.minimum(np.where(z <= 1., .5 * z**2, z - .5), 5.)
        if usable is not None:
            penalties = np.where(usable, penalties, np.nan)
        groups = []
        for columns in GROUPS:
            subset = penalties[:, columns]
            count = np.isfinite(subset).sum(axis=1)
            groups.append(np.divide(np.nansum(subset, axis=1), count,
                                    out=np.full(len(values), np.nan), where=count > 0))
        return np.stack(groups, axis=1)

    def score(self, paths_yards, roles):
        grouped = self.group_penalties(paths_yards, roles)
        if not np.isfinite(grouped).any(axis=1).all():
            raise ValueError("No comparable role groups in at least one trajectory.")
        return np.exp(-np.nanmean(grouped, axis=1))

    def score_native(self, states):
        """Accept native windows with source, physical states, and sink on CPU or GPU."""
        if hasattr(states, "detach"):
            states = states.detach().cpu().numpy()
        states = np.asarray(states)
        if states.ndim == 3:
            states = states[None]
        if states.ndim != 4 or states.shape[1] < 4 or states.shape[2:] != (all_players, state_dim):
            raise ValueError(f"Expected native [batch, rows, {all_players}, {state_dim}] source-to-sink windows.")
        physical_states = states[:, 1:-1]
        if not (physical_states[..., POST_SNAP] > .5).all():
            raise ValueError("Role reward requires genuine post-snap positions in every physical state.")
        roles = NATIVE_TO_COHORT[physical_states[:, 0, :, ROLE].argmax(axis=-1)]
        positions = physical_states[..., POSITION] * field_scale
        return self.score(positions, roles)


@dataclass
class WeightedRoleReward(RolePathReward):
    """The half-strength role reward with fitted relative group weights."""
    weights: np.ndarray

    def __post_init__(self):
        if (self.weights.shape != (len(ROLE_GROUPS),) or not np.isfinite(self.weights).all()
                or np.any(self.weights <= 0) or not np.isclose(self.weights.sum(), 1.)):
            raise ValueError("Role group weights must be positive and sum to one")

    def score(self, paths_yards, roles):
        return np.exp(self.log_reward(self.group_penalties(paths_yards, roles)))

    def log_reward(self, grouped):
        available = np.isfinite(grouped) @ self.weights
        if np.any(available <= 0):
            raise ValueError("A path has no measurable role groups")
        return -.5 * (np.nan_to_num(grouped) @ self.weights) / available
