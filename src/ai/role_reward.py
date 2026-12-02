"""Positive, train-calibrated 2-second terminal rewards for native TB trajectories."""
from dataclasses import dataclass

import numpy as np


# These are the analysis cohort's role codes. Native one-hot columns use another order.
QB, WR, TE, RB, OL, DB, LB, DL, NA = range(9)
NATIVE_TO_COHORT = np.array([DB, DL, LB, NA, OL, QB, RB, TE, WR])
FEATURES = (
    "OL_DL_gap_early", "OL_DL_gap_late", "OL_same_DL",
    "WR_TE_DB_gap_early", "WR_TE_DB_gap_late",
    "OL_travel", "WR_TE_travel", "DB_travel",
)
GROUPS = (slice(0, 3), slice(3, 5), slice(5, 8))


def _geometry(path, roles):
    if path.shape != (61, 22, 2) or roles.shape != (22,):
        raise ValueError("Expected one 61-frame path in yards and 22 role codes.")
    if not np.isfinite(path).all() or not np.isin(roles, np.arange(9)).all():
        raise ValueError("Expected finite coordinates and known role codes.")
    # The source orders defense first. Side masks also exclude any malformed cross-team label.
    offense = np.arange(22) >= 11
    linemen = offense & (roles == OL)
    receivers = offense & np.isin(roles, (WR, TE))
    line = ~offense & (roles == DL)
    backs = ~offense & (roles == DB)
    output = np.full(len(FEATURES), np.nan)
    # Sample spacing at 1/3-second intervals; use identity at one and two seconds.
    checkpoints = path[10::10]
    for source, target, start in ((linemen, line, 0), (receivers, backs, 3)):
        if source.any() and target.any():
            relative = checkpoints[:, source, None] - checkpoints[:, None, target]
            distance = np.linalg.norm(relative, axis=-1)
            gaps = distance.min(axis=-1)
            output[start:start + 2] = [gaps[:3].mean(), gaps[3:].mean()]
            if start == 0:
                nearest = distance.argmin(axis=-1)
                output[2] = (nearest[2] == nearest[-1]).mean()
    # A stationary player could maintain realistic spacing by staying motionless.
    travel = np.linalg.norm(np.diff(path[::10], axis=0), axis=-1).sum(axis=0)
    for j, mask in enumerate((linemen, receivers, backs), start=5):
        if mask.any():
            output[j] = travel[mask].mean()
    return output


def features(paths_yards, roles):
    paths = np.asarray(paths_yards, dtype=float)
    if paths.ndim == 3:
        paths = paths[None]
    roles = np.broadcast_to(roles, (len(paths), 22))
    return np.stack([_geometry(x, r) for x, r in zip(paths, roles)])


@dataclass
class RolePathReward:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, training_paths_yards, roles):
        values = features(training_paths_yards, roles)
        if len(values) < 4:
            raise ValueError("Reward calibration requires at least four tracked training plays.")
        # The interquartile range is estimated independently for each feature.
        # A floor in its own units handles discrete nearest-opponent retention.
        floors = np.array([.25, .25, .10, .25, .25, .25, .25, .25])
        median = np.full(len(FEATURES), np.nan)
        scale = np.ones(len(FEATURES))
        for j in range(len(FEATURES)):
            valid = values[np.isfinite(values[:, j]), j]
            if len(valid) >= 4:
                lo, median[j], hi = np.quantile(valid, [.25, .5, .75])
                scale[j] = max((hi - lo) / 1.349, floors[j])
        return cls(median, scale)

    def score(self, paths_yards, roles):
        values = features(paths_yards, roles)
        z = np.abs((values - self.median) / self.scale)
        # Huber with unit transition, capped to keep unusual real plays trainable.
        penalties = np.minimum(np.where(z <= 1., .5 * z**2, z - .5), 5.)
        groups = []
        for columns in GROUPS:
            subset = penalties[:, columns]
            count = np.isfinite(subset).sum(axis=1)
            groups.append(np.divide(np.nansum(subset, axis=1), count,
                                    out=np.full(len(values), np.nan), where=count > 0))
        grouped = np.stack(groups, axis=1)
        if not np.isfinite(grouped).any(axis=1).all():
            raise ValueError("No comparable role groups in at least one trajectory.")
        return np.exp(-np.nanmean(grouped, axis=1))

    def score_native(self, states):
        """Accept one or more native source + 61 physical states + sink windows, on CPU or GPU."""
        if hasattr(states, "detach"):
            states = states.detach().cpu().numpy()
        states = np.asarray(states)
        if states.ndim == 3:
            states = states[None]
        if states.shape[1:] != (63, 22, 48):
            raise ValueError("Expected native [batch, 63, 22, 48] source-to-sink windows.")
        if not (states[:, 1:62, :, 40] > .5).all():
            raise ValueError("Role reward requires 61 genuine post-snap positions.")
        roles = NATIVE_TO_COHORT[states[:, 1, :, 30:39].argmax(axis=-1)]
        positions = states[:, 1:62, :, 43:45] * [100., 80. / 3.]
        return self.score(positions, roles)
