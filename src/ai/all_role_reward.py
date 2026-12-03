"""A fixed trajectory reward learned from matched football continuations."""
from dataclasses import dataclass

import numpy as np

from ai.constants import action_dim, state_dim, x_axis, y_axis
from ai.role_reward import COHORT_ROLES, NATIVE_TO_COHORT, POSITION, POST_SNAP, ROLE
from common.constants import all_players, fps, team_players
from data.constants import field_scale


ROLE_NAMES = tuple(role for role in COHORT_ROLES if role != "NA")
MEASURES = ("downfield", "lateral", "travel", "early_gap_change", "late_gap_change")
FEATURE_NAMES = tuple(f"{role}.{measure}" for role in ROLE_NAMES for measure in MEASURES)
_MEASURE_INDEX = {name: index for index, name in enumerate(MEASURES)}
OPPONENTS = {
    "QB": ("DL", "LB"), "WR": ("DB",), "TE": ("DB", "LB"), "RB": ("LB",),
    "OL": ("DL",), "DB": ("WR", "TE"), "LB": ("RB", "TE"), "DL": ("OL",),
}
OFFENSIVE = {"QB", "WR", "TE", "RB", "OL"}
VERSION = "matched-role-irl-v1"


def _average(values, valid):
    """Average eligible player or player-time entries separately for each draw."""
    return values[:, valid].mean(axis=1) if valid.any() else np.full(len(values), np.nan)


def measurements(paths, roles, observed, cadence):
    """Compute five features per role in yards for all candidates from one snap."""
    paths = np.asarray(paths, dtype=float)
    if paths.ndim == 3:
        paths = paths[None]
    roles = np.asarray(roles)
    if roles.dtype.kind in "iu":
        roles = np.asarray(COHORT_ROLES)[roles]
    if (paths.ndim != 4 or paths.shape[2:] != (all_players, action_dim)
            or roles.shape != (all_players,) or not np.isin(roles, COHORT_ROLES).all()):
        raise ValueError("Expected candidate paths and one known role code for each player.")
    steps = paths.shape[1] - 1
    if steps < 1 or int(cadence) != cadence or cadence < 1:
        raise ValueError("Expected a positive trajectory length and integer cadence.")
    observed = np.ones(paths.shape[1:3], dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    if observed.shape != paths.shape[1:3] or not np.isfinite(paths[:, observed]).all():
        raise ValueError("Expected finite measured points and matching observation flags.")
    frames = np.unique(np.r_[np.arange(0, steps, int(cadence)), min(fps, steps), steps])
    sample = paths[:, frames]
    visible = observed[frames]
    offense = np.arange(all_players) >= team_players
    result = np.full((len(paths), len(ROLE_NAMES), len(MEASURES)), np.nan)
    for j, role in enumerate(ROLE_NAMES):
        own_side = offense if role in OFFENSIVE else ~offense
        source = own_side & (roles == role)
        target = ~own_side & np.isin(roles, OPPONENTS[role])
        if not source.any():
            continue
        xy = sample[:, :, source]
        known = visible[:, source]
        net = xy[:, -1] - xy[:, 0]
        endpoints = known[0] & known[-1]
        result[:, j, _MEASURE_INDEX["downfield"]] = _average(net[..., x_axis], endpoints)
        result[:, j, _MEASURE_INDEX["lateral"]] = _average(np.abs(net[..., y_axis]), endpoints)
        travel = np.linalg.norm(np.diff(xy, axis=1), axis=-1).sum(axis=1)
        result[:, j, _MEASURE_INDEX["travel"]] = _average(travel, known.all(axis=0))
        if target.any():
            gaps = np.linalg.norm(xy[:, :, :, None] - sample[:, :, None, target], axis=-1).min(axis=-1)
            change = gaps - gaps[:, :1]
            measured = known & visible[:, target].all(axis=1)[:, None]
            measured &= measured[:1].copy()
            intervals = (("early_gap_change", (frames > 0) & (frames <= fps)),
                         ("late_gap_change", frames > fps))
            for measure, interval in intervals:
                result[:, j, _MEASURE_INDEX[measure]] = _average(change, measured & interval[:, None])
    return result.reshape(len(paths), -1)


@dataclass
class AllRoleReward:
    cadence: int
    steps: int
    median: np.ndarray
    scale: np.ndarray
    neutral: np.ndarray
    weights: np.ndarray
    strength: float

    @classmethod
    def from_dict(cls, payload, cadence=None):
        if payload["version"] != VERSION or tuple(payload["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Unknown all-role reward version or feature order.")
        cadence = payload["default_cadence"] if cadence is None else cadence
        cadences = payload["cadences"]
        if str(cadence) not in cadences:
            raise ValueError(f"Role calibration has no fit at {cadence}-frame cadence.")
        entry = cadences[str(cadence)]
        arrays = [np.asarray(entry[k], dtype=float) for k in ("median", "scale", "neutral", "weights")]
        if (any(a.shape != (len(FEATURE_NAMES),) or not np.isfinite(a).all() for a in arrays)
                or np.any(arrays[1] <= 0.) or np.any(arrays[3] < 0.) or not np.isclose(arrays[3].sum(), 1.)):
            raise ValueError("Invalid feature calibration or coefficients.")
        return cls(int(cadence), int(payload["steps"]), *arrays, float(payload["strength"]))

    def penalties(self, values):
        z = np.abs((values - self.median) / self.scale)
        penalties = np.minimum(np.where(z <= 1., .5*z*z, z-.5), 5.)
        # Missing features have fixed training-mean cost in every same-snap choice.
        return np.where(np.isfinite(penalties), penalties, self.neutral)

    def score(self, paths_yards, roles, observed=None):
        paths = np.asarray(paths_yards)
        if paths.ndim == 3:
            paths = paths[None]
        if paths.shape[1] != self.steps + 1:
            raise ValueError(f"All-role reward was fitted on {self.steps} transitions.")
        role_rows = np.broadcast_to(roles, (len(paths), all_players))
        masks = np.ones(paths.shape[:3], dtype=bool) if observed is None else np.broadcast_to(observed, paths.shape[:3])
        vals = np.concatenate([measurements(path, group, mask, self.cadence)
                               for path, group, mask in zip(paths, role_rows, masks, strict=True)])
        return np.exp(-self.strength * (self.penalties(vals) @ self.weights))

    def score_native(self, states, observed=None):
        if hasattr(states, "detach"):
            states = states.detach().cpu().numpy()
        states = np.asarray(states)
        if states.ndim == 3:
            states = states[None]
        if states.shape[1:] != (self.steps + 3, all_players, state_dim):
            raise ValueError("Native trajectory dimensions do not match the all-role fit.")
        physical = states[:, 1:-1]
        if not (physical[..., POST_SNAP] > .5).all():
            raise ValueError("Expected post-snap physical frames.")
        roles = NATIVE_TO_COHORT[physical[:, 0, :, ROLE].argmax(axis=-1)]
        if observed is not None:
            if hasattr(observed, "detach"):
                observed = observed.detach().cpu().numpy()
            observed = np.broadcast_to(observed, states.shape[:3])[:, 1:-1]
        return self.score(physical[..., POSITION] * field_scale, roles, observed)
