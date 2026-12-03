"""Opt-in, training-calibrated terminal rewards for complete trajectories."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ai.constants import x_axis
from common.constants import all_players, team_players

from ai.role_reward import (DB, DL, FEATURES, LINE_FEATURES, OL, RECEIVER_FEATURES, TE,
                            TRAVEL_FEATURES, WR, RolePathReward, features)


_GROUPS = (
    LINE_FEATURES,
    RECEIVER_FEATURES + ("WR_TE_DB_opening",),
    TRAVEL_FEATURES,
    ("OL_dx", "WR_TE_dx", "DL_dx", "DB_dx"),
)
_FIELDS = tuple(field for group in _GROUPS for field in group)
_FLOORS = np.array([.10 if field == "OL_same_DL" else .25 for field in _FIELDS])


def _profile(interpretation, *, targets=None, weights=None, travel_weight=1., lower_bounds=(), strength=1.):
    return {
        "interpretation": interpretation,
        "target_offsets": targets or {},
        "feature_weights": weights or {},
        "travel_weight": travel_weight,
        "lower_bounds": list(lower_bounds),
        "strength": strength,
    }


_PROFILES = {
    "compact_line_early": _profile(
        "Favor tighter OL–DL spacing during the first second.",
        targets={"OL_DL_gap_early": -.5}, weights={"OL_DL_gap_early": 3.}),
    "compact_line_late": _profile(
        "Favor tighter OL–DL spacing after the first second through the terminal step.",
        targets={"OL_DL_gap_late": -.5}, weights={"OL_DL_gap_late": 3.}),
    "stable_blocking": _profile(
        "Favor retaining the same nearest DL at one second and at the terminal step.",
        targets={"OL_same_DL": .5}, weights={"OL_same_DL": 3.}),
    "line_engagement": _profile(
        "Favor compact early and late OL–DL gaps and sustained nearest-opponent engagement.",
        targets={"OL_DL_gap_early": -.5, "OL_DL_gap_late": -.5, "OL_same_DL": .5}),
    "receiver_separation_early": _profile(
        "Favor larger WR/TE gaps to the nearest DB during the first second.",
        targets={"WR_TE_DB_gap_early": .5}, weights={"WR_TE_DB_gap_early": 3.}),
    "receiver_separation_late": _profile(
        "Favor larger WR/TE gaps to the nearest DB after the first second through the terminal step.",
        targets={"WR_TE_DB_gap_late": .5}, weights={"WR_TE_DB_gap_late": 3.}),
    "coverage_closing": _profile(
        "Favor late WR/TE–DB gaps that are smaller relative to early gaps.",
        targets={"WR_TE_DB_opening": -.5}, weights={"WR_TE_DB_opening": 2.}),
    "role_travel": _profile(
        "Give calibrated OL, WR/TE and DB travel greater influence within the energy.",
        travel_weight=3.),
    "travel_floor": _profile(
        "Penalize OL, WR/TE and DB travel below their training medians.",
        lower_bounds=TRAVEL_FEATURES),
    "directional_realism": _profile(
        "Regularize signed OL, WR/TE, DL and DB longitudinal motion to training medians.",
        weights={field: 1. for field in _GROUPS[3]}),
    "receiver_depth": _profile(
        "Favor greater WR/TE displacement downfield with DB displacement calibrated to training.",
        targets={"WR_TE_dx": .5}, weights={"WR_TE_dx": 2., "DB_dx": 1.}),
    "line_countermovement": _profile(
        "Favor OL advancement and DL movement toward the offense in offense-oriented coordinates.",
        targets={"OL_dx": .5, "DL_dx": -.5}, weights={"OL_dx": 1., "DL_dx": 1.}),
    "downfield_vs_coverage": _profile(
        "Favor downfield WR/TE displacement, lesser DB retreat and tighter late gaps.",
        targets={"WR_TE_dx": .5, "DB_dx": -.5, "WR_TE_DB_gap_late": -.5},
        weights={"WR_TE_dx": 1., "DB_dx": 1.}),
    "line_and_release": _profile(
        "Favor early line engagement and a larger WR/TE gap to DBs late.",
        targets={"OL_DL_gap_early": -.5, "OL_same_DL": .5, "WR_TE_DB_gap_late": .5}),
    "reward_soft": _profile(
        "Halve log-reward differences under the original role energy.", strength=.5),
    "reward_strong": _profile(
        "Double log-reward differences under the original role energy.", strength=2.),
}


def role_profiles():
    """Return serializable opt-in configurations with train-scale target offsets."""
    return deepcopy(_PROFILES)


def _role_measurements(paths_yards, roles):
    paths = np.asarray(paths_yards, dtype=float)
    if paths.ndim == 3:
        paths = paths[None]
    roles = np.broadcast_to(roles, (len(paths), all_players))
    calibrated = features(paths, roles)
    offense = np.arange(all_players) >= team_players
    displacement = paths[:, -1, :, x_axis] - paths[:, 0, :, x_axis]
    direction = []
    # Tracking preprocessing orients every offense toward positive x.
    for mask in (offense & (roles == OL), offense & np.isin(roles, (WR, TE)),
                 ~offense & (roles == DL), ~offense & (roles == DB)):
        counts = mask.sum(axis=1)
        direction.append(np.divide((displacement * mask).sum(axis=1), counts,
                                   out=np.full(len(paths), np.nan), where=counts > 0))
    late_gap = FEATURES.index("WR_TE_DB_gap_late")
    early_gap = FEATURES.index("WR_TE_DB_gap_early")
    opening = calibrated[:, late_gap] - calibrated[:, early_gap]
    split = late_gap + 1
    return np.column_stack((calibrated[:, :split], opening, calibrated[:, split:], *direction))


@dataclass
class TunedRolePathReward(RolePathReward):
    weights: np.ndarray
    lower_bounds: np.ndarray
    travel_weight: float
    strength: float

    @classmethod
    def fit(cls, training_paths_yards, roles, profile):
        config = _PROFILES[profile]
        values = _role_measurements(training_paths_yards, roles)
        if len(values) < 4:
            raise ValueError("Reward calibration requires at least four tracked training plays.")
        targets = np.full(len(_FIELDS), np.nan)
        scales = np.ones(len(_FIELDS))
        for j, field in enumerate(_FIELDS):
            valid = values[np.isfinite(values[:, j]), j]
            if len(valid) >= 4:
                low, center, high = np.quantile(valid, [.25, .5, .75])
                scales[j] = max((high - low) / 1.349, _FLOORS[j])
                targets[j] = center + scales[j] * config["target_offsets"].get(field, 0.)
                if field == "OL_same_DL":
                    targets[j] = np.clip(targets[j], 0., 1.)
                elif field in FEATURES:
                    targets[j] = max(targets[j], 0.)
        weights = np.array([config["feature_weights"].get(field, float(field in FEATURES)) for field in _FIELDS])
        lower_bounds = np.array([field in config["lower_bounds"] for field in _FIELDS])
        return cls(targets, scales, weights, lower_bounds, config["travel_weight"], config["strength"],
                   calibrated_steps=np.shape(training_paths_yards)[-3] - 1)

    def score(self, paths_yards, roles):
        self._check_horizon(paths_yards)
        values = _role_measurements(paths_yards, roles)
        residuals = (self.median - values) / self.scale
        z = np.where(self.lower_bounds, residuals.clip(min=0.), np.abs(residuals))
        penalties = np.minimum(np.where(z <= 1., .5 * z**2, z - .5), 5.)
        energies = []
        for group in _GROUPS:
            columns = [_FIELDS.index(field) for field in group]
            weights = self.weights[columns]
            selected = penalties[:, columns]
            totals = (np.isfinite(selected) * weights).sum(axis=1)
            energies.append(np.divide(np.nansum(selected * weights, axis=1), totals,
                                      out=np.full(len(values), np.nan), where=totals > 0))
        energies = np.stack(energies, axis=1)
        if not np.isfinite(energies).any(axis=1).all():
            raise ValueError("No comparable role groups in at least one trajectory.")
        group_weights = np.array([1., 1., self.travel_weight, 1.])
        mean_energy = np.nansum(energies * group_weights, axis=1) / (np.isfinite(energies) * group_weights).sum(axis=1)
        return np.exp(-self.strength * mean_energy)
