from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai.breakpoints import breakpoint_scores, interior_steps
from ai.role_reward import ROLE_GROUPS, WeightedRoleReward
from test_role_tuning import _cohort, _container
from ai import motion_training
from ai.constants import action_dim
from types import SimpleNamespace
import torch


def test_distinct_routes_meet_again_and_missing_players_are_ignored():
    truth = np.zeros((1, 61, 2, 2))
    paths = np.repeat(truth[:, None], 2, axis=1)
    paths[0, :, 30, 0, 0] = [-1., 1.]
    paths[0, :, :, 1, 0] = 100.
    observed = np.ones(truth.shape[:-1], dtype=bool)
    observed[..., 1] = False
    observed[0, 15] = False
    score = breakpoint_scores(paths, truth, observed, 3)
    first, middle, last = score["per_frame"]
    assert (first["energy"], middle["spread"], middle["energy"], last["spread"]) == (None, 2., 0., 0.)
    assert score["spread"] == 1.
    assert breakpoint_scores(paths, truth, observed, 3, include_self=True)["per_frame"][1]["energy"] == .5
    assert interior_steps(60, 3).tolist() == [15, 30, 45]
    assert interior_steps(60, 5).tolist() == [10, 20, 30, 40, 50]
    assert len(np.unique(interior_steps(60, 59))) == 59
    with pytest.raises(ValueError):
        interior_steps(60, 60)


def test_fitted_weights_grade_native_training_windows():
    paths, roles = _cohort()
    fitting = [_container(path, roles) for path in paths[:6]]
    val = _container(paths[-1], roles)
    weights = np.array([.45, .15, .4])
    pf, pb = (SimpleNamespace(center="velocity", reward_kind="role", motion_scale=torch.zeros(action_dim),
                             role_profile=None, role_coefficients=dict(zip(ROLE_GROUPS, weights)))
              for _ in range(2))
    motion_training.prepare_training(SimpleNamespace(containers=fitting), SimpleNamespace(containers=[val]),
                                     pf, pb, fit_containers=fitting)
    from ai.role_reward import RolePathReward
    base = RolePathReward.fit(paths[:6], roles)
    fitted = WeightedRoleReward(base.median, base.scale, weights)
    np.testing.assert_allclose(val.rewards[-1].item(), fitted.score(paths[-1], roles)[0], rtol=1e-5)
    uniform = WeightedRoleReward(base.median, base.scale, np.full(3, 1 / 3))
    np.testing.assert_allclose(uniform.score(paths, roles), np.sqrt(base.score(paths, roles)))
