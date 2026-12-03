"""Checks for opt-in role energy and isolated calibration."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai import motion_training
from ai.constants import action_dim, player_state_slice, state_dim, state_index
from ai.role_reward import DB, DL, LB, NA, OL, QB, RB, TE, WR, NATIVE_TO_COHORT, RolePathReward
from ai.role_tuning import TunedRolePathReward, role_profiles
from common.constants import all_players, team_players
from data.constants import field_scale, motion_frames, motion_rows


def _cohort():
    roles = np.array([DL] * 4 + [LB] * 3 + [DB] * 4 + [OL] * 5 + [WR] * 2 + [TE, QB, RB, NA])
    starts = np.column_stack((
        np.arange(all_players) < team_players,
        np.arange(all_players) % team_players,
    ))
    rng = np.random.default_rng(31)
    endpoint = rng.normal(size=(8, all_players, action_dim))
    endpoint[..., 0] += np.where(np.isin(roles, [WR, TE, DB]), 3., 0.)
    paths = starts + np.linspace(0., 1., motion_frames)[None, :, None, None] * endpoint[:, None]
    return paths, roles


def test_role_profile_catalog_and_reward_strength():
    paths, roles = _cohort()
    profiles = role_profiles()
    assert len(profiles) == 16
    assert json.loads(json.dumps(profiles)) == profiles
    profiles["reward_soft"]["strength"] = 25
    assert role_profiles()["reward_soft"]["strength"] == .5

    training = paths[:6]
    legacy = RolePathReward.fit(training, roles).score(paths, roles)
    for name in role_profiles():
        reward = TunedRolePathReward.fit(training, roles, name).score(paths, roles)
        assert ((reward > 0) & (reward <= 1)).all()
        assert not np.allclose(legacy, reward)
        if name in {"reward_soft", "reward_strong"}:
            np.testing.assert_allclose(reward, legacy ** role_profiles()[name]["strength"])


def _container(path, roles):
    states = torch.zeros((motion_rows, all_players, state_dim))
    states[1:-1, :, player_state_slice("position")] = torch.tensor(path / field_scale)
    states[1:-1, :, state_index["player_post_snap"]] = 1.
    role_columns = player_state_slice("role").start + np.argsort(NATIVE_TO_COHORT)[roles]
    states[1:-1, np.arange(all_players), role_columns] = 1.
    return SimpleNamespace(states=SimpleNamespace(tensor=states),
                           actions=SimpleNamespace(tensor=torch.zeros((motion_rows, all_players, action_dim))),
                           is_terminal=torch.arange(motion_rows) == motion_rows - 1, rewards=torch.ones(motion_rows))


def test_selected_role_profile_is_fit_on_training_containers_only():
    paths, roles = _cohort()
    fitting = [_container(path, roles) for path in paths[:6]]
    unused = _container(paths[-1], roles)
    validation = _container(paths[-2], roles)
    env = SimpleNamespace(containers=[*fitting, unused])
    validation_env = SimpleNamespace(containers=[validation])
    pf, pb = (SimpleNamespace(center="velocity", reward_kind="role", motion_scale=torch.zeros(action_dim),
                             role_profile="receiver_depth") for _ in range(2))

    motion_training.prepare_training(env, validation_env, pf, pb, fit_containers=fitting)

    expected = TunedRolePathReward.fit(paths[:6], roles, pf.role_profile).score(paths[-2], roles)[0]
    np.testing.assert_allclose(validation.rewards[-1].item(), expected, rtol=1e-6)
    assert unused.rewards[-1] == 1.
