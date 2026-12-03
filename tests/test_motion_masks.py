"""Verify missing tracking does not become supervised motion."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai import motion_training
from ai.constants import action_dim, state_dim
from common.constants import all_players
from data.constants import motion_frames, motion_rows
from data.datasets import OfflineTrajectoryDataset
from data.names import action_flattened_colnames, metadata_colnames, reward_colname, state_colnames
from data.play_gfn import MOTION_OBSERVED_COLUMNS, PlayEnv, PlayPreprocessor
from data.utils import build_trajectories_from_batch


MISSING_FRAME = 15


def tracking_frame():
    columns = state_colnames + action_flattened_colnames + metadata_colnames + [reward_colname]
    frame = pd.DataFrame(0., index=pd.MultiIndex.from_product([["play"], range(motion_rows)]), columns=columns)
    sink = ("play", motion_rows - 1)
    physical = pd.IndexSlice[:, 1:motion_frames]
    frame.loc[sink, state_colnames] = 1
    frame.loc[("play", 0), "play_is_first"] = 1
    frame.loc[sink, "play_is_last"] = 1
    frame.loc[sink, reward_colname] = .5
    frame.loc[physical, "play_true_length"] = motion_rows
    for i in range(1, all_players + 1):
        frame.loc[physical, f"player_post_snap-{i:02d}"] = 1
        frame.loc[physical, f"player_x-{i:02d}"] = np.arange(motion_frames, dtype=float)
    observed = pd.DataFrame(True, index=frame.index, columns=MOTION_OBSERVED_COLUMNS)
    observed.iloc[[0, -1]] = False
    observed.iloc[MISSING_FRAME, 0] = False
    return pd.concat([frame, observed], axis=1)


def research_policies():
    return [SimpleNamespace(
        center="velocity", reward_kind="yardage", motion_scale=torch.ones(action_dim),
        physical_balance=True, balance_weight=.2, window_weight=.3,
    ) for _ in range(2)]


def test_mask_survives_training_bridge_and_excludes_missing_scale_samples():
    frame = tracking_frame()
    frame.loc[("play", MISSING_FRAME), "player_x-01"] = 900
    frame.loc[("play", MISSING_FRAME + 1), "player_vx-01"] = -900
    env = PlayEnv([frame], PlayPreprocessor(state_dim))
    pf, pb = research_policies()
    motion_training.prepare_training(env, None, pf, pb)
    torch.testing.assert_close(pf.motion_scale, torch.tensor([1., 1e-6]))
    batch = next(iter(DataLoader(OfflineTrajectoryDataset(env.containers), batch_size=1)))
    trajectories = build_trajectories_from_batch(batch, torch.device("cpu"))
    assert trajectories.motion_observed.shape == (motion_rows, 1, all_players)
    assert not trajectories.motion_observed[MISSING_FRAME, 0, 0]
    assert trajectories.motion_observed[MISSING_FRAME, 0, 1]
    assert not trajectories[:1].motion_observed[MISSING_FRAME, 0, 0]
    legacy_env = PlayEnv([frame.drop(columns=MOTION_OBSERVED_COLUMNS)], PlayPreprocessor(state_dim))
    assert len(OfflineTrajectoryDataset(legacy_env.containers)[0]) == 3


def test_mask_excludes_forward_backward_likelihood_and_whole_windows(monkeypatch):
    env = PlayEnv([tracking_frame()], PlayPreprocessor(state_dim))
    pf, pb = research_policies()
    batch = next(iter(DataLoader(OfflineTrajectoryDataset(env.containers), batch_size=1)))
    trajectories = build_trajectories_from_batch(batch, torch.device("cpu"))
    probability = torch.zeros(motion_rows - 1, 1, all_players)
    normal_shape = motion_frames, 1, all_players, action_dim
    normal = torch.stack([torch.zeros(normal_shape), torch.ones(normal_shape)])

    def probability_terms(*args):
        pf.parameter_observer(normal)
        return probability, -probability

    monkeypatch.setattr(motion_training, "get_trajectory_pfs_and_pbs", probability_terms)
    model = motion_training.MotionBalance(pf, pb, logZ=torch.tensor(0.))
    initial = model.loss(trajectories, False)
    for t in (MISSING_FRAME - 1, MISSING_FRAME):
        trajectories.actions.tensor[t, 0, 0] = 900
        probability[t, 0, 0] = 900
    torch.testing.assert_close(model.loss(trajectories, False), initial)
    trajectories.actions.tensor[MISSING_FRAME + 1, 0, 0] = 900
    probability[MISSING_FRAME + 1, 0, 0] = 900
    assert model.loss(trajectories, False) > initial


def test_segment_energy_normalization_and_missing_intervals():
    # Each unit-variance coordinate has the same standardized CRPS at its mean,
    # including the short two-frame tail of a five-frame trajectory.
    mean = torch.zeros((5, 1, 2, action_dim), requires_grad=True)
    sigma = torch.ones_like(mean, requires_grad=True)
    truth = torch.zeros_like(mean)
    scale = torch.ones(action_dim)
    mask = torch.ones((5, 1, 2, 1), dtype=torch.bool)
    mask[1, 0, 0] = False
    truth[2, 0, 0] = 50.
    crps = motion_training.MotionBalance.displacement_energy(mean, sigma, truth, mask, scale, 3)
    torch.testing.assert_close(crps, torch.tensor((2**.5 - 1) / np.pi**.5, dtype=crps.dtype))
    crps.backward()
    assert torch.isfinite(sigma.grad).all() and not sigma.grad[:3, 0, 0].any()
    assert torch.isfinite(mean.grad).all()
    mask[:] = False
    assert motion_training.MotionBalance.displacement_energy(mean, sigma, truth, mask, scale, 3) == 0
