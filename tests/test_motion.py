"""Regression checks for cross-play isolation and genuine closed-loop sampling."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.attender import Attender
from ai.constants import (
    action_dim, formation_slice, play_context_slice, player_features_slice,
    player_state_slice, state_dim, state_index,
)
from ai.motion_sampling import load_policy, sample
from ai.motion_training import fit_formation, transform_formation
from common.constants import all_players
from data.constants import state_mapping
from data.names import play_state_colnames, player_state_colnames


def test_named_state_layout_matches_serialized_columns():
    player_columns = [column.rsplit("-", 1)[0] for column in player_state_colnames[0]]
    for slot_columns in player_state_colnames:
        assert [column.rsplit("-", 1)[0] for column in slot_columns] == player_columns
    serialized = play_state_colnames + player_columns
    assert len(serialized) == state_dim
    assert [state_mapping[i][1] for i in range(state_dim)] == serialized
    assert state_index == {name: i for i, name in enumerate(serialized)}
    assert serialized[formation_slice] == ["play_formation_distance", "play_formation_entropy"]
    assert serialized[player_state_slice("snap")] == ["player_pre_snap", "player_post_snap"]
    assert serialized[player_state_slice("acceleration")] == ["player_ax", "player_ay"]
    assert serialized[player_state_slice("position")] == ["player_x", "player_y"]
    assert serialized[player_state_slice("velocity")] == ["player_vx", "player_vy"]
    assert serialized[player_state_slice("team")] == ["player_defense", "player_offense"]
    assert serialized[player_state_slice("role")] == [
        name for name in serialized if name.startswith("player_position_")
    ]
    assert serialized[play_context_slice] == [name for name in play_state_colnames if name != "play_true_length"]
    assert serialized[player_features_slice] == [
        name for name in player_columns if name not in {"player_defense", "player_offense"}
    ]


def test_saved_formation_transform_is_independent_of_query_cohort():
    import json
    train_counts = np.array([[1,2,2,5,4,3,4], [1,3,1,5,5,2,4], [1,4,0,5,6,1,4]], dtype="float32")
    # An unseen grouping is transformed with recorded training centers.
    unseen = np.array([[1,5,0,5,6,2,3]], dtype="float32")
    restored = json.loads(json.dumps(fit_formation(train_counts)))
    np.testing.assert_allclose(transform_formation(train_counts, restored)[:,0], 0., atol=1e-6)
    together = transform_formation(np.concatenate([train_counts, unseen]), restored)
    np.testing.assert_array_equal(together[-1], transform_formation(unseen, restored)[0])
    assert together[-1, 0] > 0.
    np.testing.assert_equal(transform_formation(unseen, fit_formation(train_counts[:1])), np.zeros((1,2)))


def test_training_partition_uses_only_the_loader_subset(monkeypatch):
    from types import SimpleNamespace
    from ai import train

    policy = object()
    containers = [SimpleNamespace(rewards=torch.tensor([reward]), is_terminal=torch.tensor([True]))
                  for reward in (0.25, 0.5, 50.0)]
    env = SimpleNamespace(containers=containers, log_z=np.log(50.75))

    def initialize_model(*, log_z, **kwargs):
        np.testing.assert_allclose(log_z, np.log(0.75))
        return SimpleNamespace(pf=policy), policy, None, None

    monkeypatch.setattr(train, "initialize_model", initialize_model)
    log_z, _, _ = train.train_model(
        False, env, policy, None, None, 2, 0.001, 0.0, 0, [0, 1], 0,
        False, torch.device("cpu"),
    )
    np.testing.assert_allclose(log_z, np.log(0.75))


def test_pre_split_postprocess_rejects_xrec_fitting():
    import pandas as pd
    from data.processing import postprocess_df

    with pytest.raises(ValueError, match="isolated training cohort"):
        postprocess_df(pd.DataFrame(), ci=[0], mw=0, add_xrec=True)


def test_pre_split_postprocess_clears_formation_statistics(monkeypatch):
    import pandas as pd
    from data import processing

    frame = pd.DataFrame({
        "index": [0, 1, 2],
        "play_is_first": [1.0, 0.0, 0.0],
        "play_is_last": [0.0, 0.0, 1.0],
        "play_padded": [0.0, 0.0, 0.0],
        "play_true_length": [4, 4, 4],
        "play_formation_distance": [8.0, 8.0, 8.0],
        "play_formation_entropy": [9.0, 9.0, 9.0],
    }, index=pd.MultiIndex.from_product([["play"], [1, 2, 3]]))
    for name in ("set_zero_play", "set_zero_player", "set_category", "set_personnel", "set_window"):
        monkeypatch.setattr(processing, name, lambda frame, **kwargs: frame)

    def unexpected_fit(*args):
        pytest.fail("Pre-split processing fitted formations")

    monkeypatch.setattr(processing, "add_formation_feature", unexpected_fit)
    result = processing.postprocess_df(frame, ci=[0], mw=0, skip_reward=True)
    for column in ("play_formation_distance", "play_formation_entropy"):
        np.testing.assert_array_equal(result[column], [0.0, 0.0, processing.lstv])


def test_bounded_attention_keeps_fields_independent():
    torch.manual_seed(19)
    attention = Attender(16, 4, .6, .05, 0., 1).eval()
    q, k, v = (torch.randn(11, 6, 16) for _ in range(3))
    with torch.no_grad():
        fields = [attention(q[:, i:i+1], k[:, i:i+1], v[:, i:i+1]) for i in range(6)]
        torch.testing.assert_close(attention(q,k,v), torch.cat(fields, 1))


@pytest.mark.skipif(not (ROOT / "research/gfn_60.pt").is_file(), reason="Requires local demo bundle")
def test_archived_policy_replays_from_one_observation():
    torch.set_num_threads(2)
    with np.load(ROOT / "research/starts_2018.npz") as starts:
        anchor = starts["anchors"][:1]
        origin = starts["truth"][0, 0]
        recorded_frames = starts["truth"].shape[1]
    model = load_policy(ROOT / "research/gfn_60.pt")
    paths = sample(model, anchor, draws=2, seed=19, batch=1)
    assert paths.shape == (1, 2, recorded_frames, all_players, action_dim)
    np.testing.assert_allclose(paths[0, :, 0], np.broadcast_to(origin, (2, all_players, action_dim)), atol=3e-5)
    assert np.isfinite(paths).all()
    assert np.linalg.norm(paths[0,0,-1]-paths[0,1,-1],axis=-1).mean() > .1
    np.testing.assert_array_equal(paths, sample(model, anchor, draws=2, seed=19, batch=1))
