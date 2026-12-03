"""Check the raw tracking boundary of the fixed snap window."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai.constants import state_index
from common.constants import all_players, fps, team_players
from data.constants import field_half_width, field_scale, motion_frames, motion_rows
from data.names import state_colnames
from data.season_windows import native_frame, native_window


def tracking_play():
    tracks = []
    for slot in range(all_players):
        x = 40 + slot % team_players
        role = "DB" if slot < team_players else "WR"
        if slot == 1:
            x, role = 40, "LB"
        if slot == 2:
            x, role = 40, "DL"
        y = field_half_width + (slot == 2)
        tracks.append({
            "player": {"player_id": slot + 1, "position_code": role},
            "team_id": int(slot >= team_players),
            "steps": [
                {"timestamp": 1_000_000 + round(frame * 1e6 / fps),
                 "time_since_snap": frame / fps, "x": field_scale[0] - x - frame,
                 "y": 2 * field_half_width - y}
                for frame in range(-2, motion_frames)
            ],
        })
    return {"play_uuid": "first", "play_offense_team_id": 1,
            "offense_left_to_right": False, "tracks": tracks[::-1]}


def chart_row():
    return SimpleNamespace(
        play_yardline=40, play_snap_y=field_half_width, play_offense_is_home_team=False,
        play_home_score=10, play_away_score=17, play_home_timeouts_remaining=1,
        play_away_timeouts_remaining=2, week="Playoffs", gsis_game_id="2018_19_LAC_NE",
        play_down=2, play_quarter=3, play_quarter_clock_remaining=450000,
        play_yards_to_go=8, play_yards_gained=3,
    )


def test_snap_prefix_preserves_slots_and_context_when_suffix_changes():
    play = tracking_play()
    row = chart_row()
    states, mask, roles, origin = native_window(play, row)
    changed = deepcopy(play)
    changed["tracks"].reverse()
    for track in changed["tracks"]:
        for step in track["steps"]:
            if step["time_since_snap"] > 0:
                step["x"] += track["player"]["player_id"]
    future_track = deepcopy(changed["tracks"][0])
    future_track["player"]["player_id"] = 1000
    future_track["steps"] = future_track["steps"][3:]
    changed["tracks"].append(future_track)
    changed_row = deepcopy(row)
    changed_row.play_yards_gained = -15
    other_states, other_mask, other_roles, other_origin = native_window(changed, changed_row)

    np.testing.assert_array_equal(states[0], other_states[0])
    np.testing.assert_array_equal(mask[0], other_mask[0])
    np.testing.assert_array_equal(origin, other_origin)
    assert roles == other_roles == ["DB", "LB", "DL"] + ["DB"] * (team_players - 3) + ["WR"] * team_players
    np.testing.assert_array_equal(states[:, :team_players, state_index["player_defense"]], 1)
    np.testing.assert_array_equal(states[:, team_players:, state_index["player_offense"]], 1)
    np.testing.assert_allclose(states[0, :, state_index["player_vx"]], 1 / field_scale[0])
    assert not np.array_equal(states[1], other_states[1])

    frame = native_frame("first", states, mask, row.play_yards_gained)
    changed_frame = native_frame("first", other_states, other_mask, changed_row.play_yards_gained)
    pd.testing.assert_series_equal(frame.loc[("first", 2)], changed_frame.loc[("first", 2)])
    context = frame.loc[("first", 2)]
    assert np.isclose(context["game_week"], 19 / 25)
    assert np.isclose(context["play_score_difference"], .07)
    assert np.isclose(context["play_offense_timeouts"], 2 / 3)
    assert np.isclose(context["play_defense_timeouts"], 1 / 3)
    assert context["play_true_length"] == motion_rows
    for field in ("play_defense_drive", "play_defense_game", "play_defense_play",
                  "play_offense_drive", "play_offense_game", "play_offense_play"):
        assert context[field] == 0
    assert frame["play_yards_gained"].iloc[:-1].eq(.5).all()
    assert frame["play_yards_gained"].iloc[-1] > .5 > changed_frame["play_yards_gained"].iloc[-1]


def test_native_frame_carries_gaps_only_within_each_play():
    play = tracking_play()
    play["tracks"][-1]["steps"][-2]["x"] = None
    play["tracks"][-1]["steps"].pop()
    following = tracking_play()
    following["play_uuid"] = "following"
    following["tracks"][-1]["steps"].pop(2)
    row = chart_row()
    frames = []
    for raw in (play, following):
        states, mask, _, _ = native_window(raw, row)
        frames.append(native_frame(raw["play_uuid"], states, mask, row.play_yards_gained))
    joined = pd.concat(frames)

    assert joined.index.is_unique
    last_physical = motion_rows - 1
    last_observed = last_physical - 2
    assert joined.loc[("first", last_observed), "motion_observed-01"]
    assert not joined.loc[("first", last_observed + 1), "motion_observed-01"]
    assert not joined.loc[("first", last_physical), "motion_observed-01"]
    assert joined.loc[("first", last_physical), "player_x-01"] == joined.loc[("first", last_observed), "player_x-01"]
    assert not joined.loc[("following", 2), "motion_observed-01"]
    previous_frame = joined.loc[("following", 2), "player_x-01"]
    assert np.isclose(previous_frame, -1 / field_scale[0])
    assert joined.loc[("following", 3), "motion_observed-01"]
    assert joined.loc[("first", motion_rows), state_colnames].eq(1).all()
    assert joined.loc[("following", 1), state_colnames].eq(-1).all()


def test_future_measurement_in_snap_bin_cannot_replace_missing_snap():
    play = tracking_play()
    missing = play["tracks"][-1]["steps"][2]
    missing["x"] = None
    changed = deepcopy(play)
    changed["tracks"][-1]["steps"].insert(3, {
        **missing, "timestamp": 1_010_000, "time_since_snap": .01, "x": 1,
    })
    states, mask, roles, _ = native_window(play, chart_row())
    changed_states, changed_mask, changed_roles, _ = native_window(changed, chart_row())
    np.testing.assert_array_equal(states[0], changed_states[0])
    np.testing.assert_array_equal(mask[0], changed_mask[0])
    assert roles == changed_roles


def test_strict_snap_between_camera_frames_uses_only_the_measured_prefix():
    play = tracking_play()
    for track in play["tracks"]:
        for step in track["steps"]:
            step["time_since_snap"] += .01
            step["timestamp"] += 10000
    changed = deepcopy(play)
    for track in changed["tracks"]:
        for step in track["steps"]:
            if step["time_since_snap"] > 0:
                step["x"] += track["player"]["player_id"]
    future_only = deepcopy(changed["tracks"][0])
    future_only["player"]["player_id"] = 999
    future_only["steps"] = [s for s in future_only["steps"] if s["time_since_snap"] > 0]
    changed["tracks"].append(future_only)
    original, seen, roles, origin = native_window(play, chart_row(), snap_cutoff=True)
    revised, new_seen, new_roles, new_origin = native_window(changed, chart_row(), snap_cutoff=True)
    np.testing.assert_array_equal(original[0], revised[0])
    np.testing.assert_array_equal(seen[0], new_seen[0])
    np.testing.assert_array_equal(origin, new_origin)
    assert roles == new_roles
    assert not np.array_equal(original[1], revised[1])
