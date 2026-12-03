"""Build 30 Hz native GFlowNet windows directly from the StatsBomb tracking feed."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ai.constants import action_dim, global_dim, player_state_slice, state_dim, state_index
from common.constants import all_players, fps, team_players
from data.constants import field_scale, fstv, lstv, motion_frames, motion_rows, motion_steps, native_role_names, reward_beta
from data.names import action_flattened_colnames, metadata_colnames, play_state_colnames, player_state_colnames, reward_colname


SCALE = np.array(field_scale)
FIELD_LENGTH, FIELD_HALF = field_scale
POSITION = player_state_slice("position")
VELOCITY = player_state_slice("velocity")
ACCELERATION = player_state_slice("acceleration")


def sample_tracks(play, steps=motion_steps):
    """Identify slots at the snap and carry the last measured point forward through camera gaps."""
    tracks = {}
    first_post = min(step["timestamp"] for track in play["tracks"] for step in track["steps"]
                     if step["time_since_snap"] >= 0)
    for track in play["tracks"]:
        player = track["player"]
        prefix = [s for s in track["steps"] if s["timestamp"] <= first_post]
        if not prefix:
            continue
        pid = int(player["player_id"])
        if pid in tracks:
            raise ValueError("Ambiguous track identity at the snap")
        observations = {}
        for s in track["steps"]:
            ix = round((s["timestamp"] - first_post) * fps / 1e6)
            if s["timestamp"] > first_post and ix == 0:
                continue
            if ix > steps or s.get("x") is None or s.get("y") is None:
                continue
            if not (math.isfinite(s["x"]) and math.isfinite(s["y"])):
                continue
            x, y = s["x"], s["y"] - FIELD_HALF
            if not play["offense_left_to_right"]:
                x, y = FIELD_LENGTH - x, -y
            if ix in observations and observations[ix] != (x, y):
                raise ValueError(f"Conflicting positions for {pid} at {ix} in {play['play_uuid']}")
            observations[ix] = (x, y)
        available = [i for i in observations if i <= 0]
        if not available:
            raise ValueError("No measured position by the snap for this roster member")
        side = track["team_id"] == play["play_offense_team_id"]
        tracks[pid] = (side, player["position_code"], observations, observations[max(available)])
    order = sorted(tracks, key=lambda pid: (tracks[pid][0], *tracks[pid][3], pid))
    if len(order) != all_players or sum(tracks[p][0] for p in order) != team_players:
        raise ValueError("Expected 11 observed players per team at the snap")
    paths = np.empty((steps + 3, all_players, action_dim))
    observed = np.zeros((steps + 3, all_players), dtype=bool)
    for j, pid in enumerate(order):
        obs = tracks[pid][2]
        earlier = [i for i in obs if i < -2]
        last = obs[max(earlier)] if earlier else None
        for i in range(-2, steps + 1):
            if i in obs:
                last = obs[i]
                observed[i + 2, j] = True
            if last is None:
                raise ValueError("Insufficient pre-snap history for incoming velocity")
            paths[i + 2, j] = last
    roles = [tracks[p][1] if tracks[p][1] in native_role_names else "NA" for p in order]
    return paths, observed, roles


def native_window(play, row):
    full, visible, roles = sample_tracks(play)
    origin = np.array([row.play_yardline, row.play_snap_y - FIELD_HALF])
    xy = (full - origin) / SCALE
    delta = np.diff(xy, axis=0)
    home = bool(row.play_offense_is_home_team)
    score = (row.play_home_score - row.play_away_score) * (1 if home else -1)
    ot, dt = row.play_home_timeouts_remaining, row.play_away_timeouts_remaining
    week = int(str(row.week).split()[-1]) if str(row.week).startswith("Week ") else int(str(row.gsis_game_id).split("_")[1])
    # Six old counters depended on other retained plays. Their features have a
    # fixed neutral value here. Use the charted week, with the game ID as fallback.
    season = int(str(row.gsis_game_id).split("_")[0])
    context = dict(game_season=(season - 1969) / 1000, game_week=week / 25, play_down=row.play_down / 4,
                   play_quarter=row.play_quarter / 4, play_time=row.play_quarter_clock_remaining / 900000,
                   play_score_difference=score / 100, play_score_equal=score == 0,
                   play_offense_in_lead=score > 0, play_defense_in_lead=score < 0,
                   play_offense_is_home_team=home, play_defense_is_home_team=not home,
                   play_offense_timeouts=(ot if home else dt) / 3, play_defense_timeouts=(dt if home else ot) / 3,
                   play_yards_needed=row.play_yards_to_go / FIELD_LENGTH, play_snap_x=origin[0] / FIELD_LENGTH,
                   play_snap_y=origin[1] / FIELD_HALF, play_snap_left=origin[1] < -37/12,
                   play_snap_right=origin[1] > 37/12, play_snap_center=abs(origin[1]) <= 37/12,
                   play_true_length=motion_rows)
    physical = np.zeros((motion_frames, all_players, state_dim), dtype=np.float32)
    physical[..., :global_dim] = [context.get(c, 0.) for c in play_state_colnames]
    physical[..., ACCELERATION] = np.diff(delta, axis=0)
    for j, role in enumerate(roles):
        physical[:, j, state_index[f"player_position_{role.lower()}"]] = 1
    physical[..., state_index["player_post_snap"]] = 1
    physical[..., VELOCITY] = delta[1:]
    physical[..., POSITION] = xy[2:]
    physical[..., state_index["player_yabs"]] = abs(xy[2:, :, 1])
    physical[:, :team_players, state_index["player_defense"]] = physical[:, team_players:, state_index["player_offense"]] = 1
    if not np.isfinite(physical).all():
        raise ValueError("Missing physical state or pre-play context")
    return physical, visible[2:], roles, origin


def native_frame(uid, states, mask, yards):
    values = np.column_stack([states[:, 0, :global_dim], states[..., global_dim:].reshape(motion_frames, -1)])
    names = play_state_colnames + [c for cols in player_state_colnames for c in cols]
    frame = pd.DataFrame(np.vstack([np.full(values.shape[1], fstv), values,
                                    np.full(values.shape[1], lstv)]).astype("float32"), columns=names)
    frame = pd.concat([frame, pd.DataFrame(0., index=frame.index,
                                           columns=action_flattened_colnames + metadata_colnames)], axis=1)
    frame["play_real"] = 1.
    frame.loc[0, "play_is_first"] = frame.loc[motion_rows - 1, "play_is_last"] = 1.
    frame[reward_colname] = .5
    reward_yards = FIELD_LENGTH / reward_beta
    frame.loc[motion_rows - 1, reward_colname] = 1 / (1 + np.exp(-float(yards) / reward_yards))
    for i, column in enumerate(mask.T):
        frame[f"motion_observed-{i+1:02}"] = np.r_[False, column, False]
    frame.index = pd.MultiIndex.from_product([[uid], range(1, motion_rows + 1)], names=["play_uuid1", "play_idx"])
    return frame


def build(data, manifest, out, *, seasons=(2018,), write_training=True):
    split = json.loads(manifest.read_text())
    members = {u: k for k, ids in split.items() for u in ids}
    if len(members) != sum(map(len, split.values())):
        raise ValueError("Overlapping play IDs")
    chart = pd.concat([
        pd.read_csv(data / f"plays/tb12_plays_dataset_{year}_{year+1}.csv", low_memory=False)
        for year in seasons
    ]).set_index("play_uuid", verify_integrity=True)
    game_sets = {k: set(chart.loc[ids, "gsis_game_id"]) for k, ids in split.items()}
    if len(set.union(*game_sets.values())) != sum(map(len, game_sets.values())):
        raise ValueError("Overlapping games")
    out.mkdir(parents=True, exist_ok=True)
    frames, records, seen = [], [], set()
    future, anchors, masks, roles, origins = [], [], [], [], []
    for item in sorted(json.loads((data / "games.json").read_text()), key=lambda g: g["game_date"]):
        if item["nfl_game_id"] not in set.union(*game_sets.values()):
            continue
        path = data / "tracking" / item["url"].split("/")[-1]
        with gzip.open(path, "rt", encoding="utf-8") as f:
            game = json.load(f)
        if game["frequency"] != fps or game["units"] != "yards":
            raise ValueError("Unexpected tracking units or frequency")
        for play in game["plays"]:
            uid = play["play_uuid"]
            if uid not in members:
                continue
            if uid in seen:
                raise ValueError("Duplicate play")
            seen.add(uid)
            row = chart.loc[uid]
            states, mask, pos, origin = native_window(play, row)
            records.append(dict(id=uid, game=item["nfl_game_id"], file=path.name, split=members[uid]))
            anchors.append(states[0])
            masks.append(mask)
            origins.append(origin)
            roles.append(pos)
            future.append(states[..., POSITION] * SCALE)
            if write_training and members[uid] == "train":
                frames.append(native_frame(uid, states, mask, row.play_yards_gained))
    if seen != members.keys():
        raise ValueError(f"Missing {len(set(members)-seen)} plays")
    if write_training:
        pd.concat(frames).to_parquet(out / "train.parquet")
    np.savez_compressed(out / "starts.npz", ids=[r["id"] for r in records], game=[r["game"] for r in records], anchors=anchors,
                        roles=roles, origin=origins)
    np.savez_compressed(out / "references.npz", ids=[r["id"] for r in records], truth=future, observed=masks)
    (out / "records.json").write_text(json.dumps(records, indent=2))
    print({k: (len(split[k]), len(game_sets[k])) for k in split}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.data, args.manifest, args.out)
