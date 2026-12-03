"""Verify the frozen Patriots inputs against raw charts and a tracking feed cut off at the snap."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.season_windows import POSITION, SCALE, native_frame, native_window


RESEARCH = Path(__file__).resolve().parents[2] / "research"
FILES = ("records.json", "starts.npz", "references.npz", "train.parquet")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(raw, inputs, external):
    manifest = RESEARCH / ("patriots-irl-splits.json" if external else "season2018.json")
    seasons = (2017, 2019) if external else (2018,)
    split_ids = json.loads(manifest.read_text())
    expected = {uid: fold for fold, uids in split_ids.items() for uid in uids}
    records = json.loads((inputs / "records.json").read_text())
    if (len(records) != len(expected) or {r["id"]: r["split"] for r in records} != expected
            or any(r.get("anchor") != "last_at_or_before_snap" for r in records)):
        raise ValueError("Frozen manifest and strict-snap records disagree.")
    frame = pd.read_parquet(inputs / "train.parquet")
    if set(frame.index.get_level_values(0)) != set(split_ids["train"]) or not frame.index.is_unique:
        raise ValueError("Training parquet must contain only the exact unique training rows.")
    charts = pd.concat([pd.read_csv(raw / f"plays/tb12_plays_dataset_{y}_{y+1}.csv", low_memory=False)
                        for y in seasons]).set_index("play_uuid", verify_integrity=True)
    by_id = {row["id"]: i for i, row in enumerate(records)}
    games = {row["game"] for row in records}
    verified, sources, games_report = set(), {}, {}
    with np.load(inputs / "starts.npz") as starts, np.load(inputs / "references.npz") as refs:
        if set(starts.files) != {"ids", "game", "anchors", "roles", "origin"}:
            raise ValueError("Starts must contain only snap-time inputs and identifiers.")
        ids = [r["id"] for r in records]
        if list(starts["ids"]) != ids or list(refs["ids"]) != ids:
            raise ValueError("Start/reference UUIDs disagree with the manifest order.")
        arrays = {k: starts[k] for k in ("game", "anchors", "roles", "origin")}
        truth, observed = refs["truth"], refs["observed"]
        for item in json.loads((raw / "games.json").read_text()):
            game_id = item["nfl_game_id"]
            if game_id not in games:
                continue
            path = raw / "tracking" / Path(item["url"]).name
            sources[path.name] = digest(path)
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                game = json.load(stream)
            sides = ("home_team", "away_team")
            teams = [game[k] for k in sides]
            pats = [t for t in teams if t["nfl_team_id"] == "NE" and t["name"] == "New England Patriots"]
            brady = {t["team_id"] for p in game["plays"] for t in p["tracks"] if t["player"]["name"] == "Tom Brady"}
            if (game_id != game["nfl_game_id"] or int(item["season_name"]) not in seasons or
                    any(item[k] != game[k] for k in sides) or len(pats) != 1 or brady != {pats[0]["team_id"]}):
                raise ValueError(f"Game identity or Brady's team differs in {game_id}")
            counts = Counter()
            folds = set()
            for play in game["plays"]:
                uid = play["play_uuid"]
                if uid not in by_id:
                    continue
                i = by_id[uid]
                row, rec = charts.loc[uid], records[i]
                if (uid in verified or row.gsis_game_id != game_id or rec["game"] != game_id
                        or arrays["game"][i] != game_id or rec["file"] != path.name
                        or row.play_offense_team_id != play["play_offense_team_id"]
                        or {row.play_offense_team_id, row.play_defense_team_id} != {t["team_id"] for t in teams}):
                    raise ValueError(f"Chart and tracking disagree for {uid}")
                states, mask, roles, origin = native_window(play, row, snap_cutoff=True)
                prefix = dict(play, tracks=[dict(t, steps=[s for s in t["steps"] if s["time_since_snap"] <= 0])
                                            for t in play["tracks"]])
                anchor, prefix_mask, prefix_roles, prefix_origin = native_window(prefix, row, snap_cutoff=True)
                np.testing.assert_array_equal(anchor[0], arrays["anchors"][i])
                np.testing.assert_array_equal(anchor[0], states[0])
                np.testing.assert_array_equal(prefix_mask[0], mask[0])
                np.testing.assert_array_equal(prefix_roles, arrays["roles"][i])
                np.testing.assert_array_equal(prefix_origin, arrays["origin"][i])
                np.testing.assert_array_equal(states[..., POSITION] * SCALE, truth[i])
                np.testing.assert_array_equal(mask, observed[i])
                if rec["split"] == "train":
                    target = native_frame(uid, states, mask, row.play_yards_gained)
                    pd.testing.assert_frame_equal(frame.loc[[uid]], target, check_exact=True)
                verified.add(uid)
                folds.add(rec["split"])
                has_ball = row.play_offense_team_id == pats[0]["team_id"]
                counts["plays"] += 1
                counts["patriots_offense"] += int(has_ball)
                if has_ball and not any(t["player"]["name"] == "Tom Brady" for t in play["tracks"]):
                    counts["patriots_plays_without_brady_track"] += 1
            if len(folds) != 1:
                raise ValueError(f"Expected one fold per game in {game_id}")
            games_report[game_id] = dict(split=folds.pop(), **counts)
    if verified != set(ids) or set(games_report) != games:
        raise ValueError("Incomplete raw verification")
    sources["games.json"] = digest(raw / "games.json")
    for season in seasons:
        path = raw / f"plays/tb12_plays_dataset_{season}_{season+1}.csv"
        sources[path.name] = digest(path)
    return dict(plays=len(verified), games=games_report, source_sha256=sources, manifest_sha256=digest(manifest),
                inputs_sha256={name: digest(inputs / name) for name in FILES},
                anchors_verified_from_nonpositive_times=len(verified),
                complete_train_trajectories_verified=len(split_ids["train"])), verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "external", "season2018", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    ext, first = verify(args.raw, args.external, True)
    season, second = verify(args.raw, args.season2018, False)
    if first & second or ext["games"].keys() & season["games"].keys():
        raise ValueError("External and downstream cohorts overlap.")
    result = dict(external=ext, season2018=season, shared_plays=0, shared_games=0)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(first)+len(second)} plays from {len(ext['games'])+len(season['games'])} Patriots games.")


if __name__ == "__main__":
    main()
