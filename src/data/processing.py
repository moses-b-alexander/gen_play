
import gzip
import json
import numpy as np
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from common.constants import (
    all_players, dtyp, fps, seed, team_players
)
from common.dirs import plays_path, tracking_path
from data.columns import (
    date_cols, pivot_cols,
    play_col_fillnas, play_col_types, play_rename_cols,
    player_cols,
    track_col_types, track_rename_cols
)
from data.constants import (
    col_fillnas, col_types,
    fstv, game_time, km_alpha_decay, km_num_clusters, lstv,
    tracking_max_dx, tracking_max_dy,
    num_drives, num_games,
    play_catgs, train_index, test_index, x_field_max,
    xgb_max_depth, xgb_num_estimators, xgb_learning_rate,
    xgb_subsample, xgb_colsample_bytree,
    y_bnd, y_hash
)
from data.names import (
    action_flattened_colnames,
    frame_colnames, metadata_colnames, num_pos_colnames,
    play_remove_colnames, play_state_colnames, play_xrec_derived_colnames,
    player_bool_flattened_colnames, player_float_flattened_colnames,
    player_location_flattened_colnames,
    player_state_flattened_colnames,
    player_uuid_colnames,
    track_remove_colnames
)


def make_empty(
    df_id: str, first_row: pd.Series, pad_size: int, pad_val: bool
) -> pd.DataFrame:
    pad_index = [df_id] * pad_size

    play_state_colnames_1 = ["game_playoffs"] + [
        c for c in play_state_colnames if c != "play_true_length"
    ] + ["play_yards_gained"]
    empty_play_array = np.full(
        (pad_size, len(play_state_colnames_1)), fill_value=None)
    for i, c in enumerate(play_state_colnames_1):
        empty_play_array[:, i] = col_types["float"](first_row[c])
    empty_play_df = pd.DataFrame(
        empty_play_array, index=pad_index, columns=play_state_colnames_1)
    empty_play_df["play_type"] = first_row["play_type"]

    empty_bool_array = np.full(
        (pad_size, len(player_bool_flattened_colnames)),
        fill_value=col_types["float"](np.nan)
    )
    empty_bool_df = pd.DataFrame(
        empty_bool_array, index=pad_index,
        columns=player_bool_flattened_colnames
    )

    empty_float_array = np.full(
        (pad_size, len(player_float_flattened_colnames)),
        fill_value=col_types["float"](np.nan)
    )
    empty_float_df = pd.DataFrame(
        empty_float_array, index=pad_index,
        columns=player_float_flattened_colnames
    )

    empty_df = pd.concat(
        [empty_play_df, empty_bool_df, empty_float_df], axis=1)
    empty_df["play_padded"] = col_types["float"](pad_val)
    empty_df["play_real"] = col_types["float"](True)
    empty_df = empty_df.copy()

    return empty_df

def get_data(
    tm: str, szn: str, mct: int, sd: str=""
) -> list[pd.DataFrame]:

    play_file = \
        os.path.join(plays_path, f"tb12_plays_dataset_{szn}_{(szn+1)}.csv")
    play = pd.read_csv(play_file)
    play = play.copy()

    num_plays = play.shape[0]
    play.loc[play.play_defense_team_short_name == "LA",
        "play_defense_team_short_name"] = "LAR"
    play.loc[play.play_offense_team_short_name == "LA",
        "play_offense_team_short_name"] = "LAR"
    play["szn"] = szn

    play = play.reset_index(drop=False)
    play = play.drop(index=play.loc[play.play_uuid.isna(),].index)
    play = play.drop(index=
        play.loc[play.play_defensive_personnel.isna(),].index)
    play = play.drop(index=
        play.loc[play.play_offensive_personnel.isna(),].index)
    play = play.drop(index=
        play.loc[
            (play.play_offense_team_short_name != tm) &
            (play.play_defense_team_short_name != tm),
        ].index)
    play = play.copy()

    play = play.drop(columns=play_remove_colnames, errors="ignore")

    play = play.drop(index=play.loc[play.week.isna(),].index)
    play = play.drop(index=play.loc[play.play_quarter == 5,].index)
    play = play.drop(index=
        play.loc[play.play_yards_gained < -x_field_max - 1e-6,].index)
    play = play.drop(index=play.loc[play.play_yards_gained.isna(),].index)
    play = play.drop(index=
        play.loc[play.play_yards_gained > +x_field_max + 1e-6,].index)
    play = play.drop(index=
        play.loc[play.play_quarter_clock_remaining.isna(),].index)
    play = play.drop(index=play.loc[
        play.play_down_negated.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_fumbled.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_pass_dropped.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_pass_intercepted.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_pass_interception_dropped.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_pass_batted.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_pass_thrownaway.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_challenged.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[
        play.play_lateral_success.astype("boolean").fillna(False),
    ].index)
    play = play.drop(index=play.loc[play.play_turnover_type.notna(),].index)
    play = play.drop(index=play.loc[
        (play.play_type == "Pass") & ~(play.play_pass_made.astype(bool)),
    ].index)
    play = play.drop(index=play.loc[play.play_penalty_types != "{}",].index)
    play = play.drop(index=play.loc[~play.play_type.isin(play_catgs),].index)

    play = play.rename(columns=play_rename_cols)
    play = play.drop(columns=[
        "play_pass_air_yards", "play_pass_ground_yards", "play_rush_yards",
    ])

    play["play_season"] = play.play_season.astype(int)
    play["play_quarter"] = play.play_quarter.astype(int)
    play["play_time"] = play.play_clock.astype(float)
    play["play_time"] = play.play_time.div(900000.000)
    play = play.drop(index=play.loc[play.play_time < 0.000 - 1e-6,].index)
    play = play.drop(index=play.loc[play.play_time > 1.000 + 1e-6,].index)

    play = play.sort_values(by=["play_quarter", "play_time"])

    play.loc[play.play_offense_is_home_team == False,
        "play_defense_is_home_team"] = True
    play.loc[play.play_offense_is_home_team == True,
        "play_defense_is_home_team"] = False
    play.loc[play.play_offense_is_home_team.isna(),
        ["play_offense_is_home_team", "play_defense_is_home_team"]] = False

    play.loc[play.play_offense_is_home_team, "play_offense_score"] = \
        play.loc[play.play_offense_is_home_team, "play_home_score"]
    play.loc[play.play_defense_is_home_team, "play_offense_score"] = \
        play.loc[play.play_defense_is_home_team, "play_away_score"]
    play.loc[play.play_offense_is_home_team, "play_defense_score"] = \
        play.loc[play.play_offense_is_home_team, "play_away_score"]
    play.loc[play.play_defense_is_home_team, "play_defense_score"] = \
        play.loc[play.play_defense_is_home_team, "play_home_score"]

    play.loc[play.play_offense_is_home_team, "play_offense_timeouts"] = \
        play.loc[play.play_offense_is_home_team, "play_home_timeouts"]
    play.loc[play.play_defense_is_home_team, "play_offense_timeouts"] = \
        play.loc[play.play_defense_is_home_team, "play_away_timeouts"]
    play.loc[play.play_offense_is_home_team, "play_defense_timeouts"] = \
        play.loc[play.play_offense_is_home_team, "play_away_timeouts"]
    play.loc[play.play_defense_is_home_team, "play_defense_timeouts"] = \
        play.loc[play.play_defense_is_home_team, "play_home_timeouts"]

    play["play_snap_y"] = play.play_snap_y.sub(np.abs(y_bnd))

    play[["play_snap_left", "play_snap_center", "play_snap_right"]] = False
    play.loc[play.play_snap_y < -np.abs(y_hash), "play_snap_left"] = True
    play.loc[
        (play.play_snap_y >= -np.abs(y_hash)) &
        (play.play_snap_y <= +np.abs(y_hash)),
    "play_snap_center"] = True
    play.loc[play.play_snap_y > +np.abs(y_hash), "play_snap_right"] = True

    play.loc[:, num_pos_colnames] = \
        play.loc[:, num_pos_colnames].clip(lower=0)

    play = play.drop(columns=[
        "week", "play_clock", "play_penalty_types",
        "play_fumbled", "play_turnover_type",
        "play_challenged", "play_down_negated",
        "play_pass_made", "play_lateral_success",
        "play_pass_intercepted", "play_pass_interception_dropped",
        "play_pass_batted", "play_pass_thrownaway", "play_pass_dropped",
        "play_home_score", "play_away_score",
        "play_home_timeouts", "play_away_timeouts",
    ])

    play = play.drop_duplicates(subset=["play_uuid"])
    play = play.drop_duplicates(
        subset=["play_game_uuid", "play_quarter", "play_time"])

    play = play.reset_index(drop=True)
    play = play.infer_objects(copy=False)
    play = play.fillna(play_col_fillnas).astype(play_col_types)
    play = play.copy()

    season_tracking_files = list(sorted([
        f for f in os.listdir(tracking_path)
        if tm in f[20:] and
        (int(f[12:16]) == (szn) and (int(f[16:18]) >= 7) or
        (int(f[12:16]) == (szn + 1) and (int(f[16:18]) < 7)))
    ]))[:mct]

    track_dfs = []
    for tracking_index in range(len(season_tracking_files)):
        tracking_file = season_tracking_files[tracking_index]
        local_file = os.path.join(tracking_path, tracking_file)
        with gzip.open(local_file, "r") as f:
            sb_tracking = json.loads(f.read().decode("utf-8"))
        tracking = pd.json_normalize(
            sb_tracking,
            ["plays", "tracks", "steps"],
            meta=[
                "game_id",
                "frequency",
                ["plays", "play_uuid"],
                ["plays", "play_offense_team_id"],
                ["plays", "offense_left_to_right"],
                ["plays", "tracks", "team_id"],
                ["plays", "tracks", "nfl_team_id"],
                ["plays", "tracks", "player", "player_id"],
                ["plays", "tracks", "player", "name"],
                ["plays", "tracks", "player", "position_code"],
            ],
        )
        tracking.columns = [x.split(".")[-1] for x in tracking.columns]
        tracking = tracking.copy()
        if "calibration_fault" in tracking.columns:
            tracking = tracking.drop(columns=["calibration_fault"])
        if tracking_index < 0 + train_index:
            tracking["play_playoffs"] = False
        elif tracking_index >= len(season_tracking_files) - test_index:
            tracking["play_playoffs"] = True
        tracking["play_year"] = int(tracking_file[12:16])
        tracking["play_month"] = int(tracking_file[16:18])
        tracking["play_day"] = int(tracking_file[18:20])
        min_timestamp = tracking.timestamp.min()
        tracking["timestamp"] = tracking["timestamp"] - min_timestamp
        freq = \
            int(list(pd.factorize(tracking.frequency.astype(np.int16))[1])[0])
        tracking = tracking.iloc[::(freq // fps), :]
        if tracking_index < 0 + train_index:
            track_dfs.append(tracking)
        elif tracking_index >= len(season_tracking_files) - test_index:
            track_dfs.append(tracking)

    track = pd.concat(track_dfs)
    track = track.reset_index(drop=True)
    track = track.copy()

    invalid_plays_1 = track.loc[
        (track.play_uuid.isna()) | (track.timestamp.isna()) |
        (track.time_since_snap.isna()) | (track.player_id.isna()),
    "play_uuid"].unique()
    track = track.loc[~track.play_uuid.isin(invalid_plays_1),].copy()

    track_frames = track.groupby(["play_uuid", "timestamp"], sort=False)
    invalid_plays_2 = track.loc[
        (track_frames["x"].transform(lambda s: s.isna().all())) |
        (track_frames["y"].transform(lambda s: s.isna().all())),
    "play_uuid"].unique()
    track = track.loc[~track.play_uuid.isin(invalid_plays_2),].copy()

    track[["player_offense", "player_defense"]] = False
    track.loc[track.team_id == track.play_offense_team_id,
        "player_offense"] = True
    track.loc[track.team_id != track.play_offense_team_id,
        "player_defense"] = True

    track.loc[
        ~track.offense_left_to_right.astype("boolean").fillna(False), "x"
    ] = track.loc[
        ~track.offense_left_to_right.astype("boolean").fillna(False), "x"
    ].rsub(x_field_max)
    track["y"] = track.y.sub(np.abs(y_bnd))
    track.loc[
        ~track.offense_left_to_right.astype("boolean").fillna(False), "y"
    ] = track.loc[
        ~track.offense_left_to_right.astype("boolean").fillna(False), "y"
    ].mul(-1)

    invalid_plays_3_defense = track.loc[
        (track.player_defense & (
            (track.position_code == "OL") |
            (track.position_code == "TE") | (track.position_code == "WR") |
            (track.position_code == "RB") | (track.position_code == "QB")
        )),
    "play_uuid"].unique()
    invalid_plays_3_offense = track.loc[
        (track.player_offense & (
            (track.position_code == "DB") | (track.position_code == "LB") |
            (track.position_code == "DL")
        )),
    "play_uuid"].unique()
    track = track.loc[~track.play_uuid.isin(invalid_plays_3_defense),]
    track = track.loc[~track.play_uuid.isin(invalid_plays_3_offense),].copy()

    track["player_post_snap"] = False
    track.loc[track.time_since_snap >= 0.0, "player_post_snap"] = True

    track[[
        "player_position_ol", "player_position_te", "player_position_wr",
        "player_position_rb", "player_position_qb",
        "player_position_db", "player_position_lb", "player_position_dl",
    ]] = False
    track["player_position_na"] = True
    track.loc[track.position_code == "OL", "player_position_ol"] = True
    track.loc[track.position_code == "TE", "player_position_te"] = True
    track.loc[track.position_code == "WR", "player_position_wr"] = True
    track.loc[track.position_code == "RB", "player_position_rb"] = True
    track.loc[track.position_code == "QB", "player_position_qb"] = True
    track.loc[track.position_code == "DB", "player_position_db"] = True
    track.loc[track.position_code == "LB", "player_position_lb"] = True
    track.loc[track.position_code == "DL", "player_position_dl"] = True
    track["player_position_not_na"] = track[[
        "player_position_ol", "player_position_te", "player_position_wr",
        "player_position_rb", "player_position_qb",
        "player_position_db", "player_position_lb", "player_position_dl",
    ]].any(axis=1)
    track["player_position_na"] = ~track["player_position_not_na"]

    track = track.drop(columns=track_remove_colnames, errors="ignore")
    track = track.rename(columns=track_rename_cols)

    track["now_time"] = track["now_time"].astype(np.uint64)
    track["min_time"] = \
        track.groupby("play_uuid", sort=False)["now_time"].transform("min")
    track["max_time"] = \
        track.groupby("play_uuid", sort=False)["now_time"].transform("max")
    track["frame_time"] = (track.now_time - track.min_time) / 1e6
    track["frame_time"] = track["frame_time"].div(100)
    track = track.drop(columns=["min_time", "now_time", "max_time"])

    track = play[["play_uuid", "play_snap_x", "play_snap_y"]].merge(
        track, on=["play_uuid"], how="inner", suffixes=("", "_track"))
    track = track.copy()

    track = track.drop_duplicates(
        subset=["play_uuid", "frame_time", "player_uuid"])

    track["player_x"] = \
        (track.player_x - track.play_snap_x) / x_field_max
    track["player_y"] = (track.player_y - track.play_snap_y) / np.abs(y_bnd)

    track[["player_dx", "player_dy"]] = col_fillnas["float"]
    track["player_dx"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_x"].diff(periods=+1)
    track["player_dy"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_y"].diff(periods=+1)

    frame_dt = 1 / (fps * 100)
    track["frame_step"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["frame_time"].diff(periods=+1)
    invalid_plays_4 = track.loc[
        (track.frame_step <= 1.5 * frame_dt) & (
            ((track.player_dx > +tracking_max_dx) | (track.player_dx < -tracking_max_dx)) |
            ((track.player_dy > +tracking_max_dy) | (track.player_dy < -tracking_max_dy))
        ),
    "play_uuid"].unique()
    track = track.loc[~track.play_uuid.isin(invalid_plays_4),].copy()
    track = track.drop(columns=["frame_step"])

    track[[
        "player_vx", "player_vy", "player_ax", "player_ay",
    ]] = col_fillnas["float"]
    track["player_vx"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_x"].diff(periods=+1) * fps
    track["player_vy"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_y"].diff(periods=+1) * fps
    track["player_ax"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_vx"].diff(periods=+1) * fps
    track["player_ay"] = track.groupby(
        ["play_uuid", "player_uuid"], sort=False
    )["player_vy"].diff(periods=+1) * fps

    track["player_vx"] = track.player_vx.div(fps)
    track["player_vy"] = track.player_vy.div(fps)
    track["player_ax"] = track.player_ax.div((fps ** 2))
    track["player_ay"] = track.player_ay.div((fps ** 2))

    track["player_yabs"] = track["player_y"].abs().astype(col_types["float"])

    first_seen = track.sort_values(
        by=["play_uuid", "player_uuid", "frame_time"]
    ).groupby(["play_uuid", "player_uuid"], sort=False).first().reset_index()
    first_seen = first_seen.sort_values(by=(
        ["play_uuid"] + ["player_offense", "player_x", "player_yabs"]
    ))
    first_seen["player_rank"] = \
        first_seen.groupby("play_uuid", sort=False).cumcount() + 1
    first_seen["player_rank"] = first_seen["player_rank"].astype(np.uint8)

    track = track.merge(
        first_seen[["play_uuid", "player_uuid", "player_rank"]],
        on=["play_uuid", "player_uuid"], how="left"
    )
    track = track.sort_values(by=(
        frame_colnames[:-1] + ["player_offense", "player_x", "player_yabs"]
    ))
    track_pivot = track.pivot(
        index=frame_colnames,
        columns="player_rank",
        values=list(player_cols.keys())
    )
    track_pivot.columns = \
        [f"{c[0]}-{c[1]:02d}" for c in track_pivot.columns]
    track_pivot = track_pivot.reset_index(drop=False)

    track_play = track[
        frame_colnames + list(date_cols.keys()) + ["play_playoffs"]
    ]
    track_play = track_play.drop_duplicates(subset=frame_colnames[:-1])

    track_merged = \
        track_play.merge(track_pivot, on=frame_colnames, how="inner")
    track_merged = track_merged.copy()

    track_new = track_merged.reindex(
        columns=(
            frame_colnames + \
            list(date_cols.keys()) + list(pivot_cols.keys()) + \
            ["play_playoffs"]
        ),
        fill_value=np.nan
    )

    track_new = track_new.drop(
        index=track_new.loc[track_new.play_uuid.isna(),].index)
    track_new = track_new.drop(
        index=track_new.loc[track_new.frame_time.isna(),].index)

    track_new = track_new.drop(
        index=track_new.loc[track_new.frame_time < 0.000 - 1e-6,].index)
    track_new = track_new.drop(
        index=track_new.loc[track_new.frame_time > 1.000 + 1e-6,].index)

    track_new = track_new.drop(
        index=track_new.loc[track_new.frame_time_snap.isna(),].index)
    track_new = track_new.sort_values(by=frame_colnames[:-1])
    track_new = track_new.reset_index(drop=True)

    play_ids = track_new.play_uuid
    frame_pos = track_new.groupby(play_ids, sort=False).cumcount()
    for n in range(1, all_players + 1):
        row_missing = track_new[f"player_defense-{n:02d}"].isna()
        track_new.loc[row_missing, f"player_defense-{n:02d}"] = \
            n <= team_players
        track_new.loc[row_missing, f"player_offense-{n:02d}"] = \
            n > team_players
        track_new.loc[row_missing, [
            f"player_position_{p}-{n:02d}"
            for p in ["ol", "te", "wr", "rb", "qb", "db", "lb", "dl"]
        ]] = False
        track_new.loc[row_missing, f"player_position_na-{n:02d}"] = True
        track_new[f"player_uuid-{n:02d}"] = track_new[
            f"player_uuid-{n:02d}"
        ].groupby(play_ids).ffill().groupby(play_ids).bfill()

        for c in [f"player_x-{n:02d}", f"player_y-{n:02d}"]:
            track_new[c] = track_new[c].astype(float)
            known = track_new[c].notna()
            pos_prev = frame_pos.where(known).groupby(play_ids).ffill()
            pos_next = frame_pos.where(known).groupby(play_ids).bfill()
            val_prev = track_new[c].groupby(play_ids).ffill()
            val_next = track_new[c].groupby(play_ids).bfill()
            fillable = (
                ~known & pos_prev.notna() & pos_next.notna() &
                ((pos_next - pos_prev - 1) <= fps)
            )
            track_new.loc[fillable, c] = (
                val_prev + (val_next - val_prev) *
                (frame_pos - pos_prev) / (pos_next - pos_prev).where(fillable)
            )[fillable]

    snap_pos = frame_pos.where(track_new.frame_time_snap >= 0.0).groupby(
        play_ids).transform("min")
    in_window = frame_pos >= (snap_pos - 2)
    frame_step = track_new.groupby(play_ids, sort=False)["frame_time"].diff()
    invalid_plays_5 = track_new.loc[
        in_window & (
            track_new[[
                f"player_{a}-{n:02d}"
                for a in ["x", "y"] for n in range(1, all_players + 1)
            ]].isna().any(axis=1) |
            (frame_step > 1.5 * frame_dt)
        ),
    "play_uuid"].unique()
    track_new = track_new.loc[~track_new.play_uuid.isin(invalid_plays_5),]
    track_new = track_new.reset_index(drop=True)

    play_ids = track_new.play_uuid
    for n in range(1, all_players + 1):
        for a in ["x", "y"]:
            d = track_new[f"player_{a}-{n:02d}"].groupby(play_ids).diff()
            track_new[f"player_d{a}-{n:02d}"] = d
            track_new[f"player_v{a}-{n:02d}"] = d
            track_new[f"player_a{a}-{n:02d}"] = d.groupby(play_ids).diff()
        track_new[f"player_yabs-{n:02d}"] = \
            track_new[f"player_y-{n:02d}"].abs()

    invalid_plays_6 = track_new.loc[(
        track_new[[
            f"player_dx-{n:02d}" for n in range(1, all_players + 1)
        ]].abs().gt(tracking_max_dx).any(axis=1) |
        track_new[[
            f"player_dy-{n:02d}" for n in range(1, all_players + 1)
        ]].abs().gt(tracking_max_dy).any(axis=1)
    ), "play_uuid"].unique()
    track_new = track_new.loc[~track_new.play_uuid.isin(invalid_plays_6),]
    track_new = track_new.reset_index(drop=True)

    track_new["defense_ct"] = \
        track_new[[
            f"player_defense-{n:02d}" for n in range(1, all_players + 1)
        ]].astype("boolean").fillna(False).astype(int).sum(axis=1)
    track_new["offense_ct"] = \
        track_new[[
            f"player_offense-{n:02d}" for n in range(1, all_players + 1)
        ]].astype("boolean").fillna(False).astype(int).sum(axis=1)
    track_new["defense_ct"] = track_new["defense_ct"].astype(int)
    track_new["offense_ct"] = track_new["offense_ct"].astype(int)

    invalid_plays_7 = track_new.loc[
        (track_new.defense_ct != team_players) |
        (track_new.offense_ct != team_players),
    "play_uuid"].unique()
    track_new = \
        track_new.loc[~track_new.play_uuid.isin(invalid_plays_7),].copy()

    track_new["all_ct"] = track_new.defense_ct + track_new.offense_ct
    track_new["no_ct"] = track_new.all_ct.rsub(all_players)

    track_new["offense_fill"] = track_new[
        ["all_ct", "defense_ct", "offense_ct", "no_ct"]
    ].apply(lambda r: [
        n + 1 for n in range(
            r["all_ct"],
            r["all_ct"] + team_players - r["offense_ct"]
        )], axis=1
    )
    track_new["defense_fill"] = track_new[
        ["all_ct", "defense_ct", "offense_ct", "no_ct"]
    ].apply(lambda r: [
        n + 1 for n in range(
            r["all_ct"] + team_players - r["offense_ct"],
            all_players
        )], axis=1
    )

    track_new[
        [f"player_offense-{n:02d}" for n in range(1, all_players + 1)]
    ] = pd.DataFrame(track_new.apply(lambda r: [
            True if n in r["offense_fill"]
            else False if n in r["defense_fill"]
            else r[f"player_offense-{n:02d}"]
            for n in range(1, all_players + 1)
    ], axis=1).tolist(), index=track_new.index)
    track_new[
        [f"player_defense-{n:02d}" for n in range(1, all_players + 1)]
    ] = pd.DataFrame(track_new.apply(lambda r: [
            True if n in r["defense_fill"]
            else False if n in r["offense_fill"]
            else r[f"player_defense-{n:02d}"]
            for n in range(1, all_players + 1)
    ], axis=1).tolist(), index=track_new.index)

    track_new[
        [f"player_position_na-{n:02d}" for n in range(1, all_players + 1)]
    ] = pd.DataFrame(track_new.apply(lambda r: [
            True if (n in r["defense_fill"] or n in r["offense_fill"])
            else r[f"player_position_na-{n:02d}"]
            for n in range(1, all_players + 1)
    ], axis=1).tolist(), index=track_new.index)

    track_new[
        [f"player_post_snap-{n:02d}" for n in range(1, all_players + 1)]
    ] = pd.DataFrame(track_new.apply(lambda r: [
        True if r["frame_time_snap"] >= 0 else False
        for n in range(1, all_players + 1)
    ], axis=1).tolist(), index=track_new.index)
    track_new = track_new.copy()
    for n in range(1, all_players + 1):
        track_new[f"player_pre_snap-{n:02d}"] = \
            ~track_new[f"player_post_snap-{n:02d}"]
        track_new = track_new.copy()

    track_new = track_new.copy()
    track_new = track_new.drop(columns=[
        "all_ct",
        "defense_ct", "offense_ct", "defense_fill", "offense_fill",
        "no_ct",
    ])
    track_new = track_new.astype(track_col_types)
    track_new = track_new.copy()

    df = play.merge(
        track_new, on=["play_uuid"], how="inner", suffixes=("", "_track"))
    df = df.copy()

    df = df.rename(columns=
        {"play_year": "year", "play_month": "month", "play_day": "day"})
    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    min_date = df["date"].min()
    days_to_subtract = (min_date.weekday() - 1) % 7
    start_of_week = min_date - pd.Timedelta(days=days_to_subtract)
    diff_days = (df["date"] - start_of_week).dt.days
    df["week_of_year"] = (diff_days // 7) + 1
    df["play_week"] = df.week_of_year.astype(col_types["int"])

    df["play_snap_x"] = \
        np.floor(df["play_snap_x"]).astype(col_types["int"])

    df.loc[df.play_type == play_catgs[-1], "play_yards_needed"] = \
        col_types["float"](2.00)
    df["play_yards_needed"] = \
        df["play_yards_needed"].fillna(col_types["float"](x_field_max))
    df["play_yards_needed"] = \
        np.ceil(df["play_yards_needed"]).astype(col_types["int"])

    df["play_defense_timeouts"] = df["play_defense_timeouts"].div(3)
    df["play_offense_timeouts"] = df["play_offense_timeouts"].div(3)

    df["play_defense_in_lead"] = False
    df.loc[df.play_defense_score > df.play_offense_score,
        "play_defense_in_lead"] = True
    df["play_defense_in_lead"] = \
        df["play_defense_in_lead"].astype(col_types["bool"])

    df["play_offense_in_lead"] = False
    df.loc[df.play_offense_score > df.play_defense_score,
        "play_offense_in_lead"] = True
    df["play_offense_in_lead"] = \
        df["play_offense_in_lead"].astype(col_types["bool"])

    df["play_defense_score"] = \
        df["play_defense_score"].astype(col_types["float"])

    df["play_offense_score"] = \
        df["play_offense_score"].astype(col_types["float"])

    df["play_score_difference"] = \
        df.play_offense_score - df.play_defense_score
    df["play_score_difference"] = \
        df["play_score_difference"].astype(col_types["float"])

    df.loc[df.play_score_difference.abs() <= 1e-2,
        "play_score_equal"] = True
    df.loc[df.play_score_difference.abs() > 1e-2,
        "play_score_equal"] = False

    df["play_time_since_start"] = \
        df["frame_time"].astype(col_types["float"])
    df["play_time_since_snap"] = \
        df["frame_time_snap"].astype(col_types["float"])

    df["play_time_before_snap"] = df.groupby(
        "play_uuid", group_keys=False, sort=False
    )["play_time_since_snap"].transform("min").abs()
    df["play_time_before_snap"] = \
        df["play_time_before_snap"].div(100.000).astype(col_types["float"])

    df["play_time_after_snap"] = df.groupby(
        "play_uuid", group_keys=False, sort=False
    )["play_time_since_snap"].transform("max").abs()
    df["play_time_after_snap"] = \
        df["play_time_after_snap"].div(100.000).astype(col_types["float"])

    df["play_season"] = \
        df.play_season.sub(1970).add(1).astype(col_types["int"])

    df = df.copy()
    df = df.drop(columns=[
        "date", "year", "month", "day", "week_of_year",
        "play_defense_score", "play_offense_score",
        "frame_time", "frame_time_snap",
    ])
    df = df.rename(columns={
        "play_season": "game_season",
        "play_week": "game_week",
        "play_playoffs": "game_playoffs",
    })
    df = df.copy()

    df["play_down"] = df.play_down.div(4).astype(col_types["float"])

    df["play_quarter"] = df.play_quarter.div(4).astype(col_types["float"])

    df["play_snap_x"] = \
        df.play_snap_x.div(x_field_max).astype(col_types["float"])
    df["play_snap_y"] = \
        df.play_snap_y.div(np.abs(y_bnd)).astype(col_types["float"])

    df["play_yards_needed"] = \
        df.play_yards_needed.div(x_field_max).astype(col_types["float"])
    df["play_yards_gained"] = \
        df.play_yards_gained.div(x_field_max).astype(col_types["float"])

    df["play_score_difference"] = \
        df.play_score_difference.div(100).astype(col_types["float"])

    df["play_time"] = df.play_time.div(1).astype(col_types["float"])
    df["play_time_since_start"] = \
        df.play_time_since_start.div(1).astype(col_types["float"])
    df["play_time_since_snap"] = \
        df.play_time_since_snap.div(1).astype(col_types["float"])

    df["game_week"] = df.game_week.div(25).astype(col_types["float"])

    df["game_season"] = df.game_season.div(1000).astype(col_types["float"])

    df = df.copy()
    df = df.reset_index(drop=True)
    df = df.sort_values(by=[
        "game_season", "game_week",
        "play_quarter", "play_time",
        "play_time_since_start",
    ])

    def_drive_dfs = []
    defense_teams = \
        list(dict.fromkeys(pd.factorize(df.play_defense_team)[1]))
    for dt in defense_teams:
        def_df = df.loc[df.play_defense_team == dt,].copy()
        def_df["play_defense_game"] = \
            def_df.groupby("play_game_uuid", sort=False).ngroup() + 1
        def_game_uuids = \
            list(dict.fromkeys(pd.factorize(def_df.play_game_uuid)[1]))
        for dgi in range(len(def_game_uuids)):
            dgu = def_game_uuids[dgi]
            def_gdf = \
                def_df.loc[def_df.play_game_uuid == dgu,].copy()
            def_gdf["play_defense_drive"] = def_gdf\
                .groupby("play_drive_uuid", sort=False).ngroup() + 1
            def_drive_uuids = list(
                dict.fromkeys(pd.factorize(def_gdf.play_drive_uuid)[1])
            )
            for ddi in range(len(def_drive_uuids)):
                ddu = def_drive_uuids[ddi]
                def_ddf = \
                    def_gdf.loc[def_gdf.play_drive_uuid == ddu,].copy()
                def_ddf["play_defense_play"] = \
                    def_ddf.groupby("play_uuid", sort=False).ngroup() + 1
                def_drive_dfs.append(def_ddf)
    defense_df = pd.concat(def_drive_dfs)[[
        "play_defense_game", "play_defense_drive", "play_defense_play"
    ]]

    off_drive_dfs = []
    offense_teams = \
        list(dict.fromkeys(pd.factorize(df.play_offense_team)[1]))
    for ot in offense_teams:
        off_df = df.loc[df.play_offense_team == ot,].copy()
        off_df["play_offense_game"] = \
            off_df.groupby("play_game_uuid", sort=False).ngroup() + 1
        off_game_uuids = \
            list(dict.fromkeys(pd.factorize(off_df.play_game_uuid)[1]))
        for ogi in range(len(off_game_uuids)):
            ogu = off_game_uuids[ogi]
            off_gdf = \
                off_df.loc[off_df.play_game_uuid == ogu,].copy()
            off_gdf["play_offense_drive"] = off_gdf\
                .groupby("play_drive_uuid", sort=False).ngroup() + 1
            off_drive_uuids = list(
                dict.fromkeys(pd.factorize(off_gdf.play_drive_uuid)[1])
            )
            for odi in range(len(off_drive_uuids)):
                odu = off_drive_uuids[odi]
                off_ddf = \
                    off_gdf.loc[off_gdf.play_drive_uuid == odu,].copy()
                off_ddf["play_offense_play"] = \
                    off_ddf.groupby("play_uuid", sort=False).ngroup() + 1
                off_drive_dfs.append(off_ddf)
    offense_df = pd.concat(off_drive_dfs)[[
        "play_offense_game", "play_offense_drive", "play_offense_play"
    ]]

    team_df = pd.concat([defense_df, offense_df], axis=1)
    df = pd.concat([df, team_df], axis=1)
    df = df.copy()

    df = df.drop(columns=["play_defense_team", "play_offense_team"])
    df[[
        c for c in df.columns if "uuid" not in c and c != "play_type"
    ]] = df[[
        c for c in df.columns if "uuid" not in c and c != "play_type"
    ]].astype(col_types["float"])
    df = df.drop(columns=player_uuid_colnames)
    df = df.copy()

    df[["play_formation_entropy", "play_formation_distance"]] = \
        col_types["float"](0.0)

    df["play_padded"] = col_types["float"](False)
    df["play_real"] = col_types["float"](True)
    df = df.copy()

    df["play_defense_game"] = \
        df.play_defense_game.div(num_games).astype(col_types["float"])
    df["play_defense_drive"] = \
        df.play_defense_drive.div(num_drives).astype(col_types["float"])
    df["play_defense_play"] = \
        df.play_defense_play.div(game_time).astype(col_types["float"])
    df["play_offense_game"] = \
        df.play_offense_game.div(num_games).astype(col_types["float"])
    df["play_offense_drive"] = \
        df.play_offense_drive.div(num_drives).astype(col_types["float"])
    df["play_offense_play"] = \
        df.play_offense_play.div(game_time).astype(col_types["float"])

    df = df.reset_index(drop=True)
    df = df.set_index("play_uuid", drop=False)

    df = df.rename(columns={"play_uuid": "play_uuid0"})
    df = df.drop(columns=[
        # "play_drive_uuid",
        "play_game_uuid",
    ])
    df = df.sort_values(by=[
        "game_season", "game_week",
        "play_quarter", "play_time",
        "play_time_since_start",
    ])
    df = df.drop(columns=["play_time_since_start"])

    df = df.loc[df["player_post_snap-01"] == True,].copy()

    df = df.copy()

    return df

def pad_plays(
    df: pd.DataFrame, pad_ct: int
) -> pd.DataFrame:

    def pad_fn(sdf: pd.DataFrame) -> pd.DataFrame:
        sdf = sdf.copy()
        dfid = str(sdf.index.min())
        dfdr = sdf.play_drive_uuid.iloc[0]
        pad_size = pad_ct - sdf.shape[0]
        fstrow = sdf.iloc[0]

        gp = dtyp(fstrow.game_playoffs)
        typ = fstrow.play_type
        yg = dtyp(fstrow.play_yards_gained)

        zerrow_df = make_empty(dfid, fstrow, 1, False)
        zerrow_df[play_state_colnames] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[player_state_flattened_colnames] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[action_flattened_colnames] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[metadata_colnames] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()

        zerrow_df = zerrow_df.copy()
        zerrow_df[[
            f"player_offense-{n:02d}" for n in range (1, team_players + 1)
        ]] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[[
            f"player_offense-{n:02d}"
            for n in range (team_players + 1, all_players + 1)
        ]] = col_types["float"](1.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[[
            f"player_defense-{n:02d}"
            for n in range (team_players + 1, all_players + 1)
        ]] = col_types["float"](0.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df[[
            f"player_defense-{n:02d}" for n in range (1, team_players + 1)
        ]] = col_types["float"](1.0)
        zerrow_df = zerrow_df.copy()
        zerrow_df["play_true_length"] = col_types["float"]((sdf.shape[0] + 2))
        zerrow_df = zerrow_df.copy()

        sdf["play_true_length"] = col_types["float"]((sdf.shape[0] + 2))
        sdf = sdf.copy()

        empty_df = make_empty(dfid, fstrow, pad_size, True)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_offense-{n:02d}" for n in range (1, team_players + 1)
        ]] = col_types["float"](0.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_offense-{n:02d}"
            for n in range (team_players + 1, all_players + 1)
        ]] = col_types["float"](1.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_defense-{n:02d}"
            for n in range (team_players + 1, all_players + 1)
        ]] = col_types["float"](0.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_defense-{n:02d}" for n in range (1, team_players + 1)
        ]] = col_types["float"](1.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_position_na-{n:02d}" for n in range(1, all_players + 1)
        ]] = col_types["float"](1.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_post_snap-{n:02d}" for n in range(1, all_players + 1)
        ]] = col_types["float"](1.0)
        empty_df = empty_df.copy()
        empty_df[[
            f"player_pre_snap-{n:02d}" for n in range(1, all_players + 1)
        ]] = col_types["float"](0.0)
        empty_df = empty_df.copy()
        empty_df["play_true_length"] = \
            col_types["float"]((empty_df.shape[0] - 2))
        empty_df = empty_df.copy()

        lstrow_df = make_empty(dfid, fstrow, 1, False)
        lstrow_df[play_state_colnames] = col_types["float"](lstv)
        lstrow_df = lstrow_df.copy()
        lstrow_df[player_state_flattened_colnames] = col_types["float"](lstv)
        lstrow_df = lstrow_df.copy()
        lstrow_df[action_flattened_colnames] = col_types["float"](lstv)
        lstrow_df = lstrow_df.copy()
        lstrow_df[metadata_colnames] = col_types["float"](0.0)
        lstrow_df = lstrow_df.copy()
        lstrow_df["play_true_length"] = col_types["float"]((sdf.shape[0] + 2))
        lstrow_df = lstrow_df.copy()

        padded_df = pd.concat(
            [zerrow_df, sdf, empty_df, lstrow_df], axis=0, ignore_index=True
        )
        padded_df = padded_df.copy()

        padded_df["play_real"] = col_types["float"](True)
        padded_df["play_is_first"] = (
            [col_types["float"](1.0)] +
            ([col_types["float"](0.0)] * (padded_df.shape[0] - 1))
        )
        padded_df["play_is_last"] = (
            ([col_types["float"](0.0)] * (padded_df.shape[0] - 1)) +
            [col_types["float"](1.0)]
        )
        padded_df["game_playoffs"] = col_types["float"](gp)
        padded_df = padded_df.copy()

        padded_df["play_yards_gained"] = col_types["float"](0.0)
        padded_df.loc[
            (padded_df.play_is_last == col_types["float"](1.0)) & \
            (padded_df.play_yards_gained.notna()),
        "play_yards_gained"] = col_types["float"](yg)
        padded_df.loc[
            (padded_df.play_is_last == col_types["float"](1.0)) & \
            (padded_df.play_yards_gained.isna()),
        "play_yards_gained"] = col_types["float"](0.0)
        padded_df = padded_df.copy()

        padded_df.loc[(padded_df.play_is_first == col_types["float"](1.0)),
            "play_true_length"] = col_types["float"](fstv)
        padded_df.loc[(padded_df.play_is_last == col_types["float"](1.0)),
            "play_true_length"] = col_types["float"](lstv)
        padded_df = padded_df.copy()

        padded_df["play_uuid1"] = dfid
        padded_df["play_drive"] = dfdr
        padded_df["play_idx"] = (
            padded_df.groupby("play_uuid1", sort=False)
            .transform("cumcount") + 1
        )
        padded_df["play_type"] = typ
        padded_df = padded_df.copy()

        return padded_df

    p_df = df.groupby(
        "play_uuid0", group_keys=False, sort=False
    ).apply(pad_fn, include_groups=False)
    p_df = p_df.drop(columns=[
        "play_time_since_snap", "play_drive_uuid",
        "play_time_before_snap", "play_time_after_snap"
    ])
    # p_df = p_df.drop(columns=["play_time_since_snap", "play_drive_uuid"])
    p_df = p_df.copy()

    p_cols = [c for c in p_df.columns if c not in [
        "play_uuid0", "play_drive", "play_idx", "play_type", "play_uuid1"
    ]]
    p_df[p_cols] = p_df[p_cols].astype(dtyp)
    p_df = p_df.copy()

    p_df["play_type"] = p_df["play_type"].astype("object")
    p_df["play_idx"] = \
        p_df["play_idx"].astype(col_types["float"]).astype(int)
    p_df["play_uuid1"] = p_df["play_uuid1"].astype("object")
    p_df["play_drive"] = p_df["play_drive"].astype("object")
    p_df = p_df.copy()

    p_df = p_df.reset_index(drop=True)
    p_df = p_df.set_index(["play_uuid1", "play_idx"], drop=True)
    p_df = p_df.copy()

    remove_ids = list(p_df.loc[
        (
            (p_df.index.get_level_values(1) == 2) |
            (p_df.index.get_level_values(1) == 3)
        ) &
        (
            (p_df[
                player_location_flattened_colnames
            ].fillna(0.0).abs().le(+1e-3).all(axis=1))
        )
    ].index.get_level_values(0))
    p_df = p_df.loc[~p_df.index.get_level_values(0).isin(remove_ids)]
    p_df = p_df.copy()

    return p_df

def set_reward(
    df: pd.DataFrame, sn: bool=False, rs: float=1.0, rb: float=1.0,
    colname: str="play_yards_gained"
) -> pd.DataFrame:
    df = df.copy()

    sgn = -1 if not sn else + 1
    scale = rs if isinstance(rs, float) and rs > 0 else 1.0
    beta = rb if isinstance(rb, float) and rb > 0 else 1.0
    if colname != "play_yards_gained" and colname != "play_xrec":
        colname = "play_yards_gained"

    rwd = lambda yg: (scale * (1 / (1 + (np.exp(sgn * yg * beta)))))
    df[colname] = df[colname].apply(rwd)
    df[colname] = df[colname].astype(dtyp)
    df = df.copy()

    return df

def set_zero_play(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df.loc[df.play_padded == col_types["float"](1.0), play_state_colnames] = \
        col_types["float"](0.0)
    df.loc[df.play_padded == col_types["float"](1.0), "play_true_length"] = \
        col_types["float"](0.0)
    df = df.copy()

    return df

def set_zero_player(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df[player_state_flattened_colnames] = \
        df[player_state_flattened_colnames].fillna(0.0)
    df[action_flattened_colnames] = df[action_flattened_colnames].fillna(0.0)

    df.loc[df.play_padded == col_types["float"](1.0),
        [f"player_position_na-{n:02d}" for n in range(1, all_players + 1)]
    ] = col_types["float"](0.0)
    df.loc[df.play_padded == col_types["float"](1.0),
        [f"player_post_snap-{n:02d}" for n in range(1, all_players + 1)]
    ] = col_types["float"](0.0)
    df = df.copy()

    return df

def set_category(
    df: pd.DataFrame, catg_idxs: list[int]=list(range(len(play_catgs)))
) -> pd.DataFrame:
    df = df.copy()

    catgs = [
        play_catgs[ci] for ci in catg_idxs
        if ci in list(range(len(play_catgs)))
    ]
    df = df.drop(index=df.loc[~df.play_type.isin(catgs),].index)
    df = df.copy()

    return df

def set_personnel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for p in ["qb", "rb", "wr", "te", "ol", "db", "lb", "dl"]:
        col = f"{p}_ct"
        df[col] = df[[
            f"player_position_{p}-{n:02d}" for n in range(1, all_players + 1)
        ]].astype(int).sum(axis=1)
    invalid_ids = list(df.loc[
        (df.play_is_first != col_types["float"](1.0)) &
        ((df.qb_ct > 1) | (df.qb_ct < 1) |
        (df.rb_ct > 2) | (df.rb_ct < 0) |
        (df.wr_ct > 4) | (df.wr_ct < 0) |
        (df.te_ct > 3) | (df.te_ct < 0) |
        (df.ol_ct > 6) | (df.ol_ct < 4) |
        (df.dl_ct > 5) | (df.dl_ct < 1) |
        (df.lb_ct > 5) | (df.lb_ct < 1) |
        (df.db_ct > 7) | (df.db_ct < 3)) &
        (df.play_padded != col_types["float"](1.0)) &
        (df.play_is_last != col_types["float"](1.0)),
    ].index.get_level_values(0))

    df = df.drop(index=
        df.loc[df.index.get_level_values(0).isin(invalid_ids)].index)
    df.index = df.index.remove_unused_levels()
    df = df.drop(columns=[
        "qb_ct", "rb_ct", "wr_ct", "te_ct", "ol_ct", "db_ct", "lb_ct", "dl_ct"
    ])
    df = df.copy()

    return df

def set_window(df: pd.DataFrame, window_len: int=0):
    df = df.copy()

    num_t = int(df.index.get_level_values(1).max())
    if window_len > 1 and window_len < num_t - 1:
        df = df[
            (df.index.get_level_values(1) < window_len + 1) | \
            (df.index.get_level_values(1) == num_t)
        ].copy()

        lvl1a_w = df.index.get_level_values(1)
        lvl1b_w = lvl1a_w.where(lvl1a_w != num_t, window_len + 1)
        df.index = pd.MultiIndex.from_arrays(
            [df.index.get_level_values(0), lvl1b_w], names=df.index.names)

        df.loc[
            (df.play_is_first != col_types["float"](1.0)) &
            (df.play_is_last != col_types["float"](1.0)), "play_true_length"
        ] = df.loc[
            (df.play_is_first != col_types["float"](1.0)) &
            (df.play_is_last != col_types["float"](1.0)), "play_true_length"
        ].clip(upper=(window_len + 1))

    df = df.copy()

    return df

def add_formation_feature(df: pd.DataFrame, km_hps: dict) -> pd.DataFrame:
    df = df.copy()
    num_p = len(list(set(df.index.get_level_values(0).tolist())))
    num_t = int(df.index.get_level_values(1).max())

    valid_1, valid_2 = False, False
    if km_hps.get("alpha_decay"):
        if km_hps["alpha_decay"] > 0.0 and km_hps["alpha_decay"] < 1.0:
            valid_1 = True
    if km_hps.get("num_clusters"):
        if km_hps["num_clusters"] > 1 and km_hps["num_clusters"] < num_p - 1:
            valid_2 = True
    if not valid_1 or not valid_2:  return df

    play_df_form = df.loc[df.index.get_level_values(1) == 2,].copy()
    idxs_off = [
        n for n in range(1, all_players + 1)
        if bool(play_df_form[f"player_offense-{n:02d}"].iloc[0])
    ]
    idxs_def = [
        n for n in range(1, all_players + 1)
        if bool(play_df_form[f"player_defense-{n:02d}"].iloc[0])
    ]
    ct_cols, ct_ema_cols = [], []
    for roles, idxs in [
        (["rb", "wr", "te", "ol"], idxs_off), (["db", "lb", "dl"], idxs_def)
    ]:
        for role in roles:
            col = f"{role}_ct"
            play_df_form[col] = play_df_form[[
                f"player_position_{role}-{n:02d}" for n in idxs
            ]].astype(int).sum(axis=1)
            ct_cols.append(col)
            ct_ema_cols.append(f"{col}_ema")

    play_df_form[ct_ema_cols] = \
        play_df_form.groupby("play_drive")[ct_cols].transform(lambda s: s.ewm(
            alpha=km_hps["alpha_decay"], adjust=False, method="single"
        ).mean())

    x_form = play_df_form[ct_ema_cols].to_numpy(dtype=dtyp)
    x_form = x_form[:, x_form.var(axis=0) > 0]
    x_form = StandardScaler().fit_transform(x_form)

    model = KMeans(
        n_clusters=km_hps["num_clusters"], random_state=seed, n_init="auto")
    cdists = model.fit_transform(x_form)

    mdists = -cdists / cdists.mean(axis=1, keepdims=True)
    mdists-= mdists.max(axis=1, keepdims=True)
    edists = np.exp(mdists)
    edists /= edists.sum(axis=1, keepdims=True)
    hdists = -(edists * np.log(edists + 1e-6)).sum(axis=1)

    df["play_formation_distance"] = \
        np.repeat(cdists.min(axis=1), num_t).astype(dtyp)
    df["play_formation_entropy"] = np.repeat(hdists, num_t).astype(dtyp)
    df = df.drop(columns=["play_drive"])

    df.loc[
        df.play_is_first == col_types["float"](1.0), "play_formation_entropy"
    ] = col_types["float"](0.0)
    df.loc[
        df.play_padded == col_types["float"](1.0), "play_formation_entropy"
    ] = col_types["float"](0.0)
    df.loc[
        df.play_is_last == col_types["float"](1.0), "play_formation_entropy"
    ] = col_types["float"](lstv)

    df.loc[
        df.play_is_first == col_types["float"](1.0), "play_formation_distance"
    ] = col_types["float"](0.0)
    df.loc[
        df.play_padded == col_types["float"](1.0), "play_formation_distance"
    ] = col_types["float"](0.0)
    df.loc[
        df.play_is_last == col_types["float"](1.0), "play_formation_distance"
    ] = col_types["float"](lstv)

    df = df.copy()

    return df

def add_xrec_feature(df: pd.DataFrame, xgb_hps: dict) -> pd.DataFrame:
    df = df.copy()
    num_t = int(df.index.get_level_values(1).max())

    play_df_x = df.loc[df.index.get_level_values(1) == 2,].copy()
    play_df_y = df.loc[df.index.get_level_values(1) == num_t,].copy()

    x_xrec = play_df_x[play_xrec_derived_colnames].to_numpy(dtype=dtyp)
    y = play_df_y["play_yards_gained"].to_numpy(dtype=dtyp)

    scaler = StandardScaler()
    x_xrec_scaled = scaler.fit_transform(x_xrec).astype(dtyp)

    model = xgb.XGBRegressor( # no guard
        **(xgb_hps | {"n_jobs": 1, "random_state": seed, "verbosity": 0}))
    model.fit(x_xrec_scaled, y)
    xrec_vals = model.predict(x_xrec_scaled)

    df["play_xrec"] = np.repeat(xrec_vals, num_t).astype(dtyp)
    df.loc[df.play_is_last != col_types["float"](1.0), "play_xrec"] = \
        col_types["float"](0.0)
    df = df.copy()

    return df

def slice_df(
    df: pd.DataFrame,
    max_score_diff: float=1.00,
    snap_x_range: tuple[float, float]=(0.00, 1.00),
    cut_two_min: bool=False
) -> pd.DataFrame:
    sdf = df.loc[df.index.get_level_values(1) == 2].copy()

    mask = pd.Series(True, index=sdf.index)

    if max_score_diff > 0.00 and max_score_diff < 1.00:
        mask &= (
            sdf["play_score_difference"].abs() <= max_score_diff
        )
    if snap_x_range[0] > 0.00 and snap_x_range[1] < 1.00:
        lo, hi = snap_x_range
        if lo < hi:
            mask &= (
                (sdf["play_snap_x"] >= lo) & (sdf["play_snap_x"] <= hi))
    if cut_two_min:
        even_q = sdf["play_quarter"].isin([0.50, 1.00])
        two_m = (even_q & (sdf["play_time"] <= (2 / 15)))
        mask &= ~two_m

    valid_ids = list(sdf.loc[mask].index.get_level_values(0))
    df_f = df.loc[df.index.get_level_values(0).isin(valid_ids)].copy()

    return df_f

def postprocess_df(
    df: pd.DataFrame,
    ci: list[int],
    mw: int,
    ad: float=km_alpha_decay, nc: int=km_num_clusters,
    sn: bool=False, rs: float=1.0, rb: float=1.0,
    msd: float=1.0, sxr: tuple[float, float]=(0.0, 1.0), ctm: bool=False,
    add_xrec: bool=False, skip_reward: bool=False,
    *, fit_training_features: bool=False
) -> pd.DataFrame:
    """Prepare plays for splitting, or fit features on an already isolated training cohort."""
    if add_xrec and not fit_training_features:
        raise ValueError("XRec fitting requires an already isolated training cohort")
    df = df.copy()

    empty_traj_ids = list(df.loc[
        (df.play_is_first != col_types["float"](1.0)) &
        (df.play_is_last != col_types["float"](1.0)) &
        (df.play_padded != col_types["float"](1.0)) &
        (df.play_true_length <= 3),
    ].index.get_level_values(0))
    df = df.loc[~df.index.get_level_values(0).isin(empty_traj_ids),].copy()

    df = set_zero_play(df)

    df = set_zero_player(df)

    df = set_category(df, catg_idxs=ci)

    df = set_personnel(df)

    df = set_window(df, window_len=mw)

    df = slice_df(
        df, max_score_diff=msd, snap_x_range=sxr, cut_two_min=ctm)

    if fit_training_features:
        if ad <= 0.0 or ad >= 1.0:  ad = km_alpha_decay * 1.0
        if nc <= 0:  nc = km_num_clusters * 1
        df = add_formation_feature(df, {"alpha_decay": ad, "num_clusters": nc})
    else:
        # Pre-split preparation cannot fit cohort-wide statistics.
        formation_columns = ["play_formation_distance", "play_formation_entropy"]
        df[formation_columns] = col_types["float"](0.0)
        df.loc[df.play_is_last == col_types["float"](1.0), formation_columns] = col_types["float"](lstv)

    if add_xrec:
        xgb_hps = dict(
            n_estimators=xgb_num_estimators, max_depth=xgb_max_depth,
            learning_rate=xgb_learning_rate,
            subsample=xgb_subsample, colsample_bytree=xgb_colsample_bytree
        )
        df = add_xrec_feature(df, xgb_hps)
    if not skip_reward:
        df = set_reward(df, sn=sn, rs=rs, rb=rb, colname="play_yards_gained")
        if add_xrec:
            df = set_reward(df, sn=sn, rs=rs, rb=rb, colname="play_xrec")

    df = df.drop(columns=["index"])
    df = df.copy()

    return df

def split_df(
    df_w: pd.DataFrame, ratio: float=1.0, random: bool=False
) -> pd.DataFrame:
    rtio = 1.0 if ratio <= 0.0 or ratio >= 1.0 else ratio
    traj_ids_w = sorted(list(set(list(pd.factorize(
        df_w.index.get_level_values(0)
    )[1]))))

    if random:  rng = np.random.default_rng(None)
    else:  rng = np.random.default_rng(seed)

    if rtio == 1.0:
        traj_ids = [t for t in traj_ids_w]
        traj_ids_n = []
    else:
        traj_ids = list(rng.choice(
            traj_ids_w, size=int(len(traj_ids_w) * rtio), replace=False
        ))
        traj_ids_n = [t for t in traj_ids_w if t not in traj_ids]

    return (traj_ids, traj_ids_n)
