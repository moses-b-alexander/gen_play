
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

DETERMINISTIC = False

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["GEN_PLAY_DETERMINISTIC"] = "1" if DETERMINISTIC else "0"
if DETERMINISTIC:  os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from copy import deepcopy
import numpy as np
import random
import subprocess
from time import localtime, perf_counter, sleep, strftime
import torch
from uuid import uuid4

from ai.aggregate import *
from ai.constants import *
from ai.hyperparameters import *
from ai.pf import *
from ai.train import *
from ai.utils import *
from common.constants import *
from common.dirs import *
from data.bridge import *
from data.constants import *
from data.names import *
from data.processing import *
from data.utils import *
from visualization.constants import *
from visualization.plots import *

import run_config as rc


def git_state() -> tuple[str, bool]:
    def git(*args):
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    return (git("rev-parse", "HEAD"), git("status", "--porcelain") != "")


def run_pipeline() -> None:
    if "--motion-fit" in sys.argv or "--motion-preview" in sys.argv:
        from motion_run import run
        return run(sys.argv[1:])
    parser = argparse.ArgumentParser(description="Run the active Gen Play configuration.", allow_abbrev=False)
    parser.add_argument("--seed", type=int, default=os.environ.get("GEN_PLAY_DASHBOARD_SEED", 31),
                        help="Random seed for Python, NumPy and PyTorch (default: %(default)s)")
    options, _ = parser.parse_known_args()
    print("\n\nMain.\n\n")
    print(strftime("%Y-%m-%d | %H:%M:%S", localtime()))
    t0 = perf_counter()

    _active_cfg = rc.load_active_config()
    rcfg = rc.build_run_config(_active_cfg)
    print(
        f"Using ACTIVE dashboard config (configurations/"
        f"{rc.ACTIVE_CONFIG_PATH.name})"
        if rc.ACTIVE_CONFIG_PATH.exists()
        else f"No {rc.ACTIVE_CONFIG_PATH.name} found, using existing defaults"
    )
    processed_path = Path(processed_dir)
    saved = (
        processed_path.is_dir() and len(list(processed_path.iterdir())) > 0
    )

    torch.cuda.empty_cache()
    torch.serialization.add_safe_globals([dtyp])

    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)

    pd.set_option("display.max_rows", 1000)
    pd.set_option("display.max_columns", 100)

    tsts = [i for i in rcfg["seasons"]]

    unified_dfs, unified_dfs_f = [], []
    if not saved:
        for ts in tsts:
            unified_df = get_data(ts[0], ts[1], rcfg["match_count"])
            unified_df = unified_df.copy()
            unified_dfs.append(unified_df)

        max_size = np.max([
            (df.groupby("play_uuid0", sort=False).count().max().iloc[0] + 2)
            for df in unified_dfs
        ])
        for i in range(len(unified_dfs)):
            ts = tsts[i]

            udf_f = pad_plays(unified_dfs[i], max_size)
            udf_f = udf_f.copy()
            udf_f.to_parquet(
                os.path.join(processed_dir, f"u_df_{ts[0]}_{ts[1]}.parquet"),
                engine="pyarrow"
            )
            unified_dfs_f.append(udf_f)

    else:
        for ts in tsts:
            udf_f = pd.read_parquet(
                os.path.join(processed_dir, f"u_df_{ts[0]}_{ts[1]}.parquet"),
                engine="pyarrow"
            )
            udf_f = udf_f.copy()
            unified_dfs_f.append(udf_f)

    df_u_f = pd.concat(unified_dfs_f, axis=0, ignore_index=False)
    df_u_f = df_u_f.copy()

    postprocess_kwargs = rcfg["postprocess_kwargs"] | dict(
        mw=min(rcfg["postprocess_kwargs"]["mw"], max_play_frames)
    )
    df_u_f = postprocess_df(df_u_f, **postprocess_kwargs, add_xrec=False, skip_reward=False)
    df_u_f = df_u_f.copy()

    num_timesteps = max(df_u_f.index.get_level_values(1).tolist())

    train_ids, test_ids = \
        split_df(df_w=df_u_f, ratio=rcfg["train_ratio"], random=False)
    df_u_f_train = \
        df_u_f.loc[df_u_f.index.get_level_values(0).isin(train_ids),]
    df_u_f_test = df_u_f.loc[df_u_f.index.get_level_values(0).isin(test_ids),]

    df_shape = df_u_f_train.shape
    get_num_plays = lambda df: (len(
        sorted(list(set(list(pd.factorize(df.index.get_level_values(0))[1]))))
    ))
    num_plays = get_num_plays(df_u_f_train)
    df_mbs = np.round(
        (df_u_f_train.memory_usage(deep=True).sum()) / (1024 * 1024), 3
    )

    print("\n\n")
    print(f"{df_shape} (Rows, Columns)")
    print(f"Total Number of Trajectories: {num_plays}")
    print(
        f"Number of Trajectories per Batch: {rcfg['schedule_args']['bs']}"
    )
    print(f"Number of Timesteps per Trajectory: {num_timesteps}")
    print(f"Number of Players per Timestep: {shape_players}")
    print(f"Number of Input|Output Vars per Player: {state_dim}|{action_dim}")
    print(f"~{df_mbs // 2} MB Used for Storage")
    print("\n\n")

    input_hps = dict(
        player_count=(shape_players//2),
        trajectory_length=(num_timesteps*1),
    )
    shared_hps = rcfg["shared_kwargs"]
    encoder_hps = \
        get_encoder_hyperparameters(**rcfg["encoder_kwargs"]) | input_hps
    diff_eq_hps = dict(rcfg["diff_eq_kwargs"])
    decoder_hps = (
        get_decoder_hyperparameters(**rcfg["decoder_kwargs"])
        | dict(max_deltas=[tracking_max_dx, tracking_max_dy])
        | input_hps
    )
    output_hps = dict(**rcfg["output_kwargs"], device=learning_device)

    pf_hps = dict(
        **input_hps,
        backwards=False,
        dim_start=state_dim,
        dim_hidden=shared_hps["dim_h"],
        dim_end=action_dim,
        pow_iters=shared_hps["pow_iters"],
        encoder_hps=encoder_hps,
        diff_eq_hps=diff_eq_hps,
        decoder_hps=decoder_hps,
        **output_hps,
    )
    pb_hps = dict(
        **input_hps,
        backwards=True,
        dim_start=state_dim,
        dim_hidden=shared_hps["dim_h"],
        dim_end=action_dim,
        pow_iters=shared_hps["pow_iters"],
        encoder_hps=encoder_hps,
        diff_eq_hps=diff_eq_hps,
        decoder_hps=decoder_hps,
        **output_hps,
    )

    git_commit, git_dirty = git_state()
    config_hps = {
        "adam_betas": (0.900, 0.999),
        "adam_eps": 1e-8,
        "add_xrec": False,
        "bag_count": rcfg["schedule_args"]["bag_count"],
        "batch_size": rcfg["schedule_args"]["bs"],
        "cut_last_two_minutes": rcfg["postprocess_kwargs"]["ctm"],
        "decoder_mean_preact_std": decoder_mean_preact_std,
        "delta_x_threshold": tracking_max_dx,
        "delta_y_threshold": tracking_max_dy,
        "drive_count_cap": num_drives,
        "dtype": str(dtyp),
        "epoch_count": rcfg["schedule_args"]["ne"],
        "eval_every": rcfg["validation_args"]["eval_every"],
        "frame_gap_tolerance": 1.5,
        "frequency": fps,
        "game_count_cap": num_games,
        "game_time_cap": game_time,
        "gap_fill_max_frames": fps,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "gradient_clip_norm": 1.0,
        "gradient_clip_scope": "encoder",
        "hidden_dimension": shared_hps["dim_h"],
        "huber_delta": "total_len + 1",
        "init_calibration": True,
        "input_dimension": state_dim,
        "kmeans_cluster_count": 0,
        "kmeans_decay_rate": 0.0,
        "learning_rate": rcfg["optimizer_args"]["lr"],
        "log_z_learned": False,
        "loss": "trajectory_balance_huber",
        "match_count": rcfg["match_count"],
        "min_delta": rcfg["validation_args"]["min_delta"],
        "model_name": model_name,
        "optimizer": "AdamW",
        "output_dimension": action_dim,
        "patience_frac": rcfg["validation_args"]["patience_frac"],
        "player_count": shape_players,
        "random_shuffle": True,
        "reward_beta": rcfg["postprocess_kwargs"]["rb"],
        "reward_scale": rcfg["postprocess_kwargs"]["rs"],
        "reward_sign": (-1 if not rcfg["postprocess_kwargs"]["sn"] else +1),
        "reward_threshold": reward_threshold,
        "score_bound": rcfg["postprocess_kwargs"]["msd"],
        "sde_method": "euler",
        "sde_solver": "sdeint_adjoint",
        "season_count": len(tsts),
        "seasons": tsts,
        "seed": options.seed,
        "snap_window_frames": 2,
        "snap_x_higher_bound": rcfg["postprocess_kwargs"]["sxr"][1],
        "snap_x_lower_bound": rcfg["postprocess_kwargs"]["sxr"][0],
        "test_match_count": test_index,
        "timestep_count": num_timesteps,
        "torch_deterministic": torch_deterministic,
        "training_match_count": train_index,
        "training_test_split_ratio": rcfg["train_ratio"],
        "trajectory_count": num_plays,
        "type": ([play_catgs[ci] for ci in rcfg["postprocess_kwargs"]["ci"]]),
        "validation_ratio": rcfg["validation_args"]["validation_ratio"],
        "weight_decay_rate": rcfg["optimizer_args"]["wdr"],
        "window_cap": rcfg["postprocess_kwargs"]["mw"],
        "window_cap_effective": postprocess_kwargs["mw"],
    }

    run_id = ""

    retsu0, run_id = train_bagged_model(
        bag_count=rcfg["schedule_args"]["bag_count"],
        validation_ratio=rcfg["validation_args"]["validation_ratio"],
        df_m=df_u_f_train,
        pf_cls=PF, pf_args=pf_hps,
        pb_cls=PF, pb_args=pb_hps,
        bs=rcfg["schedule_args"]["bs"], ne=rcfg["schedule_args"]["ne"],
        lr=rcfg["optimizer_args"]["lr"], wdr=rcfg["optimizer_args"]["wdr"],
        patience_frac=rcfg["validation_args"]["patience_frac"],
        eval_every=rcfg["validation_args"]["eval_every"],
        min_delta=rcfg["validation_args"]["min_delta"],
        random=True,
        write_model=True,
        cfg_dict=config_hps,
        use_wandb=False, wandb_project="gen_play",
        runner_device=learning_device
    )

    if not run_id:  run_id = ""

    retsu0 = []
    for r in load_models(run_id, learning_device):
        mr = PF(**r[1])
        _ = mr.load_state_dict(r[3])
        mr.eval()
        retsu0.append((r[0], mr, dtyp(-1.0)))

    num_eval_traj = rcfg["schedule_args"]["bs"] // 4
    eval_states, eval_ids, eval_df = produce_evaluation_states(
        num=num_eval_traj, df_e=df_u_f_test, random=False
    )

    avgs = aggregate_samples(retsu0, eval_states)

    orig = [tensorize_xy(eval_df, eval_id) for eval_id in eval_ids]
    gend = [
        accumulate_xy(avg.to(eval_state_tensor), eval_state_tensor)
        for avg, eval_state_tensor
        in zip(avgs.unbind(dim=1), eval_states.tensor.unbind(dim=1))
    ]

    ips = list(range(num_eval_traj))
    for ip in ips[::((len(ips) // 3) + 1)]:
        _ = plot_play_2(None, orig[ip], gend[ip], num_timesteps, 1)
        plt.show()
        plt.close("all")

    t1 = perf_counter()
    print(f"\n\nRan for {round((t1 - t0), 3)} Seconds.\n\n")
    print("\n\nDone.\n\n")


if __name__ == "__main__":
    run_pipeline()
