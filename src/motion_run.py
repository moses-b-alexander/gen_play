"""Opt-in fit and closed-loop playback of the original 60-transition GFlowNet."""
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from ai.motion_preset import parameters
from ai.motion_sampling import load_policy, sample
from ai.research_policy import ResearchPF
from ai.train import train_bagged_model


def field_inputs(path, origin):
    absolute = path + origin + np.array([0., 80/3])
    padded = np.concatenate([absolute[:1], absolute, absolute[-1:]])
    return ((padded[:, :11, 0], padded[:, 11:, 0]),
            (padded[:, :11, 1], padded[:, 11:, 1]), (origin[0], origin[1] + 80/3))


def run(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--motion-fit", type=Path, help="Postprocessed training pool parquet with 63 rows/play")
    mode.add_argument("--motion-preview", type=Path, help="Saved forward-policy checkpoint")
    parser.add_argument("--starts", type=Path, help="Observed anchor archive for preview")
    parser.add_argument("--play", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--batch", type=int, choices=[2, 4], default=4)
    parser.add_argument("--reward", choices=["yardage", "role"], default="yardage")
    parser.add_argument("--objective", choices=["native", "physical-window"], default="physical-window")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-sample", type=Path, help="Write the preview draw for reproducible playback")
    options = parser.parse_args(args)
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    device = torch.device(options.device)
    if options.motion_fit:
        if options.epochs < 1:
            parser.error("--epochs must be positive")
        frame = pd.read_parquet(options.motion_fit)
        physical = options.objective == "physical-window"
        hp = parameters() | dict(motion_scale=[.001, .001], device=device, reward_kind=options.reward,
                                 physical_balance=physical, window_weight=.3 if physical else 0.)
        _, uid = train_bagged_model(
            bag_count=1, validation_ratio=.01, df_m=frame, pf_cls=ResearchPF, pb_cls=ResearchPF,
            pf_args=hp | {"backwards": False}, pb_args=hp | {"backwards": True},
            bs=options.batch, lr=.001, wdr=1e-5, ne=options.epochs, random=False,
            write_model=True, runner_device=device, cfg_dict=dict(architecture="1169301-motion",
            seed=options.seed, reward=options.reward, objective=options.objective, horizon=60))
        print(f"Saved GFlowNet to output/{uid}/model_1.pt")
        return
    if options.starts is None:
        parser.error("--motion-preview requires --starts")
    with np.load(options.starts) as data:
        i = options.play
        if not 0 <= i < len(data["ids"]):
            parser.error("--play is outside this set of starts")
        anchor, truth, origin = data["anchors"][i:i+1], data["truth"][i], data["origin"][i]
        uid = str(data["ids"][i])
    model = load_policy(options.motion_preview, options.device)
    pred = sample(model, anchor, draws=1, seed=options.seed, batch=1)[0, 0]
    if options.save_sample:
        np.savez_compressed(options.save_sample, pred=pred, truth=truth, id=uid, origin=origin)
        return
    from matplotlib import pyplot as plt
    from visualization.plots import plot_play_2
    axes, slider = plot_play_2(None, field_inputs(truth, origin), field_inputs(pred, origin), 63)
    axes[1].set_title(f"GFlowNet · {uid[:8]} · draw seed {options.seed}", loc="right")
    plt.show()
