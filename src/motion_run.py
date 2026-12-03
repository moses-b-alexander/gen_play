"""Opt-in fit and closed-loop playback of the research GFlowNet."""
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from ai.motion_preset import parameters
from ai.motion_sampling import load_policy, sample
from ai.research_policy import ResearchPF
from ai.role_tuning import role_profiles
from ai.train import train_bagged_model
from data.constants import motion_rows, motion_steps


def run(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--motion-fit", type=Path,
                      help=f"Postprocessed training pool parquet with {motion_rows} rows per play")
    mode.add_argument("--motion-preview", type=Path, help="Saved forward-policy checkpoint")
    parser.add_argument("--starts", type=Path, help="Observed anchor archive for preview")
    parser.add_argument("--reference", type=Path, help="Optional reference archive for a separately prepared season")
    parser.add_argument("--play", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--validation-ratio", type=float, default=.01,
                        help="Fraction reserved inside the supplied training pool; use 0 for a pre-split season")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--batch", type=int, choices=[2, 4], default=4)
    parser.add_argument("--reward", choices=["yardage", "role"], default="yardage")
    parser.add_argument("--role-profile", choices=tuple(role_profiles()), help="Training-calibrated football role reward")
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--window-weight", type=float, default=.3)
    parser.add_argument("--balance-weight", type=float, default=.15)
    parser.add_argument("--objective", choices=["native", "physical-window"], default="physical-window")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--draws", type=int, default=4, help="How many generated samples to show in the viewer")
    parser.add_argument("--save-sample", type=Path, help="Write the preview draw for reproducible playback")
    parser.add_argument("--save-html", type=Path, help="Write a standalone interactive viewer")
    options = parser.parse_args(args)
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    device = torch.device(options.device)
    if options.motion_fit:
        if options.epochs < 1 or not 0 <= options.validation_ratio < 1:
            parser.error("Use positive epochs and a validation ratio in [0, 1)")
        if options.role_profile and options.reward != "role":
            parser.error("--role-profile requires --reward role")
        if options.lr <= 0 or min(options.window_weight, options.balance_weight) < 0:
            parser.error("Use a positive learning rate and nonnegative loss weights")
        frame = pd.read_parquet(options.motion_fit)
        physical = options.objective == "physical-window"
        hp = parameters() | dict(motion_scale=[.001, .001], device=device, reward_kind=options.reward,
                                 physical_balance=physical, window_weight=options.window_weight if physical else 0.,
                                 balance_weight=options.balance_weight, role_profile=options.role_profile)
        _, uid = train_bagged_model(
            bag_count=1, validation_ratio=options.validation_ratio, df_m=frame, pf_cls=ResearchPF, pb_cls=ResearchPF,
            pf_args=hp | {"backwards": False}, pb_args=hp | {"backwards": True},
            bs=options.batch, lr=options.lr, wdr=1e-5, ne=options.epochs, random=False,
            write_model=True, runner_device=device, cfg_dict=dict(architecture="1169301-motion",
            seed=options.seed, reward=options.reward, objective=options.objective, horizon=motion_steps,
            lr=options.lr, window_weight=hp["window_weight"], balance_weight=hp["balance_weight"],
            role_profile=options.role_profile))
        print(f"Saved GFlowNet to output/{uid}/model_1.pt")
        return
    if options.starts is None:
        parser.error("--motion-preview requires --starts")
    if options.draws < 1:
        parser.error("--draws must be positive")
    with np.load(options.starts) as data:
        i = options.play
        if not 0 <= i < len(data["ids"]):
            parser.error("--play is outside this set of starts")
        anchor, origin = data["anchors"][i:i+1], data["origin"][i]
        truth = data["truth"][i] if "truth" in data else None
        uid = str(data["ids"][i])
        roles = data["roles"][i] if "roles" in data else None
        game = data["game"][i] if "game" in data else None
    if truth is None or options.reference is not None:
        reference = options.reference or options.starts.with_name("references.npz")
        with np.load(reference) as tracked:
            if "ids" in tracked and str(tracked["ids"][i]) != uid:
                raise ValueError("Reference and start archives must contain the same plays in the same order")
            truth = tracked["truth"][i]
    if roles is not None and roles.dtype.kind in "US":
        from ai.role_reward import COHORT_ROLES, NA
        roles = [COHORT_ROLES.index(role) if role in COHORT_ROLES else NA for role in roles]
    model = load_policy(options.motion_preview, options.device)
    if len(truth) != model.trajectory_length - 2:
        raise ValueError(f"References must match the checkpoint's {model.trajectory_length - 3}-transition window")
    if options.save_sample and not options.save_html:
        pred = sample(model, anchor, draws=1, seed=options.seed, batch=1)[0, 0]
        np.savez_compressed(options.save_sample, pred=pred, truth=truth, id=uid, origin=origin)
        return
    draws = sample(model, anchor, draws=options.draws, seed=options.seed, batch=1)[0]
    if options.save_sample:
        np.savez_compressed(options.save_sample, pred=draws[0], truth=truth, id=uid, origin=origin)
    if options.save_html:
        from visualization.motion_web import export_motion_html
        export_motion_html(options.save_html, truth[None], {"GFlowNet": draws[None]}, origin[None], [uid],
                           None if roles is None else np.asarray(roles)[None], None if game is None else [game])
        return
    from matplotlib import pyplot as plt
    from visualization.motion import plot_motion
    figure, controls = plot_motion(truth, draws, origin, roles)
    figure.canvas.manager.set_window_title(f"GFlowNet · {uid[:8]} · draw seed {options.seed}")
    plt.show()
