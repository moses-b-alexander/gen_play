"""Opt-in fit and closed-loop playback of the research GFlowNet."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from ai.constants import action_dim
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
    parser.add_argument("--role-coefficients", type=Path, help="Group weights JSON from fit_role_coefficients.py")
    parser.add_argument("--all-role-irl", type=Path, help="Frozen all-role reward fitted on the external seasons")
    parser.add_argument("--role-cadence", type=int, choices=(3, 6, 10))
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--sde-width", type=int, default=16)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--teammate-lags", type=int, nargs="+", default=(5, 10))
    parser.add_argument("--opponent-lags", type=int, nargs="+", default=(10, 20))
    parser.add_argument("--energy-weight", type=float, default=0.)
    parser.add_argument("--energy-stride", type=int, default=6)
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
        coefficients = None
        frozen = None
        if options.all_role_irl:
            if options.reward != "role" or options.role_profile or options.role_coefficients:
                parser.error("--all-role-irl requires --reward role and selects its terminal reward")
            frozen = json.loads(options.all_role_irl.read_text())
        if options.role_cadence and frozen is None:
            parser.error("--role-cadence requires --all-role-irl")
        if options.role_coefficients:
            if options.reward != "role" or options.role_profile:
                parser.error("--role-coefficients requires --reward role and is exclusive with --role-profile")
            fitted_reward = json.loads(options.role_coefficients.read_text())
            if fitted_reward["steps"] != motion_steps:
                parser.error("--role-coefficients must match the configured number of motion steps")
            coefficients = fitted_reward["group_weights"]
        if options.epochs < 1 or not 0 <= options.validation_ratio < 1:
            parser.error("Use positive epochs and a validation ratio in [0, 1)")
        if options.role_profile and options.reward != "role":
            parser.error("--role-profile requires --reward role")
        if options.lr <= 0 or min(options.window_weight, options.balance_weight) < 0:
            parser.error("Use a positive learning rate and nonnegative loss weights")
        frame = pd.read_parquet(options.motion_fit)
        physical = options.objective == "physical-window"
        hp = parameters(width=options.width, sde_width=options.sde_width, heads=options.heads,
                        teammate_lags=options.teammate_lags, opponent_lags=options.opponent_lags,
                        dropout=options.dropout) | dict(motion_scale=[.001] * action_dim, device=device, reward_kind=options.reward,
                                 all_role_irl=frozen, role_cadence=options.role_cadence,
                                 energy_weight=options.energy_weight, energy_stride=options.energy_stride,
                                 physical_balance=physical, window_weight=options.window_weight if physical else 0.,
                                 balance_weight=options.balance_weight, role_profile=options.role_profile,
                                 role_coefficients=coefficients)
        _, uid = train_bagged_model(
            bag_count=1, validation_ratio=options.validation_ratio, df_m=frame, pf_cls=ResearchPF, pb_cls=ResearchPF,
            pf_args=hp | {"backwards": False}, pb_args=hp | {"backwards": True},
            bs=options.batch, lr=options.lr, wdr=1e-5, ne=options.epochs, random=False,
            write_model=True, runner_device=device, cfg_dict=dict(architecture="1169301-motion",
            seed=options.seed, reward=options.reward, objective=options.objective, horizon=motion_steps,
            lr=options.lr, window_weight=hp["window_weight"], balance_weight=hp["balance_weight"],
            role_profile=options.role_profile, role_coefficients=coefficients))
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
