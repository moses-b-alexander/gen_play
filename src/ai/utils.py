
from math import sqrt
import matplotlib.pyplot as plt
import numpy as np
import os
import random
import torch
import torch.nn as nn

from ai.constants import (
    action_dim, state_index, x_axis, y_axis
)
from common.constants import defense_slots, dtyp, fps, offense_slots, seed
from common.dirs import output_dir
from data.constants import (
    shape_players, state_mapping, x_field_max, y_mid, y_bnd
)
from data.play_gfn import PlayStates
from gflownet.estimators import Estimator


def inv_sqrt(q: float) -> float:

    return (1.00 / (sqrt(q)))

def seed_worker(worker_id: int) -> None:
    worker_seed = (seed + worker_id) % ((2 ** 31) - 1)

    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    return None

def sinusoidal_positional_encoding(
    max_len: int, actual_lens: torch.Tensor, dim_out: int, tau: float,
    device: torch.device
) -> torch.Tensor:
    B = actual_lens.size(0)
    true_lens = actual_lens.unsqueeze(0).float()

    p = torch.arange(max_len, device=device).float().unsqueeze(1)
    nt = ((2 * torch.pi) * p) / (true_lens * 1)

    i = torch.arange(dim_out, device=device).float().view(1, 1, -1)
    ei = 2 * (i // 2) / dim_out

    angles = ((nt / tau).unsqueeze(-1)) / (10000 ** ei)

    pe = torch.zeros(max_len, B, dim_out, device=device)
    pe[..., 0::2] = torch.sin(angles[..., 0::2])
    pe[..., 1::2] = torch.cos(angles[..., 1::2])

    return pe

def visualize_latent(
    h: torch.Tensor, label: str="latent", max_cos_rows: int=200,
    save_path: str | None=None,
) -> dict:
    eps = 1e-12
    h = h.detach().reshape(-1, h.shape[-1])

    var = h.var(dim=-1, unbiased=False)
    mean_sq = h.mean(dim=-1) ** 2
    rms = (var + mean_sq).sqrt()
    direction_frac = var / (var + mean_sq + eps)

    n = h.size(0)
    if n > max_cos_rows:
        idx = torch.randperm(n, device=h.device)[:max_cos_rows]
        h_s = h[idx]
    else:
        h_s = h
    h_norm = nn.functional.normalize(h_s, dim=-1, eps=eps)
    cos = h_norm @ h_norm.T
    mask = ~torch.eye(cos.size(0), dtype=torch.bool, device=cos.device)
    off_diag_cos = cos[mask]

    stats = dict(
        rms=rms.cpu().numpy(),
        var=var.cpu().numpy(),
        mean_sq=mean_sq.cpu().numpy(),
        direction_frac=direction_frac.cpu().numpy(),
        cos_sim=off_diag_cos.cpu().numpy(),
    )

    print(
        f"[{label}]  n={n}"
        f"  rms median={np.median(stats['rms']):.4g}"
        f"  direction_frac median={np.median(stats['direction_frac']):.4g}"
        f"  (min={np.min(stats['direction_frac']):.4g})"
        f"  cos_sim mean={np.mean(stats['cos_sim']):.4g}"
        f"  (max={np.max(stats['cos_sim']):.4g})"
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=150)

    axes[0].hist(stats["rms"], bins=40, color="#2a78d6")
    axes[0].set_title("Per-row RMS")
    axes[0].set_xlabel("sqrt(var + mean^2)")

    axes[1].hist(stats["direction_frac"], bins=40, color="#1baf7a")
    axes[1].set_title("Direction-dominance fraction")
    axes[1].set_xlabel("var / (var + mean^2)")
    axes[1].set_xlim(0, 1)

    axes[2].hist(stats["cos_sim"], bins=40, color="#eb6834")
    axes[2].set_title("Pairwise cosine similarity")
    axes[2].set_xlabel("cosine similarity (subsampled, off-diagonal)")
    axes[2].set_xlim(-1, 1)

    fig.suptitle(label)
    fig.tight_layout()

    if save_path is None:
        save_path = os.path.join(output_dir, f"z_diagnostics_{label}.png")
    fig.savefig(save_path)
    plt.close(fig)
    print(f"saved: {os.path.abspath(save_path)}")

    return stats

def load_models(
    uid: str, storage_device: torch.device
) -> list[tuple[dtyp, dict]]:
    l = []
    if uid == "":  return []
    udir = os.path.join(output_dir, uid)
    if os.path.exists(udir) and os.path.isdir(udir):
        wd = udir
    else:
        return []
    sl = [f for f in os.listdir(wd)]
    for s in sl:
        ss = os.path.join(wd, s)
        t = torch.load(ss, map_location=storage_device, weights_only=False)
        log_z = dtyp(t["log_z"])
        hps = t["hyperparameters"].copy()
        cfg = t["config"].copy()
        p_f = t["pf"].copy()
        l.append((log_z, hps, cfg, p_f))

    return l

def collect_distributions(
    tups: list[tuple[dtyp, Estimator, dtyp]], states: PlayStates
) -> list[torch.distributions.independent.Independent]:
    dists = [
        t[1].to_probability_distribution(states, None, True) for t in tups
    ]

    return dists

def pad_second_dimension(t: torch.Tensor, n: int) -> torch.Tensor:
    val = n - t.size(1)
    if val > 0:
        if len(t.shape) == 4:  tup = (0, 0, 0, 0, 0, val, 0, 0)
        elif len(t.shape) == 3:  tup = (0, 0, 0, val, 0, 0)
        elif len(t.shape) == 2:  tup = (0, val, 0, 0)
        elif len(t.shape) == 1:  tup = (0, val)

    if val > 0:  return nn.functional.pad(t, tup, "constant", dtyp(0.0))
    else:  return t

def permute_batch_first(t: torch.Tensor) -> torch.Tensor:
    if len(t.shape) == 2:  t1 = t.permute(1, 0)
    elif len(t.shape) == 3:  t1 = t.permute(1, 0, 2)
    elif len(t.shape) == 4:  t1 = t.permute(1, 0, 2, 3)
    else:  t1 = t

    return t1.contiguous()

def accumulate_xy(
    td: torch.Tensor, ts: torch.Tensor, cut: int=0, cut_pad: bool=False
) -> tuple[tuple]:
    sx, sy = state_index["play_snap_x"], state_index["play_snap_y"]
    plr_x, plr_y = state_index["player_x"], state_index["player_y"]
    ptl = state_index["play_true_length"]

    t = torch.zeros((ts.shape[0], shape_players, action_dim))
    te = torch.zeros((ts.shape[0], shape_players, action_dim))

    tdd_x = torch.cat(
        [torch.zeros_like(td[:1, ..., x_axis]), td[..., x_axis].cumsum(dim=0)[:-1]],
        dim=0
    )
    tdd_y = torch.cat(
        [torch.zeros_like(td[:1, ..., y_axis]), td[..., y_axis].cumsum(dim=0)[:-1]],
        dim=0
    )

    t[..., x_axis] = (ts[1, :, sx] + tdd_x + ts[1, :, plr_x])
    t[..., y_axis] = (ts[1, :, sy] + tdd_y + ts[1, :, plr_y])

    if not isinstance(cut, int):  cut = 0
    if cut >= t.size(0) or cut <= (-1 * t.size(0)) + 2:  cut = 0
    if cut >= 0 and cut <= 2:  cut = 0
    if cut != 0:
        t[cut:, :, x_axis] = ts[1, :, sx]
        t[cut:, :, y_axis] = ts[1, :, sy]

    if cut == 0 and cut_pad:
        pad_idx = int(ts[1, 0, ptl].item()) - 1
        t[pad_idx:, :, x_axis] = ts[1, :, sx]
        t[pad_idx:, :, y_axis] = ts[1, :, sy]

    t[..., x_axis] *= x_field_max
    t[..., y_axis] *= np.abs(y_bnd)

    tt = te.clone() if t.size(1) != shape_players else t.clone()

    return (
        (tt[:, defense_slots, x_axis], tt[:, offense_slots, x_axis]),
        (tt[:, defense_slots, y_axis], tt[:, offense_slots, y_axis]),
        (
            torch.round(ts[..., sx] * x_field_max, decimals=0)[1][1].item(),
            torch.round(
                (ts[..., sy] * np.abs(y_bnd)) + y_mid, decimals=3
            )[1][1].item()
        )
    )

xy_derivable_features = (
    "player_ax", "player_ay", "player_vx", "player_vy",
    "player_x", "player_y", "player_yabs",
)

def resolve_xy_feature(feature: int | str) -> int:
    if isinstance(feature, str):
        idx = [k for k, v in state_mapping.items() if v[1] == feature]
        if not idx:  raise KeyError(f"unknown feature name: {feature}")
        feature = idx[0]
    feature_name = state_mapping.get(feature, (None, None))[1]
    if feature_name not in xy_derivable_features:
        raise ValueError(
            f"feature {feature} is not derivable from xy trajectories; "
            f"choose from {xy_derivable_features}"
        )

    return feature

def xy_feature_tensors(
    tups: tuple[tuple], t_len: int | None=None
) -> dict[int, torch.Tensor]:
    (xs0, xs1), (ys0, ys1), _ = tups
    x = torch.cat([torch.as_tensor(xs0), torch.as_tensor(xs1)], dim=1).float()
    y = torch.cat([torch.as_tensor(ys0), torch.as_tensor(ys1)], dim=1).float()
    if t_len is not None:  x, y = x[:t_len], y[:t_len]

    vx, vy = x.diff(dim=0) * fps, y.diff(dim=0) * fps
    ax, ay = vx.diff(dim=0) * fps, vy.diff(dim=0) * fps

    names = {
        "player_ax": ax, "player_ay": ay,
        "player_vx": vx[1:], "player_vy": vy[1:],
        "player_x": x[2:], "player_y": y[2:], "player_yabs": y[2:].abs(),
    }

    return {resolve_xy_feature(k): v for k, v in names.items()}

def kl_divergence_xy(
    orig: list[tuple[tuple]], gend: list[tuple[tuple]],
    feature: int | str=41, bins: int=64,
    q_range: tuple[float, float]=(0.005, 0.995),
    eps: float=1e-6, trim: bool=True,
    **roles: int | list[int],
) -> dict[str, float]:
    fi = resolve_xy_feature(feature)

    o_list, g_list = [], []
    for o, g in zip(orig, gend, strict=True):
        t_len = min(o[0][0].size(0), g[0][0].size(0)) if trim else None
        o_list.append(xy_feature_tensors(o, t_len)[fi])
        g_list.append(xy_feature_tensors(g, t_len)[fi])
    fo = torch.cat(o_list, dim=0).numpy()
    fg = torch.cat(g_list, dim=0).numpy()

    groups = {"all": list(range(fo.shape[1]))}
    for k, v in roles.items():
        idxs = [v] if isinstance(v, int) else list(v)
        if any(i < 0 or i >= fo.shape[1] for i in idxs):
            raise IndexError(
                f"role {k} has indices outside [0, {fo.shape[1]})")
        groups[k] = idxs

    kls = {}
    for k, idxs in groups.items():
        so, sg = fo[:, idxs].ravel(), fg[:, idxs].ravel()
        so, sg = so[np.isfinite(so)], sg[np.isfinite(sg)]
        lo, hi = np.quantile(so, q_range)
        if hi - lo < eps:  lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, bins + 1)

        co, _ = np.histogram(np.clip(so, lo, hi), bins=edges)
        cg, _ = np.histogram(np.clip(sg, lo, hi), bins=edges)
        p = (co / co.sum()) + eps
        q = (cg / cg.sum()) + eps
        p, q = p / p.sum(), q / q.sum()

        kls[k] = float(np.sum(p * np.log(p / q)))

    return kls
