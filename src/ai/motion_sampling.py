"""Sample the revised native PF using one observed snap and generated history."""
import random
import numpy as np
import torch
from ai.constants import (
    action_dim, formation_slice, global_dim, play_context_slice,
    player_features_slice, player_state_slice, state_dim, state_index, state_slice,
)
from ai.research_policy import ResearchPF
from common.constants import all_players, defense_slots, offense_slots, team_players
from data.constants import field_scale


_POST_SNAP = state_slice("player_post_snap")
_PLAY_LENGTH = state_index["play_true_length"]
_DEFENSE_FLAG = state_index["player_defense"]
_OFFENSE_FLAG = state_index["player_offense"]
_ACCELERATION = player_state_slice("acceleration")
_VELOCITY = player_state_slice("velocity")
_POSITION = player_state_slice("position")
_LATERAL_POSITION = state_index["player_y"]
_ABS_LATERAL_POSITION = state_index["player_yabs"]
_TEAM_SLICES = (defense_slots, offense_slots)


def single_time_encoding(model, history, t, eplay, eclock):
    """Reuse trained encoder blocks for a single time slice of the causal computation."""
    enc = model.encoder
    state = history[-1]
    batch = len(state)

    def expand(x):
        return x[:, None, :].expand(-1, team_players, -1)

    snap = enc.snap_enc(state[:, 0, _POST_SNAP])
    context = [expand(eplay), expand(eclock[t])]
    if enc.include_idx:
        indices = enc.index_enc(state[None, ..., global_dim:])
        context.append(indices[None].expand(batch, -1, -1))
    context.append(expand(snap))
    g = enc.global_conditioning_proj(torch.cat(context, dim=-1).reshape(batch * team_players, -1))
    h = enc.conditioning_w1(g)
    now = state[..., player_features_slice]
    z = {}
    for branch, keys in enc.player_keys_d.items():
        query_side = 0 if branch.startswith("def") else 1
        other_side = query_side if branch.endswith("tm") else 1-query_side
        first = now[:, _TEAM_SLICES[query_side]]
        for key in keys:
            lag = int(key[-4:])
            other = (history[t - lag][:, _TEAM_SLICES[other_side], player_features_slice]
                     if t >= lag else torch.zeros_like(first))
            full = torch.cat([first, other], dim=1).reshape(batch * all_players, -1)
            features = {}
            for fs in enc.player_feature_slices:
                initial = enc.player_initial_projs[key][fs](full)
                features[fs] = enc.block_1(initial,fs,key)
            z[key] = enc.block_2(features,key)
    groups = {key:enc.block_3(z,key) for key in enc.player_keys_d}
    return torch.stack([
        enc.post_conditioning_projs[side](enc.block_4(groups, g, h, side))
        .reshape(batch, team_players, -1)
        for side in ("def", "off")
    ])


def decoder_heads(decoder, z):
    # z is side x batch x team players x embedding. The native decoder embeds the field
    # and player axes in its trajectory-length-dependent reshape.
    mu, sigma = [], []
    for side, part in zip(("def","off"),z):
        heads = decoder.output_projs
        mu.append(decoder.max_delta * heads[side+"_mean"](part).tanh())
        sigma.append(decoder.min_stdv + (decoder.max_stdv-decoder.min_stdv) * heads[side+"_stdv"](part).sigmoid())
    return torch.cat(mu,dim=1), torch.cat(sigma,dim=1)


def load_policy(checkpoint,device="cpu",query_skip=None):
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    hp=ck["hyperparameters"]|{"device":torch.device(device)}
    if hp.pop("local_opponents", False):
        raise ValueError("Use the opponent-geometry experiment sampler for this checkpoint.")
    if query_skip is not None:
        hp["query_skip"]=query_skip
    model=ResearchPF(**hp).eval()
    model.load_state_dict(ck["pf"],strict=True)
    model.formation_context = ck.get("formation_context")
    model.encoder.checkpoints=False
    return model


@torch.inference_mode()
def sample(model, anchors, draws=4, seed=2063, prior_only=False, batch=4,
           learned_mean=True, learned_sigma=True, action_seed=None):
    """An optional independent action stream pairs noise even across different latent widths."""
    device=next(model.parameters()).device
    action_rng = None if action_seed is None else torch.Generator(device=device)
    anchors=torch.as_tensor(anchors,dtype=torch.float32,device=device)
    if anchors.ndim != 3 or tuple(anchors.shape[1:]) != (all_players, state_dim):
        raise ValueError(f"Expected one {all_players}-player observed state per start")
    motion_rows = model.trajectory_length
    motion_frames = motion_rows - 2
    motion_steps = motion_frames - 1
    if not torch.all(anchors[..., _PLAY_LENGTH] == motion_rows):
        raise ValueError(f"Starts must match the checkpoint's {motion_steps}-transition window")
    defense, offense = _TEAM_SLICES
    assert torch.all(anchors[:, defense, _DEFENSE_FLAG] == 1)
    assert torch.all(anchors[:, offense, _OFFENSE_FLAG] == 1)
    context = getattr(model, "formation_context", None)
    if context is not None:
        from ai.motion_training import personnel, transform_formation
        formation = transform_formation(personnel(anchors), context)
        anchors = anchors.clone()
        anchors[..., formation_slice] = anchors.new_tensor(formation)[:, None, :]
    model.eval()
    paths=[]
    for offset in range(0,len(anchors),batch):
        group=anchors[offset:offset+batch].repeat_interleave(draws,0)
        hist=[group]
        enc=model.encoder
        ep = enc.play_enc(group[:, 0, play_context_slice])
        et = enc.timestep_enc(group[:, 0, _PLAY_LENGTH])
        for t in range(motion_steps):
            nonce=seed+offset*997+t
            torch.manual_seed(nonce)
            np.random.seed(nonce)
            random.seed(nonce)
            z=single_time_encoding(model,hist,t,ep,et)
            latent=model.diff_eq(z).reshape_as(z)
            raw_mean,raw_std=decoder_heads(model.decoder,latent+1e-12)
            mean,sigma=model.action_parameters(hist[-1],raw_mean,raw_std,prior_only)
            if not (learned_mean and learned_sigma):
                mu0,sd0=model.action_parameters(hist[-1],raw_mean,raw_std,True)
                if not learned_mean:
                    mean=mu0
                if not learned_sigma:
                    sigma=sd0
            if action_rng is None:
                noise = torch.randn_like(mean)
            else:
                action_rng.manual_seed(action_seed + offset * 997 + t)
                noise = torch.randn(mean.shape, generator=action_rng, device=device, dtype=mean.dtype)
            action = mean + noise * sigma
            nxt=hist[-1].clone()
            nxt[..., _ACCELERATION] = action - nxt[..., _VELOCITY]
            nxt[..., _VELOCITY] = action
            nxt[..., _POSITION] += action
            nxt[..., _ABS_LATERAL_POSITION] = nxt[..., _LATERAL_POSITION].abs()
            hist.append(nxt)
        normalized = torch.stack([state[..., _POSITION] for state in hist], dim=1)
        paths.append(normalized.reshape(-1, draws, motion_frames, all_players, action_dim).cpu().numpy())
    return np.concatenate(paths) * np.array(field_scale, dtype="float32")
