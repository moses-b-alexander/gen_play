"""Sample the revised native PF using one observed snap and generated history."""
import random
import numpy as np
import torch
from ai.research_policy import ResearchPF


def single_time_encoding(model, history, t, eplay, eclock):
    """Reuse trained encoder blocks for a single time slice of the causal computation."""
    enc = model.encoder
    state = history[-1]
    batch = len(state)
    def expand(x):
        return x[:,None,:].expand(-1,11,-1)
    snap = enc.snap_enc(state[:,0,40:41])
    context = [expand(eplay), expand(eclock[t])]
    if enc.include_idx:
        indices = enc.index_enc(state[None, ..., 28:])
        context.append(indices[None].expand(batch, -1, -1))
    context.append(expand(snap))
    g = enc.global_conditioning_proj(torch.cat(context, dim=-1).reshape(batch * 11, -1))
    h = enc.conditioning_w1(g)
    now = state[:,:,28:-2]
    z = {}
    for branch, keys in enc.player_keys_d.items():
        query_side = 0 if branch.startswith("def") else 1
        other_side = query_side if branch.endswith("tm") else 1-query_side
        first = now[:,query_side*11:(query_side+1)*11]
        for key in keys:
            lag = int(key[-4:])
            other = (history[t-lag][:,other_side*11:(other_side+1)*11,28:-2]
                     if t >= lag else torch.zeros_like(first))
            full = torch.cat([first,other],dim=1).reshape(batch*22,-1)
            features = {}
            for fs in enc.player_feature_slices:
                initial = enc.player_initial_projs[key][fs](full)
                features[fs] = enc.block_1(initial,fs,key)
            z[key] = enc.block_2(features,key)
    groups = {key:enc.block_3(z,key) for key in enc.player_keys_d}
    return torch.stack([enc.post_conditioning_projs[side](enc.block_4(groups,g,h,side)).reshape(batch,11,-1)
                        for side in ("def","off")])


def decoder_heads(decoder, z):
    # z is side x batch x 11 x embedding; native decoder embeds the field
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
           learned_mean=True, learned_sigma=True):
    """Use matched group/step innovations; preserve batch and order for paired comparisons."""
    device=next(model.parameters()).device
    anchors=torch.as_tensor(anchors,dtype=torch.float32,device=device)
    if anchors.ndim!=3 or tuple(anchors.shape[1:])!=(22,48):
        raise ValueError("Expected one 22-player observed state per start")
    assert torch.all(anchors[...,27]==63)
    assert torch.all(anchors[:,:11,46]==1) and torch.all(anchors[:,11:,47]==1)
    context = getattr(model, "formation_context", None)
    if context is not None:
        from ai.motion_training import personnel, transform_formation
        formation = transform_formation(personnel(anchors), context)
        anchors = anchors.clone()
        anchors[..., 9:11] = anchors.new_tensor(formation)[:, None, :]
    model.eval()
    paths=[]
    for offset in range(0,len(anchors),batch):
        group=anchors[offset:offset+batch].repeat_interleave(draws,0)
        hist=[group]
        enc=model.encoder
        ep=enc.play_enc(group[:,0,:27])
        et=enc.timestep_enc(group[:,0,27])
        for t in range(60):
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
            action=mean+torch.randn_like(mean)*sigma
            nxt=hist[-1].clone()
            nxt[...,28:30]=action-nxt[...,41:43]
            nxt[...,41:43]=action
            nxt[...,43:45]+=action
            nxt[...,45]=nxt[...,44].abs()
            hist.append(nxt)
        normalized=torch.stack([s[...,43:45] for s in hist],1)
        paths.append(normalized.reshape(-1,draws,61,22,2).cpu().numpy())
    return np.concatenate(paths)*np.array([100.,80/3],dtype="float32")
