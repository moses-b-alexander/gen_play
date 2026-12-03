"""Infer role-feature weights from conditional choices among matched Patriots plays."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp, softmax
import torch

from ai.all_role_reward import AllRoleReward, FEATURE_NAMES, MEASURES, ROLE_NAMES, VERSION, measurements
from ai.motion_sampling import load_policy, sample
from ai.role_reward import COHORT_ROLES, ROLE_GROUPS, RolePathReward, WeightedRoleReward
from ai.tuning_metrics import _observed_role_features, _write_atomic
from common.constants import all_players, team_players
from fit_external_role_proposal import EXTERNAL_MANIFEST, PROPOSAL_RECIPE, PROVENANCE_VERSION, digest, training_plays


CADENCES = (3, 6, 10)
TRAIN_FAMILIES = ("yardage", "donor", *ROLE_NAMES)
FAMILIES = (*TRAIN_FAMILIES, "role_policy")
PRIOR = np.full(len(FEATURE_NAMES), 1. / len(FEATURE_NAMES))
STRENGTH = .5  # Native log-reward strength; the historical comparison uses the same value.


def read_inputs(inputs):
    rows = json.loads((inputs / "records.json").read_text())
    ids = [row["id"] for row in rows]
    games = np.array([row["game"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    if len(set(ids)) != len(ids) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected distinct plays and all three development folds.")
    if any(len(set(splits[games == game])) != 1 for game in set(games)):
        raise ValueError("A pretraining game crosses folds.")
    if any(not game.startswith(("2017_", "2019_")) for game in games):
        raise ValueError("The reward pretraining pool must be external to the 2018 model season.")
    with np.load(inputs / "starts.npz") as starts, np.load(inputs / "references.npz") as ref:
        if list(starts["ids"]) != ids or list(ref["ids"]) != ids:
            raise ValueError("Anchor, reference and manifest order must agree.")
        if "game" in starts and not np.array_equal(starts["game"], games):
            raise ValueError("Anchor games and manifest games must agree.")
        anchors, names = starts["anchors"], starts["roles"]
        truth, observed = ref["truth"], ref["observed"]
    return ids, games, splits, anchors, names, truth, observed


def policy_bank(checkpoint, inputs, cache, key, draws, seed, batch):
    """Cache anchor-only draws separately from any fitted coefficients or scores."""
    file = cache / (key + ".npz")
    metadata = dict(checkpoint=digest(checkpoint), starts=digest(inputs / "starts.npz"),
                    draws=draws, seed=seed, batch=batch)
    if file.exists():
        with np.load(file) as saved:
            if json.loads(str(saved["metadata"])) == metadata:
                return saved["paths"]
    with np.load(inputs / "starts.npz") as starts:
        anchors = starts["anchors"]
    model = load_policy(checkpoint, "cpu")
    print(f"Sampling {key}: {len(anchors)} snaps, {draws} draws", flush=True)
    paths = sample(model, anchors, draws=draws, batch=batch, seed=seed)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as fp:
        temp_path = Path(fp.name)
    try:
        np.savez_compressed(temp_path, paths=paths.astype(np.float32), metadata=json.dumps(metadata))
        temp_path.replace(file)
    finally:
        temp_path.unlink(missing_ok=True)
    return paths


def donor_bank(truth, observed, roles, games, splits, draws, seed, *, play_ids=None):
    """Transplant coordinated movements from similarly aligned training formations."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero((splits == "train") & observed.all(axis=(1, 2)))
    if play_ids is not None:
        play_ids = np.asarray(play_ids)
        pool = pool[np.argsort(play_ids[pool])]
    personnel = np.stack([(roles == r).sum(axis=1) for r in COHORT_ROLES], axis=1)
    result = np.empty((len(truth), draws, *truth.shape[1:]), dtype=np.float32)
    swaps = []
    for i in range(len(truth)):
        if play_ids is not None:
            key = hashlib.sha256(f"{seed}/{play_ids[i]}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        donors = pool[games[pool] != games[i]]
        if len(donors) < draws:
            raise ValueError("Too few complete out-of-game training donors.")
        count_dist = abs(personnel[donors] - personnel[i]).sum(axis=1)
        candidates = donors[np.lexsort((rng.random(len(donors)), count_dist))[:64]]
        matches = []
        for j in candidates:
            slots = []
            cost_total = 0.
            for side in (np.arange(team_players), np.arange(team_players, all_players)):
                offset = truth[i, 0, side, None] - truth[j, 0, side][None]
                cost = np.linalg.norm(offset, axis=-1)
                cost += 25. * (roles[i, side, None] != roles[j, side][None])
                row, col = linear_sum_assignment(cost)
                slots.extend(side[col])
                cost_total += cost[row, col].sum()
            matches.append((cost_total, j, np.asarray(slots)))
        near = sorted(matches, key=lambda e: e[0])[:max(draws, 16)]
        for d, selected in enumerate(rng.choice(len(near), draws, replace=False)):
            _, j, slots = near[selected]
            donor = truth[j][:, slots]
            result[i, d] = truth[i, :1] + donor - donor[:1]
            swaps.append((roles[i] != roles[j, slots]).sum())
    return result, dict(complete_training_donors=len(pool), mean_position_label_mismatches=float(np.mean(swaps)),
                        max_position_label_mismatches=int(max(swaps)))


def external_draws(checkpoint, anchors, ids, splits, draws, seed, batch):
    """Sample each fold in a stable order so other folds cannot change its random draws."""
    policy = load_policy(checkpoint, "cpu")
    paths = None
    ids = np.asarray(ids)
    for number, fold in enumerate(("train", "val", "test")):
        indices = np.flatnonzero(splits == fold)
        indices = indices[np.argsort(ids[indices])]
        generated = sample(policy, anchors[indices], draws=draws, batch=batch, seed=seed + number * 1000003)
        if paths is None:
            paths = np.empty((len(ids), *generated.shape[1:]), dtype=generated.dtype)
        paths[indices] = generated
    return paths


def validate_proposal_receipt(receipt, records, checkpoint_config, checkpoint_hash):
    config = receipt.get("config", {})
    if receipt.get("checkpoint_sha256") != checkpoint_hash or config != checkpoint_config:
        raise ValueError("External proposal checkpoint does not match its provenance receipt.")
    if config.get("provenance_version") != PROVENANCE_VERSION or any(
        config.get(key) != value for key, value in PROPOSAL_RECIPE.items()
    ):
        raise ValueError("Expected the fixed external native yardage proposal recipe.")
    plays = config.get("training_plays", {})
    if not plays or plays != training_plays(records) or any(
        not game.startswith(("2017_", "2019_")) for game in plays.values()
    ):
        raise ValueError("Proposal provenance must match the external train plays and games exactly.")


def choice_features(truth, roles, observed, yardage, role_policy, donors, cadence, pilot):
    n, draws = yardage.shape[:2]
    families = TRAIN_FAMILIES if role_policy is None else FAMILIES
    shape = (n, len(families), draws + 1)
    raw = np.full((*shape, len(FEATURE_NAMES)), np.nan)
    pilot_scores = np.full(shape, np.nan)
    eligible = np.ones(shape[:2], dtype=bool)
    for i in range(n):
        reference, name, mask = truth[i], roles[i], observed[i]
        buffers = []
        for f, family in enumerate(families):
            if family in ROLE_NAMES:
                slots = name == family
                eligible[i, f] = slots.any() and mask[[0, -1]][:, slots].all(axis=0).any()
                candidates = np.where(slots[None, None, :, None], donors[i], reference[None])
            else:
                candidates = {"yardage": yardage, "role_policy": role_policy, "donor": donors}[family][i]
            buffers.append(candidates)
        packed = np.concatenate([reference[None], *buffers])
        raw_i = measurements(packed, name, mask, cadence)
        raw[i, :, 0] = raw_i[0]
        raw[i, :, 1:] = raw_i[1:].reshape(len(families), draws, -1)
        if pilot is not None:
            # The historical three-group reward has its own fixed sampling frequency.
            role_code = np.array([COHORT_ROLES.index(role) for role in name])
            usable = _observed_role_features(role_code, mask)
            grouped = pilot.group_penalties(packed, role_code, usable)
            if np.isfinite(grouped[0]).any():
                values = pilot.log_reward(grouped)
                pilot_scores[i, :, 0] = values[0]
                pilot_scores[i, :, 1:] = values[1:].reshape(len(families), draws)
    return raw, pilot_scores, eligible


def calibrate(raw, training):
    values = raw[training, 0, 0]
    counts = np.isfinite(values).sum(axis=0)
    if (counts < 4).any():
        raise ValueError(f"Insufficient external training observations for {np.array(FEATURE_NAMES)[counts < 4]}")
    low, mid, high = np.nanquantile(values, [.25, .5, .75], axis=0)
    scale = np.maximum((high-low)/1.349, .25)
    z = abs((values-mid)/scale)
    neutral = np.nanmean(np.minimum(np.where(z<=1., .5*z*z, z-.5), 5.), axis=0)
    return mid, scale, neutral, counts


def comparison_rows(games, mask, eligible):
    """Equal games, then equal plays, then equal proposal families (including isolated-role swaps as one family)."""
    selected = np.flatnonzero(mask)
    g, count = np.unique(games[selected], return_counts=True)
    game_weight = dict(zip(g, 1./(count*len(g))))
    rows, weights = [], []
    for i in selected:
        present = np.flatnonzero(eligible[i, 2:2+len(ROLE_NAMES)]) + 2
        for j, w in [(0, .375), (1, .375), *((j, .25 / len(present)) for j in present)]:
            rows.append((i, j))
            weights.append(game_weight[games[i]] * w)
    return tuple(np.asarray(rows).T), np.asarray(weights) / np.sum(weights)


def optimize(costs, row_weights, shrinkage, temperature, initial=None):
    """Convex regularized conditional log likelihood, analytic gradient on the simplex."""
    floor = .05 / len(PRIOR)
    def objective(w):
        logits = -temperature * (costs @ w)
        risk = (logsumexp(logits, axis=1) - logits[:, 0]) @ row_weights
        probabilities = softmax(logits, axis=1)
        slopes = costs[:, 0] - np.einsum("nk,nkf->nf", probabilities, costs)
        diff = w - PRIOR
        l2 = shrinkage * len(w)
        return risk + .5*l2*(diff @ diff), temperature*(row_weights @ slopes) + l2*diff

    init = PRIOR if initial is None else initial
    out = minimize(objective, init, jac=True, method="SLSQP", bounds=[(floor,1.)]*len(PRIOR),
                   constraints=[{"type":"eq", "fun":lambda w:w.sum()-1., "jac":lambda w:np.ones_like(w)}],
                   options={"ftol":1e-11, "maxiter":400})
    if not out.success or not np.isfinite(out.fun):
        raise ValueError(f"Preference optimization failed: {out.message}")
    _, grad = objective(out.x)
    active = out.x > floor + 1e-6
    level = grad[active].mean()
    kkt = max(abs(grad[active]-level).max(), np.maximum(level-grad[~active],0.).max(initial=0.))
    return out.x, dict(iterations=int(out.nit), objective=float(out.fun), kkt_error=float(kkt))


def metrics(logits, games, mask):
    x = logits[mask]
    gs = games[mask]
    good = np.isfinite(x).all(axis=1)
    x, gs = x[good], gs[good]
    if not len(x):
        return {"plays": 0}
    diff = x[:, :1]-x[:, 1:]
    stats = np.column_stack([logsumexp(x, axis=1)-x[:, 0], ((diff > 0)+.5*(diff==0)).mean(axis=1)])
    by_game = {g: stats[gs==g].mean(axis=0).tolist() for g in np.unique(gs)}
    mean = np.mean(list(by_game.values()), axis=0)
    return dict(plays=len(x), choice_nll=float(mean[0]), beat_draw=float(mean[1]), by_game=by_game)


def fit_cadence(raw, eligible, pilot_scores, games, splits, cadence):
    train, dev = [splits == k for k in ("train", "val")]
    mid, scale, neutral, support = calibrate(raw, train)
    calibration = AllRoleReward(cadence, 0, mid, scale, neutral, PRIOR, STRENGTH)
    costs = calibration.penalties(raw)
    fit_idx, fit_mass = comparison_rows(games, train, eligible)
    dev_idx, dev_mass = comparison_rows(games, dev, eligible)
    fcost, dcost = costs[fit_idx], costs[dev_idx]
    trials = []
    for temperature in (1., 3., 6.):
        for reg in (.015, .075, .3):
            w, diag = optimize(fcost, fit_mass, reg, temperature)
            logits = -temperature*(dcost @ w)
            dev_loss = float(dev_mass @ (logsumexp(logits, axis=1)-logits[:,0]))
            trials.append((dev_loss, reg, temperature, w, diag))
    # Within .005 nats of the minimum prefer stronger shrinkage for stability.
    best = min(v[0] for v in trials)
    loss, reg, temp, w, diag = min((v for v in trials if v[0] <= best+.005), key=lambda v:(-v[1],v[0]))
    alt_init = np.arange(1.,len(PRIOR)+1)
    w2, _ = optimize(fcost, fit_mass, reg, temp, alt_init/alt_init.sum())
    diag["max_weight_change_second_start"] = float(abs(w-w2).max())
    def role_mass(weights):
        return weights.reshape(len(ROLE_NAMES),-1).sum(axis=1)
    # Leave-one-training-game-out coefficient sensitivity at fixed selected settings.
    jack = []
    for g in np.unique(games[train]):
        ix, weights = comparison_rows(games, train & (games!=g), eligible)
        omitted, _ = optimize(costs[ix],weights,reg,temp,w)
        jack.append(role_mass(omitted))
    jack = np.stack(jack)
    entry = dict(median=mid.tolist(), scale=scale.tolist(), neutral=neutral.tolist(), weights=w.tolist(),
                 support=support.tolist(), role_mass=dict(zip(ROLE_NAMES,role_mass(w).tolist())),
                 jackknife_role_mass_range={r:[float(jack[:,j].min()),float(jack[:,j].max())] for j,r in enumerate(ROLE_NAMES)},
                 temperature=temp, shrinkage=reg, default_selection_nll=loss, convergence=diag,
                 validation_grid=[dict(nll=a, shrinkage=b, temperature=c) for a,b,c,_,_ in trials])
    all_logits = {"equal": -temp * (costs @ PRIOR), "fitted": -temp * (costs @ w)}
    if pilot_scores is not None:
        all_logits["pilot"] = temp * pilot_scores / STRENGTH
    families = FAMILIES[:raw.shape[1]]
    entry["validation"] = {name:{family:metrics(scores[:,j],games,dev & eligible[:,j])
                                 for j,family in enumerate(families)} for name,scores in all_logits.items()}
    return entry, all_logits


def run(args):
    inputs, output = args.inputs.resolve(), args.output.resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.strict_proposal:
        from data.verify_final_cohorts import FILES
        if not args.verified_inputs:
            raise ValueError("Strict pretraining requires the raw-source verification receipt.")
        external_hashes = json.loads(args.verified_inputs.read_text())["external"]["inputs_sha256"]
        if {name: digest(inputs / name) for name in FILES} != external_hashes:
            raise ValueError("External inputs changed after raw-source verification.")
    ids, games, splits, anchors, roles, truth, observed = read_inputs(inputs)
    if args.draws < 2:
        raise ValueError("Each proposal family needs at least two draws.")
    if args.batch < 1:
        raise ValueError("Specify a positive CPU batch size.")
    torch.set_num_threads(2)
    checkpoints = args.checkpoints
    if args.strict_proposal:
        if args.pilot:
            raise ValueError("The historical pilot cannot be used in strict external mode.")
        names = ("model.pt",)
        receipt = json.loads((checkpoints / "provenance.json").read_text())
        records = json.loads((inputs / "records.json").read_text())
        path = checkpoints / names[0]
        saved = torch.load(path, map_location="cpu", weights_only=False)
        validate_proposal_receipt(receipt, records, saved["config"], digest(path))
        expected = json.loads(EXTERNAL_MANIFEST.read_text())
        if any(set(np.asarray(ids)[splits == split]) != set(members) for split, members in expected.items()):
            raise ValueError("Strict reward fitting requires the frozen external play manifest.")
        if receipt["config"]["training_parquet_sha256"] != digest(inputs / "train.parquet"):
            raise ValueError("The rebuilt proposal parquet does not match its training receipt.")
        if (int(saved["pf"]["global_step"].item()) != receipt["updates"]
                or int(saved["pb"]["global_step"].item()) != receipt["updates"]
                or receipt["updates"] != int(np.ceil(len(receipt["config"]["training_plays"]) / receipt["batch_size"]))
                or any(row.get("anchor") != "last_at_or_before_snap" for row in records)):
            raise ValueError("Proposal optimizer updates or strict snap provenance disagree.")
        del saved
        families = TRAIN_FAMILIES
        cadences = CADENCES
        policies = [external_draws(path, anchors, ids, splits, args.draws, args.seed, args.batch)]
    else:
        names = ("balance_high_seed31.pt", "role_reward_soft_seed31.pt")
        families = FAMILIES
        cadences = CADENCES
        policies = [policy_bank(checkpoints / name, inputs, args.cache, family, args.draws,
                                args.seed, args.batch)
                    for name,family in zip(names, ("yardage", "role_policy"))]
    for bank in policies:
        if bank.shape != (len(ids),args.draws,*truth.shape[1:]) or not np.isfinite(bank).all():
            raise ValueError("Invalid policy draw bank")
        np.testing.assert_allclose(bank[:,:,0], np.broadcast_to(truth[:,None,0],bank[:,:,0].shape), atol=3e-5)
    donors, match = donor_bank(truth, observed, roles, games, splits, args.draws, args.seed + 1,
                               play_ids=ids if args.strict_proposal else None)
    np.testing.assert_allclose(donors[:,:,0],np.broadcast_to(truth[:,None,0],donors[:,:,0].shape),atol=3e-5)
    # Keep the side chat's published weights; account for feature eligibility
    # and calibrate centers and scales on the same external training games.
    if args.pilot:
        pilot_cfg = json.loads(args.pilot.read_text())
        fits = splits == "train"
        cal = RolePathReward.fit(truth[fits], np.vectorize(COHORT_ROLES.index)(roles[fits]))
        weights = np.asarray([pilot_cfg["group_weights"][key] for key in ROLE_GROUPS])
        pilot = WeightedRoleReward(cal.median, cal.scale, weights)
    else:
        pilot = None
    result = dict(version=VERSION, feature_names=list(FEATURE_NAMES), steps=truth.shape[1]-1, strength=STRENGTH,
                  cadences={}, donors=match, draws_per_family=args.draws, proposal_seed=args.seed,
                  proposal_batch=args.batch, model_hashes={n:digest(checkpoints/n) for n in names},
                  splits={s:dict(plays=int((splits==s).sum()), games=sorted(set(games[splits==s])))
                          for s in np.unique(splits)}, definition=dict(
                      reward="exp(-0.5 times the weighted sum of capped standardized feature costs).",
                      missing="Missing features get their external-training expected penalty for every same-snap choice. Unknown position codes have no fitted features.",
                      features="Role mean signed downfield displacement, absolute lateral displacement, path length, and early and late change in nearest-opponent distance from snap (yards).",
                      eligibility="Motion needs measured snap and endpoint. Travel needs measured sampled points. Opponent spacing requires a measured source and all comparators at the snap and sampled instant.",
                      proposals="3/8 yardage model, 3/8 whole-play donor, and 1/4 role-isolated donor swaps shared over roles present per snap. Donors are complete cross-game training plays. The half-strength role policy is reserved for proposal transfer.",
                      objective="Conditional multinomial log likelihood at a fitted preference temperature with quadratic shrinkage to uniform weights. Minimum feature weight is 5% of equal share. Equal weight per game, then per snap. Frozen native reward strength is independent of preference temperature.",
                      selection="Select temperature and shrinkage on external validation games, preferring stronger shrinkage within 0.005 nats of best. Select cadence by validation loss; ties prefer the coarser cadence within 0.005 nats. The audit is reported only for the chosen fit.",
                      pilot="Side-chat blocking/receiver/travel weights. Historical native feature calibration is refit on external training demonstrations. Ranking compares log reward. For common conditional likelihood, all scores share the selected preference temperature.",
                      unidentified="Relative preferences against the named proposal bank; defensive coverage and individual blocking assignments are unobserved."
                  ))
    pilot_scores = None
    audit_outputs = {}
    if args.strict_proposal:
        result["proposal_provenance"] = dict(
            mode="strict_external", receipt_sha256=digest(checkpoints / "provenance.json"),
            checkpoint_sha256=receipt["checkpoint_sha256"],
            external_inputs_sha256=external_hashes,
            training_plays=len(receipt["config"]["training_plays"]),
            training_games=sorted(set(receipt["config"]["training_plays"].values())),
        )
        result["definition"].update(
            proposals=("3/8 freshly fit external native yardage policy, 3/8 whole-play donor, and 1/4 role-isolated "
                       "donor swaps shared over roles present per snap. Donors are complete cross-game external training plays."),
            selection=("Choose cadence, temperature and shrinkage on external development games under the original "
                       "0.005-nat tie rules. Role strength applies only at downstream training. Proposals are generated "
                       "afresh per fold and donor draws use a stable per-play seed."),
        )
        del result["definition"]["pilot"]
    role_policy = policies[1] if len(policies) == 2 else None
    for cadence in cadences:
        print(f"Computing role contrasts, frame stride {cadence}", flush=True)
        raw, old_scores, eligible = choice_features(truth, roles, observed, policies[0], role_policy, donors, cadence,
                                                     pilot if pilot_scores is None else None)
        if pilot is not None and pilot_scores is None:
            pilot_scores = old_scores
        entry, logits = fit_cadence(raw, eligible, pilot_scores, games, splits, cadence)
        result["cadences"][str(cadence)] = entry
        audit_outputs[cadence] = logits, eligible
        print(f"Stride {cadence} converged: dev {entry['default_selection_nll']:.4f}", flush=True)
    best = min(v["default_selection_nll"] for v in result["cadences"].values())
    cadence = max(c for c in cadences if result["cadences"][str(c)]["default_selection_nll"] <= best+.005)
    result["default_cadence"] = cadence
    logits, eligible = audit_outputs[cadence]
    audit = splits=="test"
    result["audit"] = {name:{family:metrics(scores[:,j],games,audit&eligible[:,j])
                              for j,family in enumerate(families)} for name,scores in logits.items()}
    if args.strict_proposal and {name: digest(inputs / name) for name in FILES} != external_hashes:
        raise ValueError("External inputs changed during coefficient fitting.")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(output, result)
    print(json.dumps(dict(cadence=cadence, weights=result["cadences"][str(cadence)]["role_mass"],
                          audit={m:{k:round(v["beat_draw"],3) for k,v in s.items() if "beat_draw" in v}
                                 for m,s in result["audit"].items()})),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--strict-proposal", action="store_true",
                        help="Use only the external yardage checkpoint and select cadence on external development games.")
    parser.add_argument("--verified-inputs", type=Path, help="Raw reconstruction receipt for strict pretraining.")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=41731)
    run(parser.parse_args())
