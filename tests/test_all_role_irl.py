"""Regression checks for masks, frozen role calibration and preference optimization."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.all_role_reward import AllRoleReward, FEATURE_NAMES, MEASURES, ROLE_NAMES, VERSION, measurements
from ai.constants import state_dim
from ai.role_reward import NATIVE_TO_COHORT, POSITION, POST_SNAP, ROLE, COHORT_ROLES
from common.constants import all_players, fps
from data.constants import field_scale
from fit_all_role_irl import PRIOR, TRAIN_FAMILIES, choice_features, donor_bank, optimize, validate_proposal_receipt
from fit_external_role_proposal import PROPOSAL_RECIPE, PROVENANCE_VERSION, digest, fit as fit_proposer
from final_reward_fits import parameters_only


def fixture():
    roles = np.array(["DB"]*5+["LB"]*3+["DL"]*3+["QB","WR","TE","RB","WR","WR"]+["OL"]*5)
    rng = np.random.default_rng(45)
    paths = rng.normal(size=(2, fps*2+1, all_players, 2)).cumsum(axis=1)
    observed = np.ones(paths.shape[1:3], dtype=bool)
    return paths, roles, observed


def test_all_role_features_ignore_hidden_coordinates_and_mask_correct_opponent_group():
    paths, roles, mask = fixture()
    mask[-1, np.flatnonzero(roles=="DL")[0]] = False
    first = measurements(paths, roles, mask, 6)
    paths[:,~mask] = 1e5
    np.testing.assert_array_equal(measurements(paths, roles, mask, 6), first)
    assert np.isfinite(first).all()
    unknown = roles.copy()
    unknown[roles=="RB"] = "NA"
    out = measurements(paths, unknown, mask, 6).reshape(len(paths),len(ROLE_NAMES),len(MEASURES))
    assert np.isnan(out[:,ROLE_NAMES.index("RB")]).all()


def test_frozen_native_score_matches_physical_path_score():
    paths, names, mask = fixture()
    mask[-1,names=="WR"] = False
    steps = paths.shape[1]-1
    entry = dict(median=np.zeros_like(PRIOR), scale=np.ones_like(PRIOR),
                 neutral=np.full_like(PRIOR,.4), weights=PRIOR)
    reward = AllRoleReward.from_dict(dict(version=VERSION, feature_names=FEATURE_NAMES, default_cadence=6,
                                          cadences={"6":entry}, steps=steps, strength=.5))
    states = np.zeros((len(paths),steps+3,all_players,state_dim))
    interior = states[:,1:-1]
    interior[...,POST_SNAP] = 1
    interior[...,POSITION] = paths/field_scale
    codes = np.array([COHORT_ROLES.index(r) for r in names])
    interior[:,:,np.arange(all_players),ROLE.start + np.argsort(NATIVE_TO_COHORT)[codes]] = 1
    native_mask = np.pad(mask,((1,1),(0,0)))
    np.testing.assert_allclose(reward.score_native(states, native_mask),reward.score(paths,names,mask))


def test_convex_fit_gives_higher_weight_to_only_discriminating_feature():
    rng = np.random.default_rng(17)
    costs = rng.uniform(0,1,(40,5,len(PRIOR)))
    costs[:,0,0] = 0.
    costs[:,1:,0] = 3.
    w, diagnostics = optimize(costs,np.full(40,1./40),.1,3.)
    assert np.isclose(w.sum(),1.) and w.argmax()==0
    assert diagnostics["kkt_error"]<1e-4


def test_donor_transfers_use_only_different_training_games():
    paths, roles, mask = fixture()
    # Constant player movement identifies the donor play exactly after reanchoring.
    truth = np.stack([paths[0,:1]+np.arange(len(mask))[:,None,None]*speed for speed in (1,2,3,4,50,100)])
    games = np.array(["A","A","B","B","C","D"])
    splits = np.array(["train"]*4+["val","test"])
    donors,_ = donor_bank(truth,np.broadcast_to(mask,truth.shape[:-1]),np.broadcast_to(roles,truth.shape[:1]+roles.shape),
                          games,splits,2,191)
    np.testing.assert_allclose(donors[:,:,0],np.broadcast_to(truth[:,None,0],donors[:,:,0].shape),atol=1e-6)
    speeds = np.rint((donors[:,:,1]-donors[:,:,0])[...,0,0]).astype(int)
    for row,pair in enumerate(speeds):
        allowed = {3,4} if row<2 else {1,2} if row<4 else {1,2,3,4}
        assert set(pair).issubset(allowed)

    ids = np.array(list("abcdef"))
    masks = np.broadcast_to(mask, truth.shape[:-1])
    role_rows = np.broadcast_to(roles, truth.shape[:1] + roles.shape)
    ordered, _ = donor_bank(truth, masks, role_rows, games, splits, 2, 191, play_ids=ids)
    # Remove the audit play and permute every remaining input row.
    order = np.array([4, 2, 3, 1, 0])
    permuted, _ = donor_bank(truth[order], masks[order], role_rows[order], games[order],
                             splits[order], 2, 191, play_ids=ids[order])
    np.testing.assert_array_equal(permuted, ordered[order])


def test_external_proposal_receipt_checks_checkpoint_train_plays_and_games():
    records = [
        dict(id="external-fit", game="2017_fit", split="train"),
        dict(id="external-dev", game="2019_dev", split="val"),
    ]
    config = dict(
        **PROPOSAL_RECIPE, provenance_version=PROVENANCE_VERSION,
        training_plays={"external-fit": "2017_fit"},
    )
    receipt = dict(config=config, checkpoint_sha256="test-hash")
    validate_proposal_receipt(receipt, records, config, "test-hash")

    with pytest.raises(ValueError, match="does not match"):
        validate_proposal_receipt(receipt, records, config, "other-hash")
    with pytest.raises(ValueError, match="match the external train"):
        altered = config | {"training_plays": config["training_plays"] | {"external-dev": "2019_dev"}}
        validate_proposal_receipt(receipt | {"config": altered}, records, altered, "test-hash")
    with pytest.raises(ValueError, match="match the external train"):
        altered = config | {"training_plays": {"external-fit": "2018_fit"}}
        validate_proposal_receipt(receipt | {"config": altered}, records, altered, "test-hash")


def test_external_choices_keep_the_same_objective_without_a_transfer_policy():
    paths, roles, observed = fixture()
    truth = paths[:1]
    yardage = paths[None]
    donor = (paths + 1)[None]
    transfer = (paths - 1)[None]
    arguments = truth, roles[None], observed[None], yardage
    strict, _, eligible = choice_features(*arguments, None, donor, 10, None)
    historical, _, old_eligible = choice_features(*arguments, transfer, donor, 10, None)
    np.testing.assert_array_equal(strict, historical[:, :len(TRAIN_FAMILIES)])
    np.testing.assert_array_equal(eligible, old_eligible[:, :len(TRAIN_FAMILIES)])


def test_proposal_fit_checks_verified_bytes_before_reading_examples(tmp_path):
    records = tmp_path / "records.json"
    frame = tmp_path / "train.parquet"
    records.write_text("[]")
    frame.write_bytes(b"verified samples")
    receipt = tmp_path / "verified.json"
    hashes = {p.name: digest(p) for p in (records, frame)}
    receipt.write_text(json.dumps({"external": {"inputs_sha256": hashes}}))
    frame.write_bytes(b"same IDs, different samples")
    with pytest.raises(ValueError, match="verified raw reconstruction"):
        fit_proposer(tmp_path, tmp_path / "new", "cpu", receipt)


def test_audit_scores_are_excluded_from_the_staged_role_reward():
    fit = json.loads((ROOT / "research/final/all-role-fit.json").read_text())
    params = parameters_only(fit)
    fit["audit"] = {"perturbed": 1e9}
    fit["cadences"][str(fit["default_cadence"])]["validation_grid"] = []
    assert parameters_only(fit) == params
    assert set(params["cadences"][str(fit["default_cadence"])]) == {"median", "scale", "neutral", "weights"}
