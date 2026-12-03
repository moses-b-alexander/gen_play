"""Regression checks for masks, frozen role calibration and preference optimization."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.all_role_reward import AllRoleReward, FEATURE_NAMES, MEASURES, ROLE_NAMES, VERSION, measurements
from ai.constants import state_dim
from ai.role_reward import NATIVE_TO_COHORT, POSITION, POST_SNAP, ROLE, COHORT_ROLES
from common.constants import all_players, fps
from data.constants import field_scale
from fit_all_role_irl import PRIOR, donor_bank, optimize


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
