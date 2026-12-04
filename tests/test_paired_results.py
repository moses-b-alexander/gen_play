import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.constants import action_dim, state_dim
from common.constants import all_players
from compare_reward_policies import compare, paired_metric
from data.constants import motion_rows
from data.verify_final_cohorts import digest
from paired_reward_search import BATCH, training_data


def test_fit_rejects_cross_fold_duplicates_and_incomplete_frame_indices(tmp_path):
    ids = [str(i) for i in range(BATCH)]
    rows = [dict(id=uid, game="train-game", split="train") for uid in ids]
    index = pd.MultiIndex.from_product([ids, range(1, motion_rows + 1)])
    frame = pd.DataFrame({"x": 0.}, index=index)
    frame.to_parquet(tmp_path / "train.parquet")
    manifest = tmp_path / "records.json"
    manifest.write_text(json.dumps(rows + [dict(id=ids[0], game="test-game", split="test")]))
    with pytest.raises(ValueError, match="Training IDs"):
        training_data(tmp_path)
    manifest.write_text(json.dumps(rows))
    assert training_data(tmp_path)[1] == BATCH
    frame.index = index[:1].append(index[:-1])
    frame.to_parquet(tmp_path / "train.parquet")
    with pytest.raises(ValueError, match="complete"):
        training_data(tmp_path)


def test_paired_result_excludes_missing_scores_for_either_model():
    left = [{"endpoint": value} for value in (3., 1., 4., None)]
    right = [{"endpoint": value} for value in (5., 1., None, 6.)]
    games = np.array(["A", "A", "B", "B"])
    result = paired_metric(left, right, games, "endpoint")
    assert result == {"mean": -1., "n_paired": 2, "plays_lower": 1, "plays_higher": 0,
                      "by_game": {"A": -1., "B": None}, "n_paired_by_game": {"A": 2, "B": 0}}
    missing = paired_metric(left[2:], right[2:], games[2:], "endpoint")
    assert missing["mean"] is None and missing["n_paired"] == 0


def test_comparison_rejects_replaced_starts_before_any_sampling(tmp_path):
    names = ("records.json", "starts.npz", "references.npz")
    for name in names:
        (tmp_path / name).write_bytes(b"verified test content")
    hashes = {name: digest(tmp_path / name) for name in names}
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"season2018": {"inputs_sha256": hashes}}))
    (tmp_path / "starts.npz").write_bytes(b"older starts with the same IDs")
    with pytest.raises(ValueError, match="differ from the verified"):
        compare(tmp_path, {}, tmp_path / "scores.json", verified_inputs=receipt)


def test_geometry_calibration_must_match_the_reference_horizon(tmp_path, role_fit):
    ids = ["fit", "heldout"]
    records = [dict(id=uid, game=uid, split=split) for uid, split in zip(ids, ("train", "test"))]
    (tmp_path / "records.json").write_text(json.dumps(records))
    reference_steps = role_fit["steps"] + 1
    truth = np.zeros((2, reference_steps + 1, all_players, action_dim))
    np.savez(tmp_path / "references.npz", ids=ids, truth=truth, observed=np.ones(truth.shape[:-1], dtype=bool))
    np.savez(tmp_path / "starts.npz", ids=ids, anchors=np.zeros((2, all_players, state_dim)),
             roles=np.full((2, all_players), "NA"), origin=np.zeros((2, action_dim)))
    frozen_fit = tmp_path / "geometry.json"
    frozen_fit.write_text(json.dumps(role_fit))
    mismatch = f"calibration uses {role_fit['steps']} transitions, but references use {reference_steps}"
    with pytest.raises(ValueError, match=mismatch):
        compare(tmp_path, {}, tmp_path / "scores.json", geometry_fit=frozen_fit)
