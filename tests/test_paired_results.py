from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_reward_policies import paired_metric


def test_paired_result_excludes_missing_scores_for_either_model():
    left = [{"endpoint": value} for value in (3., 1., 4., None)]
    right = [{"endpoint": value} for value in (5., 1., None, 6.)]
    games = np.array(["A", "A", "B", "B"])
    result = paired_metric(left, right, games, "endpoint")
    assert result == {"mean": -1., "n_paired": 2, "plays_lower": 1, "plays_higher": 0,
                      "by_game": {"A": -1., "B": None}, "n_paired_by_game": {"A": 2, "B": 0}}
    missing = paired_metric(left[2:], right[2:], games[2:], "endpoint")
    assert missing["mean"] is None and missing["n_paired"] == 0
