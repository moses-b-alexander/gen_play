from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai.all_role_reward import FEATURE_NAMES, VERSION
from data.constants import motion_steps


@pytest.fixture
def role_fit():
    """A synthetic role calibration with deliberately separate selection diagnostics."""
    count = len(FEATURE_NAMES)
    return {
        "version": VERSION, "feature_names": list(FEATURE_NAMES), "steps": motion_steps,
        "strength": 0.5, "default_cadence": 6, "audit": {"score": 0.7},
        "cadences": {"6": {
            "median": [0.0] * count, "scale": [1.0] * count, "neutral": [0.5] * count,
            "weights": [1.0 / count] * count, "validation_grid": [{"nll": 1.0}],
        }},
    }
