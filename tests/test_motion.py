"""Regression checks for cross-play isolation and genuine closed-loop sampling."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.attender import Attender
from ai.motion_sampling import load_policy, sample
from ai.motion_training import fit_formation, transform_formation


def test_saved_formation_transform_is_independent_of_query_cohort():
    import json
    train_counts = np.array([[1,2,2,5,4,3,4], [1,3,1,5,5,2,4], [1,4,0,5,6,1,4]], dtype="float32")
    # An unseen grouping is transformed with recorded training centers.
    unseen = np.array([[1,5,0,5,6,2,3]], dtype="float32")
    restored = json.loads(json.dumps(fit_formation(train_counts)))
    np.testing.assert_allclose(transform_formation(train_counts, restored)[:,0], 0., atol=1e-6)
    together = transform_formation(np.concatenate([train_counts, unseen]), restored)
    np.testing.assert_array_equal(together[-1], transform_formation(unseen, restored)[0])
    assert together[-1, 0] > 0.
    np.testing.assert_equal(transform_formation(unseen, fit_formation(train_counts[:1])), np.zeros((1,2)))


def test_bounded_attention_keeps_fields_independent():
    torch.manual_seed(19)
    attention = Attender(16, 4, .6, .05, 0., 1).eval()
    q, k, v = (torch.randn(11, 6, 16) for _ in range(3))
    with torch.no_grad():
        fields = [attention(q[:, i:i+1], k[:, i:i+1], v[:, i:i+1]) for i in range(6)]
        torch.testing.assert_close(attention(q,k,v), torch.cat(fields, 1))


@pytest.mark.skipif(not (ROOT / "research/gfn_60.pt").is_file(), reason="Requires local demo bundle")
def test_archived_policy_replays_from_one_observation():
    torch.set_num_threads(2)
    with np.load(ROOT / "research/starts_2018.npz") as starts:
        anchor = starts["anchors"][:1]
        origin = starts["truth"][0, 0]
    model = load_policy(ROOT / "research/gfn_60.pt")
    paths = sample(model, anchor, draws=2, seed=19, batch=1)
    assert paths.shape == (1, 2, 61, 22, 2)
    np.testing.assert_allclose(paths[0, :, 0], np.broadcast_to(origin,(2,22,2)), atol=3e-5)
    assert np.isfinite(paths).all()
    assert np.linalg.norm(paths[0,0,-1]-paths[0,1,-1],axis=-1).mean() > .1
    np.testing.assert_array_equal(paths, sample(model, anchor, draws=2, seed=19, batch=1))
