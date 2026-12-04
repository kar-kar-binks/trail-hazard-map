import subprocess
import sys
from pathlib import Path

import numpy as np

from trail_hazard_map.features.matching import match
from trail_hazard_map.features.sift import extract
from trail_hazard_map.learning.classifier import cross_validate, grouped_folds, metrics

ROOT = Path(__file__).resolve().parents[1]


def test_features_match_across_translation():
    from trail_hazard_map.features.image import gaussian

    rng = np.random.default_rng(0)
    big = gaussian(rng.random((260, 340)), 1.5)
    big = (big - big.min()) / (big.max() - big.min())
    k1, d1 = extract(big[20:220, 20:300], 500, 3)
    k2, d2 = extract(big[27:227, 33:313], 500, 3)
    m = match(d1, d2)
    shift = k1[m[:, 0]] - k2[m[:, 1]]
    good = np.linalg.norm(shift - [13, 7], axis=1) < 2.0
    assert len(m) > 60 and good.mean() > 0.9


def test_grouped_folds_never_split_a_group():
    rng = np.random.default_rng(1)
    groups = [f"g{i // 4}" for i in range(80)]
    y = np.array([(i // 4) % 2 for i in range(80)])
    folds = grouped_folds(groups, y, 5, rng)
    for g in set(groups):
        assert len({folds[i] for i in range(80) if groups[i] == g}) == 1
    X = y[:, None] + rng.normal(0, 0.1, (80, 1))
    pred = (cross_validate([X], y, folds, 1.0) > 0.5).astype(int)
    assert metrics(y, pred)["balanced_accuracy"] > 0.95


def test_no_comments_or_docstrings():
    r = subprocess.run([sys.executable, str(ROOT / "tools/check_no_comments.py"), str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "tests")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
