"""Tests for the corrected metrics (metrics_v2) against brute force over every order of tied genes."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import metrics_v2 as M2  # noqa: E402
from evical.q1_common import qmetrics  # noqa: E402


def brute(scores, positives):
    """Exact expectations by enumerating every order of each tie group (small inputs only)."""
    s = np.asarray(scores, float)
    vals = sorted(set(s.tolist()), reverse=True)
    blocks = [list(np.where(s == v)[0]) for v in vals]
    aps, rrs, rks = [], [], {K: [] for K in M2.KS}
    for perm in itertools.product(*[itertools.permutations(b) for b in blocks]):
        order = [g for b in perm for g in b]
        ranks = sorted(order.index(p) + 1 for p in positives)
        aps.append(np.mean([(i + 1) / rk for i, rk in enumerate(ranks)]))
        rrs.append(1.0 / ranks[0])
        for K in M2.KS:
            rks[K].append(sum(rk <= K for rk in ranks) / len(ranks))
    return dict(AP=np.mean(aps), RR=np.mean(rrs), **{f"R@{K}": np.mean(v) for K, v in rks.items()})


def test_reviewer_counterexamples():
    # positives at ranks 1 and 3: standard first-relevant RR is 1 (the old "MRR" averaged to 0.6667)
    m = M2.metrics_from_scores([5, 4, 3, 2, 1], [], [0, 2])
    assert m["RR"] == pytest.approx(1.0) and m["mean_pos_RR"] == pytest.approx((1 + 1 / 3) / 2)
    # two genes tied, one relevant: expected AP 0.75 (mid-rank AP gave 0.6667)
    assert M2.metrics_from_scores([1, 1], [], [0])["AP"] == pytest.approx(0.75)
    # three genes tied, two relevant: expected AP 0.80556 (mid-rank AP gave 0.75)
    assert M2.metrics_from_scores([1, 1, 1], [], [0, 1])["AP"] == pytest.approx(0.8055555556)


@pytest.mark.parametrize("seed", range(40))
def test_against_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 8))
    scores = rng.integers(0, 3, n).astype(float)          # many ties
    npos = int(rng.integers(1, min(3, n) + 1))
    pos = sorted(rng.choice(n, npos, replace=False).tolist())
    got, ref = M2.metrics_from_scores(scores, [], pos), brute(scores, pos)
    for k in ("AP", "RR", "R@1", "R@5"):
        assert got[k] == pytest.approx(ref[k], abs=1e-12)


@pytest.mark.parametrize("seed", range(60))
def test_reconstruction_from_archived_record(seed):
    """The archived record format (frozen code) must lead back to a range that contains the exact value."""
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(30, 400))
    scores = rng.integers(0, int(rng.integers(3, 60)), n).astype(float)
    npos = int(rng.integers(1, 4))
    pos = sorted(rng.choice(n, npos, replace=False).tolist())
    stored = qmetrics(scores, pos)                        # frozen per-query record (with mid-ranks)
    exact = M2.metrics_from_scores(scores, [], pos)
    rec = M2.corrected_record(stored)
    assert rec["status"] != "failed"
    assert rec["AP_lo"] - 1e-9 <= exact["AP"] <= rec["AP_hi"] + 1e-9
    assert rec["RR_lo"] - 1e-9 <= exact["RR"] <= rec["RR_hi"] + 1e-9
    if rec["status"] in ("single", "exact"):
        assert rec["AP"] == pytest.approx(exact["AP"], abs=1e-9)


def test_nonfinite_scores_rejected():
    with pytest.raises(ValueError):
        M2.metrics_from_scores([1.0, np.nan, 0.5], [], [0])
