"""Full-candidate ranking metrics (protocol P1).

Candidates for query d: all genes except d's training positives. Unlabelled pairs are not
"negatives" in a biological sense; AUROC is unlabelled-as-negative ranking AUROC.
Ties: expected value under a uniformly random order of tied items.
"""
from __future__ import annotations

import numpy as np

KS = (1, 5, 10, 15, 50)


def _harmonic(n: np.ndarray) -> np.ndarray:
    # H(n) = sum_{i=1..n} 1/i, exact for small n, asymptotic otherwise
    n = np.asarray(n, dtype=np.float64)
    out = np.empty_like(n)
    small = n < 64
    if small.any():
        cs = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 64))])
        out[small] = cs[n[small].astype(int)]
    big = ~small
    nb = n[big]
    out[big] = np.log(nb) + 0.5772156649015329 + 1 / (2 * nb) - 1 / (12 * nb ** 2)
    return out


def rank_positives(scores: np.ndarray, train_pos: set, positives: set):
    """Return per-positive (n_greater, n_equal_others, n_candidates, n_less)."""
    s = np.asarray(scores, dtype=np.float64).copy()
    if train_pos:
        s[list(train_pos)] = np.nan
    cand = s[~np.isnan(s)]
    pos_vals = np.array([s[g] for g in positives])
    out = []
    for g in positives:
        v = s[g]
        gt = int(np.sum(cand > v)); eq = int(np.sum(cand == v)) - 1
        # negatives (non-positive candidates) strictly below / tied, for AUROC
        neg_lt = int(np.sum(cand < v)) - int(np.sum(pos_vals < v))
        neg_eq = int(np.sum(cand == v)) - int(np.sum(pos_vals == v))
        out.append((gt, eq, cand.size, neg_lt, neg_eq))
    return out


def query_metrics(scores, train_pos, positives) -> dict:
    stats = rank_positives(scores, train_pos, positives)
    npos = len(positives)
    res = {}
    gts = np.array([s[0] for s in stats]); eqs = np.array([s[1] for s in stats])
    # P(rank <= K) for each positive, rank uniform on [gt+1, gt+eq+1]
    for K in KS:
        p = np.clip((K - gts) / (eqs + 1), 0, 1)
        res[f"R@{K}"] = float(p.sum() / npos)
        res[f"P@{K}"] = float(p.sum() / K)
    # expected reciprocal rank of each positive, averaged (mostly 1 positive per query)
    rr = (_harmonic(gts + eqs + 1) - _harmonic(gts)) / (eqs + 1)
    res["MRR"] = float(rr.mean())
    res["first_RR"] = float(rr.max())
    # standard NDCG@15 with expected gains: sum_i P(pos at rank r) / log2(r+1)
    dcg = 0.0
    for gt, eq in zip(gts, eqs):
        ranks = np.arange(gt + 1, gt + eq + 2)
        ranks = ranks[ranks <= 15]
        dcg += np.sum(1.0 / np.log2(ranks + 1)) / (eq + 1)
    idcg = np.sum(1.0 / np.log2(np.arange(1, min(npos, 15) + 1) + 1))
    res["NDCG@15"] = float(dcg / idcg)
    nneg = stats[0][2] - npos
    res["AUROC"] = float(np.mean([(s[3] + 0.5 * s[4]) / max(1, nneg) for s in stats]))
    res["mean_rank"] = float(np.mean(gts + 1 + eqs / 2))
    return res


def evaluate(score_matrix: np.ndarray, queries, train_pos: dict, val_pos: dict) -> dict:
    """Macro average over queries. Returns {'mean': {...}, 'per_query': {d: {...}}}."""
    per = {}
    for i, d in enumerate(queries):
        d = int(d)
        per[d] = query_metrics(score_matrix[i], train_pos.get(d, set()), val_pos[d])
    keys = next(iter(per.values())).keys()
    mean = {k: float(np.mean([p[k] for p in per.values()])) for k in keys}
    return {"mean": mean, "per_query": per}
