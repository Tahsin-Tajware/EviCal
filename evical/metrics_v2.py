"""Corrected ranking metrics (protocol P7, after the external review of 2026-10-13).

The frozen `metrics.py` / `q1_common.qmetrics` stay unchanged because they produced the archived results. Two of
their secondary metrics differ from the usual definitions:

* "MRR" there is the mean over ALL positives of each positive's expected reciprocal rank. The usual query reciprocal
  rank uses the FIRST relevant gene. The old quantity is kept here as `mean_pos_RR`; `RR` is the standard
  first-relevant reciprocal rank.
* "MAP" there plugs mid-tie ranks into the AP formula. The expectation of AP over a random order of tied genes is
  not AP at the expected ranks. `AP` here is that exact expectation.

All expectations are over a uniformly random order within each group of tied scores, as in `metrics.py`.
Recall@K is unchanged (it already was an exact expectation).

A tie group that contains positives is described by
    t = candidates with a strictly higher score,  n = group size (positives included),
    r = positives in the group,                   b = positives with a strictly higher score.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

KS = (1, 5, 10, 15, 50)
TOL = 1e-7
_CS = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 4096))])


def _H(x):
    """Harmonic number H(x) for integer arrays: exact up to 4095, asymptotic (error < 1e-15) above."""
    x = np.asarray(x, dtype=np.int64)
    out = np.empty(x.shape, dtype=np.float64)
    small = x < 4096
    out[small] = _CS[x[small]]
    xb = x[~small].astype(np.float64)
    out[~small] = np.log(xb) + 0.5772156649015329 + 1 / (2 * xb) - 1 / (12 * xb ** 2) + 1 / (120 * xb ** 4)
    return out


def _D(t, n):
    """sum_{k=1..n} 1 / (t + k)."""
    return _H(np.asarray(t) + np.asarray(n)) - _H(t)


def rr_old(t, n):
    """Per-positive expected reciprocal rank as metrics.py computes it (rank uniform on t+1 .. t+n)."""
    return _D(t, n) / np.asarray(n, dtype=np.float64)


def ap_sum(t, n, r, b):
    """Sum over the r positives of a tie group of E[precision at the positive's rank] (exact).

    Position k of the group holds a positive with probability r/n; given that, the number of other positives before it
    is hypergeometric with mean (k-1)(r-1)/(n-1), and the rank t+k is fixed, so
        sum_k (r/n) (b + 1 + (k-1)(r-1)/(n-1)) / (t+k)
      = (r/n) [ (b+1) D + (r-1)/(n-1) (n - (t+1) D) ],   D = sum_k 1/(t+k)."""
    t = np.asarray(t, dtype=np.int64); n = np.asarray(n, dtype=np.int64)
    D = _D(t, n)
    nf = n.astype(np.float64)
    second = np.where(n > 1, (r - 1) / np.maximum(nf - 1, 1) * (nf - (t + 1) * D), 0.0)
    return (r / nf) * ((b + 1) * D + second)


def first_rr(t: int, n: int, r: int) -> float:
    """E[1 / rank of the first positive] when the first positive lies in this group (exact).
    P(first at k) = C(n-k, r-1) / C(n, r); successive ratios are (n-k-r+1) / (n-k)."""
    if r == 1:
        return float(rr_old(t, n))
    k = np.arange(1, n - r + 2, dtype=np.float64)
    ratio = (n - k[:-1] - r + 1) / (n - k[:-1])
    p = (r / n) * np.concatenate([[1.0], np.cumprod(ratio)])
    return float(np.sum(p / (t + k)))


def _recall(t, n, K):
    return np.clip((K - np.asarray(t, dtype=np.float64)) / np.asarray(n, dtype=np.float64), 0.0, 1.0)


def metrics_from_groups(groups) -> dict:
    """groups: (t, n, r, b) for every tie group that contains positives."""
    groups = sorted(groups)
    npos = sum(g[2] for g in groups)
    out = {f"R@{K}": float(sum(r * _recall(t, n, K) for t, n, r, _ in groups) / npos) for K in KS}
    out["AP"] = float(sum(ap_sum(t, n, r, b) for t, n, r, b in groups) / npos)
    t, n, r, _ = groups[0]
    out["RR"] = first_rr(t, n, r)
    out["mean_pos_RR"] = float(sum(r * rr_old(t, n) for t, n, r, _ in groups) / npos)
    return out


def groups_from_scores(scores, exclude, positives):
    """Tie groups of the positives from a full score vector (candidates = all genes except `exclude`)."""
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError(f"{int((~np.isfinite(s)).sum())} non-finite scores")
    ex = set(exclude) - set(positives)
    mask = np.ones(s.size, bool)
    if ex:
        mask[list(ex)] = False
    cand = s[mask]
    by_score = Counter(float(s[g]) for g in positives)
    groups, b = [], 0
    for v in sorted(by_score, reverse=True):
        groups.append((int(np.sum(cand > v)), int(np.sum(cand == v)), by_score[v], b)); b += by_score[v]
    return groups


def metrics_from_scores(scores, exclude, positives) -> dict:
    return metrics_from_groups(groups_from_scores(scores, exclude, positives))


# ----------------------------------------------------------------------------------------------------------------
# Corrected values from the archived per-query records (no scores were archived for the test sets)
# ----------------------------------------------------------------------------------------------------------------
def _options(m: float, r: int):
    """All (t, n) with mid-tie rank m = t + 1 + (n-1)/2, integer t >= 0 and n >= r."""
    n = np.arange(r, int(2 * m) + 1)
    t2 = 2 * (m - 1) - (n - 1)                       # = 2t
    ok = (t2 >= 0) & (np.abs(t2 - np.round(t2)) < 1e-9) & (np.round(t2).astype(np.int64) % 2 == 0)
    return (np.round(t2[ok]).astype(np.int64) // 2), n[ok]


def _nan_record(status):
    nan = float("nan")
    return dict(AP=nan, AP_lo=nan, AP_hi=nan, RR=nan, RR_lo=nan, RR_hi=nan, status=status)


def corrected_record(stored: dict, max_enum: int = 3000) -> dict:
    """Corrected AP and first-relevant RR for one archived per-query record.

    Archived per positive: the mid-tie rank m; per query: R@K (K in KS) and the mean and max of the per-positive
    expected reciprocal rank. Positives with equal m share one tie group (equal scores give equal (t, n)). Each
    group's tie size is unknown, so every (t, n) consistent with m is a candidate. Candidates are pruned by interval
    propagation on the archived sums (R@K, MRR), the archived max (first_RR) and the order of the groups; if few
    combinations remain they are enumerated and checked exactly against every archived field. The result is the
    range [lo, hi] of the corrected metric over all surviving candidates (lo == hi: exact).
    """
    ranks = [float(x) for x in stored["ranks"]]
    npos = len(ranks)
    if npos == 1:
        v = float(stored["MRR"])            # single positive: AP = first RR = E[1/rank] = archived per-positive RR
        return dict(AP=v, AP_lo=v, AP_hi=v, RR=v, RR_lo=v, RR_hi=v, status="single")
    mids = Counter(round(m * 2) / 2 for m in ranks)
    keys = sorted(mids)
    rK = {K: float(stored[f"R@{K}"]) * npos for K in KS}          # archived sums over positives
    msum = float(stored["MRR"]) * npos
    frr = float(stored["first_RR"])
    tol = TOL * npos
    G = []                                   # per group: dict of candidate arrays
    for m in keys:
        r = mids[m]
        T, N = _options(m, r)
        G.append(dict(r=r, T=T, N=N))
    for g in G:
        g["rr"] = rr_old(g["T"], g["N"])
        g["c"] = {K: g["r"] * _recall(g["T"], g["N"], K) for K in KS}

    def keep(g, mask):
        for k in ("T", "N", "rr"):
            g[k] = g[k][mask]
        g["c"] = {K: v[mask] for K, v in g["c"].items()}

    for _ in range(6):                       # interval propagation
        changed = False
        for i, g in enumerate(G):
            if g["T"].size == 0:
                return _nan_record("failed")
            mask = np.ones(g["T"].size, bool)
            others = [h for j, h in enumerate(G) if j != i]
            for K in KS:
                lo_o = sum(float(h["c"][K].min()) for h in others); hi_o = sum(float(h["c"][K].max()) for h in others)
                mask &= (g["c"][K] >= rK[K] - hi_o - tol) & (g["c"][K] <= rK[K] - lo_o + tol)
            lo_o = sum(float((h["r"] * h["rr"]).min()) for h in others); hi_o = sum(float((h["r"] * h["rr"]).max()) for h in others)
            v = g["r"] * g["rr"]
            mask &= (v >= msum - hi_o - tol) & (v <= msum - lo_o + tol)
            mask &= g["rr"] <= frr + TOL
            if others and max(float(h["rr"].max()) for h in others) < frr - TOL:
                mask &= np.abs(g["rr"] - frr) <= TOL
            if i > 0:                                     # starts after the previous group ends
                prev = G[i - 1]
                mask &= g["T"] >= int((prev["T"] + prev["N"]).min())
            if i < len(G) - 1:
                mask &= g["T"] + g["N"] <= int(G[i + 1]["T"].max())
            if not mask.all():
                keep(g, mask); changed = True
            if g["T"].size == 0:
                return _nan_record("failed")
        if not changed:
            break
    bs, b = [], 0
    for g in G:
        bs.append(b); b += g["r"]
    for g, bb in zip(G, bs):
        g["ap"] = ap_sum(g["T"], g["N"], g["r"], bb)
    sizes = [g["T"].size for g in G]
    if np.prod([float(s) for s in sizes[:-1]]) <= max_enum:
        import itertools
        L = G[-1]
        ap_vals, rr_vals = [], []
        for combo in itertools.product(*[range(s) for s in sizes[:-1]]):
            part = [(int(G[i]["T"][j]), int(G[i]["N"][j]), G[i]["r"], i, j) for i, j in enumerate(combo)]
            if any(part[i + 1][0] < part[i][0] + part[i][1] for i in range(len(part) - 1)):
                continue
            ok = L["T"] >= (part[-1][0] + part[-1][1]) if part else np.ones(L["T"].size, bool)
            for K in KS:
                tot = sum(float(G[i]["c"][K][j]) for *_, i, j in part) + L["c"][K]
                ok &= np.abs(tot - rK[K]) <= tol
            rr_part = [float(G[i]["rr"][j]) for *_, i, j in part]
            ok &= np.abs(sum(G[i]["r"] * float(G[i]["rr"][j]) for *_, i, j in part) + L["r"] * L["rr"] - msum) <= tol
            ok &= np.abs(np.maximum(max(rr_part) if rr_part else 0.0, L["rr"]) - frr) <= TOL
            if not ok.any():
                continue
            ap_part = sum(float(G[i]["ap"][j]) for *_, i, j in part)
            ap_vals.extend(((ap_part + L["ap"][ok]) / npos).tolist())
            if part:
                t0, n0, r0, _, _ = part[0]
                rr_vals.append(first_rr(t0, n0, r0))
            else:
                rr_vals.extend(first_rr(int(t), int(n), L["r"]) for t, n in zip(L["T"][ok], L["N"][ok]))
        if ap_vals:
            lo, hi, rlo, rhi = min(ap_vals), max(ap_vals), min(rr_vals), max(rr_vals)
            return dict(AP=(lo + hi) / 2, AP_lo=lo, AP_hi=hi, RR=(rlo + rhi) / 2, RR_lo=rlo, RR_hi=rhi,
                        status="exact" if hi - lo < 1e-12 and rhi - rlo < 1e-12 else "range")
        return _nan_record("failed")
    # many combinations remain: outer bounds over each group's surviving candidates
    lo = sum(float(g["ap"].min()) for g in G) / npos
    hi = sum(float(g["ap"].max()) for g in G) / npos
    g0 = G[0]
    f = [first_rr(int(t), int(n), g0["r"]) for t, n in zip(g0["T"], g0["N"])]
    return dict(AP=(lo + hi) / 2, AP_lo=lo, AP_hi=hi, RR=(min(f) + max(f)) / 2, RR_lo=min(f), RR_hi=max(f),
                status="bounded")
