"""Shared helpers for the Q1 completion analyses (protocol P4).

Frozen modules (ecp.py, phenosim.py, gencc_data.py, gencc_baselines.py, metrics.py, gencc_train.py,
gencc_test.py) are imported, never modified. Everything here only adds evaluation/bookkeeping.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time
import zipfile

import numpy as np
from scipy.stats import wilcoxon

from .metrics import query_metrics, rank_positives

METRICS = ["R@1", "R@5", "R@10", "R@15", "R@50", "MRR", "MAP", "NDCG@15", "AUROC"]
SEED_RE = re.compile(r"^(.*)_s(\d{4})$")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# query index -> gene indices that are already known for that query and must not be ranked (prospective setting:
# a known disease's snapshot genes). Empty everywhere else, which reproduces the earlier protocols exactly.
EXCLUDE: dict = {}


def qmetrics(row, positives, exclude=()) -> dict:
    """Frozen protocol metrics + average precision (MAP) + expected ranks of the positives.
    AP uses expected (mid-tie) ranks: AP = mean_i i / r_(i)."""
    ex = set(exclude) - set(positives)
    m = query_metrics(row, ex, positives)
    st = rank_positives(row, ex, positives)
    r = np.sort(np.array([s[0] + 1 + s[1] / 2 for s in st], dtype=float))
    m["MAP"] = float(np.mean([(i + 1) / max(ri, i + 1) for i, ri in enumerate(r)]))
    m["ranks"] = r.tolist()
    return m


def arm_seed(name):
    m = SEED_RE.match(name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


RECEIPTS = "_receipts"   # completion receipts live in a subfolder, so load_arms and the table builders never see them


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_json_atomic(p, obj, **kw):
    """Write to a temporary file, then rename: a crash never leaves a half-written file under the final name."""
    with open(p + ".tmp", "w") as fh:
        json.dump(obj, fh, **kw)
    os.replace(p + ".tmp", p)


def write_receipt(out, name, extra_files=()):
    """Completion receipt, written last: sha256 of every file that belongs to one result (paths relative to out).
    save_arm writes one for its json + npz; a caller that writes more files for the same result (p7_run: the
    corrected-metric json) writes it again afterwards, listing them in extra_files."""
    files = [f"{name}.json", f"{name}_top100.npz", *extra_files]
    os.makedirs(os.path.join(out, RECEIPTS), exist_ok=True)
    write_json_atomic(os.path.join(out, RECEIPTS, f"{name}.json"),
                      dict(name=name, files={f: _sha256(os.path.join(out, f)) for f in files}), indent=1)


def _receipt_ok(out, name, need):
    p = os.path.join(out, RECEIPTS, f"{name}.json")
    if not os.path.exists(p):
        return need is None                    # archived runs predate receipts: accepted unless one is required
    try:
        files = json.load(open(p))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if any(f not in files for f in need or ()):
        return False
    return all(os.path.exists(os.path.join(out, f)) and _sha256(os.path.join(out, f)) == h for f, h in files.items())


def _finite_metrics(rec):
    return isinstance(rec, dict) and all(
        isinstance(rec.get(k), (int, float)) and np.isfinite(rec[k]) for k in METRICS)


def why_incomplete(out, name, expect_n=None, expect=None, expect_queries=None, receipt=None):
    """'' for a complete result, otherwise the first reason it is not (see done)."""
    p = os.path.join(out, f"{name}.json")
    if not os.path.exists(p):
        return "no result file"
    try:
        r = json.load(open(p))
    except (OSError, ValueError):
        return "json unreadable"
    per, mean = r.get("per_query"), r.get("mean")
    if not isinstance(per, dict) or not per:
        return "no per-query records"
    if r.get("n") != len(per) or (expect_n is not None and len(per) != expect_n):
        return "wrong number of queries"
    if not _finite_metrics(mean):
        return "mean metrics missing or non-finite"
    if not all(_finite_metrics(v) for v in per.values()):
        return "a per-query metric is missing or non-finite"
    try:
        ids = sorted(int(q) for q in per)
    except ValueError:
        return "query ids are not integers"
    if expect_queries is not None and ids != sorted(int(q) for q in expect_queries):
        return "different query ids"
    if any(r.get(k) != v for k, v in (expect or {}).items()):
        return "different configuration"
    try:
        with np.load(os.path.join(out, f"{name}_top100.npz")) as z:
            qz, top = np.asarray(z["queries"]), np.asarray(z["top"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return "top-100 file missing or unreadable"
    if sorted(qz.tolist()) != ids or top.ndim != 2 or top.shape[0] != len(ids) or not 0 < top.shape[1] <= 100:
        return "top-100 file does not match the queries"
    if not _receipt_ok(out, name, receipt):
        return "completion receipt missing or does not verify"
    return ""


def done(out, name, expect_n=None, expect=None, expect_queries=None, receipt=None):
    """True only for a complete result. Checked: the json loads; `mean` and every per-query record hold all METRICS
    as finite numbers; n equals the number of records (and expect_n if given); the query ids equal expect_queries
    if given; every key in `expect` matches (e.g. a config or code fingerprint stored by save_arm); the top-100 npz
    loads, lists the same queries and has one row per query; the completion receipt verifies. receipt=None accepts
    a result without a receipt (archived runs predate receipts) but still verifies one that exists; a tuple of
    extra file names requires a receipt that also covers those files.
    Hardened after the external reviews of 2026-10-13 (before, the file name alone counted as done) and 2026-10-14
    (before, an empty mean, a NaN per-query value or an unreadable npz still passed)."""
    if not os.path.exists(os.path.join(out, f"{name}.json")):
        return False
    why = why_incomplete(out, name, expect_n, expect, expect_queries, receipt)
    if why:
        log(f"resume: {name} not accepted ({why}), recomputing")
    return not why


def save_arm(out, name, S, Q, pos, allow_nonfinite=False, **extra):
    """Per-query extended metrics (json) + top-100 genes per query (npz).

    Scores must be finite. A non-finite score raises unless allow_nonfinite=True, in which case the values are
    replaced (NaN and -inf to the bottom, +inf to the top) and their count is stored in the json as `nonfinite`.
    Before the external review of 2026-10-13 the replacement happened silently; no archived run had non-finite
    scores in the checked matrices."""
    os.makedirs(out, exist_ok=True)
    S = np.asarray(S, dtype=np.float64)
    bad = int((~np.isfinite(S)).sum())
    if bad:
        if not allow_nonfinite:
            raise ValueError(f"{name}: {bad} non-finite scores")
        log(f"{name}: replacing {bad} non-finite scores")
        S = np.nan_to_num(S, nan=-1e30, posinf=1e30, neginf=-1e30)
    extra["nonfinite"] = bad
    per = {}
    for i, d in enumerate(Q):
        per[int(d)] = qmetrics(S[i], pos[int(d)], EXCLUDE.get(int(d), ()))
    mean = {k: float(np.mean([p[k] for p in per.values()])) for k in METRICS}
    top = np.argsort(-S, axis=1, kind="stable")[:, :100].astype(np.int32)
    arm, seed = arm_seed(name)
    # order: npz, then json, then the receipt (each written atomically), so an interrupted run never looks complete
    npz = os.path.join(out, f"{name}_top100.npz")
    with open(npz + ".tmp", "wb") as fh:
        np.savez_compressed(fh, queries=np.asarray(Q, np.int64), top=top)
    os.replace(npz + ".tmp", npz)
    write_json_atomic(os.path.join(out, f"{name}.json"),
                      dict(name=name, arm=arm, seed=seed, n=len(Q), mean=mean, per_query=per, **extra))
    write_receipt(out, name)
    log(f"{name:34s} n={len(Q):4d} " + " ".join(f"{k}={mean[k]:.4f}" for k in ("R@1", "R@15", "R@50", "MAP", "AUROC")))
    return mean


def load_arms(*dirs, prefix_filter=None):
    """{arm: {seed: per_query}} from save_arm json files."""
    arms = collections.defaultdict(dict)
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json") or f.startswith(("STATUS", "OPENED", "META", "BUILD")):
                continue
            r = json.load(open(os.path.join(d, f)))
            if "per_query" not in r:
                continue
            if prefix_filter and not r["arm"].startswith(prefix_filter):
                continue
            arms[r["arm"]][r["seed"]] = {int(k): v for k, v in r["per_query"].items()}
    return arms


def pq(arms, arm, metric, queries=None):
    """Seed-averaged per-query metric over queries present in every seed."""
    seeds = arms[arm]
    ds = set.intersection(*[set(v) for v in seeds.values()])
    if queries is not None:
        ds &= set(queries)
    return {d: float(np.mean([seeds[s][d][metric] for s in seeds])) for d in ds}


def boot(diff: dict, group: dict, B=10000, seed=0):
    """Cluster bootstrap of a macro mean (clusters = HPO profile groups). Returns (estimate, lo, hi)."""
    g = collections.defaultdict(list)
    for d, v in diff.items():
        g[group[d]].append(v)
    vals = list(g.values())
    if not vals:
        return float("nan"), float("nan"), float("nan")
    sums = np.array([sum(v) for v in vals]); cnt = np.array([len(v) for v in vals])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), (B, len(vals)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(sums.sum() / cnt.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def wilcoxon_p(x):
    x = np.asarray(list(x), float)
    if len(x) < 2 or np.allclose(x, 0):
        return 1.0
    try:
        return float(wilcoxon(x, zero_method="zsplit").pvalue)
    except ValueError:
        return 1.0


def holm(p: dict) -> dict:
    keys = sorted(p, key=lambda k: p[k]); m = len(keys); out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def contrasts(arms, pairs, group, metrics=("R@15", "MAP", "R@50", "MRR", "AUROC"), queries=None):
    """Paired contrasts A-B: cluster-bootstrap CI + Wilcoxon signed-rank p (Holm within each metric)."""
    res = {}
    for m in metrics:
        raw = {}
        for A, Bn in pairs:
            if A not in arms or Bn not in arms:
                continue
            x, y = pq(arms, A, m, queries), pq(arms, Bn, m, queries)
            ks = sorted(x.keys() & y.keys())
            diff = {d: x[d] - y[d] for d in ks}
            est, lo, hi = boot(diff, group)
            raw[f"{A} - {Bn}"] = dict(diff=est, lo=lo, hi=hi, n=len(ks), p=wilcoxon_p(diff.values()))
        adj = holm({k: v["p"] for k, v in raw.items()})
        for k, v in raw.items():
            v["p_holm"] = adj[k]
            res.setdefault(k, {})[m] = v
    return res


def arm_table(arms, group, metrics=METRICS, queries=None):
    """Seed-averaged macro means + seed SD of R@15 + bootstrap CI of R@15."""
    tab = {}
    for arm in arms:
        row = {}
        for m in metrics:
            v = pq(arms, arm, m, queries)
            row[m] = float(np.mean(list(v.values()))) if v else float("nan")
        r15 = pq(arms, arm, "R@15", queries)
        _, lo, hi = boot(r15, group) if r15 else (0, float("nan"), float("nan"))
        per_seed = [float(np.mean([s[d]["R@15"] for d in s if queries is None or d in queries]))
                    for s in arms[arm].values()]
        row.update(n=len(r15), seeds=len(arms[arm]), R15_lo=lo, R15_hi=hi,
                   R15_seed_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0)
        tab[arm] = row
    return dict(sorted(tab.items(), key=lambda kv: -kv[1]["R@15"]))


class Status:
    def __init__(self, path):
        self.path = path
        self.s = json.load(open(path)) if os.path.exists(path) else {}

    def get(self, k):
        return self.s.get(k, {}).get("status")

    def set(self, k, status, **kw):
        self.s[k] = dict(status=status, time=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)
        json.dump(self.s, open(self.path, "w"), indent=1)
