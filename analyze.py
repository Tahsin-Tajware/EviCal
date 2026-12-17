"""Aggregate P1 development runs and compute paired, disease-clustered bootstrap contrasts.

python analyze.py --runs runs/dev --baselines runs/baselines --contrast A:B [A:B ...]
Arm names: neural run name prefix (e.g. migcn_test_none) or baseline '<Model>_<gg>' (e.g. RWR_test).
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

METRICS = ["R@15", "AUROC", "MRR", "NDCG@15", "R@50", "R@5"]


def load(runs, baselines, field="val_per_query"):
    arms = collections.defaultdict(dict)       # arm -> fold -> {seed: per_query}
    meta = collections.defaultdict(list)
    for p in glob.glob(os.path.join(runs, "*.json")):
        if p.endswith("_history.json"):
            continue
        r = json.load(open(p))
        if "args" not in r:                      # non-neural reference stored in the same folder
            if field in r:
                arms[f"{r['model']}_{r['gg']}"].setdefault(r["fold"], {})[0] = r[field]
            continue
        arm = r["tag"].rsplit("_f", 1)[0]
        f, s = r["args"]["fold"], r["args"]["seed"]
        arms[arm].setdefault(f, {})[s] = r[field]
        best = r.get("best", {})
        meta[arm].append(dict(fold=f, seed=s, best_epoch=r.get("best_epoch"), capped=r.get("capped", False),
                              wall=r.get("wall_s"), theta=best.get("theta"), kappa=best.get("kappa")))
    if baselines:
        for p in glob.glob(os.path.join(baselines, "*.json")):
            r = json.load(open(p))
            arms[f"{r['model']}_{r['gg']}"].setdefault(r["fold"], {})[0] = r[field]
    return arms, meta


def per_query(arm_data, metric):
    """{(fold, disease): mean over seeds}"""
    out = {}
    for f, seeds in arm_data.items():
        ds = set.intersection(*[set(v) for v in seeds.values()])
        for d in ds:
            out[(f, d)] = float(np.mean([seeds[s][d][metric] for s in seeds]))
    return out


def seed_sd(arm_data, metric):
    sds = []
    for f, seeds in arm_data.items():
        if len(seeds) > 1:
            means = [np.mean([q[metric] for q in seeds[s].values()]) for s in seeds]
            sds.append(np.std(means, ddof=1))
    return float(np.mean(sds)) if sds else float("nan")


def bootstrap(diff, B=10000, seed=0):
    keys = list(diff)
    folds = sorted({f for f, _ in keys})
    diseases = sorted({d for _, d in keys})
    rng = np.random.default_rng(seed)
    by_d = collections.defaultdict(list)
    for (f, d), v in diff.items():
        by_d[d].append(v)
    vals = [np.array(by_d[d]) for d in diseases]
    sums = np.array([v.sum() for v in vals]); cnts = np.array([v.size for v in vals])
    est = sums.sum() / cnts.sum()
    bs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(diseases), len(diseases))
        bs[b] = sums[idx].sum() / cnts[idx].sum()
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--baselines", default=None)
    ap.add_argument("--contrast", nargs="*", default=[]); ap.add_argument("--out", default=None)
    ap.add_argument("--field", default="val_per_query")
    a = ap.parse_args()
    arms, meta = load(a.runs, a.baselines, a.field)
    report = {"arms": {}, "contrasts": {}}
    print(f"{'arm':34s} {'n_cells':>7s} " + " ".join(f"{m:>9s}" for m in METRICS) + "   seedSD(R@15)  best_epochs")
    for arm in sorted(arms):
        row = {m: float(np.mean(list(per_query(arms[arm], m).values()))) for m in METRICS}
        ncell = sum(len(v) for v in arms[arm].values())
        sd = seed_sd(arms[arm], "R@15")
        be = sorted(x["best_epoch"] for x in meta.get(arm, []))
        report["arms"][arm] = dict(mean=row, cells=ncell, seed_sd_R15=sd, best_epochs=be,
                                   capped=sum(x["capped"] for x in meta.get(arm, [])),
                                   theta=[x["theta"] for x in meta.get(arm, []) if x["theta"]],
                                   kappa=[x["kappa"] for x in meta.get(arm, []) if x["kappa"] is not None])
        print(f"{arm:34s} {ncell:7d} " + " ".join(f"{row[m]:9.4f}" for m in METRICS) + f"   {sd:10.4f}   {be}")
    for c in a.contrast:
        A, B = c.split(":")
        res = {}
        for m in METRICS:
            pa, pb = per_query(arms[A], m), per_query(arms[B], m)
            diff = {k: pa[k] - pb[k] for k in pa.keys() & pb.keys()}
            res[m] = bootstrap(diff)
        report["contrasts"][c] = res
        print(f"\n{A} - {B}:  " + "  ".join(f"{m}: {e:+.4f} [{lo:+.4f},{hi:+.4f}]" for m, (e, lo, hi) in res.items()))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
