"""Benchmark B analysis: arm means (seed-averaged), paired contrasts with bootstrap clustered by HPO profile group.
python analyze_gencc.py --runs runs_gencc/dev --baselines runs_gencc/baselines --contrast pg_full:migcn_id ...
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

METRICS = ["R@15", "AUROC", "MRR", "NDCG@15", "R@50"]
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=[]); ap.add_argument("--baselines", default=None)
ap.add_argument("--data", default="data_gencc"); ap.add_argument("--field", default="val_per_query")
ap.add_argument("--contrast", nargs="*", default=[]); ap.add_argument("--out", default=None)
a = ap.parse_args()
meta = json.load(open(os.path.join(a.data, "dev.json")))
group = meta["profile_group"]
arms = collections.defaultdict(dict); info = collections.defaultdict(list)
for d in a.runs + ([a.baselines] if a.baselines else []):
    for p in glob.glob(os.path.join(d, "*.json")):
        if p.endswith("_history.json") or os.path.basename(p) in ("OPENED.json", "BUILD_SUMMARY.json"):
            continue
        r = json.load(open(p))
        if a.field not in r:
            continue
        if "arm" in r:                                   # sealed-test files
            arm, seed = r["arm"], r["seed"]
        elif "tag" in r and "args" in r:                 # development runs (neural / ECP)
            arm, seed = r["tag"].rsplit("_s", 1)[0], r["args"]["seed"]
            info[arm].append((r.get("best_epoch"), r.get("capped"), round(r.get("best", {}).get("ev_gate", float("nan")), 3)))
        else:                                            # non-neural references
            arm, seed = r["model"], 0
        arms[arm][seed] = r[a.field]


def pq(arm, m):
    seeds = arms[arm]
    ds = set.intersection(*[set(v) for v in seeds.values()])
    return {d: float(np.mean([seeds[s][d][m] for s in seeds])) for d in ds}


def boot(diff, B=10000):
    g = collections.defaultdict(list)
    for d, v in diff.items():
        g[group[int(d)]].append(v)
    vals = list(g.values()); sums = np.array([sum(v) for v in vals]); cnt = np.array([len(v) for v in vals])
    rng = np.random.default_rng(0)
    bs = [sums[i].sum() / cnt[i].sum() for i in (rng.integers(0, len(vals), len(vals)) for _ in range(B))]
    return sums.sum() / cnt.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rep = {"arms": {}, "contrasts": {}}
print(f"{'arm':22s} {'n':>3s} " + " ".join(f"{m:>8s}" for m in METRICS) + "  seedSD(R@15)  (best_epoch, capped, ev_gate)")
for arm in sorted(arms, key=lambda x: -np.mean(list(pq(x, "R@15").values()))):
    mean = {m: float(np.mean(list(pq(arm, m).values()))) for m in METRICS}
    sd = np.std([np.mean([q["R@15"] for q in v.values()]) for v in arms[arm].values()], ddof=1) if len(arms[arm]) > 1 else float("nan")
    rep["arms"][arm] = dict(mean=mean, seeds=len(arms[arm]), seed_sd_R15=sd, info=info.get(arm, []))
    print(f"{arm:22s} {len(arms[arm]):3d} " + " ".join(f"{mean[m]:8.4f}" for m in METRICS) + f"  {sd:10.4f}  {info.get(arm, '')}")
for c in a.contrast:
    A, Bn = c.split(":")
    res = {}
    for m in METRICS:
        x, y = pq(A, m), pq(Bn, m)
        res[m] = boot({d: x[d] - y[d] for d in x.keys() & y.keys()})
    rep["contrasts"][c] = res
    print(f"\n{A} - {Bn}: " + "  ".join(f"{m}: {e:+.4f} [{lo:+.4f},{hi:+.4f}]" for m, (e, lo, hi) in res.items()))
if a.out:
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
