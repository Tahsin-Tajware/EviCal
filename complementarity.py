"""Complementarity of MiGCN-R and path-evidence scorers on validation (diagnostic, not a model).

Per query, scores are converted to within-query percentiles; fused = (1-w)*migcn + w*evidence.
w = 0.5 is fixed a priori; the w-grid row is an ORACLE upper bound (tuned on validation).
Also reports overlap of top-15 hits between the two models.
python complementarity.py --runs runs/dev --arm migcn_test_none --baselines runs/baselines --evidence RWR_test
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import rankdata

from evical import data as D
from evical.metrics import evaluate


def pct(S):
    return np.vstack([rankdata(r) / r.size for r in S])


ap = argparse.ArgumentParser()
ap.add_argument("--runs"); ap.add_argument("--arm"); ap.add_argument("--baselines"); ap.add_argument("--evidence")
ap.add_argument("--split", default="../02_Audit_MiGCN/evidence/inner_split_v1")
a = ap.parse_args()
summ = D.load_split_summary(a.split)
grid = [0, 0.25, 0.5, 0.75, 1.0]
res = {w: [] for w in grid}
both, only_m, only_e, none_ = 0, 0, 0, 0
for p in sorted(glob.glob(os.path.join(a.runs, f"{a.arm}_f*_s*_valscores.npz"))):
    f = int(p.split("_f")[-1].split("_")[0])
    fold = D.load_fold(a.split, f, summ)
    m = np.load(p); e = np.load(os.path.join(a.baselines, f"{a.evidence}_f{f}_valscores.npz"))
    assert (m["queries"] == e["queries"]).all()
    Pm, Pe = pct(m["scores"]), pct(e["scores"])
    for w in grid:
        res[w].append(evaluate((1 - w) * Pm + w * Pe, fold.queries, fold.train_pos, fold.val_pos)["mean"])
    rm = evaluate(m["scores"], fold.queries, fold.train_pos, fold.val_pos)["per_query"]
    re_ = evaluate(e["scores"], fold.queries, fold.train_pos, fold.val_pos)["per_query"]
    for d in rm:
        hm, he = rm[d]["R@15"] > 0.5, re_[d]["R@15"] > 0.5
        both += hm and he; only_m += hm and not he; only_e += he and not hm; none_ += not (hm or he)
print(f"{'w(evidence)':>12s} {'R@15':>8s} {'AUROC':>8s} {'MRR':>8s} {'NDCG@15':>8s}  cells={len(res[0])}")
for w in grid:
    mm = {k: np.mean([r[k] for r in res[w]]) for k in ("R@15", "AUROC", "MRR", "NDCG@15")}
    print(f"{w:12.2f} {mm['R@15']:8.4f} {mm['AUROC']:8.4f} {mm['MRR']:8.4f} {mm['NDCG@15']:8.4f}")
tot = both + only_m + only_e + none_
print(f"top-15 hit overlap (query-cells): both={both/tot:.3f} only_migcn={only_m/tot:.3f} "
      f"only_evidence={only_e/tot:.3f} neither={none_/tot:.3f}")
