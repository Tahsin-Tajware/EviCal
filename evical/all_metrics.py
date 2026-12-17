"""Every metric of every arm on benchmark C, from the archived P10 final results (descriptive; no new run).

python -m evical.all_metrics --benchC <05_Raw_Run_Outputs/P10_Final_Kaggle/final/p10c/benchC> --out <dir>
Recall@1/5/10/15/50, NDCG@15, AUROC and the median rank of the true gene come from the per-query records of each arm;
AP and MRR are the corrected tie-aware values (v2metrics, protocol P7). Trained arms are averaged over their seeds per
disease before the mean over diseases. Recall@15 remains the pre-specified primary metric (P10b); this table only adds
the others, for completeness.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

import numpy as np

LABEL = {"X4": "EviCal", "C3_genebio_aug_rank": "EviCal stage 2", "ECP-GBDT": "EviCal stage 1", "ECP-linear": "EviCal stage 1 (linear ranker)",
         "Learned-fusion": "Learned linear fusion", "DD-vote+PPI": "DD-vote + PPI", "DD-vote": "DD-vote",
         "IDLP": "IDLP (adapted)", "RWR": "RWR", "Cardigan": "Cardigan (adapted)", "Resnik-BMA": "Resnik phenotype match",
         "Phenotype-match": "Phenotype cosine", "MiGCN-ID": "MiGCN", "Popularity": "Popularity"}
MAIN = ("R@1", "R@5", "R@10", "R@15", "R@50", "NDCG@15", "AUROC")


def arms_of(d):
    by = collections.defaultdict(list)
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r"(.+?)(?:_s(\d{4}))?\.json", f)
        if m and m.group(1) in LABEL:
            by[m.group(1)].append(f)
    return by


def table(d):
    rows = []
    for arm, files in arms_of(d).items():
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for f in files:
            for q, v in json.load(open(os.path.join(d, f)))["per_query"].items():
                for k in MAIN:
                    per[q][k].append(v[k])
                per[q]["rank"].append(v["mean_rank"])
            vf = os.path.join(d, "v2metrics", f)
            if os.path.exists(vf):
                for q, v in json.load(open(vf))["per_query"].items():
                    per[q]["AP"].append(v["AP"]); per[q]["MRR"].append(v["RR"])
        qs = sorted(per)
        mean = lambda k: float(np.mean([np.mean(per[q][k]) for q in qs])) if all(per[q][k] for q in qs) else float("nan")
        rows.append(dict(arm=arm, label=LABEL[arm], seeds=len(files), n=len(qs), **{k: mean(k) for k in MAIN + ("AP", "MRR")},
                         median_rank=float(np.median([np.mean(per[q]["rank"]) for q in qs]))))
    return sorted(rows, key=lambda r: -r["R@15"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchC", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = table(a.benchC)
    got = {r["arm"]: round(r["R@15"], 3) for r in rows}
    assert got["X4"] == 0.242 and got["Cardigan"] == 0.190 and got["ECP-GBDT"] == 0.189, got   # = the reported values
    f3 = lambda x: "–" if x != x else f"{x:.3f}"
    head = ["Method", "Seeds", "R@1", "R@5", "R@10", "R@15", "R@50", "NDCG@15", "AP", "MRR", "AUROC", "Median rank"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([r["label"], str(r["seeds"])] + [f3(r[k]) for k in ("R@1", "R@5", "R@10", "R@15", "R@50",
                     "NDCG@15", "AP", "MRR", "AUROC")] + [f"{r['median_rank']:,.0f}"]) + " |")
    note = ("Benchmark C, all 2,034 diseases; archived P10 final results (descriptive). Trained arms averaged over seeds per "
            "disease. AP and MRR: corrected tie-aware values; '–' = not written by that arm. Median rank: median over diseases "
            "of the mean rank of the disease's true genes among 19,298. Recall@15 is the pre-specified primary metric.")
    md = "\n".join(lines) + "\n\n" + note + "\n"
    open(os.path.join(a.out, "table_benchC_all_metrics.md"), "w", encoding="utf-8").write(md)
    json.dump(rows, open(os.path.join(a.out, "table_benchC_all_metrics.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
