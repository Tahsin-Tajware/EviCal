"""Share of benchmark-C disease-gene pairs whose gene has mouse (MP) phenotypes in INDIGENA's input (descriptive, P12).

python -m evical.p12_mp_coverage --labels <09_Q1_Enhancement/03_Benchmark_C/sealed/LABELS_C.json>
    --gene_phenotypes <05_Raw_Run_Outputs/P12_INDIGENA_Kaggle/indigena/data/gene_phenotypes.csv> --out <dir>
Reads archived files only (benchmark C was opened in P10b); no model is run. Written on 2026-10-20 to give the
coverage numbers reported in Supplement S5.14 a saved source file.
"""
from __future__ import annotations

import argparse
import csv
import json
import os


def coverage(labels, mp_genes):
    out = {}
    subsets = {"C_all": sorted(labels["positives"]), "C_novel_gene": sorted(labels["C_novel_gene"])}
    for name, qs in subsets.items():
        pairs = [(q, g) for q in qs for g in labels["positives"][q]]
        hit = sum(g in mp_genes for _, g in pairs)
        out[name] = dict(diseases=len(qs), pairs=len(pairs), pairs_gene_with_mp=hit, share=hit / len(pairs))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--gene_phenotypes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    labels = json.load(open(a.labels))
    mp = {r["Gene"].rsplit("/", 1)[-1].replace("HGNC_", "HGNC:") for r in csv.DictReader(open(a.gene_phenotypes))}
    res = dict(mp_genes=len(mp), **coverage(labels, mp))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "P12_MP_COVERAGE.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
