"""Export Benchmark B in the plain-file format of leakage_audit.py (and of the planned release).

python -m evical.export_benchmark --fw <final_workspace> --out <dir>
Writes diseases.tsv (disease_id, split, profile_group, hpo_terms, title) and pairs.tsv (disease_id, gene_id, gene_symbol,
support_pmids) from the Phase-4 derived files (light files only: no PPI or mouse records).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    D = os.path.join(a.fw, "Phase4_Protocol", "derived"); G = os.path.join(a.fw, "Phase4_Data_Gate")
    assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    genes = set(json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json"))))
    hp = collections.defaultdict(set)
    for line in open(os.path.join(G, "derived", "disease_phenotype_evidence.jsonl")):
        r = json.loads(line)
        if r["disease"] in assign:
            hp[r["disease"]].add(r["term"])
    title, symbol = {}, {}
    with open(os.path.join(G, "raw", "gencc.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            title.setdefault(r["disease_curie"], r["disease_title"])
    with open(os.path.join(G, "raw", "hgnc.tsv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            symbol[r["hgnc_id"]] = r["symbol"]
    with open(os.path.join(a.out, "diseases.tsv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["disease_id", "split", "profile_group", "hpo_terms", "title"])
        for d in sorted(assign):
            w.writerow([d, assign[d]["split"], assign[d]["profile_group"], ";".join(sorted(hp[d])), title.get(d, "")])
    n = 0
    with open(os.path.join(a.out, "pairs.tsv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["disease_id", "gene_id", "gene_symbol", "support_pmids"])
        for r in sorted(json.load(open(os.path.join(D, "cohort.json"))), key=lambda r: (r["disease"], r["gene"])):
            if r["disease"] in assign and r["gene"] in genes:
                pm = sorted({p for s in r.get("supports", []) for p in (s.get("pmids") or [])})
                w.writerow([r["disease"], r["gene"], symbol.get(r["gene"], ""), ";".join(pm)]); n += 1
    print(len(assign), "diseases,", n, "pairs ->", a.out)


if __name__ == "__main__":
    main()
