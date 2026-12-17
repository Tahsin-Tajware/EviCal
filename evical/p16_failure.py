"""Protocol P16 (configs/protocol_P16_failure_analysis.json): where the final ECP fails on benchmark C (descriptive), and
the compute cost of the methods. Only reads archived files; light enough for a PC (the PPI file is streamed).

python -m evical.p16_failure --pkg <migcn_p10final_kaggle.zip> --p10c <P10 final p10c dir> --sealed <benchmark C sealed dir>
       --runs <05_Raw_Run_Outputs> --out <dir>
Pool: benchmark-C diseases with one gene. Gene properties (mouse phenotypes, BioGRID partners with >= 2 publications)
come from the framework files inside the P10 final package; Recall@15 per disease from the archived per-query results.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import zipfile

import numpy as np

from .p14_select import ranks
from .p7_local import write_table
from .p9_local import load_by_id, per_patient
from .q1_common import boot

FW = "migcn_q1_kaggle/fw/"
ARMS = (("X4", "ECP"), ("C3_genebio_aug_rank", "ECP-GB"), ("ECP-GBDT", "ECP-core"), ("Cardigan", "Cardigan"),
        ("MiGCN-ID", "MiGCN"), ("Phenotype-match", "Phenotype cosine"))


def gene_properties(pkg, genes):
    """has_mouse (an MGI record whose MP term is projected) and BioGRID partners with >= 2 publications, for `genes`."""
    z = zipfile.ZipFile(pkg)
    proj = set(json.loads(z.read(FW + "Phase4_Protocol/derived/phenotype_projection.json")))
    universe = set(json.loads(z.read(FW + "Phase4_Data_Gate/derived/candidate_gene_universe.json")))
    mouse = set()
    for line in io.TextIOWrapper(z.open(FW + "Phase4_Protocol/derived/mouse_records.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["gene"] in genes and r["term"] in proj:
            mouse.add(r["gene"])
    pubs = collections.defaultdict(set)
    for line in io.TextIOWrapper(z.open(FW + "Phase4_Protocol/derived/ppi_records.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        a, b = r["gene_a"], r["gene_b"]
        if a == b or a not in universe or b not in universe or (a not in genes and b not in genes):
            continue
        pubs[(min(a, b), max(a, b))].update(r.get("pmids") or ())
    deg = collections.Counter()
    for (a, b), p in pubs.items():
        if len(p) >= 2:
            deg[a] += 1; deg[b] += 1
    return {g: dict(has_mouse=g in mouse, ppi=deg.get(g, 0)) for g in genes}


def ppi_bin(n):
    return "0" if n == 0 else "1-5" if n <= 5 else "6-20" if n <= 20 else ">20"


def term_bin(n):
    return "1-5" if n <= 5 else "6-10" if n <= 10 else "11-20" if n <= 20 else ">20"


ORDER = {"gene novelty": ["known", "new"], "mouse phenotypes": ["yes", "no"], "protein interactions": ["0", "1-5", "6-20", ">20"],
         "phenotype profile size": ["1-5", "6-10", "11-20", ">20"], "relation to Benchmark B": ["C_strict", "related"],
         "taxonomy": ["known gene, mouse data", "known gene, no mouse data", "new gene, mouse data", "new gene, no mouse data"]}


def compute_cost(runs):
    """Wall-clock minutes from the archived run records (Kaggle T4 machine type, Xeon 2.00 GHz)."""
    s10 = json.load(open(os.path.join(runs, "P10_Final_Kaggle", "final", "p10c", "STATUS.json")))
    r1 = json.load(open(os.path.join(runs, "P10_Final_Kaggle", "run1_idlp_oom", "p10c", "STATUS.json")))
    m = lambda s, k: s[k]["minutes"]
    return [["non-neural baselines (popularity, phenotype cosine, Resnik, DD-vote, RWR, fusion)", "1", f"{m(s10, 'baselines'):.1f}", "CPU", "P10 final, all together"],
            ["ECP-core", "3", f"{m(s10, 'ecp'):.1f}", "CPU", "features, training and scoring"],
            ["ECP-GB", "3", f"{m(s10, 'ecpv2'):.1f}", "CPU", "features, training and scoring"],
            ["ECP (final)", "3", f"{m(s10, 'ecpx'):.1f}", "CPU (diffusion LU in float64)", "features, training and scoring"],
            ["Cardigan (adapted)", "1", f"< {m(r1, 'cardigan_idlp'):.1f}", "GPU", "run 1: Cardigan finished before IDLP failed"],
            ["IDLP (adapted)", "1", f"{m(s10, 'cardigan_idlp'):.1f}", "CPU", "GPU out of memory (incident 21)"],
            ["MiGCN", "3", f"{m(s10, 'migcn'):.1f}", "GPU", "45 epochs per seed"],
            ["INDIGENA", "1", "about 330 + 60", "GPU", "training to early stop (epoch 390) + scoring (P12; from file times)"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("pkg", "p10c", "sealed", "runs", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lab = json.load(open(os.path.join(a.sealed, "LABELS_C.json")))
    pos, novel = lab["positives"], set(lab["C_novel_gene"])
    queries = {q["id"]: q for q in json.load(open(os.path.join(a.sealed, "QUERIES_C.json")))}
    pool = sorted(d for d, g in pos.items() if len(g) == 1)
    props = gene_properties(a.pkg, {pos[d][0] for d in pool})
    bench = os.path.join(a.p10c, "benchC")
    arms, meta = load_by_id(bench)
    group = {p: m["group"] for p, m in meta.items()}
    z = np.load(os.path.join(bench, "X4_s2022_top100.npz"), allow_pickle=False)
    zz = zipfile.ZipFile(a.pkg)
    universe = json.loads(zz.read(FW + "Phase4_Data_Gate/derived/candidate_gene_universe.json"))
    idx_meta = json.load(open(os.path.join(bench, "META_queries.json")))          # B index -> query entry
    row_of = {idx_meta[str(int(q))]["query_id"]: r for r, q in enumerate(z["queries"])}
    rk = ranks(pool, pos, row_of, z["top"], {g: i for i, g in enumerate(universe)})
    level = {}
    for d in pool:
        g = pos[d][0]; p = props[g]
        nov = "new" if d in novel else "known"
        mo = "yes" if p["has_mouse"] else "no"
        level[d] = {"gene novelty": nov, "mouse phenotypes": mo, "protein interactions": ppi_bin(p["ppi"]),
                    "phenotype profile size": term_bin(len(queries[d]["terms"])),
                    "relation to Benchmark B": "C_strict" if queries[d]["strict"] else "related",
                    "taxonomy": f"{nov} gene, {'mouse data' if mo == 'yes' else 'no mouse data'}"}
    fails = {d for d in pool if rk[d] is None}
    report = ["# P16: failure analysis of the final ECP on benchmark C (descriptive)", "",
              f"Pool: {len(pool):,} benchmark-C diseases with one gene; ECP (seed 2022) misses the gene's top 100 for "
              f"{len(fails):,} ({100 * len(fails) / len(pool):.1f}%). Recall@15 seed-averaged; 95% CI from the cluster bootstrap.", ""]
    summary = {"pool": len(pool), "ecp_failures": len(fails), "strata": {}}
    for strat, levels in ORDER.items():
        rows = []
        for lv in levels:
            ids = {d for d in pool if level[d][strat] == lv}
            if not ids:
                continue
            vals = {}
            for arm, name in ARMS:
                if arm in arms:
                    v = per_patient(arms, arm, ids)
                    vals[name] = (float(np.mean(list(v.values()))), *boot(v, group)[1:]) if v else (float("nan"),) * 3
            row = [lv, len(ids), f"{100 * len(ids) / len(pool):.1f}%", f"{100 * len(ids & fails) / max(len(fails), 1):.1f}%"]
            row += [f"{vals['ECP'][0]:.3f} [{vals['ECP'][1]:.3f}, {vals['ECP'][2]:.3f}]"]
            row += [f"{vals[n][0]:.3f}" for _, n in ARMS[1:] if n in vals]
            rows.append(row)
            summary["strata"].setdefault(strat, {})[lv] = dict(n=len(ids), ecp_failures=len(ids & fails),
                                                                r15={n: v[0] for n, v in vals.items()})
        md = write_table(os.path.join(a.out, "table_" + strat.replace(" ", "_")),
                         [strat, "diseases", "share of pool", "share of ECP's failures", "ECP R@15 [95% CI]"] + [n for _, n in ARMS[1:]],
                         rows, "Descriptive (post hoc, protocol P16); benchmark C was opened in P10b.")
        report += [f"## {strat}", "", md, ""]
    md = write_table(os.path.join(a.out, "compute_cost"), ["Method", "seeds", "minutes on benchmark C (2,034 diseases)", "device", "note"],
                     compute_cost(a.runs), "Kaggle T4 machine type (Xeon 2.00 GHz, 4 CPU cores, Tesla T4); wall-clock, from the run records.")
    report += ["## Compute cost", "", md, ""]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P16.json"), "w"), indent=1)
    open(os.path.join(a.out, "README_P16.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
