"""Protocol P14, local part: the explained cases (Kaggle) with the ranks the other models gave the true gene, as a report.

python -m evical.p14_local --runs ../05_Raw_Run_Outputs --p14 <P14 Kaggle output dir> --cases <CASES_P14_A.json>
       --out <dir>
Other models' ranks come from their archived top-100 lists (seed 2022 where seeded); a gene outside the list is
reported as '>100'. Every selected case is reported, in the protocol's drawing order. Only reads files.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

COMPARE = {                                      # stage -> [(label, folder under --runs, arm file stem)]
    "benchC": [("ECP-GB", "P10_Final_Kaggle/final/p10c/benchC", "C3_genebio_aug_rank_s2022"),
               ("ECP-core", "P10_Final_Kaggle/final/p10c/benchC", "ECP-GBDT_s2022"),
               ("Cardigan", "P10_Final_Kaggle/final/p10c/benchC", "Cardigan_s2022"),
               ("MiGCN", "P10_Final_Kaggle/final/p10c/benchC", "MiGCN-ID_s2022")],
    "temporal": [("ECP-GB", "P5_ECPv2/p5/eval/temporal", "C3_genebio_aug_rank_s2022"),
                 ("ECP-core", "P5_ECPv2/q1/temporal", "ECP-GBDT_s2022"),
                 ("Cardigan", "P8_Baselines_Kaggle/p8/temporal", "Cardigan_s2022"),
                 ("MiGCN", "P5_ECPv2/q1/temporal", "MiGCN-ID_s2022")],
}


def top_lists(folder, stem):
    """query id -> top-100 gene indices of one archived arm."""
    meta = json.load(open(os.path.join(folder, "META_queries.json")))
    z = np.load(os.path.join(folder, stem + "_top100.npz"), allow_pickle=False)
    return {meta[str(int(q))]["query_id"]: z["top"][i] for i, q in enumerate(z["queries"])}


def rank_in(top, g):
    hit = np.nonzero(top == g)[0] if top is not None else []
    return int(hit[0]) + 1 if len(hit) else None


def fmt(r):
    return ">100" if r is None else str(r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("runs", "p14", "cases", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(a.cases))
    order = {c["id"]: (i, c) for i, c in enumerate(sel["cases"])}
    lines = ["# P14 case studies (descriptive)", "",
             f"Pool: {sel['pool']:,} benchmark-C diseases with one gene. Strata by ECP's rank (seed 2022): "
             + "; ".join(f"{s} {v['n']:,} ({100 * v['share']:.1f}%)" for s, v in sel["strata"].items())
             + ". Cases drawn by the fixed rule of protocol P14 (seed 20261019); none was replaced.", ""]
    summary = {"strata": sel["strata"], "cases": []}
    for stage in ("benchC", "temporal"):
        p = os.path.join(a.p14, f"CASES_{stage}.json")
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        tops = {lab: top_lists(os.path.join(a.runs, folder), stem) for lab, folder, stem in COMPARE[stage]}
        cases = sorted(res["cases"], key=lambda r: order.get(r["query"], (999, None))[0])
        head = "benchmark C" if stage == "benchC" else "temporal set: every disease first published in 2025 or later"
        lines += [f"## {head}", ""]
        if stage == "temporal":
            lines += [f"Rule: {res['info'].get('rule', '')}; diseases: {len(cases)}.", ""]
        rows = []
        for r in cases:
            tg = r["true_genes"][0]
            others = {lab: rank_in(t.get(r["query"]), tg["index"]) for lab, t in tops.items()}
            meta_c = order.get(r["query"], (None, {}))[1] or {}
            role = (meta_c.get("stratum", "") + (" (novel gene)" if meta_c.get("role") == "novel_gene" else "")) or "recent"
            rows.append(f"| {r['query']} | {r['title'][:60]} | {role} | {tg['gene']} | {tg['rank']:,} | "
                        + " | ".join(fmt(others[lab]) for lab, _, _ in COMPARE[stage])
                        + f" | {'yes' if r['integrity']['r15_equal'] and r['integrity']['top100_equal'] else 'NO'} |")
            fam = r["contributions"][0]["families"]
            lead = ", ".join(f"{k} {v:+.2f}" for k, v in list(fam.items())[:3])
            near = r["nearest_by_hpo_cosine"][0]
            summary["cases"].append(dict(stage=stage, query=r["query"], title=r["title"], role=role, gene=tg["gene"],
                                         ecp_rank=tg["rank"], others=others, has_mouse=tg["has_mouse"],
                                         ppi_degree=tg["ppi_degree"], lead_families=lead, top10=r["top10"],
                                         nearest=near, integrity=r["integrity"]))
        lines += ["| Disease | Name | Case | True gene | ECP | " + " | ".join(lab for lab, _, _ in COMPARE[stage]) + " | Reproduced |",
                  "|---" * (6 + len(COMPARE[stage])) + "|"] + rows + [""]
        for r in cases:
            tg = r["true_genes"][0]
            c0 = r["contributions"][0]
            lines += [f"### {r['query']} {r['title']}", "",
                      f"- HPO terms: {r['n_terms']}; most specific: " + "; ".join(t['name'] or t['id'] for t in r["top_terms"]),
                      f"- True gene {tg['gene']}: ECP rank {tg['rank']:,}; mouse phenotypes: {'yes' if tg['has_mouse'] else 'no'}; "
                      f"PPI partners: {tg['ppi_degree']}",
                      f"- ECP's top 10: " + ", ".join(r["top10"]),
                      "- Evidence for the true gene (contribution to the ranking score by family): "
                      + ", ".join(f"{k} {v:+.3f}" for k, v in c0["families"].items()),
                      "- Largest single features: " + ", ".join(f"{f['feature']} = {f['value']:.3g} ({f['contribution']:+.3f})" for f in c0["top_features"]),
                      "- Nearest training diseases (HPO cosine): " + "; ".join(
                          f"{n['title'] or n['disease']} ({n['similarity']:.2f}; genes {', '.join(n['genes'][:4])}{'; carries the true gene' if n['carries_true_gene'] else ''})"
                          for n in r["nearest_by_hpo_cosine"]),
                      "- Nearest training diseases (semantic): " + "; ".join(
                          f"{n['title'] or n['disease']} ({n['similarity']:.2f}{'; carries the true gene' if n['carries_true_gene'] else ''})"
                          for n in r["nearest_by_semantic"]), ""]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P14_cases.json"), "w"), indent=1, default=str)
    open(os.path.join(a.out, "README_P14_cases.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
