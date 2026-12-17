"""Protocol P10b, local analysis of the one benchmark-C evaluation (configs/protocol_P10b_ecpx.json).

python -m evical.p10_local --p10c <final output dir, containing benchC/> --benchC <sealed dir> --out <dir>
Written on 2026-10-17, before any ECP-X or benchmark-C result existed. Recall@15 is seed-averaged per disease; 95% CIs
from the cluster bootstrap over benchmark-C profile groups (10,000); p-values from the cluster sign-flip permutation
test (100,000). Primary (C_all), Holm over the family: ECP-X - Cardigan, ECP-X - ECP v1, ECP-v2 - Cardigan; if ECP-X
was not adopted: ECP-v2 - Cardigan and ECP v1 - Cardigan. Secondary: the same contrasts on C_strict and C_novel_gene,
ECP-X - MiGCN on C_all, tie-aware AP and MRR. Descriptive: every arm on every subset.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .p7_local import NAME, perm_test, pfmt, write_table
from .p9_local import load_by_id, per_patient
from .q1_common import boot, holm

V1, V2, CARD, MIGCN = "ECP-GBDT", "C3_genebio_aug_rank", "Cardigan", "MiGCN-ID"
ORDER = ("C3_genebio_aug_rank", "ECP-GBDT", "ECP-linear", "Cardigan", "IDLP", "MiGCN-ID", "RWR", "DD-vote+PPI", "DD-vote",
         "Learned-fusion", "Resnik-BMA", "Phenotype-match", "Popularity")


def lab(arm, x):
    return "ECP-X" if arm == x else {"Cardigan": "Cardigan (adapted)", "IDLP": "IDLP (adapted)"}.get(arm, NAME.get(arm, arm))


def contrast(arms, a, b, ids, group, B):
    x, y = per_patient(arms, a, ids), per_patient(arms, b, ids)
    diff = {p: x[p] - y[p] for p in x.keys() & y.keys()}
    e, lo, hi = boot(diff, group)
    return len(diff), e, lo, hi, perm_test(diff, group, B=B)


def v2_means(d, arm, ids, meta):
    """Seed-averaged tie-aware AP and MRR over the given disease ids (v2metrics files of the final run)."""
    vd = os.path.join(d, "v2metrics")
    idx = {v["query_id"]: k for k, v in meta.items()}
    vals = {"AP": [], "RR": []}
    for f in sorted(os.listdir(vd)) if os.path.isdir(vd) else []:
        if f.startswith(arm + "_s") and f[len(arm) + 2:-5].isdigit():
            per = json.load(open(os.path.join(vd, f)))["per_query"]
            rows = [per[idx[i]] for i in ids if idx.get(i) in per]
            for k in vals:
                vals[k].append(float(np.mean([r[k] for r in rows])) if rows else np.nan)
    return {k: float(np.mean(v)) if v else np.nan for k, v in vals.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--p10c", required=True); ap.add_argument("--benchC", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = os.path.join(a.p10c, "benchC")
    arms, meta = load_by_id(d)
    fz = json.load(open(os.path.join(a.p10c, "FROZEN_ECPX_used.json")))
    X = fz.get("candidate")
    labels = json.load(open(os.path.join(a.benchC, "LABELS_C.json")))
    group = {p: m["group"] for p, m in meta.items()}
    sets = {"C_all": set(meta), "C_strict": {p for p, m in meta.items() if m.get("query_set") == "C_strict"},
            "C_novel_gene": set(labels["C_novel_gene"]) & set(meta)}
    readme = ["# P10 local analysis: the one evaluation on benchmark C", "",
              "Protocols `configs/protocol_P10a_benchmarkC.json` (benchmark) and `protocol_P10b_ecpx.json` (models, analysis). "
              f"ECP-X = frozen candidate `{X}`." if X else "ECP-X was not adopted (selection rule); no ECP-X arm.",
              "Deployment setting: models built from all Benchmark B associations. Recall@15 seed-averaged per disease; 95% CIs "
              f"from the cluster bootstrap over benchmark-C profile groups (10,000); cluster sign-flip permutation ({a.perm:,}).", "",
              "Diseases: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), ""]
    fam = [(X, CARD), (X, V1), (V2, CARD)] if X else [(V2, CARD), (V1, CARD)]
    summary = {"candidate": X, "n": {k: len(v) for k, v in sets.items()}}
    for sname, ids in sets.items():
        rows, praw, res = [], {}, []
        for x, y in fam + ([(X, MIGCN)] if X and sname == "C_all" else []):
            if x in arms and y in arms:
                n, e, lo, hi, p = contrast(arms, x, y, ids, group, a.perm)
                res.append((x, y, n, e, lo, hi, p))
                if (x, y) in fam:
                    praw[(x, y)] = p
        hp = holm(praw) if praw else {}
        role = "primary (P10b, Holm over the family)" if sname == "C_all" else "secondary (pre-specified subset)"
        for x, y, n, e, lo, hi, p in res:
            r = role if (x, y) in fam else "secondary"
            rows.append([r, f"{lab(x, X)} - {lab(y, X)}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(p, a.perm),
                         pfmt(hp[(x, y)], a.perm) if (x, y) in hp else "-"])
            summary.setdefault("contrasts", []).append(dict(set=sname, a=x, b=y, n=n, delta=e, lo=lo, hi=hi, p=p, holm=hp.get((x, y))))
        md = write_table(os.path.join(a.out, f"contrasts_{sname}"),
                         ["Role", f"Comparison ({sname}, R@15)", "n", "Delta [95% cluster-bootstrap CI]", "cluster permutation p", "Holm p"],
                         rows, "Holm is applied within each subset's pre-specified family. A null result means these data did "
                               "not establish a difference.")
        readme += [f"## Contrasts on {sname}", "", md, ""]
        trows = []
        for arm in [x for x in ((X,) if X else ()) + ORDER if x in arms]:
            v = per_patient(arms, arm, ids)
            if not v:
                continue
            e, lo, hi = boot(v, group)
            m = v2_means(d, arm, ids, json.load(open(os.path.join(d, "META_queries.json"))))
            trows.append([lab(arm, X), len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]", f"{m['AP']:.4f}", f"{m['RR']:.4f}"])
        trows.sort(key=lambda r: -float(r[3]))
        md = write_table(os.path.join(a.out, f"table_{sname}"), ["Method", "n", "seeds", "R@15", "95% CI", "AP (corrected)", "MRR (corrected)"],
                         trows, "Benchmark C: Orphanet's assessed disease-causing genes for diseases outside Benchmark B.")
        readme += [f"## All arms on {sname}", "", md, ""]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P10_local.json"), "w"), indent=1, default=float)
    open(os.path.join(a.out, "README_P10_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
