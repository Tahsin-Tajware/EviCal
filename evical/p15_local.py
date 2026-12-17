"""Protocol P15, local analysis of the one historical evaluation (configs/protocol_P15_historical.json).

python -m evical.p15_local --p15 <run output dir, containing p15/> --sealed <dir with LABELS_P15.json, SEAL.json> --out <dir>
Written on 2026-10-20, before any P15 result existed. Recall@15 is seed-averaged per disease; 95% CIs from the cluster
bootstrap over P15 profile groups (10,000); p-values from the two-sided cluster sign-flip permutation test (100,000).
Primary (P15_all), Holm over the two: ECP - Cardigan, ECP - ECP-core. Secondary: the same on P15_strict and
P15_novel_gene; ECP - MiGCN and ECP-GB - Cardigan on P15_all (uncorrected p); AP and MRR in the arm tables. If P15_all
has fewer than 100 diseases every result is descriptive (protocol minimum_size).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

from .p10_local import contrast, v2_means
from .p7_local import NAME, pfmt, write_table
from .p9_local import load_by_id, per_patient
from .q1_common import boot, holm

V1, V2, CARD, MIGCN = "ECP-GBDT", "C3_genebio_aug_rank", "Cardigan", "MiGCN-ID"
ORDER = ("C3_genebio_aug_rank", "ECP-GBDT", "ECP-linear", "Cardigan", "MiGCN-ID", "RWR", "DD-vote+PPI", "DD-vote",
         "Learned-fusion", "Resnik-BMA", "Phenotype-match", "Popularity")
PAPER = {"ECP-GBDT": "ECP-core", "ECP-linear": "ECP-core (linear ranker)", "C3_genebio_aug_rank": "ECP-GB",
         "Cardigan": "Cardigan (adapted)", "MiGCN-ID": "MiGCN"}


def lab(arm, x):
    return "ECP" if arm == x else PAPER.get(arm, NAME.get(arm, arm))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--p15", required=True); ap.add_argument("--sealed", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000)
    ap.add_argument("--name", default="P15", help="P15 or P15b (heading and file names only)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    seal = json.load(open(os.path.join(a.sealed, "SEAL.json")))
    lp = os.path.join(a.sealed, "LABELS_P15.json")
    assert hashlib.sha256(open(lp, "rb").read()).hexdigest() == seal["labels_sha256"], "LABELS_P15.json differs from SEAL.json"
    labels = json.load(open(lp))
    d = os.path.join(a.p15, "p15")
    arms, meta = load_by_id(d)
    X = json.load(open(os.path.join(a.p15, "FROZEN_ECPX_used.json")))["candidate"]
    group = {p: m["group"] for p, m in meta.items()}
    sets = {"P15_all": set(meta), "P15_strict": {p for p, m in meta.items() if m.get("query_set") == "P15_strict"},
            "P15_novel_gene": set(labels["P15_novel_gene"]) & set(meta)}
    descriptive = len(sets["P15_all"]) < 100
    pfile = "protocol_P15_historical.json" if a.name == "P15" else "protocol_P15b_historical_current_profiles.json"
    readme = [f"# {a.name} local analysis: historical validation (knowledge of October 2019)", "",
              f"Protocol `configs/{pfile}`. Every model was rebuilt from the 2019 training diseases with "
              f"its frozen recipe (ECP = `{X}`). Recall@15 seed-averaged per disease; 95% CIs from the cluster bootstrap over "
              f"P15 profile groups (10,000); cluster sign-flip permutation ({a.perm:,}).", "",
              "Diseases: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + ".",
              "Sealed-set counts: " + ", ".join(f"{k} {v}" for k, v in seal["counts"].items() if k.startswith(("eval_", "excl_", "training_", "P15_"))) + ".",
              ""]
    if descriptive:
        readme += ["**Fewer than 100 diseases: every result below is descriptive (protocol minimum_size).**", ""]
    fam = [(X, CARD), (X, V1)]
    summary = {"candidate": X, "n": {k: len(v) for k, v in sets.items()}, "descriptive_only": descriptive}
    for sname, ids in sets.items():
        rows, praw, res = [], {}, []
        for x, y in fam + ([(X, MIGCN), (V2, CARD)] if sname == "P15_all" else []):
            if x in arms and y in arms:
                n, e, lo, hi, p = contrast(arms, x, y, ids, group, a.perm)
                res.append((x, y, n, e, lo, hi, p))
                if (x, y) in fam:
                    praw[(x, y)] = p
        hp = holm(praw) if praw else {}
        role = ("descriptive" if descriptive else "primary (P15, Holm over two)") if sname == "P15_all" else "secondary (pre-specified subset)"
        for x, y, n, e, lo, hi, p in res:
            r = role if (x, y) in fam else "secondary"
            rows.append([r, f"{lab(x, X)} - {lab(y, X)}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(p, a.perm),
                         pfmt(hp[(x, y)], a.perm) if (x, y) in hp else "-"])
            summary.setdefault("contrasts", []).append(dict(set=sname, a=x, b=y, n=n, delta=e, lo=lo, hi=hi, p=p, holm=hp.get((x, y))))
        md = write_table(os.path.join(a.out, f"contrasts_{sname}"),
                         ["Role", f"Comparison ({sname}, R@15)", "n", "Delta [95% cluster-bootstrap CI]", "cluster permutation p", "Holm p"],
                         rows, "Holm is applied within each subset's pre-specified pair. A null result means these data did not "
                               "establish a difference.")
        readme += [f"## Contrasts on {sname}", "", md, ""]
        trows = []
        qm = json.load(open(os.path.join(d, "META_queries.json")))
        for arm in [x for x in (X,) + ORDER if x in arms]:
            v = per_patient(arms, arm, ids)
            if not v:
                continue
            e, lo, hi = boot(v, group)
            m = v2_means(d, arm, ids, qm)
            trows.append([lab(arm, X), len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]", f"{m['AP']:.4f}", f"{m['RR']:.4f}"])
            summary.setdefault("arms", []).append(dict(set=sname, arm=arm, n=len(v), r15=e, lo=lo, hi=hi, ap=m["AP"], mrr=m["RR"]))
        trows.sort(key=lambda r: -float(r[3]))
        md = write_table(os.path.join(a.out, f"table_{sname}"), ["Method", "n", "seeds", "R@15", "95% CI", "AP (corrected)", "MRR (corrected)"],
                         trows, "P15: genes first published from 2020 on for diseases whose gene was unknown in October 2019.")
        readme += [f"## All arms on {sname}", "", md, ""]
    # per-disease ranks (descriptive): mean rank of the true gene among 19,298, averaged over seeds
    queries = {x["id"]: x for x in json.load(open(os.path.join(a.sealed, "QUERIES_P15.json")))}
    idx = {v["query_id"]: k for k, v in json.load(open(os.path.join(d, "META_queries.json"))).items()}
    show = [x for x in (X, V2, V1, CARD, MIGCN, "RWR", "Phenotype-match") if x in arms]
    rk = {}
    for arm in show:
        files = sorted(f for f in os.listdir(d) if f.endswith(".json") and (f == arm + ".json" or (f.startswith(arm + "_s") and f[len(arm) + 2:-5].isdigit())))
        per = [json.load(open(os.path.join(d, f)))["per_query"] for f in files]
        rk[arm] = {q: float(sum(p[idx[q]]["mean_rank"] for p in per) / len(per)) for q in idx}
    drows = [[q, queries[q]["name"], ", ".join(labels["positives"][q]), "yes" if queries[q]["strict"] else "no"] +
             [f"{rk[arm][q]:,.0f}" for arm in show] for q in sorted(idx)]
    md = write_table(os.path.join(a.out, "table_P15_diseases"), ["Disease", "Name", "Gene (HGNC)", "P15_strict"] + [lab(x, X) for x in show],
                     drows, "Mean rank of the true gene among 19,298 (seed-averaged); descriptive.")
    readme += ["## Every P15 disease (descriptive)", "", md, ""]
    summary["disease_ranks"] = {lab(arm, X): rk[arm] for arm in show}
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P15_local.json"), "w"), indent=1, default=float)
    open(os.path.join(a.out, "README_P15_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
