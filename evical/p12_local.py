"""Protocol P12 (exploratory), local analysis: INDIGENA on benchmark C against the frozen P10 arms.

python -m evical.p12_local --p10c <P10 final p10c dir> --p12 <P12 output dir> --benchC <sealed dir> --out <dir>
Contrasts on C_all, C_strict and C_novel_gene, Holm over the two per subset: ECP (final; run name ECP-X) - INDIGENA and
ECP-core (run name ECP v1) - INDIGENA. Same statistics as p10_local (seed-averaged Recall@15 per disease, cluster
bootstrap over profile groups, cluster sign-flip permutation). Arms are joined by disease id.
"""
from __future__ import annotations

import argparse
import json
import os

from .p10_local import V1, V2, CARD, v2_means
from .p7_local import perm_test, pfmt, write_table
from .p9_local import load_by_id, per_patient
from .q1_common import boot, holm

IND = "INDIGENA"
NAMES = {"X4": "ECP (final)", V1: "ECP-core", V2: "ECP-GB", CARD: "Cardigan (adapted)", "IDLP": "IDLP (adapted)",
         "MiGCN-ID": "MiGCN", IND: "INDIGENA (adapted)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("p10c", "p12", "benchC", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--perm", type=int, default=100000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d10, d12 = os.path.join(a.p10c, "benchC"), os.path.join(a.p12, "benchC")
    arms, meta = load_by_id(d10)
    a12, m12 = load_by_id(d12)
    # the score file is INDIGENA_s0.json and arm_seed splits only four-digit seeds, so its arm field reads INDIGENA_s0
    a12 = {IND if k == IND + "_s0" else k: v for k, v in a12.items()}
    assert set(m12) <= set(meta), "INDIGENA queries are not benchmark-C queries of the P10 run"
    arms.update(a12)
    X = json.load(open(os.path.join(a.p10c, "FROZEN_ECPX_used.json")))["candidate"]
    labels = json.load(open(os.path.join(a.benchC, "LABELS_C.json")))
    group = {p: m["group"] for p, m in meta.items()}
    sets = {"C_all": set(m12), "C_strict": {p for p in m12 if meta[p].get("query_set") == "C_strict"},
            "C_novel_gene": set(labels["C_novel_gene"]) & set(m12)}
    fam = [(X, IND), (V1, IND)]
    info = json.load(open(os.path.join(a.p12, "P12_SCORE.json"))) if os.path.exists(os.path.join(a.p12, "P12_SCORE.json")) else {}
    readme = ["# P12 local analysis (exploratory): INDIGENA on benchmark C", "",
              "Protocol `configs/protocol_P12_indigena.json`, written after benchmark C had been opened for P10b: every "
              "contrast here is exploratory. INDIGENA = its published inductive Graph-4 TransD setting, trained on the "
              "Benchmark B associations whose ends INDIGENA's graph can hold; scored by its BMA over all 19,298 genes "
              "(genes without mouse phenotypes ranked below). " + (f"Genes scored by BMA: {info.get('scored_genes')}; "
              f"queries without a usable HP term: {info.get('queries_without_terms')}." if info else ""), "",
              "Diseases: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), ""]
    summary = {"n": {k: len(v) for k, v in sets.items()}, "score_info": info, "contrasts": []}
    for sname, ids in sets.items():
        res, praw = [], {}
        for x, y in fam:
            xs, ys = per_patient(arms, x, ids), per_patient(arms, y, ids)
            diff = {p: xs[p] - ys[p] for p in xs.keys() & ys.keys()}
            e, lo, hi = boot(diff, group)
            p = perm_test(diff, group, B=a.perm)
            res.append((x, y, len(diff), e, lo, hi, p)); praw[(x, y)] = p
        hp = holm(praw)
        rows = []
        for x, y, n, e, lo, hi, p in res:
            rows.append(["exploratory (P12, Holm over 2)", f"{NAMES[x]} - {NAMES[y]}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                         pfmt(p, a.perm), pfmt(hp[(x, y)], a.perm)])
            summary["contrasts"].append(dict(set=sname, a=x, b=y, n=n, delta=e, lo=lo, hi=hi, p=p, holm=hp[(x, y)]))
        md = write_table(os.path.join(a.out, f"contrasts_{sname}"),
                         ["Role", f"Comparison ({sname}, R@15)", "n", "Delta [95% cluster-bootstrap CI]", "cluster permutation p", "Holm p"],
                         rows, "Exploratory: benchmark C had been opened before this protocol was written.")
        readme += [f"## Contrasts on {sname}", "", md, ""]
        trows = []
        for arm in (X, V2, V1, CARD, "IDLP", "MiGCN-ID", IND):
            if arm not in arms:
                continue
            v = per_patient(arms, arm, ids)
            e, lo, hi = boot(v, group)
            m = v2_means(d12 if arm == IND else d10, arm, ids, json.load(open(os.path.join(d12 if arm == IND else d10, "META_queries.json"))))
            trows.append([NAMES[arm], len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]", f"{m['AP']:.4f}", f"{m['RR']:.4f}"])
        trows.sort(key=lambda r: -float(r[3]))
        md = write_table(os.path.join(a.out, f"table_{sname}"), ["Method", "n", "seeds", "R@15", "95% CI", "AP (corrected)", "MRR (corrected)"],
                         trows, "Other arms: the P10 final run (unchanged files).")
        readme += [f"## Arms on {sname}", "", md, ""]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P12_local.json"), "w"), indent=1, default=float)
    open(os.path.join(a.out, "README_P12_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
