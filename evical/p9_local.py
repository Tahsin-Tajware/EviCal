"""Protocol P9, local part (no training): extended real-patient evaluation and its pre-specified contrasts.

python -m evical.p9_local --runs ../05_Raw_Run_Outputs --p9 ../05_Raw_Run_Outputs/P9_Patients_Kaggle/p9 \
       --out ../05_Raw_Run_Outputs/P9_Local
Written on 2026-10-17, before any P9 result existed (configs/protocol_P9_patients_ext.json). Every arm is keyed by
patient id, Recall@15 is seed-averaged per patient, 95% CIs come from the cluster bootstrap over HPO profile groups
of the diagnosed disease (10,000) and p-values from the cluster sign-flip permutation test (100,000).
Primary: ECP (v1) - MiGCN on all test-disease patients. Secondary: ECP (v1) - Cardigan and ECP (v1) - RWR, Holm over
the two. Descriptive: each source, validation-disease patients; ECP-v2 contrasts are exploratory.
Reproducibility: on the pp_test_old patients the frozen arms are compared with their P4 per-patient Recall@15.
Archived files are only read.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .p7_local import NAME, perm_test, pfmt, write_table
from .q1_common import boot, holm, load_arms

P4_PAT, P4_V2 = "P5_ECPv2/q1/patients", "P5_ECPv2/p5/eval/patients"
ECP, MIGCN, V2 = "ECP-GBDT", "MiGCN-ID", "C3_genebio_aug_rank"
ARMS = ("ECP-GBDT", "C3_genebio_aug_rank", "ECP-linear", "MiGCN-ID", "Cardigan", "IDLP", "RWR", "DD-vote+PPI",
        "DD-vote", "Learned-fusion", "Resnik-BMA", "Phenotype-match", "Popularity")
FROZEN_P4 = ("ECP-GBDT", "ECP-linear", "MiGCN-ID", "RWR", "DD-vote+PPI", "DD-vote", "Learned-fusion", "Resnik-BMA",
             "Phenotype-match", "Popularity")
LABEL = {**NAME, "Cardigan": "Cardigan (adapted)", "IDLP": "IDLP (adapted)", "DD-vote+PPI": "DD-vote + PPI"}
KEY = "R@15"


def lab(arm):
    return LABEL.get(arm, arm)


def load_by_id(d, prefix_filter=None):
    """({arm: {seed: {patient id: record}}}, {patient id: META_queries entry}) of one result folder."""
    if not os.path.exists(os.path.join(d, "META_queries.json")):
        return {}, {}
    meta = json.load(open(os.path.join(d, "META_queries.json")))
    arms = {arm: {s: {meta[str(q)]["query_id"]: v for q, v in per.items()} for s, per in seeds.items()}
            for arm, seeds in load_arms(d, prefix_filter=prefix_filter).items()}
    return arms, {v["query_id"]: v for v in meta.values()}


def per_patient(arms, arm, ids):
    """Seed-averaged Recall@15 over the given patients that every seed scored."""
    seeds = arms[arm]
    common = set.intersection(*[set(v) for v in seeds.values()]) & set(ids)
    return {p: float(np.mean([seeds[s][p][KEY] for s in seeds])) for p in common}


def contrast(arms, a, b, ids, group, B):
    x, y = per_patient(arms, a, ids), per_patient(arms, b, ids)
    diff = {p: x[p] - y[p] for p in x.keys() & y.keys()}
    e, lo, hi = boot(diff, group)
    return len(diff), e, lo, hi, perm_test(diff, group, B=B)


def sets_of(meta):
    """Query-set tag -> patient ids; plus the two pooled sets of the protocol."""
    by = {}
    for p, m in meta.items():
        by.setdefault(m.get("query_set", ""), set()).add(p)
    test = set().union(*[v for k, v in by.items() if k.startswith("pp_test_") or (k.startswith("rb_") and k.endswith("_test"))])
    val = set().union(*[v for k, v in by.items() if k.startswith("pp_val_") or (k.startswith("rb_") and k.endswith("_val"))])
    return by, test, val


def reproducibility(runs, arms, meta, ids):
    """Frozen arms on the pp_test_old patients against their archived P4 per-patient Recall@15."""
    p4, p4meta = load_by_id(os.path.join(runs, P4_PAT))
    v2, _ = load_by_id(os.path.join(runs, P4_V2), prefix_filter=V2)
    p4.update(v2)
    same = {p for p in ids if p in p4meta and p4meta[p].get("query_set") == "patient_test"
            and p4meta[p]["disease"] == meta[p]["disease"]}
    rows = []
    for arm in FROZEN_P4 + (V2,):
        if arm not in arms or arm not in p4:
            continue
        a, b = per_patient(arms, arm, same), per_patient(p4, arm, same)
        common = sorted(a.keys() & b.keys())
        if not common:
            continue
        d = np.array([a[p] - b[p] for p in common])
        rows.append([lab(arm), len(common), f"{np.mean([b[p] for p in common]):.4f}", f"{np.mean([a[p] for p in common]):.4f}",
                     f"{np.mean(np.abs(d) < 1e-9):.3f}", f"{np.max(np.abs(d)):.4f}"])
    return rows, len(same), len(ids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--p9", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    arms, meta = load_by_id(os.path.join(a.p9, "patients_ext"))
    v2, v2meta = load_by_id(os.path.join(a.p9, "patients_ext_ecpv2"), prefix_filter=V2)
    arms.update(v2)
    meta = {**v2meta, **meta}
    group = {p: m["group"] for p, m in meta.items()}
    by, test, val = sets_of(meta)
    readme = ["# P9 local analysis: extended real-patient evaluation", "",
              "Protocol `configs/protocol_P9_patients_ext.json` (frozen before any P9 result). Every model is the frozen "
              "one; nothing is trained or selected on these patients. Recall@15 is seed-averaged per patient; 95% CIs "
              "from the cluster bootstrap over HPO profile groups (10,000); p-values from the cluster sign-flip "
              f"permutation test ({a.perm:,}).", ""]
    mp = os.path.join(a.p9, "patients_ext", "META_patients_ext.json")
    if os.path.exists(mp):
        readme += ["Patient matching counts (Kaggle run): `" + json.dumps(json.load(open(mp)), default=str) + "`", ""]
    summary = {"n_test_patients": len(test), "n_val_patients": len(val),
               "query_sets": {k: len(v) for k, v in sorted(by.items())}}

    # pre-specified contrasts on all test-disease patients
    rows, praw = [], {}
    if ECP in arms and MIGCN in arms:
        n, e, lo, hi, p = contrast(arms, ECP, MIGCN, test, group, a.perm)
        rows.append(["primary (P9)", f"ECP (v1) - {lab(MIGCN)}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(p, a.perm), "-"])
        summary["primary"] = dict(n=n, delta=e, lo=lo, hi=hi, p=p)
    sec = []
    for b in ("Cardigan", "RWR"):
        if ECP in arms and b in arms:
            n, e, lo, hi, p = contrast(arms, ECP, b, test, group, a.perm)
            praw[b] = p
            sec.append((b, n, e, lo, hi))
    hp = holm(praw) if praw else {}
    for b, n, e, lo, hi in sec:
        rows.append(["secondary (P9, Holm over 2)", f"ECP (v1) - {lab(b)}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                     pfmt(praw[b], a.perm), pfmt(hp[b], a.perm)])
        summary[f"secondary_{b}"] = dict(n=n, delta=e, lo=lo, hi=hi, p=praw[b], holm=hp[b])
    if V2 in arms:
        for b in (MIGCN, "Cardigan", ECP):
            if b in arms:
                n, e, lo, hi, p = contrast(arms, V2, b, test, group, a.perm)
                rows.append(["exploratory", f"ECP-v2 - {lab(b)}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(p, a.perm), "-"])
    md = write_table(os.path.join(a.out, "contrasts_test_patients"),
                     ["Role", "Comparison (all test-disease patients, R@15)", "n", "Delta [95% cluster-bootstrap CI]",
                      "cluster permutation p", "Holm p"], rows,
                     "Test-disease patients = phenopacket-store 0.1.27 + phenopacket-store main (new) + RareBench test "
                     "diseases. The sealed test diseases were opened in P3; these patients are new evidence on them, "
                     "not a new held-out disease set. A null result means these data did not establish a difference.")
    readme += ["## Pre-specified contrasts (all test-disease patients)", "", md, ""]

    # descriptive: every arm on every set
    parts = [("all test-disease patients", test)] + [(k, v) for k, v in sorted(by.items()) if k.endswith("_test") or "_test_" in k]
    parts += [("all validation-disease patients", val)] + [(k, v) for k, v in sorted(by.items()) if k.endswith("_val") or "_val_" in k]
    rows = []
    for ptag, ids in parts:
        for arm in [x for x in ARMS if x in arms]:
            v = per_patient(arms, arm, ids)
            if not v:
                continue
            e, lo, hi = boot(v, group)
            rows.append([ptag, lab(arm), len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]"])
    md = write_table(os.path.join(a.out, "table_by_source"), ["Patient set", "Method", "n", "seeds", "R@15", "95% CI"], rows,
                     "Descriptive. RareBench cases carry a disease label only; their positives are all GenCC genes of the "
                     "disease. LIRICAL cases may repeat phenopacket-store case reports under another HPO coding.")
    readme += ["## Recall@15 by patient source (descriptive)", "", md, ""]
    rows = []
    for ptag, ids in parts:
        if ECP in arms and MIGCN in arms and ptag not in ("all test-disease patients",):
            n, e, lo, hi, _ = contrast(arms, ECP, MIGCN, ids, group, 1)
            if n:
                rows.append([ptag, n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]"])
    md = write_table(os.path.join(a.out, "primary_by_source"), ["Patient set", "n", "ECP (v1) - MiGCN [95% CI]"], rows,
                     "Descriptive split of the primary contrast; no p-values.")
    readme += ["## Primary contrast by source (descriptive)", "", md, ""]

    # reproducibility of the P4 patients
    rrows, n_same, n_old = reproducibility(a.runs, arms, meta, by.get("pp_test_old", set()))
    md = write_table(os.path.join(a.out, "reproducibility_P4"),
                     ["Method", "patients", "P4 R@15", "P9 R@15", "share identical", "max |difference|"], rrows,
                     f"{n_same} of {n_old} pp_test_old patients have the same id and diagnosed disease as in P4. P9 builds "
                     "without P4's simulated patients and with the new patients, so a method whose score for one patient "
                     "depends on the other patients in the build need not reproduce exactly.")
    readme += ["## Reproducibility check against P4 (pp_test_old patients)", "", md, ""]
    summary["reproducibility"] = dict(same_id_and_disease=n_same, pp_test_old=n_old,
                                      rows=[dict(zip(["method", "n", "p4", "p9", "identical", "max_abs"], r)) for r in rrows])
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P9_local.json"), "w"), indent=1)
    open(os.path.join(a.out, "README_P9_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
