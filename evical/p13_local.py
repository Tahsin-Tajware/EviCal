"""Protocol P13 (exploratory), local part: the final ECP (ECP-X, X4) against the archived arms on the Benchmark B sealed
test, the temporal set and the P9 patients.

python -m evical.p13_local --runs ../05_Raw_Run_Outputs --p13 <P13 output dir> --out <dir> [--integrity_only]
Step 1 (--integrity_only): ECP-GB recomputed in P13 against its archived per-query Recall@15, per setting and seed; the
ECP-X files are not opened. Step 2: contrasts as fixed in configs/protocol_P13_ecp_exploratory.json, Holm over
ECP-X - ECP-core and ECP-X - Cardigan within each setting; descriptive ECP-X - ECP-GB and ECP-X - MiGCN. Recall@15
seed-averaged per query, cluster bootstrap over HPO profile groups (10,000), cluster sign-flip permutation.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .p7_local import perm_test, pfmt, write_table
from .p9_local import load_by_id, per_patient, sets_of
from .q1_common import boot, holm

X, CORE, C3, CARD, MIGCN = "X4", "ECP-GBDT", "C3_genebio_aug_rank", "Cardigan", "MiGCN-ID"
NAMES = {X: "ECP (final)", CORE: "ECP-core", C3: "ECP-GB", CARD: "Cardigan (adapted)", MIGCN: "MiGCN",
         "IDLP": "IDLP (adapted)", "RWR": "RWR"}
ARCHIVE = {                                      # setting -> [(folder under --runs, arms taken from it)]
    "sealed": [("P5_ECPv2/q1/sealed", (CORE, MIGCN, "RWR")), ("P5_ECPv2/p5/eval/sealed", (C3,)),
               ("P8_Baselines_Kaggle/p8/sealed", (CARD, "IDLP"))],
    "temporal": [("P5_ECPv2/q1/temporal", (CORE, MIGCN)), ("P5_ECPv2/p5/eval/temporal", (C3,)),
                 ("P8_Baselines_Kaggle/p8/temporal", (CARD, "IDLP"))],
    "patients": [("P9_Patients_Kaggle/p9/patients_ext", (CORE, MIGCN, CARD, "IDLP", "RWR")),
                 ("P9_Patients_Kaggle/p9/patients_ext_ecpv2", (C3,))],
}


def archived(runs, setting):
    arms, meta = {}, {}
    for folder, want in ARCHIVE[setting]:
        a, m = load_by_id(os.path.join(runs, folder))
        arms.update({k: v for k, v in a.items() if k in want})
        meta = {**m, **meta}
    return arms, meta


def integrity(new_seeds, old_seeds):
    """Per seed: queries compared, share with identical Recall@15 (|d| < 1e-12), largest |difference|."""
    rows = {}
    for s in sorted(set(new_seeds) | set(old_seeds)):
        a, b = new_seeds.get(s, {}), old_seeds.get(s, {})
        common = sorted(a.keys() & b.keys())
        d = np.array([a[q]["R@15"] - b[q]["R@15"] for q in common]) if common else np.zeros(0)
        rows[s] = dict(n=len(common), n_new=len(a), n_old=len(b),
                       identical=float(np.mean(np.abs(d) < 1e-12)) if common else 0.0,
                       max_abs=float(np.max(np.abs(d))) if common else float("nan"))
    return rows


def eval_ids(setting, meta):
    return sets_of(meta)[1] if setting == "patients" else set(meta)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--p13", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000); ap.add_argument("--integrity_only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    report, summary = ["# P13 local analysis (exploratory): the final ECP on the sealed test, temporal set and patients", ""], {}
    rows = []
    for setting in ARCHIVE:
        d13 = os.path.join(a.p13, setting)
        if not os.path.isdir(d13):
            continue
        old, meta = archived(a.runs, setting)
        new, meta13 = load_by_id(d13, prefix_filter=C3)
        mism = [q for q in meta13 if q in meta and meta13[q].get("disease") != meta[q].get("disease")]
        for s, r in integrity(new.get(C3, {}), old.get(C3, {})).items():
            rows.append([setting, s, r["n"], r["n_new"], r["n_old"], f"{r['identical']:.3f}", f"{r['max_abs']:.2e}"])
            summary.setdefault("integrity", {}).setdefault(setting, {})[str(s)] = r
        summary.setdefault("query_disease_mismatch", {})[setting] = len(mism)
    md = write_table(os.path.join(a.out, "integrity_c3"), ["Setting", "seed", "queries compared", "P13", "archived",
                     "share identical", "max |difference|"], rows,
                     "ECP-GB (C3) recomputed in P13 against its archived per-query Recall@15. The ECP-X files are not read here.")
    report += ["## Integrity control (ECP-GB recomputed)", "", md, "",
               "Queries whose diagnosed disease differs between P13 and the archive: "
               + json.dumps(summary.get("query_disease_mismatch", {})), ""]
    if not a.integrity_only:
        for setting in ARCHIVE:
            d13 = os.path.join(a.p13, setting)
            if not os.path.isdir(d13):
                continue
            arms, meta = archived(a.runs, setting)
            x, mx = load_by_id(d13, prefix_filter=X)
            arms.update({X: x[X]} if X in x else {})
            if X not in arms:
                continue
            group = {p: m["group"] for p, m in {**mx, **meta}.items()}
            ids = eval_ids(setting, meta) & set(mx)
            crow, praw, res = [], {}, []
            for b in (CORE, CARD):
                if b in arms:
                    xs, ys = per_patient(arms, X, ids), per_patient(arms, b, ids)
                    diff = {p: xs[p] - ys[p] for p in xs.keys() & ys.keys()}
                    e, lo, hi = boot(diff, group)
                    praw[b] = perm_test(diff, group, B=a.perm)
                    res.append((b, len(diff), e, lo, hi))
            hp = holm(praw) if praw else {}
            for b, n, e, lo, hi in res:
                crow.append(["exploratory (P13, Holm over 2)", f"ECP (final) - {NAMES[b]}", n, f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                             pfmt(praw[b], a.perm), pfmt(hp[b], a.perm)])
                summary.setdefault("contrasts", []).append(dict(setting=setting, a=X, b=b, n=n, delta=e, lo=lo, hi=hi,
                                                                p=praw[b], holm=hp[b]))
            for b in (C3, MIGCN):
                if b in arms:
                    xs, ys = per_patient(arms, X, ids), per_patient(arms, b, ids)
                    diff = {p: xs[p] - ys[p] for p in xs.keys() & ys.keys()}
                    e, lo, hi = boot(diff, group)
                    crow.append(["descriptive", f"ECP (final) - {NAMES[b]}", len(diff), f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", "-", "-"])
            md = write_table(os.path.join(a.out, f"contrasts_{setting}"),
                             ["Role", f"Comparison ({setting}, R@15)", "n", "Delta [95% cluster-bootstrap CI]",
                              "cluster permutation p", "Holm p"], crow,
                             "Exploratory, as pre-specified in P10b: these sets were used before for other models.")
            trow = []
            for arm in (X, C3, CORE, CARD, "IDLP", "RWR", MIGCN):
                if arm in arms:
                    v = per_patient(arms, arm, ids)
                    if v:
                        e, lo, hi = boot(v, group)
                        trow.append([NAMES[arm], len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]"])
            trow.sort(key=lambda r: -float(r[3]))
            md2 = write_table(os.path.join(a.out, f"table_{setting}"), ["Method", "n", "seeds", "R@15", "95% CI"], trow,
                              "Other arms: archived per-query results (unchanged files).")
            report += [f"## {setting}", "", md, "", md2, ""]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P13_local.json"), "w"), indent=1, default=float)
    open(os.path.join(a.out, "README_P13_local.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
