"""Protocol P8, local part (no training): Cardigan and IDLP next to the archived arms, and the pre-specified contrasts.

python -m evical.p8_local --runs ../05_Raw_Run_Outputs --p8 ../05_Raw_Run_Outputs/P8_Baselines_Kaggle/p8 \
       --out ../05_Raw_Run_Outputs/P8_Local
Every arm is aligned by query id to the archived setting (META_queries.json). Contrasts (sealed test, Recall@15):
ECP (v1) - Cardigan and ECP (v1) - IDLP with a profile-group cluster bootstrap (10,000) and a cluster sign-flip
permutation test (100,000), Holm over these two; ECP-v2 contrasts are exploratory. Archived files are only read.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

from .p7_local import NAME, perm_test, pfmt, write_table
from .q1_common import boot, holm, load_arms

Q1, P5E = "P5_ECPv2/q1", "P5_ECPv2/p5/eval"
NEW = ("Cardigan", "IDLP")
REF = ("ECP-GBDT", "C3_genebio_aug_rank", "MiGCN-ID", "RWR", "DD-vote+PPI", "Learned-fusion", "Exomiser-mouse+ppi",
       "LightGCN_e1890", "FeatSAGE_e1860")
P7GNN = "P7_Review_Kaggle/p7/gnn_retest/sealed"      # P7 GNN re-runs at the validation-best epoch (sealed test only)
SETTINGS = {"sealed": (["sealed"], None), "temporal": (["temporal"], None),
            "patients": (["patients"], ("patient_test", "patient_validation", "simulated"))}
LABEL = {**NAME, "Cardigan": "Cardigan (adapted)", "IDLP": "IDLP (adapted)", "DD-vote+PPI": "DD-vote + PPI",
         "LightGCN_e1890": "LightGCN (P7, 1,890 epochs)", "FeatSAGE_e1860": "GraphSAGE adaptation (P7, 1,860 epochs)"}


def load_mapped(d, id2q):
    """{arm: {seed: {reference query index: record}}} for one result folder, aligned by query id."""
    if not os.path.isdir(d):
        return {}
    meta = json.load(open(os.path.join(d, "META_queries.json")))
    out = {}
    for arm, seeds in load_arms(d).items():
        out[arm] = {s: {id2q[meta[str(q)]["query_id"]]: v for q, v in per.items() if meta[str(q)]["query_id"] in id2q}
                    for s, per in seeds.items()}
    return out


def v2_means(d, arm, id2q=None, queries=None):
    """Mean tie-corrected AP and MRR of a P8 arm (seed-averaged), from its v2metrics files; with id2q and queries,
    over those reference queries only (the patient folder holds three query sets)."""
    vals = collections.defaultdict(list)
    vd = os.path.join(d, "v2metrics")
    meta = json.load(open(os.path.join(d, "META_queries.json"))) if queries is not None else None
    for f in sorted(os.listdir(vd)) if os.path.isdir(vd) else []:
        if f.startswith(arm + "_s"):
            r = json.load(open(os.path.join(vd, f)))
            if queries is None:
                m = r["mean"]
            else:
                per = [v for q, v in r["per_query"].items() if id2q.get(meta[q]["query_id"]) in queries]
                m = {k: float(np.mean([v[k] for v in per])) for k in ("AP", "RR")}
            vals["AP"].append(m["AP"]); vals["RR"].append(m["RR"])
    return {k: float(np.mean(v)) for k, v in vals.items()}


def per_query(arms, arm, key, queries=None):
    seeds = arms[arm]
    ds = set.intersection(*[set(v) for v in seeds.values()])
    if queries is not None:
        ds &= set(queries)
    return {d: float(np.mean([seeds[s][d][key] for s in seeds])) for d in ds}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--p8", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    readme = ["# P8 local analysis: Cardigan and IDLP against the archived arms", "",
              "Protocol `configs/protocol_P8_baselines.json`. Both methods are adapted to our inputs (HPO similarity, "
              "BioGRID >= 2 publications, training labels only); settings were chosen on validation before any test "
              "scoring (`select/P8_SELECTED.json`). Recall@15 means are seed-averaged per query; 95% CIs from the "
              "profile-group cluster bootstrap.", ""]
    sel = os.path.join(a.p8, "select", "P8_SELECTED.json")
    if os.path.exists(sel):
        s = json.load(open(sel))
        readme += ["Selected on validation: Cardigan " + json.dumps(s["Cardigan"]) + "; IDLP " + json.dumps(s["IDLP"]), ""]
    summary = {}
    for tag, (dirs, subsets) in SETTINGS.items():
        ref_dir = os.path.join(a.runs, Q1, dirs[0])
        meta = json.load(open(os.path.join(ref_dir, "META_queries.json")))
        id2q = {v["query_id"]: int(k) for k, v in meta.items()}
        group = {int(k): v["group"] for k, v in meta.items()}
        arms = load_mapped(ref_dir, id2q)
        for arm, seeds in load_mapped(os.path.join(a.runs, P5E, dirs[0]), id2q).items():
            if arm.startswith("C3_genebio_aug_rank"):
                arms["C3_genebio_aug_rank"] = seeds
        if tag == "sealed":
            arms.update(load_mapped(os.path.join(a.runs, P7GNN), id2q))
        p8d = os.path.join(a.p8, tag)
        arms.update({k: v for k, v in load_mapped(p8d, id2q).items() if k in NEW})
        parts = {tag: None} if not subsets else {f"{tag}_{s}": {int(k) for k, v in meta.items() if v.get("query_set") == s}
                                                  for s in subsets}
        for ptag, qs in parts.items():
            rows = []
            for arm in [x for x in NEW + REF if x in arms]:
                v = per_query(arms, arm, "R@15", qs)
                if not v:
                    continue
                e, lo, hi = boot(v, group)
                extra = v2_means(p8d, arm, id2q, qs) if arm in NEW else {}
                rows.append([LABEL.get(arm, arm), len(v), len(arms[arm]), f"{e:.4f}", f"[{lo:.3f}, {hi:.3f}]",
                             f"{extra['AP']:.4f}" if "AP" in extra else "", f"{extra['RR']:.4f}" if "RR" in extra else ""])
            rows.sort(key=lambda r: -float(r[3]))
            md = write_table(os.path.join(a.out, f"table_{ptag}"),
                             ["Method", "n", "seeds", "R@15", "95% CI", "AP (corrected)", "MRR (corrected)"], rows,
                             "AP / MRR shown for the new arms only (archived arms: 14_review_P7/table_corrected_*).")
            readme += [f"## {ptag}", "", md, ""]
            summary[ptag] = {r[0]: float(r[3]) for r in rows}
        if tag != "sealed":
            continue
        # pre-specified contrasts (sealed test, Recall@15)
        rows, praw = [], {}
        for b in NEW:
            if b not in arms or "ECP-GBDT" not in arms:
                continue
            x, y = per_query(arms, "ECP-GBDT", "R@15"), per_query(arms, b, "R@15")
            diff = {d: x[d] - y[d] for d in x.keys() & y.keys()}
            e, lo, hi = boot(diff, group)
            praw[b] = perm_test(diff, group, B=a.perm)
            rows.append(["pre-specified (P8, Holm over 2)", f"ECP (v1) - {LABEL[b]}", len(diff),
                         f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", b])
        hp = holm(praw) if praw else {}
        rows = [r[:4] + [pfmt(praw[r[4]], a.perm), pfmt(hp[r[4]], a.perm)] for r in rows]
        for b in NEW:
            if b in arms and "C3_genebio_aug_rank" in arms:
                x, y = per_query(arms, "C3_genebio_aug_rank", "R@15"), per_query(arms, b, "R@15")
                diff = {d: x[d] - y[d] for d in x.keys() & y.keys()}
                e, lo, hi = boot(diff, group)
                rows.append(["exploratory (second look)", f"ECP-v2 - {LABEL[b]}", len(diff),
                             f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(perm_test(diff, group, B=a.perm), a.perm), "-"])
        md = write_table(os.path.join(a.out, "contrasts_sealed"),
                         ["Role", "Comparison (sealed test, R@15)", "n", "Delta [95% cluster-bootstrap CI]",
                          "cluster permutation p", "Holm p"], rows,
                         "The sealed test had been opened in P3; these are additional baseline comparisons fixed in P8 "
                         "before any P8 result. ECP is unchanged.")
        readme += ["## Contrasts (sealed test)", "", md, ""]
        summary["contrasts_sealed"] = [dict(zip(["role", "comparison", "n", "delta_ci", "perm_p", "holm_p"], r)) for r in rows]
    json.dump(summary, open(os.path.join(a.out, "SUMMARY_P8_local.json"), "w"), indent=1)
    open(os.path.join(a.out, "README_P8_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
