"""Protocol P7 part C report: GNN saturation, GNN with gene biology, development controls (tables, figure, README)."""
from __future__ import annotations

import collections
import csv
import json
import os

import numpy as np

from .q1_common import boot, load_arms

LABEL = {"C0_v1": "C0 = ECP v1", "C2_genebio_aug": "C2 = + gene biology + noisy training (sklearn GBDT, binary)",
         "C3_genebio_aug_rank": "C3 = ECP-v2 (LightGBM, lambdarank)", "C3_lgbm_binary": "C3 inputs, LightGBM binary",
         "C3_minus_genebio": "C3 without gene biology", "C3_minus_aug": "C3 without noisy training",
         "C0_v1_no_mouse": "ECP v1 without any mouse information (information of MiGCN)"}
PAIRS = [("C3_genebio_aug_rank", "C3_lgbm_binary", "ranking objective (same library, same inputs)"),
         ("C3_lgbm_binary", "C2_genebio_aug", "boosting library (same objective type, same inputs)"),
         ("C3_genebio_aug_rank", "C3_minus_genebio", "gene biology inside C3"),
         ("C3_genebio_aug_rank", "C3_minus_aug", "noisy training inside C3"),
         ("C0_v1", "C0_v1_no_mouse", "mouse-phenotype information inside ECP v1")]
PARTS = ("dev_clean", "dev_noisy", "temporal_dev")


def table(path, header, rows):
    with open(path + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    f = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(f(x) for x in r) + " |" for r in rows]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    return "\n".join(md)


def dev_records(dev):
    """{cand: {part: {qid_key: (R@15, AP, RR, group)}}} pooled over the CV folds (query keys made unique per fold)."""
    rec = collections.defaultdict(lambda: collections.defaultdict(dict))
    for d in sorted(os.listdir(dev)):
        dd = os.path.join(dev, d)
        if not os.path.isdir(dd):
            continue
        qm = json.load(open(os.path.join(dd, "META_queries.json")))
        vd = os.path.join(dd, "v2metrics")
        for f in (sorted(os.listdir(vd)) if os.path.isdir(vd) else []):
            r = json.load(open(os.path.join(vd, f)))
            cand = r["name"].rsplit("_s", 1)[0]
            for q, v in r["per_query"].items():
                part = qm[q]["query_set"] if d.startswith("cv") else "temporal_dev"
                if part not in PARTS:
                    continue
                rec[cand][part][f"{d}:{q}"] = (v["R@15"], v["AP"], v["RR"], f"{d}:{qm[q]['group']}")
    return rec


def main(out, p5, p6, q1=None):
    q1 = q1 or os.path.join(p5, "..", "q1")
    R = ["# P7 part C: development-only controls (external review, 2026-10-13)", "",
         "Protocol `configs/protocol_P7_review.json`. Development data only, except the baseline-favouring sealed-test "
         "re-run of a GNN whose validation-best epoch changed. Nothing here changes ECP v1 or ECP-v2.", ""]
    S = {}
    # ---- GNN saturation
    p = os.path.join(out, "gnn_saturation", "GNN_EPOCHS_P7.json")
    if os.path.exists(p):
        g = json.load(open(p)); p6e = json.load(open(os.path.join(p6, "gnn", "GNN_EPOCHS.json")))
        rows = []
        for arch, v in g.items():
            at = dict(v["curve"]).get(v["p6_epochs"], float("nan"))
            grid_max = max(e for e, _ in v["curve"])
            rows.append([arch, v["p6_epochs"], p6e[arch]["val_R15"], at, v["epochs"], v["val_R15"],
                         "yes" if v["epochs"] == grid_max else "no"])
        R += ["## C1. GNN epochs searched again (validation split, seed 2022, grid 10..2000)", "",
              table(os.path.join(out, "table_gnn_saturation"),
                    ["GNN", "P6 epochs", "P6 val R@15", "P7 val R@15 at the P6 epoch (reproduction)", "P7 best epoch",
                     "P7 best val R@15", "best at the grid edge"], rows), ""]
        S["gnn_saturation"] = {r[0]: dict(p6_epochs=r[1], best_epochs=r[4], best_val_R15=r[5]) for r in rows}
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
            for arch, v in g.items():
                e, r = zip(*v["curve"]); ax.plot(e, r, label=arch, lw=1.6)
                ax.axvline(v["p6_epochs"], color="#c3c2b7", lw=0.8)
            ax.set_xlabel("epochs"); ax.set_ylabel("validation R@15"); ax.legend(frameon=False)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            fig.tight_layout(); fig.savefig(os.path.join(out, "fig_gnn_saturation.png")); plt.close(fig)
        except Exception:  # noqa: BLE001
            pass
    # ---- re-test
    p = os.path.join(out, "gnn_retest", "RETEST.json")
    if os.path.exists(p):
        rt = json.load(open(p))
        R += ["## C1b. Sealed-test re-run of a GNN whose best epoch changed", ""]
        if not rt["changed"]:
            R += ["No validation-best epoch changed, so no sealed-test re-run was needed.", ""]
        else:
            arms = load_arms(os.path.join(out, "gnn_retest", "sealed"))
            old = load_arms(os.path.join(p6, "gnn", "sealed"))
            rows = []
            for arch, ep in rt["changed"].items():
                new = arms.get(f"{arch}_e{ep}", {})
                if not new:
                    continue
                r_new = float(np.mean([np.mean([m["R@15"] for m in s.values()]) for s in new.values()]))
                r_old = float(np.mean([np.mean([m["R@15"] for m in s.values()]) for s in old[arch].values()]))
                rows.append([arch, json.load(open(os.path.join(p6, "gnn", "GNN_EPOCHS.json")))[arch]["epochs"], r_old, ep, r_new])
            R += [table(os.path.join(out, "table_gnn_retest"), ["GNN", "P6 epochs", "P6 sealed R@15", "new epochs", "new sealed R@15"], rows), ""]
            S["gnn_retest"] = rows
    # ---- GNN with gene biology
    p = os.path.join(out, "gnn_info", "GNN_INFO.json")
    if os.path.exists(p):
        gi = json.load(open(p))["FeatSAGE_plus_gene_biology"]
        base = json.load(open(os.path.join(out, "gnn_saturation", "GNN_EPOCHS_P7.json"))).get("FeatSAGE", {})
        R += ["## C4b. GraphSAGE given the gene-level ECP-v2 biology (validation split)", "",
              table(os.path.join(out, "table_gnn_info"), ["Model", "best epoch", "best val R@15"],
                    [["GraphSAGE adaptation (phenotype features + gene ID)", base.get("epochs", ""), base.get("val_R15", float("nan"))],
                     [f"GraphSAGE + gene biology ({gi['gene_feature_columns']} columns)", gi["epochs"], gi["val_R15"]]]),
              "", "Reference: ECP v1 reached validation R@15 0.1619 (seed 2022) before it was frozen (protocol P3).", ""]
        S["gnn_info"] = dict(base=base.get("val_R15"), plus=gi["val_R15"])
    # ---- development controls
    dev = os.path.join(out, "dev_controls")
    if os.path.isdir(dev):
        rec = dev_records(dev)
        sel = json.load(open(os.path.join(p5, "SELECTION.json")))["table"]
        rows = []
        for c in LABEL:
            if c not in rec:
                continue
            parts = {pt: float(np.mean([v[0] for v in rec[c][pt].values()])) for pt in PARTS if rec[c][pt]}
            score = float(np.mean([parts.get(pt, np.nan) for pt in PARTS]))
            ref = sel.get(c, {}).get("score")
            ap = float(np.mean([v[1] for pt in PARTS for v in rec[c][pt].values()]))
            rr = float(np.mean([v[2] for pt in PARTS for v in rec[c][pt].values()]))
            rows.append([LABEL[c], parts.get("dev_clean", np.nan), parts.get("dev_noisy", np.nan),
                         parts.get("temporal_dev", np.nan), score, "" if ref is None else f"{ref:.4f}", ap, rr])
        R += ["## C2–C4a. Development controls (R@15; CV over 5 grouped folds, noisy CV, temporal-dev 2019; seed 2022)", "",
              "The last-but-two column repeats the P5 selection score where the candidate existed in P5 (reproduction "
              "check). AP and MRR are the corrected metrics, pooled over the three parts.", "",
              table(os.path.join(out, "table_dev_controls"),
                    ["Candidate", "CV clean", "CV noisy", "temporal-dev", "score (mean of 3)", "P5 score", "AP", "MRR"], rows), ""]
        crow = []
        for a_, b_, what in PAIRS:
            if a_ not in rec or b_ not in rec:
                continue
            for pt in PARTS:
                x, y = rec[a_][pt], rec[b_][pt]
                ks = sorted(x.keys() & y.keys())
                if not ks:
                    continue
                diff = {k: x[k][0] - y[k][0] for k in ks}
                e, lo, hi = boot(diff, {k: x[k][3] for k in ks})
                crow.append([what, f"{LABEL[a_]} − {LABEL[b_]}", pt, len(ks), f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]"])
        R += ["Paired differences (cluster bootstrap over HPO profile groups within each fold):", "",
              table(os.path.join(out, "contrasts_dev_controls"), ["Effect", "Comparison", "Part", "n", "ΔR@15 [95% CI]"], crow), ""]
        # information matched to MiGCN: ECP v1 without mouse information vs MiGCN on the same P4 CV folds (clean)
        mig = []
        for f in range(5):
            arms = load_arms(os.path.join(q1, "cv", f"fold{f}"))
            if "MiGCN-ID" in arms:
                mig.append(float(np.mean([np.mean([m["R@15"] for m in s.values()]) for s in arms["MiGCN-ID"].values()])))
        if mig and "C0_v1_no_mouse" in rec:
            nm = {}
            for k, v in rec["C0_v1_no_mouse"]["dev_clean"].items():
                nm.setdefault(k.split(":")[0], []).append(v[0])
            R += ["Information matched to MiGCN (CV clean, mean of the 5 fold means): "
                  f"ECP v1 without mouse information {np.mean([np.mean(v) for v in nm.values()]):.4f}, "
                  f"MiGCN {np.mean(mig):.4f} (P4 CV, same folds).", ""]
            S["info_matched_cv"] = dict(ecp_no_mouse=float(np.mean([np.mean(v) for v in nm.values()])), migcn=float(np.mean(mig)))
        S["dev_controls"] = rows; S["dev_contrasts"] = crow
    open(os.path.join(out, "README_P7.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    json.dump(S, open(os.path.join(out, "SUMMARY_P7.json"), "w"), indent=1, default=str)
    print("P7 report written")
