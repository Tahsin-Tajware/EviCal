"""Publication figures from the verified result directories (no number is typed by hand).

python paper_figures.py --q1 ../05_Raw_Run_Outputs/P5_ECPv2/q1 --p5 ../05_Raw_Run_Outputs/P5_ECPv2/p5 --p6 ../05_Raw_Run_Outputs/P6_GNN_Extras/p6 \
       --omim ../07_Paper_and_Reports/P3_Tables_Figures/fig3_A_omim.png --out ../06_Results_for_Paper/figures
Add --p7 ../05_Raw_Run_Outputs/P7_Review_Kaggle/p7 to draw Figure 1 with the GNN baselines re-trained at their
validation-best epochs (P7); the same figure with the earlier P6 GNN values is then kept as Fig. S1.
Colour follows the method in every figure; knowledge-leaked references (tool knowledge base contains the evaluated
associations) are never drawn on the same axis as fair methods - they are listed in a side note.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evical.q1_common import arm_table, boot, load_arms, pq  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"LightGCN": "#e34948", "FeatSAGE": "#a5662a", "ECP-v2": "#184f95", "ECP-GBDT": "#2a78d6", "ECP-linear": "#86b6ef", "MiGCN-ID": "#eb6834",
         "PG-MiGCN": "#f2a57f", "RWR": "#1baf7a", "Exomiser-mouse+ppi": "#eda100", "Phen2Gene": "#e87ba4",
         "Resnik-BMA": "#4a3aa7", "Learned-fusion": "#008300", "DD-vote+PPI": "#b4b2a9", "DD-vote": "#c3c2b7",
         "Phenotype-match": "#898781", "Popularity": "#e1e0d9"}
LABEL = {"LightGCN": "LightGCN", "FeatSAGE": "GraphSAGE adaptation (phenotype features + gene ID)", "ECP-v2": "ECP-v2", "ECP-GBDT": "ECP (v1)", "ECP-linear": "ECP, linear ranker", "MiGCN-ID": "MiGCN",
         "PG-MiGCN": "PG-MiGCN", "RWR": "RWR", "Exomiser-mouse+ppi": "Exomiser (mouse + PPI)", "Phen2Gene": "Phen2Gene",
         "Resnik-BMA": "Resnik phenotype match", "Learned-fusion": "Learned linear fusion", "DD-vote+PPI": "DD-vote + PPI",
         "DD-vote": "DD-vote", "Phenotype-match": "Phenotype cosine", "Popularity": "Popularity"}
# Paper names (draft v8): one model, EviCal, built in three pre-specified stages. Result files keep the run names
# (ECP-GBDT = "EviCal stage 1", ECP-v2 = "EviCal stage 2", X4 = the final "EviCal").
T = {"sealed_note": "EviCal stage 2 was selected on development data only and frozen (protocol P5); this is a second "
                    "evaluation of the sealed test.",
     "abl_xlabel": "change in Recall@15 vs full EviCal stage 1 (95% CI); blue = CI excludes 0",
     "dev_names": {"C0_v1": "C0: EviCal stage 1 (reference)", "C1_genebio": "C1: + gene biology features",
                   "C2_genebio_aug": "C2: + noise-augmented training", "C3_genebio_aug_rank": "C3: + LambdaMART ranking"},
     "dev_frozen": "  <- frozen as EviCal stage 2",
     "dev_title": "Stage 2 candidates: selection on development data only (sealed-test diseases excluded)",
     "sens": (("sens_v1", "EviCal stage 1"), ("sens_v2", "EviCal stage 2"))}
T["sealed_note"] = ("EviCal stage 2 and EviCal were selected on development data only and frozen (protocols P5, "
                    "P10b); their sealed-test results are second looks (EviCal's under protocol P13, Supplement S5.15).")
COLOR["ECP-X"] = "#0d366b"
LABEL["ECP-X"] = "EviCal (exploratory)"
LABEL.update({"ECP-v2": "EviCal stage 2", "ECP-GBDT": "EviCal stage 1", "ECP-linear": "EviCal stage 1, linear ranker"})
LEAKED = {"Exomiser-human+mouse+fish+ppi": "Exomiser (full, incl. human disease data)", "Phen2Gene": "Phen2Gene (KB Jan 2021)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 10,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)


P6 = None          # set by main(): P6 run directory with modern GNN baselines (merged by query id)


def setting(q1, name, p5=None, cand=None):
    d = os.path.join(q1, name)
    meta = json.load(open(os.path.join(d, "META_queries.json"))) if os.path.exists(os.path.join(d, "META_queries.json")) else \
        json.load(open(os.path.join(q1, "sealed", "META_queries.json")))
    arms = load_arms(d)
    group = {int(k): v["group"] for k, v in meta.items()}
    qset = {int(k): v.get("query_set", "") for k, v in meta.items()}
    if p5 and cand and os.path.isdir(os.path.join(p5, "eval", name)):
        m2 = json.load(open(os.path.join(p5, "eval", name, "META_queries.json")))
        id2q = {v["query_id"]: int(k) for k, v in meta.items()}
        for a, seeds in load_arms(os.path.join(p5, "eval", name)).items():
            if a.startswith(cand):
                arms["ECP-v2"] = {s: {id2q[m2[str(q)]["query_id"]]: v for q, v in pqd.items() if m2[str(q)]["query_id"] in id2q}
                                  for s, pqd in seeds.items()}
    if P6 and os.path.isdir(os.path.join(P6, "gnn", name)):
        m3 = json.load(open(os.path.join(P6, "gnn", name, "META_queries.json")))
        id2q = {v["query_id"]: int(k) for k, v in meta.items()}
        for a, seeds in load_arms(os.path.join(P6, "gnn", name)).items():
            arms[a] = {s: {id2q[m3[str(q)]["query_id"]]: v for q, v in pqd.items() if m3[str(q)]["query_id"] in id2q}
                       for s, pqd in seeds.items()}
    return arms, group, qset


def with_p7_gnn(arms, q1, p7):
    """Sealed-test arms with LightGCN / FeatSAGE replaced by the P7 re-runs (validation-best epochs), matched by
    query id. Returns (arms, {arch: (P7 epochs, P6 epochs)})."""
    d = os.path.join(p7, "gnn_retest", "sealed")
    if not os.path.isdir(d):
        return arms, {}
    meta = json.load(open(os.path.join(q1, "sealed", "META_queries.json")))
    m7 = json.load(open(os.path.join(d, "META_queries.json")))
    id2q = {v["query_id"]: int(k) for k, v in meta.items()}
    ep = {k: (v["epochs"], v["p6_epochs"]) for k, v in
          json.load(open(os.path.join(p7, "gnn_saturation", "GNN_EPOCHS_P7.json"))).items()}
    new = dict(arms)
    for a, seeds in load_arms(d).items():
        new[a.split("_e")[0]] = {s: {id2q[m7[str(q)]["query_id"]]: v for q, v in pqd.items() if m7[str(q)]["query_id"] in id2q}
                                 for s, pqd in seeds.items()}
    return new, ep


def with_p13(arms, q1, p13):
    """Sealed-test arms plus the final ECP (X4, three seeds) of protocol P13, matched by query id, as 'ECP-X'."""
    d = os.path.join(p13, "p13", "sealed")
    if not os.path.isdir(d):
        return arms
    meta = json.load(open(os.path.join(q1, "sealed", "META_queries.json")))
    m13 = json.load(open(os.path.join(d, "META_queries.json")))
    id2q = {v["query_id"]: int(k) for k, v in meta.items()}
    new = dict(arms)
    for a, seeds in load_arms(d).items():
        if a == "X4":
            new["ECP-X"] = {s: {id2q[m13[str(q)]["query_id"]]: v for q, v in pqd.items() if m13[str(q)]["query_id"] in id2q}
                            for s, pqd in seeds.items()}
    return new


def fig_sealed(arms, group, out, labels=None, gnn_note=None):
    tab = arm_table(arms, group)
    label = {**LABEL, **(labels or {})}
    fair = [a for a in ["ECP-X", "ECP-v2", "ECP-GBDT", "ECP-linear", "LightGCN", "FeatSAGE", "MiGCN-ID", "PG-MiGCN", "RWR", "DD-vote+PPI", "Learned-fusion",
                        "Resnik-BMA", "Exomiser-mouse+ppi", "Phenotype-match", "Popularity"] if a in tab]
    fig, ax = plt.subplots(figsize=(6.6, 0.36 * len(fair) + 1.3))
    for i, a in enumerate(fair[::-1]):
        r = tab[a]
        ax.barh(i, r["R@15"], 0.66, color=COLOR[a])
        ax.errorbar(r["R@15"], i, xerr=[[r["R@15"] - r["R15_lo"]], [r["R15_hi"] - r["R@15"]]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.text(r["R15_hi"] + 0.003, i, f"{r['R@15']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(fair))); ax.set_yticklabels([label[a] for a in fair[::-1]])
    ax.set_xlabel("Recall@15 on 583 sealed-test diseases (95% CI, profile-group bootstrap)")
    ax.set_xlim(0, max(tab[a]["R15_hi"] for a in fair) * 1.2); clean(ax)
    leaked = [f"{LEAKED[a]}: {tab[a]['R@15']:.3f}" for a in LEAKED if a in tab]
    notes = [gnn_note] if gnn_note else []
    if "ECP-v2" in tab or "ECP-X" in tab:
        notes.append(T["sealed_note"])
    if leaked:
        notes.append("Not comparable (knowledge base contains the test associations): " + "; ".join(leaked) + ".")
    if notes:
        import textwrap
        fig.text(0.01, 0.0, "\n".join(textwrap.fill(n, 120) for n in notes), fontsize=7.2, color=MUTED, ha="left", va="top")
    ax.set_title("Sealed test: unseen Mendelian diseases", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_topk(arms, out):
    ks = np.unique(np.round(np.logspace(0, 3, 160)).astype(int))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for a in [x for x in ["ECP-v2", "ECP-GBDT", "MiGCN-ID", "RWR", "Resnik-BMA", "Exomiser-mouse+ppi"] if x in arms]:
        s0 = sorted(arms[a])[0]
        r = np.array([x for v in arms[a][s0].values() for x in v["ranks"]])
        ax.plot(ks, [(r <= k).mean() * 100 for k in ks], color=COLOR[a], lw=2.2 if a.startswith("ECP") else 1.4, label=LABEL[a])
    for k in (15, 50):
        ax.axvline(k, color=GRID, lw=0.8, zorder=0)
        ax.text(k * 1.04, 1, f"k = {k}", fontsize=7, color=MUTED)
    ax.set_xscale("log"); ax.set_xlabel("rank cutoff k (19,298 candidate genes)"); ax.set_ylabel("% of true genes ranked ≤ k")
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=7.8, loc="upper left"); clean(ax, "y")
    ax.set_title("Sealed test: cumulative recall", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_ablation(arms, group, out):
    items = []
    names = {"ECP-GBDT_no-neighbour": "− disease-neighbour evidence", "ECP-GBDT_no-phenotype": "− all phenotype features",
             "ECP-GBDT_no-ppi": "− PPI propagation", "ECP-GBDT_no-bma": "− Resnik BMA", "ECP-GBDT_no-prior": "− gene priors",
             "ECP-linear": "GBDT → logistic regression"}
    for b, lab in names.items():
        if b in arms and "ECP-GBDT" in arms:
            x, y = pq(arms, b, "R@15"), pq(arms, "ECP-GBDT", "R@15")
            items.append((lab,) + boot({d: x[d] - y[d] for d in x.keys() & y.keys()}, group))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(items) + 1.0))
    for i, (lab, e, lo, hi) in enumerate(items[::-1]):
        sig = hi < 0 or lo > 0
        ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", ms=6, color=COLOR["ECP-GBDT"] if sig else "#b4b2a9",
                    elinewidth=1.3, capsize=2)
        ax.text(1.01, i, f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=7.8,
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items[::-1]])
    ax.set_xlabel(T["abl_xlabel"]); clean(ax)
    ax.set_title("What EviCal stage 1 relies on (sealed-test ablation)", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_strata(arms, strata, out):
    defs = [("gene seen in training", lambda s: s["gene_seen"]), ("gene never seen in training", lambda s: not s["gene_seen"]),
            ("gene has mouse phenotypes", lambda s: s["mouse"]), ("gene lacks mouse phenotypes", lambda s: not s["mouse"]),
            ("same-name family in training", lambda s: s["family"]), ("no same-name family", lambda s: not s["family"])]
    meths = [a for a in ["ECP-v2", "ECP-GBDT", "MiGCN-ID", "RWR", "Exomiser-mouse+ppi"] if a in arms]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    w = 0.8 / len(meths)
    for j, a in enumerate(meths):
        vals = []
        for lab, fn in defs:
            qs = {q for q, s in strata.items() if fn(s)}
            v = pq(arms, a, "R@15", qs)
            vals.append(np.mean(list(v.values())) if v else np.nan)
        ax.barh(np.arange(len(defs)) - 0.4 + w * (j + 0.5), vals, w * 0.9, color=COLOR[a], label=LABEL[a])
    labels = [f"{lab} (n = {sum(1 for s in strata.values() if fn(s))})" for lab, fn in defs]
    ax.set_yticks(range(len(defs))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Recall@15"); ax.legend(frameon=False, fontsize=7.8, loc="lower right"); clean(ax)
    ax.set_title("Sealed test by stratum", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_robustness(q1, p5, cand, out, gnn_note=None):
    panels = [("sealed", None, "Sealed test\n583 diseases"), ("temporal", None, "Temporal\nfirst published\n≥ 2021"),
              ("sens_pmid", None, "Sealed test,\nno discovery-paper\nevidence"),
              ("patients", "patient_test", "Real patients\nof test\ndiseases"), ("patients", "patient_validation", "Real patients\nof validation\ndiseases"),
              ("patients", "simulated", "Simulated\nnoisy\npatients")]
    meths = ["ECP-v2", "ECP-GBDT", "LightGCN", "FeatSAGE", "MiGCN-ID", "RWR", "Exomiser-mouse+ppi", "Phen2Gene"]
    data = {}
    for name, part, lab in panels:
        if not os.path.isdir(os.path.join(q1, name)):
            continue
        arms, group, qset = setting(q1, name, p5, cand)
        qs = {q for q, s in qset.items() if s == part} if part else None
        data[lab] = {}
        for a in meths:
            if a not in arms or (a == "Phen2Gene" and name != "temporal"):
                continue
            v = pq(arms, a, "R@15", qs)
            if v:
                e, lo, hi = boot(v, group)
                data[lab][a] = (e, lo, hi)
    present = [a for a in meths if any(a in d for d in data.values())]
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    w = 0.82 / len(present)
    for j, a in enumerate(present):
        for i, lab in enumerate(data):
            if a in data[lab]:
                e, lo, hi = data[lab][a]
                x = i - 0.41 + w * (j + 0.5)
                ax.bar(x, e, w * 0.9, color=COLOR[a], label=LABEL[a] if i == next(k for k, l in enumerate(data) if a in data[l]) else None)
                ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    ax.set_xticks(range(len(data))); ax.set_xticklabels(list(data), fontsize=8)
    ax.set_ylabel("Recall@15 (95% CI)"); clean(ax, "y")
    top = max(hi for d in data.values() for (_, _, hi) in d.values())
    ax.set_ylim(0, top * 1.35)
    ax.legend(frameon=False, fontsize=8, ncol=(len(present) + 1) // 2, loc="upper right")
    ax.set_title("Robustness across evaluation settings", loc="left")
    note = ("Phen2Gene is shown only on the temporal set, where its January 2021 knowledge base predates the evaluated "
            "associations by publication year (a proxy: overlap is reduced, not excluded).")
    fig.text(0.01, -0.03, "\n".join([note] + ([gnn_note] if gnn_note else [])), fontsize=7.2, color=MUTED, va="top")
    fig.savefig(out); plt.close(fig)


def fig_cv(q1, out):
    import glob
    per = {}
    for fd in sorted(glob.glob(os.path.join(q1, "cv", "fold*"))):
        for a, seeds in load_arms(fd).items():
            per.setdefault(a, []).append(float(np.mean([v["R@15"] for v in next(iter(seeds.values())).values()])))
    meths = [a for a in ["ECP-GBDT", "ECP-linear", "Learned-fusion", "DD-vote+PPI", "RWR", "MiGCN-ID", "Resnik-BMA", "Phenotype-match"] if a in per]
    if not meths:
        return
    fig, ax = plt.subplots(figsize=(6.2, 0.38 * len(meths) + 1.0))
    for i, a in enumerate(meths[::-1]):
        v = per[a]
        ax.plot(v, [i] * len(v), "o", color=COLOR[a], ms=4.5, alpha=0.85)
        ax.plot([np.mean(v)] * 2, [i - 0.28, i + 0.28], color=INK, lw=1.6)
        ax.text(max(v) + 0.004, i, f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}", va="center", fontsize=7.8)
    ax.set_yticks(range(len(meths))); ax.set_yticklabels([LABEL[a] for a in meths[::-1]])
    ax.set_xlabel("Recall@15 per fold (dots), mean (bar); 5 folds grouped by HPO profile"); clean(ax)
    ax.set_xlim(0, max(max(v) for v in per.values() if v) * 1.25)
    ax.set_title("Cross-validation over development diseases", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_importance(q1, out):
    p = os.path.join(q1, "importance", "importance_validation.json")
    if not os.path.exists(p):
        return
    s = json.load(open(p))["summary"]
    groups = {"neighbour": "disease-neighbour evidence", "phenotype": "all phenotype features", "ppi": "PPI propagation",
              "bma": "Resnik BMA", "prior": "gene priors"}
    items = sorted([(groups[k], s[k]["dR15"]) for k in groups if k in s], key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.barh(range(len(items)), [-v for _, v in items[::-1]], 0.6, color=COLOR["ECP-GBDT"])
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(-v + 0.002, i, f"{-v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items[::-1]])
    ax.set_xlabel("drop in validation Recall@15 when the feature group is permuted"); clean(ax)
    ax.set_title("Permutation importance (validation set)", loc="left")
    fig.savefig(out); plt.close(fig)


def fig_similarity(q1, out):
    p = os.path.join(q1, "audit", "test_strata.json")
    if not os.path.exists(p):
        return
    s = json.load(open(p))
    x = np.array([v["nn_cosine"] for v in s.values()])
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    ax.hist(x, bins=np.linspace(0, 1, 41), color="#86b6ef", edgecolor="white")
    ax.set_xlabel("highest phenotype cosine between a test disease and any training disease")
    ax.set_ylabel("test diseases"); clean(ax, "y")
    ax.set_title(f"Leakage audit: 0 identical profiles; {int((x >= 0.9).sum())} of {len(x)} with cosine ≥ 0.9", loc="left", fontsize=9)
    fig.savefig(out); plt.close(fig)


def fig_dev_selection(p5, out):
    p = os.path.join(p5, "SELECTION.json")
    if not os.path.exists(p):
        return
    sel = json.load(open(p))
    comps = [("dev_clean", "5-fold CV\nclean profiles"), ("dev_noisy", "5-fold CV\nnoisy simulated\npatients"),
             ("temporal_dev", "temporal dev split\ntrain < 2019\ntest 2019-2020"), ("score", "selection score\n(mean of 3)")]
    names = T["dev_names"]
    shades = ["#b4b2a9", "#86b6ef", "#3987e5", "#184f95"]
    cands = list(sel["table"])
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    w = 0.8 / len(cands)
    for j, c in enumerate(cands):
        vals = [sel["table"][c].get(k, np.nan) for k, _ in comps]
        xs = np.arange(len(comps)) - 0.4 + w * (j + 0.5)
        ax.bar(xs, vals, w * 0.9, color=shades[j % 4], label=names.get(c, c) + (T["dev_frozen"] if c == sel["candidate"] and c != "C0_v1" else ""))
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.002, f"{v:.3f}", ha="center", fontsize=6.4, rotation=90)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels([l for _, l in comps], fontsize=8)
    ax.set_ylabel("Recall@15 on development data"); clean(ax, "y")
    ax.set_ylim(0, max(v.get("dev_clean", 0) for v in sel["table"].values()) * 1.45)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax.set_title(T["dev_title"], loc="left", fontsize=9.5)
    fig.text(0.01, -0.10, f"Internally pre-specified rule: {sel['rule']}. Frozen {sel['time']}.", fontsize=7, color=MUTED)
    fig.savefig(out); plt.close(fig)


def fig_sensitivity(p6, out):
    import glob
    panels = []
    for stage, lab in T["sens"]:
        per = {}
        for fd in sorted(glob.glob(os.path.join(p6, stage, "fold*"))):
            for a, seeds in load_arms(fd).items():
                per.setdefault(a, []).append(float(np.mean([m["R@15"] for m in next(iter(seeds.values())).values()])))
        base = next((k for k in per if k.endswith("_default")), None)
        if base:
            items = [(k.split("_", 1)[1], np.array(v) - np.array(per[base][:len(v)])) for k, v in per.items() if k != base]
            panels.append((lab, float(np.mean(per[base])), sorted(items, key=lambda t: t[0])))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 0.33 * max(len(p[2]) for p in panels) + 1.5), squeeze=False)
    for ax, (lab, base, items) in zip(axes[0], panels):
        for i, (k, d) in enumerate(items[::-1]):
            ax.plot(d, [i] * len(d), "o", color="#86b6ef", ms=4)
            ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=COLOR["ECP-GBDT"], lw=2)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items[::-1]], fontsize=8)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(f"change in R@15 vs frozen default ({base:.3f})\ndots = CV folds, bar = mean"); clean(ax)
        ax.set_title(f"Sensitivity of {lab} (development CV)", loc="left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_benchC(p10local, out):
    """Benchmark C (protocol P10b): Recall@15 with its 95% cluster-bootstrap CI for every arm, C_all."""
    import csv
    p = os.path.join(p10local, "table_C_all.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    name = {"ECP-X": "EviCal", "ECP-v2": "EviCal stage 2", "ECP (v1)": "EviCal stage 1",
            "ECP, linear ranker": "EviCal stage 1, linear ranker"}
    # table_C_all.csv rounds to 4 decimals (fusion 0.2005); label with the full-precision value where it exists
    full = {}
    fp = os.path.join(os.path.dirname(os.path.abspath(p10local)), "AllMetrics_Local", "table_benchC_all_metrics.json")
    if os.path.exists(fp):
        alias = {"EviCal stage 1 (linear ranker)": "ECP, linear ranker", "DD-vote + PPI": "DD-vote+PPI", "EviCal": "ECP-X",
                 "EviCal stage 2": "ECP-v2", "EviCal stage 1": "ECP (v1)"}
        full = {alias.get(r["label"], r["label"]): r["R@15"] for r in json.load(open(fp))}
    col = {"ECP-X": "#0d366b", "ECP-v2": "#2a78d6", "ECP (v1)": "#86b6ef", "ECP, linear ranker": "#b9d4f5",
           "MiGCN": COLOR["MiGCN-ID"], "Cardigan (adapted)": "#7a4fbf", "IDLP (adapted)": "#b48ee0", "RWR": COLOR["RWR"]}
    rows = sorted(rows, key=lambda r: float(r["R@15"]))
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        e = float(r["R@15"]); lo, hi = [float(x) for x in r["95% CI"].strip("[]").split(",")]
        c = col.get(r["Method"], "#b4b2a9")
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="round")
        ax.plot([e], [i], "o", ms=8, color=c, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(hi + 0.004, i, f"{full.get(r['Method'], e):.3f}", va="center", fontsize=7.6, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([name.get(r["Method"], r["Method"]) for r in rows])
    ax.set_xlim(0, max(float(r["95% CI"].strip("[]").split(",")[1]) for r in rows) * 1.15)
    ax.set_xlabel("Recall@15 on 2,034 sealed benchmark-C diseases (95% CI, profile-group bootstrap)"); clean(ax)
    fig.text(0.01, 0.0, "Benchmark C (Orphanet, outside the development benchmark) was read once, after EviCal had been frozen. "
             "Seed-averaged over three seeds for the EviCal stages and MiGCN.", fontsize=7.2, color=MUTED, ha="left", va="top")
    fig.savefig(out); plt.close(fig)


def fig_dev_selection_x(p10dev, out):
    """Stage 3 (protocol P10b): development Recall@15 of the candidates (seed 2022), with the frozen choice marked."""
    p = os.path.join(p10dev, "SELECTION_X.json")
    if not os.path.exists(p):
        return
    sel = json.load(open(p))
    comps = [("dev_clean", "5-fold CV\nclean profiles"), ("dev_noisy", "5-fold CV\nnoisy simulated\npatients"),
             ("temporal_dev", "temporal dev split\ntrain < 2019\ntest 2019-2020"), ("score", "selection score\n(mean of 3)")]
    names = {"X0": "X0: EviCal stage 2 (reference)", "X1": "X1: + diffusion", "X2": "X2: + ESM-2 neighbours",
             "X3": "X3: + SapBERT semantic neighbours", "X4": "X4: + all three", "X5": "X5: all three, no noise augmentation"}
    shades = ["#b4b2a9", "#cfe0f7", "#9cc0ee", "#5d9be6", "#0d366b", "#3a6fb6"]
    cands = [c for c in names if c in sel["table"]]
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    w = 0.8 / len(cands)
    for j, c in enumerate(cands):
        vals = [sel["table"][c].get(k, np.nan) for k, _ in comps]
        xs = np.arange(len(comps)) - 0.4 + w * (j + 0.5)
        ax.bar(xs, vals, w * 0.9, color=shades[j], label=names[c] + ("  <- frozen as EviCal" if c == sel.get("adopted") else ""))
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.002, f"{v:.3f}", ha="center", fontsize=6.0, rotation=90)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels([l for _, l in comps], fontsize=8)
    ax.set_ylabel("Recall@15 on development data"); clean(ax, "y")
    ax.set_ylim(0, max(v.get("dev_clean", 0) for v in sel["table"].values()) * 1.55)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax.set_title("Stage 3 candidates: selection on development data only (benchmark C unread)", loc="left", fontsize=9.5)
    fig.text(0.01, -0.10, f"Internally pre-specified rule: {sel['rule']}. Frozen {sel['time']} UTC.", fontsize=7, color=MUTED)
    fig.savefig(out); plt.close(fig)


def fig_failure(p16local, out):
    """P16 (descriptive): Recall@15 of ECP, ECP-core, Cardigan and phenotype cosine in the four cells of gene novelty x
    mouse phenotypes, benchmark-C diseases with one gene."""
    p = os.path.join(p16local, "SUMMARY_P16.json")
    if not os.path.exists(p):
        return
    tax = json.load(open(p))["strata"]["taxonomy"]
    cells = ["known gene, mouse data", "known gene, no mouse data", "new gene, mouse data", "new gene, no mouse data"]
    arms = [("ECP", "#0d366b", "EviCal"), ("ECP-core", "#86b6ef", "EviCal stage 1"), ("Cardigan", "#7a4fbf", "Cardigan (adapted)"),
            ("Phenotype cosine", COLOR["Phenotype-match"], "Phenotype cosine")]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.19
    for j, (k, c, lab) in enumerate(arms):
        xs = [i + (j - 1.5) * w for i in range(len(cells))]
        ys = [tax[cl]["r15"].get(k, 0.0) for cl in cells]
        ax.bar(xs, ys, w * 0.92, color=c, label=lab, edgecolor="white", linewidth=0.8)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.008, f"{y:.2f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([cl.replace(", ", "\n") + f"\n(n = {tax[cl]['n']:,})" for cl in cells])
    ax.set_ylabel("Recall@15"); ax.set_ylim(0, max(tax[cl]["r15"].get("ECP", 0) for cl in cells) * 1.25)
    ax.legend(frameon=False, fontsize=7.6, ncol=4, loc="upper right"); clean(ax, grid="y")
    ax.set_title("Benchmark C, diseases with one gene: where the methods work and where they fail", loc="left")
    fig.text(0.01, -0.14, "Descriptive (post hoc, protocol P16). 'New gene': not associated with any Benchmark B disease. "
             "'Mouse data': at least one MGI phenotype in uPheno.", fontsize=7.2, color=MUTED, ha="left", va="top")
    fig.savefig(out); plt.close(fig)


def _box(ax, x, y, w, h, text, fc, ec="#c3c2b7", fs=7.6, color=INK, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight="bold" if bold else "normal",
            linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0))


def fig_design(out):
    """Study design: what was fixed, selected, opened and deposited, in order (protocol numbers in brackets)."""
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    ax.set_xlim(0, 100); ax.set_ylim(-4, 100); ax.axis("off")
    dev, test, ex, fut = "#eef4fc", "#fde9e2", "#f1f0ec", "#e8f6ef"
    fs = 7.0
    lanes = [("Benchmark A\nMiGCN's OMIM data", 89), ("Benchmark B\nGenCC, 3,953\ndiseases", 67), ("Benchmark C\nOrphanet, 2,034\ndiseases", 44),
             ("After the\nconfirmatory test\n(exploratory)", 23.5), ("Prospective", 5)]
    for t, y in lanes:
        ax.text(0, y, t, fontsize=7.0, color=MUTED, va="center", ha="left", weight="bold", linespacing=1.2)
    _box(ax, 17, 84, 25, 10, "Code audit of MiGCN\n(reported epoch chosen\non test AUROC)", ex, fs=fs)
    _box(ax, 47, 84, 24, 10, "Re-evaluation with\nvalidation-based\nselection [P1]", dev, fs=fs)
    _box(ax, 76, 84, 22.5, 10, "MiGCN close to RWR;\nthe graph file matters\nmore than the model", ex, fs=fs)
    _arrow(ax, 42.6, 89, 46.4, 89); _arrow(ax, 71.6, 89, 75.4, 89)
    xs = (17, 38, 59, 80)
    texts = ("Disease-disjoint split\n+ automated leakage\naudit [P2-P4]", "EviCal stage 1\nfixed [P3]",
             "Sealed test\nopened once [P3]", "Stages 2 and 3\nselected on development\ndata only [P5, P10b]")
    for x, t, fc, ec in zip(xs, texts, (dev, dev, test, dev), ("#c3c2b7", "#c3c2b7", "#e34948", "#c3c2b7")):
        _box(ax, x, 62, 18.5, 10, t, fc, ec=ec, fs=fs)
    for x in xs[:-1]:
        _arrow(ax, x + 19.1, 67, x + 20.4, 67)
    _box(ax, 17, 39, 24, 10, "Construction rule\nfrozen before the\nsource was downloaded [P10a]", dev, fs=fs)
    _box(ax, 45, 39, 20, 10, "Labels sealed\n(SHA-256)", ex, fs=fs)
    _box(ax, 69, 39, 29.5, 10, "Read once, 33 minutes after\nEviCal was frozen:\nconfirmatory test [P10b]", test, ec="#e34948", fs=fs, bold=True)
    _arrow(ax, 41.6, 44, 44.4, 44); _arrow(ax, 65.6, 44, 68.4, 44)
    _arrow(ax, 89.25, 61.4, 89.25, 49.6)
    _box(ax, 17, 18.5, 81.5, 10, "INDIGENA, the closest recent method [P12]   |   second looks: sealed test, temporal set, patients [P13]\n"
         "case studies chosen by a fixed rule [P14]   |   failure analysis [P16]", ex, fs=fs)
    _box(ax, 17, 0, 38, 10, "Predictions of 6 frozen models for\n3,805 diseases without known genes\ndeposited with SHA-256 seals [P11]", fut, fs=fs)
    _box(ax, 60, 0, 38.5, 10, "Evaluation against genes discovered\nafter the deposit, from April 2027", fut, fs=fs)
    _arrow(ax, 55.6, 5, 59.4, 5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=dev, ec="#c3c2b7", label="fixed or selected on development data"),
                       Patch(fc=test, ec="#e34948", label="test labels read (once)"),
                       Patch(fc=fut, ec="#c3c2b7", label="prospective"),
                       Patch(fc=ex, ec="#c3c2b7", label="audit, sealing, exploratory")],
              loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=4, frameon=False, fontsize=6.8)
    fig.savefig(out); plt.close(fig)


def fig_ecp(out):
    """EviCal: identity-free evidence features for every (disease, gene) pair, ranked by a gradient-boosted model."""
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set_xlim(-2, 100); ax.set_ylim(0, 100); ax.axis("off")
    inp = ["Query disease: its HPO profile", "Training diseases and their genes", "MGI mouse phenotypes (uPheno)",
           "BioGRID interactions (>= 2 publications)", "gnomAD, paralogs, GTEx", "ESM-2 protein embeddings", "SapBERT HPO-term embeddings"]
    fam = [("transfer from similar training diseases", "#86b6ef", "1"), ("mouse phenotype match (IC cosine, Resnik)", "#86b6ef", "1"),
           ("network propagation (1-3 hops, RWR)", "#86b6ef", "1-2"), ("gene biology (constraint, paralogs, tissue)", "#2a78d6", "2"),
           ("diffusion of similar diseases' genes", "#0d366b", "3"), ("protein-embedding neighbours", "#0d366b", "3"),
           ("semantic phenotype neighbours", "#0d366b", "3")]
    ax.text(0, 98, "Inputs (no label of any test disease)", fontsize=7.4, color=MUTED, weight="bold")
    ax.text(34, 98, "Evidence features for each (disease, gene) pair", fontsize=7.4, color=MUTED, weight="bold")
    ax.text(80, 98, "Ranking", fontsize=7.4, color=MUTED, weight="bold")
    ys = [86 - i * 13 for i in range(7)]
    for y, t in zip(ys, inp):
        _box(ax, 0, y - 4, 27, 8, t, "#f1f0ec", fs=6.8)
    for y, (t, c, st) in zip(ys, fam):
        _box(ax, 34, y - 4, 34, 8, t, "white", ec=c, fs=6.8)
        ax.text(69.6, y, f"stage {st}", fontsize=6.4, color=c, va="center")
    ax.plot([30.5, 30.5], [ys[-1], ys[0]], color="#c3c2b7", lw=1.0)
    _arrow(ax, 30.5, 47, 33.4, 47)
    ax.plot([76.5, 76.5], [ys[-1], ys[0]], color="#c3c2b7", lw=1.0)
    _arrow(ax, 76.5, 60, 79.4, 60)
    _box(ax, 80, 53, 19, 14, "Gradient-boosted ranker\n(GBDT in stage 1,\nLambdaMART in 2 and 3)", "#eef4fc", ec="#2a78d6", fs=6.8)
    _box(ax, 80, 28, 19, 11, "All 19,298 genes\nranked for the disease", "#eef4fc", ec="#0d366b", fs=6.8, bold=True)
    _arrow(ax, 89.5, 52.4, 89.5, 39.6)
    fig.text(0.01, 0.02, "No parameter belongs to a disease or a gene, so a disease never seen in training is scored through its "
             "evidence. Neighbour-type features use training diseases outside the query's profile group only.",
             fontsize=7.0, color=MUTED, ha="left", va="top")
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1", required=True); ap.add_argument("--p5", default=None); ap.add_argument("--omim", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--p6", default=None)
    ap.add_argument("--p7", default=None, help="Kaggle P7 output folder: GNN re-runs at validation-best epochs")
    ap.add_argument("--p10local", default=None, help="P10 local analysis folder (benchmark C tables)")
    ap.add_argument("--p10dev", default=None, help="P10 development output folder (SELECTION_X.json)")
    ap.add_argument("--p13", default=None, help="P13 Kaggle output folder: the final ECP on the sealed test (exploratory)")
    ap.add_argument("--p16local", default=None, help="P16 local analysis folder (failure analysis)")
    a = ap.parse_args()
    global P6
    P6 = a.p6
    os.makedirs(a.out, exist_ok=True)
    cand = None
    if a.p5 and os.path.exists(os.path.join(a.p5, "FROZEN_ECPv2.json")):
        c = json.load(open(os.path.join(a.p5, "FROZEN_ECPv2.json")))["candidate"]
        cand = None if c == "C0_v1" else c
    arms, group, _ = setting(a.q1, "sealed", a.p5, cand)
    arms7, ep = with_p7_gnn(arms, a.q1, a.p7) if a.p7 else (arms, {})
    rob_note = None
    if ep:
        L, F = ep["LightGCN"], ep["FeatSAGE"]
        fig_sealed(with_p13(arms7, a.q1, a.p13) if a.p13 else arms7, group, os.path.join(a.out, "Fig1_sealed_test_recall15.png"),
                   labels={"LightGCN": f"LightGCN ({L[0]:,} epochs)", "FeatSAGE": f"GraphSAGE adaptation ({F[0]:,} epochs)"},
                   gnn_note=f"GNN baselines re-trained after the review at their validation-best epochs (P7); the "
                            f"earlier P6 values ({L[1]} / {F[1]} epochs) are in Fig. S1.")
        fig_sealed(arms, group, os.path.join(a.out, "FigS1_sealed_test_recall15_P6_GNN.png"),
                   labels={"LightGCN": f"LightGCN ({L[1]} epochs, P6)", "FeatSAGE": f"GraphSAGE adaptation ({F[1]} epochs, P6)"},
                   gnn_note=f"Supplement: GNN baselines at the P6 training length, later found to be under-trained "
                            f"(validation-best {L[0]:,} / {F[0]:,} epochs, Fig. 1).")
        rob_note = (f"LightGCN and GraphSAGE use the P6 training length ({L[1]} / {F[1]} epochs) in every setting; "
                    f"P7 re-trained them for the sealed test only (Fig. 1).")
    else:
        fig_sealed(arms, group, os.path.join(a.out, "Fig1_sealed_test_recall15.png"))
    fig_topk(arms, os.path.join(a.out, "Fig2_sealed_test_cumulative_recall.png"))
    fig_ablation(arms, group, os.path.join(a.out, "Fig3_ablation.png"))
    st = json.load(open(os.path.join(a.q1, "audit", "test_strata.json")))
    fig_strata(arms, {int(k): v for k, v in st.items()}, os.path.join(a.out, "Fig4_strata.png"))
    fig_robustness(a.q1, a.p5, cand, os.path.join(a.out, "Fig5_robustness_settings.png"), rob_note)
    fig_cv(a.q1, os.path.join(a.out, "Fig6_cross_validation.png"))
    fig_importance(a.q1, os.path.join(a.out, "Fig7_permutation_importance.png"))
    fig_similarity(a.q1, os.path.join(a.out, "Fig8_leakage_similarity.png"))
    if a.omim and os.path.exists(a.omim):
        shutil.copy(a.omim, os.path.join(a.out, "Fig9_benchmarkA_OMIM.png"))
    if a.p5:
        fig_dev_selection(a.p5, os.path.join(a.out, "Fig10_EviCal_stage2_selection.png"))
    if a.p6:
        fig_sensitivity(a.p6, os.path.join(a.out, "Fig11_sensitivity.png"))
    if a.p10local:
        fig_benchC(a.p10local, os.path.join(a.out, "Fig12_benchmarkC_recall15.png"))
    if a.p10dev:
        fig_dev_selection_x(a.p10dev, os.path.join(a.out, "Fig13_EviCal_stage3_selection.png"))
    if a.p16local:
        fig_failure(a.p16local, os.path.join(a.out, "Fig14_failure_analysis.png"))
    fig_design(os.path.join(a.out, "Fig15_study_design.png"))
    fig_ecp(os.path.join(a.out, "Fig16_EviCal_overview.png"))
    print("figures ->", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
