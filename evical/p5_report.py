"""P5 report: development selection + frozen ECP-v2 vs frozen ECP-v1 and references on every setting.
All comparisons are paired by query id; CI = cluster bootstrap over HPO profile groups; p = Wilcoxon signed-rank on
per-query log expected rank (continuous; internally pre-specified in P5) with Holm correction, R@15 Wilcoxon also given.
python -m evical.p5_report <p5 out> <q1 out>"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .q1_common import boot, contrasts, load_arms, pq
from .q1_report import write_table

V2 = "ECP-v2"
REFS = ["ECP-GBDT", "MiGCN-ID", "RWR", "Learned-fusion", "Resnik-BMA", "Exomiser-mouse+ppi", "Phen2Gene"]
LABEL = {"ECP-GBDT": "ECP-v1", "MiGCN-ID": "MiGCN", "Exomiser-mouse+ppi": "Exomiser (mouse+PPI)"}
METRICS = ["R@1", "R@5", "R@15", "R@50", "MAP", "AUROC"]
COL = {V2: "#2a78d6", "ECP-GBDT": "#86b6ef", "MiGCN-ID": "#52514e", "RWR": "#b4b2a9", "Exomiser-mouse+ppi": "#eb6834",
       "Phen2Gene": "#eda100", "Learned-fusion": "#c3c2b7", "Resnik-BMA": "#898781"}


def keyed(d, keep=None, rename=None):
    """Arms of a run dir re-keyed by query id (stable across variants), with LOGRANK = -mean log expected rank."""
    p = os.path.join(d, "META_queries.json")
    if not os.path.isdir(d) or not os.path.exists(p):
        return {}, {}, {}
    qm = json.load(open(p))
    arms = {}
    for arm, seeds in load_arms(d).items():
        if keep and arm not in keep:
            continue
        name = rename(arm) if rename else arm
        arms[name] = {s: {qm[str(q)]["query_id"]: dict(v, LOGRANK=-float(np.mean(np.log(v["ranks"]))))
                          for q, v in pqd.items()} for s, pqd in seeds.items()}
    group = {v["query_id"]: v["group"] for v in qm.values()}
    qset = {v["query_id"]: v.get("query_set", "") for v in qm.values()}
    return arms, group, qset


def lab(a, name):
    """Phen2Gene's January 2021 knowledge base contains the pre-2021 associations: knowledge-leaked (†) everywhere
    except on the temporal set (associations first published >= 2021)."""
    return LABEL.get(a, a) + (" †" if a == "Phen2Gene" and not name.startswith("temporal") else "")


def setting_table(name, arms, group, out, queries=None):
    order = [a for a in [V2] + REFS if a in arms]
    rows = []
    for a in order:
        r = [lab(a, name)]
        for m in METRICS:
            v = pq(arms, a, m, queries)
            r.append(round(float(np.mean(list(v.values()))), 4) if v else float("nan"))
        e, lo, hi = boot(pq(arms, a, "R@15", queries), group)
        r += [f"[{lo:.3f}, {hi:.3f}]", len(pq(arms, a, "R@15", queries)), len(arms[a])]
        rows.append(r)
    md = write_table(os.path.join(out, f"table_{name}"), ["Method"] + METRICS + ["R@15 95% CI", "n", "seeds"], rows)
    pairs = [(V2, b) for b in order if b != V2]
    cons = contrasts(arms, pairs, group, metrics=("R@15", "MAP", "R@50", "AUROC", "LOGRANK"), queries=queries) if V2 in arms else {}
    crow = [[lab(k.split(" - ")[1], name)] +
            [f"{v[m]['diff']:+.4f} [{v[m]['lo']:+.4f}, {v[m]['hi']:+.4f}]" for m in ("R@15", "MAP", "R@50", "AUROC")] +
            [f"{v['LOGRANK']['p']:.2g}", f"{v['LOGRANK']['p_holm']:.2g}", f"{v['R@15']['p']:.2g}", v["R@15"]["n"]]
            for k, v in cons.items()]
    md2 = write_table(os.path.join(out, f"contrasts_{name}"),
                      ["ECP-v2 minus", "ΔR@15 [95% CI]", "ΔMAP", "ΔR@50", "ΔAUROC", "p (log-rank, Wilcoxon)", "Holm p",
                       "p (R@15)", "n"], crow) if crow else ""
    return rows, cons, md, md2


def main(p5, q1):
    out = os.path.join(p5, "report"); os.makedirs(out, exist_ok=True)
    figs = os.path.join(out, "figs"); os.makedirs(figs, exist_ok=True)
    lines = ["# ECP-v2 (protocol P5) results", ""]
    S = {}
    sel_p = os.path.join(p5, "SELECTION.json")
    if os.path.exists(sel_p):
        sel = json.load(open(sel_p))
        rows = [[c, round(v.get("dev_clean", np.nan), 4), round(v.get("dev_noisy", np.nan), 4),
                 round(v.get("temporal_dev", np.nan), 4), round(v["score"], 4)] for c, v in sel["table"].items()]
        lines += ["## 1. Development selection (CV clean, CV noisy, temporal-dev 2019; development diseases only)", "",
                  write_table(os.path.join(out, "table_dev_selection"),
                              ["Candidate", "CV clean R@15", "CV noisy R@15", "temporal-dev R@15", "selection score"], rows),
                  "", f"Rule: {sel['rule']}. Best: **{sel['best']}**; frozen ECP-v2 = **{sel['candidate']}** "
                      f"(frozen {sel['time']}).", ""]
        S["selection"] = sel
        _fig_selection(sel, os.path.join(figs, "fig_p5_dev_selection.png"))
        cand = sel["candidate"]
    else:
        cand = None
    overview = {}
    for setting in ("sealed", "temporal", "sens_pmid", "patients"):
        v2_arms, group, qset = keyed(os.path.join(p5, "eval", setting), rename=lambda a: V2 if cand and a.startswith(cand) else a)
        v1_arms, g1, qs1 = keyed(os.path.join(q1, setting), keep=set(REFS))
        if not v2_arms and not v1_arms:
            continue
        arms = {**v1_arms, **{k: v for k, v in v2_arms.items() if k == V2}}
        group = {**g1, **group}; qset = {**qs1, **qset}
        parts = {"all": None}
        if setting == "patients":
            parts = {s: {q for q, v in qset.items() if v == s} for s in ("patient_test", "patient_validation", "simulated")}
        for part, qs in parts.items():
            tag = setting if part == "all" else f"{setting}_{part}"
            rows, cons, md, md2 = setting_table(tag, arms, group, out, qs)
            lines += [f"## {tag}", "", md, "", md2, ""]
            S[tag] = dict(rows=rows, contrasts=cons)
            overview[tag] = {r[0]: (r[3], r[7]) for r in rows}
            if setting == "sealed":
                _strata(arms, group, os.path.join(q1, "audit", "test_strata.json"), os.path.join(q1, "sealed", "META_queries.json"),
                        out, lines, S)
    if overview:
        _fig_overview(overview, os.path.join(figs, "fig_p5_overview.png"))
    lines += ["", "† knowledge-leaked reference: Phen2Gene's January 2021 knowledge base already contains the evaluated "
                  "pre-2021 disease-gene associations (it is fair only on the temporal set).",
              "", "Second-look caveat: the sealed, temporal, patient and sensitivity sets were already used to evaluate "
                  "ECP-v1 (P3/P4). ECP-v2 was designed after seeing ECP-v1's aggregate weaknesses, but selected on "
                  "development data only (SELECTION.json) and frozen before this evaluation."]
    open(os.path.join(out, "README_P5.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(S, open(os.path.join(out, "SUMMARY_P5.json"), "w"), indent=1, default=str)
    print("P5 report:", out)


def _strata(arms, group, strata_p, meta_p, out, lines, S):
    if V2 not in arms or not os.path.exists(strata_p):
        return
    qm = json.load(open(meta_p)); st = json.load(open(strata_p))
    by = {qm[k]["query_id"]: v for k, v in st.items() if k in qm}
    defs = {"positive gene seen in training": lambda s: s["gene_seen"], "positive gene NOT seen in training": lambda s: not s["gene_seen"],
            "gene has mouse phenotypes": lambda s: s["mouse"], "gene lacks mouse phenotypes": lambda s: not s["mouse"]}
    rows = []
    for lab, fn in defs.items():
        qs = {q for q, s in by.items() if fn(s)}
        r = [lab, len(qs)]
        for a in (V2, "ECP-GBDT", "MiGCN-ID", "RWR"):
            v = pq(arms, a, "R@15", qs) if a in arms else {}
            r.append(round(float(np.mean(list(v.values()))), 4) if v else float("nan"))
        x, y = pq(arms, V2, "R@15", qs), pq(arms, "ECP-GBDT", "R@15", qs)
        e, lo, hi = boot({d: x[d] - y[d] for d in x.keys() & y.keys()}, group)
        r.append(f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append(r)
    lines += ["### sealed: strata", "", write_table(os.path.join(out, "table_sealed_strata_v2"),
                                                     ["Stratum", "n", "ECP-v2", "ECP-v1", "MiGCN", "RWR", "v2 − v1 ΔR@15"], rows), ""]
    S["sealed_strata"] = rows


def _fig_selection(sel, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comps = [("dev_clean", "CV clean"), ("dev_noisy", "CV noisy"), ("temporal_dev", "temporal-dev"), ("score", "selection score")]
    cands = list(sel["table"])
    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=160)
    w = 0.8 / len(cands)
    shades = ["#b4b2a9", "#86b6ef", "#3987e5", "#184f95"]
    for j, c in enumerate(cands):
        vals = [sel["table"][c].get(k, np.nan) for k, _ in comps]
        ax.bar(np.arange(len(comps)) + (j - (len(cands) - 1) / 2) * w, vals, w * 0.92, color=shades[j % 4],
               label=c + (" (frozen)" if c == sel["candidate"] else ""), edgecolor="#0b0b0b" if c == sel["candidate"] else "none")
    ax.set_xticks(range(len(comps))); ax.set_xticklabels([l for _, l in comps])
    ax.set_ylabel("Recall@15 (development)", color="#52514e"); ax.legend(fontsize=7.5, frameon=False, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("ECP-v2 candidates on development data", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _fig_overview(ov, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    settings = list(ov)
    methods = [m for m in ["ECP-v2", "ECP-v1", "MiGCN", "RWR", "Exomiser (mouse+PPI)", "Phen2Gene"] if any(m in ov[s] for s in settings)]
    colors = {"ECP-v2": "#2a78d6", "ECP-v1": "#86b6ef", "MiGCN": "#52514e", "RWR": "#b4b2a9",
              "Exomiser (mouse+PPI)": "#eb6834", "Phen2Gene": "#eda100"}
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=160)
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        xs = np.arange(len(settings)) + (j - (len(methods) - 1) / 2) * w
        vals = [ov[s].get(m, (np.nan, 0))[0] for s in settings]
        ax.bar(xs, vals, w * 0.92, color=colors[m], label=m)
    ax.set_xticks(range(len(settings))); ax.set_xticklabels([s.replace("patients_", "patients\n").replace("_", " ") for s in settings], fontsize=8)
    ax.set_ylabel("Recall@15", color="#52514e"); ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("ECP-v2 vs ECP-v1 and references across evaluation settings", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
