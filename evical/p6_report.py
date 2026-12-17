"""P6 report: modern GNN baselines vs ECP / ECP-v2, prospective GenCC check, hyper-parameter sensitivity.
python -m evical.p6_report <p6 out> <q1 out> <p5 out>"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from .p5_report import keyed
from .q1_common import arm_table, boot, contrasts, load_arms, pq
from .q1_report import write_table

LAB = {"ECP-v2": "ECP-v2", "ECP-GBDT": "ECP (v1)", "MiGCN-ID": "MiGCN", "LightGCN": "LightGCN", "FeatSAGE": "GraphSAGE adaptation (phenotype features + gene ID)",
       "RWR": "RWR", "Exomiser-mouse+ppi": "Exomiser (mouse + PPI)", "Exomiser-human+mouse+fish+ppi": "Exomiser (full)",
       "Phen2Gene": "Phen2Gene", "Learned-fusion": "Learned linear fusion", "Resnik-BMA": "Resnik phenotype match"}
ORDER = ["ECP-v2", "ECP-GBDT", "LightGCN", "FeatSAGE", "MiGCN-ID", "RWR", "Learned-fusion", "Resnik-BMA",
         "Exomiser-mouse+ppi", "Exomiser-human+mouse+fish+ppi", "Phen2Gene"]
METRICS = ["R@1", "R@15", "R@50", "MAP", "AUROC"]


def table(tag, arms, group, out, queries=None, leaked=()):
    tab = arm_table(arms, group, metrics=METRICS, queries=queries)
    order = [a for a in ORDER if a in tab]
    rows = [[LAB.get(a, a) + (" †" if a in leaked else ""), tab[a]["n"], tab[a]["seeds"]] + [round(tab[a][m], 4) for m in METRICS] +
            [f"[{tab[a]['R15_lo']:.3f}, {tab[a]['R15_hi']:.3f}]"] for a in order]
    md = write_table(os.path.join(out, f"table_{tag}"), ["Method", "n", "seeds"] + METRICS + ["R@15 95% CI"], rows)
    lead = "ECP-v2" if "ECP-v2" in arms else "ECP-GBDT"
    pairs = [(lead, b) for b in order if b != lead and b not in leaked]
    cons = contrasts(arms, pairs, group, metrics=("R@15", "MAP", "AUROC", "LOGRANK"), queries=queries)
    crow = [[LAB.get(k.split(" - ")[1], k)] + [f"{v[m]['diff']:+.4f} [{v[m]['lo']:+.4f}, {v[m]['hi']:+.4f}]" for m in ("R@15", "MAP", "AUROC")] +
            [f"{v['LOGRANK']['p']:.2g}", f"{v['LOGRANK']['p_holm']:.2g}", v["R@15"]["n"]] for k, v in cons.items()]
    md2 = write_table(os.path.join(out, f"contrasts_{tag}"), [f"{LAB[lead]} minus", "ΔR@15 [95% CI]", "ΔMAP", "ΔAUROC",
                                                               "p (log-rank)", "Holm p", "n"], crow) if crow else ""
    return tab, md, md2


def merged(p6, q1, p5, setting):
    """Arms keyed by query id: references from P4 (q1), ECP-v2 from P5, GNN baselines from P6."""
    fz = json.load(open(os.path.join(p5, "FROZEN_ECPv2.json")))["candidate"] if os.path.exists(os.path.join(p5, "FROZEN_ECPv2.json")) else None
    a1, g1, s1 = keyed(os.path.join(q1, setting), keep={"ECP-GBDT", "MiGCN-ID", "RWR", "Exomiser-mouse+ppi", "Phen2Gene", "Learned-fusion"})
    a2, g2, s2 = keyed(os.path.join(p5, "eval", setting), rename=lambda a: "ECP-v2" if fz and a.startswith(fz) else a)
    a3, g3, s3 = keyed(os.path.join(p6, "gnn", setting))
    arms = {**a1, **{k: v for k, v in a2.items() if k == "ECP-v2"}, **a3}
    return arms, {**g1, **g2, **g3}, {**s1, **s2, **s3}


def main(p6, q1, p5):
    out = os.path.join(p6, "report"); os.makedirs(out, exist_ok=True)
    figs = os.path.join(out, "figs"); os.makedirs(figs, exist_ok=True)
    L = ["# P6 results: modern GNN baselines, prospective check, sensitivity", ""]
    S = {}
    ep = os.path.join(p6, "gnn", "GNN_EPOCHS.json")
    if os.path.exists(ep):
        e = json.load(open(ep))
        L += ["## 1. Modern GNN baselines", "", "Epochs selected on the benchmark-B validation split only: " +
              ", ".join(f"{k} {v['epochs']} (val R@15 {v['val_R15']:.4f})" for k, v in e.items()), ""]
        for setting, parts in (("sealed", {"all": None}), ("temporal", {"all": None}),
                               ("patients", {"patient_test": "patient_test", "patient_validation": "patient_validation", "simulated": "simulated"})):
            arms, group, qset = merged(p6, q1, p5, setting)
            if not any(a in arms for a in ("LightGCN", "FeatSAGE")):
                continue
            for part, qs_name in parts.items():
                qs = None if qs_name is None else {q for q, s in qset.items() if s == qs_name}
                tag = f"gnn_{setting}" + ("" if part == "all" else f"_{part}")
                leaked = () if setting == "temporal" else ("Phen2Gene",)
                tab, md, md2 = table(tag, arms, group, out, qs, leaked)
                S[tag] = tab
                L += [f"### {tag}", "", md, "", md2, ""]
    pp = os.path.join(p6, "prospective")
    if os.path.exists(os.path.join(pp, "META_prospective.json")):
        info = json.load(open(os.path.join(pp, "META_prospective.json")))
        L += ["## 2. Prospective check (GenCC associations added after the snapshot)", "", "```", json.dumps(info, indent=1), "```", ""]
        if os.path.exists(os.path.join(pp, "META_queries.json")):
            arms, group, qset = keyed(pp)
            fz = json.load(open(os.path.join(p5, "FROZEN_ECPv2.json")))["candidate"]
            arms = {("ECP-v2" if a.startswith(fz) else a): v for a, v in arms.items()}
            for part in ["all"] + sorted(set(qset.values())):
                qs = None if part == "all" else {q for q, s in qset.items() if s == part}
                # pairs first published before 2024 may already be in Exomiser's (2406) / Phen2Gene's (2021) human data
                leaked = () if part.endswith("_recent") else ("Exomiser-human+mouse+fish+ppi", "Phen2Gene")
                tab, md, md2 = table(f"prospective_{part}", arms, group, out, qs, leaked)
                S[f"prospective_{part}"] = tab
                L += [f"### prospective: {part} (n = {len(qs) if qs is not None else len(qset)})", "", md, "", md2, ""]
    for stage, lab in (("sens_v1", "ECP (v1)"), ("sens_v2", "ECP-v2")):
        folds = sorted(glob.glob(os.path.join(p6, stage, "fold*")))
        if not folds:
            continue
        per = {}
        for fd in folds:
            for a, seeds in load_arms(fd).items():
                v = next(iter(seeds.values()))
                per.setdefault(a, []).append((np.mean([m["R@15"] for m in v.values()]), np.mean([m["MAP"] for m in v.values()])))
        base = next(k for k in per if k.endswith("_default"))
        rows = []
        for a, vals in sorted(per.items(), key=lambda kv: (kv[0] != base, kv[0])):
            r15 = np.array([x[0] for x in vals]); b15 = np.array([x[0] for x in per[base]][:len(vals)])
            rows.append([a.replace(stage[-2:] + "_", ""), len(vals), round(float(r15.mean()), 4), round(float(r15.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                         f"{float((r15 - b15).mean()):+.4f}", round(float(np.mean([x[1] for x in vals])), 4)])
        L += [f"## 3. Sensitivity of {lab} (5-fold CV on development diseases; one setting changed at a time)", "",
              write_table(os.path.join(out, f"table_{stage}"), ["Setting", "folds", "R@15 mean", "R@15 SD", "Δ vs default", "MAP"], rows), ""]
        S[stage] = rows
    open(os.path.join(out, "README_P6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(S, open(os.path.join(out, "SUMMARY_P6.json"), "w"), indent=1, default=float)
    print("P6 report:", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
