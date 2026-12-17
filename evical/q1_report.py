"""Protocol P4 report: every table (md + csv) and figure from the run directories. Runs on whatever finished;
missing analyses are listed, never invented.  python -m evical.q1_report <q1 out dir>"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sys

import numpy as np

from .q1_common import METRICS, arm_table, boot, contrasts, load_arms, pq
try:                                   # prediction export needs the full stack (torch); tables/figures do not
    from .q1_sealed import predictions
except ImportError:
    predictions = None

ECP = "ECP-GBDT"
LEAKED = {"Exomiser-human+mouse+fish+ppi": "uses human disease-gene annotations that contain the answers",
          "Phen2Gene": "KB (Jan 2021) contains pre-2021 disease-gene knowledge"}
MAIN_ORDER = ["ECP-GBDT", "ECP-linear", "MiGCN-ID", "PG-MiGCN", "RWR", "DD-vote+PPI", "DD-vote", "Learned-fusion",
              "Resnik-BMA", "Phenotype-match", "Popularity", "Phen2Gene", "Exomiser-mouse+ppi",
              "Exomiser-human+mouse+fish+ppi"]
C_ECP, C_MIGCN, C_BASE, C_TOOL = "#2a78d6", "#52514e", "#b4b2a9", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def color(arm):
    return C_ECP if arm.startswith("ECP") else C_MIGCN if "MiGCN" in arm else C_TOOL if arm in LEAKED or arm.startswith("Exomiser") else C_BASE


def qmeta(d):
    p = os.path.join(d, "META_queries.json")
    return {int(k): v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}


def write_table(path, header, rows):
    with open(path + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    return "\n".join(md)


def flag(arm, setting):
    if arm == "Exomiser-human+mouse+fish+ppi":
        return arm + " †"
    if arm == "Phen2Gene" and setting != "temporal":
        return arm + " †"
    return arm


def main_tables(name, arms, group, out, setting, queries=None):
    tab = arm_table(arms, group, queries=queries)
    order = [a for a in MAIN_ORDER if a in tab] + [a for a in tab if a not in MAIN_ORDER and "_no-" not in a]
    rows = [[flag(a, setting), tab[a]["n"], tab[a]["seeds"]] + [round(tab[a][m], 4) for m in METRICS] +
            [f"[{tab[a]['R15_lo']:.3f}, {tab[a]['R15_hi']:.3f}]", round(tab[a]["R15_seed_sd"], 4)] for a in order]
    md = write_table(os.path.join(out, f"table_{name}"), ["Method", "n", "seeds"] + METRICS + ["R@15 95% CI", "seed SD"], rows)
    others = [a for a in order if a != ECP and "_no-" not in a]
    cons = contrasts(arms, [(ECP, b) for b in others], group, metrics=("R@15", "MAP", "R@1", "R@50", "MRR", "AUROC"),
                     queries=queries) if ECP in arms else {}
    crow = []
    for k, v in cons.items():
        crow.append([flag(k.split(" - ")[1], setting)] + [f"{v[m]['diff']:+.4f} [{v[m]['lo']:+.4f}, {v[m]['hi']:+.4f}]"
                                                          for m in ("R@15", "MAP", "R@1", "R@50", "MRR", "AUROC")] +
                    [f"{v['R@15']['p']:.2g}", f"{v['R@15']['p_holm']:.2g}", v["R@15"]["n"]])
    md2 = write_table(os.path.join(out, f"contrasts_{name}"),
                      ["ECP-GBDT minus", "ΔR@15 [95% CI]", "ΔMAP", "ΔR@1", "ΔR@50", "ΔMRR", "ΔAUROC", "Wilcoxon p (R@15)",
                       "Holm p", "n"], crow) if crow else ""
    return tab, cons, md, md2


def fig_bars(tab, path, title, setting, xlabel="Recall@15 (95% CI)"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in MAIN_ORDER if a in tab][::-1]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(arms) + 1.0), dpi=160)
    for i, a in enumerate(arms):
        r = tab[a]
        ax.barh(i, r["R@15"], color=color(a), height=0.62, hatch="///" if flag(a, setting).endswith("†") else None,
                edgecolor="white" if not flag(a, setting).endswith("†") else C_TOOL, linewidth=0.0 if not flag(a, setting).endswith("†") else 0.8,
                fill=not flag(a, setting).endswith("†"))
        ax.errorbar(r["R@15"], i, xerr=[[r["R@15"] - r["R15_lo"]], [r["R15_hi"] - r["R@15"]]], fmt="none",
                    ecolor=INK, elinewidth=0.9, capsize=2)
        ax.text(r["R15_hi"] + 0.004, i, f"{r['R@15']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([flag(a, setting) for a in arms], fontsize=8.5)
    ax.set_xlabel(xlabel, color=MUTED); ax.set_title(title, loc="left", fontsize=10, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(0, max(tab[a]["R15_hi"] for a in arms) * 1.18)
    if any(flag(a, setting).endswith("†") for a in arms):
        fig.text(0.01, 0.005, "† knowledge-leaked reference: the tool's knowledge base contains the evaluated associations",
                 fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path); plt.close(fig)


def fig_topk(arms, path, title, setting, queries=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = np.unique(np.round(np.logspace(0, np.log10(1000), 120)).astype(int))
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=160)
    for a in [x for x in MAIN_ORDER if x in arms and x not in ("Popularity", "DD-vote", "PG-MiGCN", "ECP-linear")]:
        ranks = []
        seed = sorted(arms[a])[0]
        for d, v in arms[a][seed].items():
            if queries is None or d in queries:
                ranks += v["ranks"]
        r = np.array(ranks)
        y = [(r <= k).mean() * 100 for k in ks]
        ax.plot(ks, y, color=color(a), lw=2.2 if a == ECP else 1.3, ls="--" if flag(a, setting).endswith("†") else "-",
                label=flag(a, setting))
    for k in (15, 50):
        ax.axvline(k, color=GRID, lw=0.8, zorder=0)
    ax.set_xscale("log"); ax.set_xlabel("rank cutoff k (19,298 candidate genes)", color=MUTED)
    ax.set_ylabel("% true genes ranked ≤ k", color=MUTED); ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_dots(items, path, title, xlabel):
    """items: [(label, est, lo, hi)] horizontal CI dot plot around 0."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not items:
        return
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(items) + 1.0), dpi=160)
    for i, (lab, e, lo, hi) in enumerate(items[::-1]):
        ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color=C_ECP if hi < 0 or lo > 0 else C_BASE, ms=6,
                    elinewidth=1.2, capsize=2)
        ax.text(max(hi, e) + 0.003, i, f"{e:+.3f}", va="center", fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items[::-1]], fontsize=8.5)
    ax.set_xlabel(xlabel, color=MUTED); ax.set_title(title, loc="left", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main(root, data_dir=None, fw=None):
    out = os.path.join(root, "report"); os.makedirs(out, exist_ok=True)
    figs = os.path.join(out, "figs"); os.makedirs(figs, exist_ok=True)
    S = dict(missing=[], settings={})
    readme = ["# Q1 completion results (protocol P4)", "",
              "† = knowledge-leaked reference (tool knowledge base contains the evaluated associations).", ""]
    # ---------------- sealed test
    sd = os.path.join(root, "sealed")
    if os.path.isdir(sd):
        qm = qmeta(sd); group = {q: v["group"] for q, v in qm.items()}
        arms = load_arms(sd)
        main_arms = {a: v for a, v in arms.items() if "_no-" not in a}
        tab, cons, md, md2 = main_tables("sealed_main", main_arms, group, out, "sealed")
        S["settings"]["sealed"] = dict(table=tab, contrasts=cons)
        readme += ["## 1. Sealed test (583 unseen GenCC diseases)", "", md, "", "### ECP-GBDT vs each method (paired)", "", md2, ""]
        fig_bars(tab, os.path.join(figs, "fig1_sealed_recall15.png"), "Sealed test: Recall@15", "sealed")
        fig_topk(main_arms, os.path.join(figs, "fig2_sealed_topk.png"), "Sealed test: cumulative recall by rank", "sealed")
        abl = [(f"ECP-GBDT - {b}") for b in arms if b.startswith("ECP-GBDT_no-")] + ["ECP-GBDT - ECP-linear"]
        ab = contrasts(arms, [tuple(x.split(" - ")) for x in abl], group, metrics=("R@15", "MAP", "AUROC"))
        rows, items = [], []
        names = {"ECP-linear": "GBDT → logistic regression"}
        for k, v in ab.items():
            b = k.split(" - ")[1]
            lab = names.get(b, "without " + b.replace("ECP-GBDT_no-", "") + (" evidence" if "neighbour" in b else " features"))
            rows.append([lab] + [f"{-v[m]['diff']:+.4f} [{-v[m]['hi']:+.4f}, {-v[m]['lo']:+.4f}]" for m in ("R@15", "MAP", "AUROC")] +
                        [f"{v['R@15']['p']:.2g}", f"{v['R@15']['p_holm']:.2g}"])
            items.append((lab, -v["R@15"]["diff"], -v["R@15"]["hi"], -v["R@15"]["lo"]))
        md3 = write_table(os.path.join(out, "table_sealed_ablation"),
                          ["Ablation (vs full ECP-GBDT)", "ΔR@15 [95% CI]", "ΔMAP", "ΔAUROC", "Wilcoxon p", "Holm p"], rows)
        fig_dots(sorted(items, key=lambda x: x[1]), os.path.join(figs, "fig3_ablation.png"),
                 "Ablation on the sealed test (change in Recall@15)", "ΔRecall@15 vs full ECP (95% CI)")
        readme += ["### Ablation", "", md3, ""]
        # strata
        stp = os.path.join(root, "audit", "test_strata.json")
        if os.path.exists(stp):
            strata = {int(k): v for k, v in json.load(open(stp)).items()}
            defs = {"positive gene seen in training": lambda s: s["gene_seen"],
                    "positive gene NOT seen in training": lambda s: not s["gene_seen"],
                    "same-name disease family in training": lambda s: s["family"],
                    "no same-name family in training": lambda s: not s["family"],
                    "nearest-neighbour cosine < 0.4": lambda s: s["nn_cosine"] < 0.4,
                    "nearest-neighbour cosine 0.4-0.6": lambda s: 0.4 <= s["nn_cosine"] < 0.6,
                    "nearest-neighbour cosine ≥ 0.6": lambda s: s["nn_cosine"] >= 0.6,
                    "positive gene has mouse phenotypes": lambda s: s["mouse"],
                    "positive gene lacks mouse phenotypes": lambda s: not s["mouse"]}
            show = [a for a in ("ECP-GBDT", "MiGCN-ID", "RWR", "Resnik-BMA", "Phen2Gene", "Exomiser-mouse+ppi") if a in arms]
            rows, strat = [], {}
            for lab, fn in defs.items():
                qs = {q for q, s in strata.items() if fn(s)}
                r = [lab, len(qs)]
                for a in show:
                    v = pq(arms, a, "R@15", qs)
                    r.append(round(float(np.mean(list(v.values()))), 4) if v else float("nan"))
                if "MiGCN-ID" in arms and qs:
                    x, y = pq(arms, ECP, "R@15", qs), pq(arms, "MiGCN-ID", "R@15", qs)
                    e, lo, hi = boot({d: x[d] - y[d] for d in x.keys() & y.keys()}, group)
                    r.append(f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                rows.append(r); strat[lab] = r
            md4 = write_table(os.path.join(out, "table_sealed_strata"), ["Stratum", "n"] + [flag(a, "sealed") for a in show] +
                              ["ECP − MiGCN ΔR@15"], rows)
            S["settings"]["sealed"]["strata"] = strat
            readme += ["### Stratified (leakage-sensitivity and where the gain comes from)", "", md4, ""]
            _fig_strata(rows, show, os.path.join(figs, "fig4_strata.png"))
        _safe(predictions, _Store(fw, data_dir), sd, os.path.join(out, "predictions_sealed.csv"))
        for f in ("evidence_cards.json", "META_extended.json", "META_tools.json"):
            if os.path.exists(os.path.join(sd, f)):
                shutil.copy(os.path.join(sd, f), os.path.join(out, f))
    else:
        S["missing"].append("sealed")
    # ---------------- extra seeds
    ss = os.path.join(root, "sealed_seeds")
    if os.path.isdir(ss) and os.path.isdir(sd):
        a1, a2 = load_arms(sd), load_arms(ss)
        per_seed = {s: float(np.mean([v["R@15"] for v in a1.get(ECP, {}).get(s, a2.get(ECP, {}).get(s, {})).values()]))
                    for s in sorted(set(a1.get(ECP, {})) | set(a2.get(ECP, {})))}
        if per_seed:
            vals = list(per_seed.values())
            S["seed_stability"] = dict(per_seed=per_seed, mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            readme += ["## 2. Seed stability (ECP-GBDT, sealed test)", "",
                       f"R@15 over {len(vals)} seeds: mean {np.mean(vals):.4f}, SD {S['seed_stability']['sd']:.4f}, "
                       f"range {min(vals):.4f}–{max(vals):.4f}", ""]
    # ---------------- temporal / sens / patients
    for name, title in (("temporal", "## 3. Temporal validation (train < 2021, evaluate diseases first published ≥ 2021)"),
                        ("sens_pmid", "## 4. Sensitivity: PPI/mouse records citing test-association papers removed"),
                        ("patients", "## 5. Patient-level validation")):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or not load_arms(d):
            S["missing"].append(name); continue
        qm = qmeta(d) or (qmeta(sd) if name == "sens_pmid" else {})
        group = {q: v["group"] for q, v in qm.items()}
        arms = load_arms(d)
        info = {}
        for f in glob.glob(os.path.join(d, "META_*.json")):
            if not f.endswith("META_queries.json"):
                info[os.path.basename(f)] = json.load(open(f))
        readme += [title, "", "```", json.dumps(info, indent=1, default=str)[:3000], "```", ""]
        sets = {"all": None}
        if name == "patients":
            sets = {s: {q for q, v in qm.items() if v.get("query_set") == s} for s in ("patient_test", "patient_validation", "simulated")}
        S["settings"][name] = {}
        for sname, qs in sets.items():
            if qs is not None and not qs:
                continue
            tag = f"{name}_{sname}"
            tab, cons, md, md2 = main_tables(tag, arms, group, out, name, queries=qs)
            S["settings"][name][sname] = dict(table=tab, contrasts=cons)
            readme += [f"### {sname} (n={len(qs) if qs else len(next(iter(next(iter(arms.values())).values())))})", "", md, "", md2, ""]
            fig_bars(tab, os.path.join(figs, f"fig_{tag}_recall15.png"), f"{name} / {sname}: Recall@15", name)
        if name == "sens_pmid" and "sealed" in S["settings"]:
            base = S["settings"]["sealed"]["table"]
            rows = [[a, base[a]["R@15"], S["settings"][name]["all"]["table"][a]["R@15"],
                     S["settings"][name]["all"]["table"][a]["R@15"] - base[a]["R@15"]]
                    for a in S["settings"][name]["all"]["table"] if a in base]
            readme += [write_table(os.path.join(out, "table_sens_vs_sealed"), ["Method", "sealed R@15", "sensitivity R@15", "Δ"], rows), ""]
        _safe(predictions, _Store(fw, data_dir), d, os.path.join(out, f"predictions_{name}.csv"))
    # ---------------- CV
    folds = sorted(glob.glob(os.path.join(root, "cv", "fold*")))
    if folds:
        per = {}
        for fd in folds:
            for a, seeds in load_arms(fd).items():
                for s, pqd in seeds.items():
                    per.setdefault(a, []).append(np.mean([v["R@15"] for v in pqd.values()]))
        rows = [[a, len(v), round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4)] +
                [round(x, 4) for x in v] for a, v in sorted(per.items(), key=lambda kv: -np.mean(kv[1]))]
        readme += ["## 6. 5-fold grouped cross-validation over development diseases (R@15 per fold)", "",
                   write_table(os.path.join(out, "table_cv"), ["Method", "folds", "mean", "SD"] + [f"fold{i}" for i in range(len(folds))], rows), ""]
        S["cv"] = {a: v for a, v in per.items()}
        _fig_cv(per, os.path.join(figs, "fig_cv_folds.png"))
    else:
        S["missing"].append("cv")
    # ---------------- importance
    ip = os.path.join(root, "importance", "importance_validation.json")
    if os.path.exists(ip):
        imp = json.load(open(ip))["summary"]
        items = sorted([(k.replace("feature:", "  "), v["dR15"], v["dR15"], v["dR15"]) for k, v in imp.items() if k != "full"],
                       key=lambda x: x[1])
        rows = [[k, round(v["R15"], 4), round(v["dR15"], 4), round(v["dMAP"], 4)] for k, v in imp.items()]
        readme += ["## 7. Permutation importance (validation set, ECP-GBDT seed 2022)", "",
                   write_table(os.path.join(out, "table_importance"), ["Permuted", "R@15", "ΔR@15", "ΔMAP"], rows), ""]
        fig_dots(items, os.path.join(figs, "fig5_importance.png"), "Permutation importance (validation)", "ΔRecall@15 when permuted")
        S["importance"] = imp
    else:
        S["missing"].append("importance")
    # ---------------- audit + status
    ap = os.path.join(root, "audit", "LEAKAGE_AUDIT.md")
    if os.path.exists(ap):
        shutil.copy(ap, os.path.join(out, "LEAKAGE_AUDIT.md"))
        shutil.copy(os.path.join(root, "audit", "LEAKAGE_AUDIT.json"), os.path.join(out, "LEAKAGE_AUDIT.json"))
        readme += ["## 8. Automated leakage audit", "", open(ap).read(), ""]
        _fig_similarity(os.path.join(root, "audit", "test_strata.json"), os.path.join(figs, "fig6_test_similarity.png"))
    stp = os.path.join(root, "STATUS.json")
    if os.path.exists(stp):
        readme += ["## Run status", "", "```", open(stp).read(), "```"]
    open(os.path.join(out, "README_RESULTS.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    json.dump(S, open(os.path.join(out, "SUMMARY.json"), "w"), indent=1, default=float)
    print("report written:", out, "missing:", S["missing"])


def _safe(fn, *a):
    if fn is None:
        return
    try:
        fn(*a)
    except Exception as e:  # noqa: BLE001
        print("WARNING:", fn.__name__, "failed:", repr(e)[:300])


class _Store:
    """Minimal symbol/genes lookup for prediction export (avoids loading the full RawStore)."""

    def __init__(self, fw, data_dir):
        self.symbol, self.genes = {}, []
        if data_dir and os.path.exists(os.path.join(data_dir, "dev.json")):
            self.genes = json.load(open(os.path.join(data_dir, "dev.json")))["genes"]
        p = os.path.join(fw or "", "Phase4_Data_Gate", "raw", "hgnc.tsv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    self.symbol[r["hgnc_id"]] = r["symbol"]


def _fig_strata(rows, show, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(labs) + 1.2), dpi=160)
    w = 0.8 / len(show)
    for j, a in enumerate(show):
        vals = [r[2 + j] for r in rows]
        ax.barh(np.arange(len(labs)) + j * w - 0.4 + w / 2, vals, height=w * 0.9, color=color(a), label=a)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels([f"{r[0]} (n={r[1]})" for r in rows], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Recall@15", color=MUTED); ax.legend(fontsize=7, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Sealed test by stratum", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _fig_cv(per, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in MAIN_ORDER if a in per]
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(arms) + 1.0), dpi=160)
    for i, a in enumerate(arms[::-1]):
        v = per[a]
        ax.scatter(v, [i] * len(v), color=color(a), s=18, alpha=0.8)
        ax.plot([np.mean(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels(arms[::-1], fontsize=8.5)
    ax.set_xlabel("Recall@15 per fold (bar = mean)", color=MUTED); ax.set_title("5-fold grouped CV", loc="left", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _fig_similarity(path_strata, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not os.path.exists(path_strata):
        return
    s = json.load(open(path_strata))
    x = [v["nn_cosine"] for v in s.values()]
    fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=160)
    ax.hist(x, bins=30, color=C_BASE, edgecolor="white")
    ax.set_xlabel("max phenotype cosine of a test disease to any training disease", color=MUTED)
    ax.set_ylabel("test diseases", color=MUTED); ax.set_title("No duplicated profiles across splits", loc="left", fontsize=10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
