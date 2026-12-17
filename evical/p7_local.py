"""Protocol P7, parts A and B (local, no training): corrected AP / MRR for every archived per-query record, and the
post-review supplementary analysis of the sealed test (cluster-level permutation tests).

Roles (wording revised after the second external review, 2026-10-14): the two primary contrasts were fixed in the
internal protocol P3 before the sealed test was opened (ECP v1 - MiGCN and ECP v1 - Learned fusion, R@15 difference
with a profile-group bootstrap CI). The permutation p-values and the Holm family of five were defined in P7, after
the test had been opened, and are reported as a post-review supplementary analysis, not as pre-registered tests.

    python -m evical.p7_local --runs ../05_Raw_Run_Outputs --out ../05_Raw_Run_Outputs/P7_Review_Local

Archived files are only read. Every output is new; each corrected file records the SHA-256 of its source and is
reused only when that hash still matches.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import time

import numpy as np

from . import metrics_v2 as M2
from .q1_common import boot, holm

NAME = {"ECP-GBDT": "ECP (v1)", "C3_genebio_aug_rank": "ECP-v2", "MiGCN-ID": "MiGCN", "ECP-linear": "ECP, linear ranker",
        "FeatSAGE": "GraphSAGE adaptation (phenotype features + gene ID)", "Exomiser-mouse+ppi": "Exomiser (mouse + PPI)",
        "Exomiser-human+mouse+fish+ppi": "Exomiser, full †", "Phen2Gene": "Phen2Gene", "Learned-fusion": "Learned linear fusion",
        "Resnik-BMA": "Resnik phenotype match", "Phenotype-match": "Phenotype cosine"}
Q1, P5E, GNN = "P5_ECPv2/q1", "P5_ECPv2/p5/eval", "P6_GNN_Extras/p6/gnn"
SETTINGS = {
    "sealed": dict(dirs=[f"{Q1}/sealed", f"{P5E}/sealed", f"{GNN}/sealed"], meta=f"{Q1}/sealed"),
    "temporal": dict(dirs=[f"{Q1}/temporal", f"{P5E}/temporal", f"{GNN}/temporal"], meta=f"{Q1}/temporal"),
    "sens_pmid": dict(dirs=[f"{Q1}/sens_pmid", f"{P5E}/sens_pmid"], meta=f"{Q1}/sealed"),
    "patients": dict(dirs=[f"{Q1}/patients", f"{P5E}/patients", f"{GNN}/patients"], meta=f"{Q1}/patients",
                     subsets=("patient_test", "patient_validation", "simulated")),
    "sealed_seeds": dict(dirs=[f"{Q1}/sealed_seeds"], meta=f"{Q1}/sealed"),
}
SETTINGS.update({f"cv_fold{k}": dict(dirs=[f"{Q1}/cv/fold{k}"], meta=None) for k in range(5)})
LEAKED = {"sealed": {"Phen2Gene", "Exomiser-human+mouse+fish+ppi"}, "sens_pmid": {"Phen2Gene"},
          "patients": {"Phen2Gene", "Exomiser-human+mouse+fish+ppi"}, "temporal": {"Exomiser-human+mouse+fish+ppi"}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def correct_file(src, dst):
    """Corrected per-query record for one archived arm file (reused only if the source hash matches)."""
    h = sha(src)
    if os.path.exists(dst):
        try:
            old = json.load(open(dst))
            if old.get("source_sha256") == h and old.get("per_query"):
                return old
        except (OSError, ValueError):
            pass
    d = json.load(open(src))
    per, status = {}, collections.Counter()
    for q, v in d["per_query"].items():
        c = M2.corrected_record(v)
        status[c["status"]] += 1
        per[q] = {"R@15": v["R@15"], "MAP_midrank": v["MAP"], "mean_pos_RR": v["MRR"], **c}
    res = dict(arm=d["arm"], seed=d["seed"], n=len(per), source=os.path.relpath(src).replace("\\", "/"),
               source_sha256=h, status=dict(status), per_query=per)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(res, open(dst, "w"))
    return res


def load_setting(runs, out, cfg, tag):
    arms = collections.defaultdict(dict)
    for d in cfg["dirs"]:
        full = os.path.join(runs, d)
        if not os.path.isdir(full):
            continue
        for f in sorted(os.listdir(full)):
            if not f.endswith(".json") or f.startswith(("META", "STATUS", "OPENED", "SUMMARY", "evidence")):
                continue
            src = os.path.join(full, f)
            try:
                head = json.load(open(src))
            except ValueError:
                continue
            if "per_query" not in head:
                continue
            r = correct_file(src, os.path.join(out, "corrected", tag, d.replace("/", "__"), f))
            arms[r["arm"]][r["seed"]] = {int(k): v for k, v in r["per_query"].items()}
    return arms


def pq(arms, arm, key, queries=None):
    seeds = arms[arm]
    ds = set.intersection(*[set(v) for v in seeds.values()])
    if queries is not None:
        ds &= set(queries)
    return {d: float(np.mean([seeds[s][d][key] for s in seeds])) for d in ds}


def perm_test(diff: dict, group: dict, B=100000, seed=0):
    """Two-sided cluster-level paired sign-flip permutation test of the mean difference."""
    g = collections.defaultdict(float)
    for d, v in diff.items():
        g[group[d]] += v
    S = np.array(list(g.values())); N = len(diff)
    obs = abs(S.sum() / N)
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < B:
        b = min(20000, B - done)
        eps = rng.integers(0, 2, (b, S.size)) * 2 - 1
        hits += int(np.sum(np.abs(eps @ S) / N >= obs - 1e-12))
        done += b
    return (hits + 1) / (B + 1)


def pfmt(p, B):
    """p-value text; the smallest attainable permutation p is 1 / (B + 1)."""
    return f"{p:.4f}" if p >= 1e-4 else f"< 0.0001 (min {1 / (B + 1):.0e})"


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, float) and np.isfinite(x) else str(x)


def write_table(path, header, rows, note=None):
    with open(path + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    if note:
        md += ["", note]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    return "\n".join(md)


# footnote of every corrected-metric table (second external review, 2026-10-14)
NOTE_CORRECTED = (
    "Note. AP (corrected) and MRR (corrected) are expected values under a random order of tied genes. For records "
    "with status 'single' or 'exact' they are exact. For 'range' records (tie groups reconstructed from the archive, "
    "several orders consistent) and 'bounded' records (outer bound only), the value is the midpoint of the interval; "
    "'AP range width' and 'MRR range width' give the mean interval width (upper - lower) over the records of the "
    "row, i.e. how far a reported mean could move at most. † knowledge base contains the evaluated associations.")


def name(arm, setting=""):
    n = NAME.get(arm, arm)
    if arm.startswith("ECP-GBDT_no-"):
        n = "ECP (v1) without " + arm.split("_no-")[1]
    if arm in LEAKED.get(setting.split("_")[0] if setting.startswith("cv") else setting, set()) and "†" not in n:
        n += " †"
    return n


def metric_table(arms, setting, queries=None):
    rows = []
    for arm in arms:
        r15 = pq(arms, arm, "R@15", queries)
        if not r15:
            continue
        mean = lambda k: float(np.mean(list(pq(arms, arm, k, queries).values())))
        st = collections.Counter()
        for s in arms[arm].values():
            for q, v in s.items():
                if queries is None or q in queries:
                    st[v["status"]] += 1
        rows.append([name(arm, setting), len(r15), len(arms[arm]), mean("R@15"), mean("MAP_midrank"), mean("AP"),
                     mean("AP") - mean("MAP_midrank"), mean("AP_hi") - mean("AP_lo"), mean("mean_pos_RR"), mean("RR"),
                     mean("RR") - mean("mean_pos_RR"), mean("RR_hi") - mean("RR_lo"),
                     f"{st['single']}/{st['exact']}/{st['range']}/{st['bounded']}/{st['failed']}"])
    rows.sort(key=lambda r: -r[3])
    return rows


HEAD = ["Method", "n", "seeds", "R@15", "MAP (archived, mid-rank)", "AP (corrected)", "Δ AP", "AP range width",
        "mean positive RR (archived 'MRR')", "MRR (corrected, first relevant)", "Δ MRR", "MRR range width",
        "records single/exact/range/bounded/failed"]


def contrasts(arms, pairs, group, queries=None, key="R@15"):
    out = []
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        x, y = pq(arms, a, key, queries), pq(arms, b, key, queries)
        ks = sorted(x.keys() & y.keys())
        diff = {d: x[d] - y[d] for d in ks}
        est, lo, hi = boot(diff, group)
        out.append(dict(a=a, b=b, n=len(ks), est=est, lo=lo, hi=hi, diff=diff))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=100000)
    ap.add_argument("--p7kaggle", default=None, help="Kaggle P7 output (p7/): adds the baseline-favouring GNN re-runs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tables, readme = {}, ["# P7 local analysis: corrected AP / MRR and the post-review supplementary analysis", "",
                          "Protocol: `configs/protocol_P7_review.json` (written 2026-10-13, after the first external "
                          "review and after the sealed test had been opened; fixed before this analysis was run). "
                          "Archived results are read only; nothing is overwritten.", ""]
    groups_of, arms_of = {}, {}
    # ---------------- A. corrected metrics
    readme += ["## A. Corrected AP and MRR", "",
               "AP = exact expected average precision over random orders of tied genes; MRR = mean expected reciprocal "
               "rank of the FIRST relevant gene. The archived 'MAP' (mid-rank AP) and 'MRR' (mean over all positives) "
               "are shown next to them under their real definitions. Recall@15 is unchanged. Records: single = one "
               "positive (exact); exact / range = several positives, tie groups reconstructed (range width shown); "
               "bounded = outer bound; failed = not reconstructible.", "", NOTE_CORRECTED, ""]
    total = collections.Counter()
    for tag, cfg in SETTINGS.items():
        log("setting", tag)
        arms = load_setting(a.runs, a.out, cfg, tag)
        if not arms:
            continue
        arms_of[tag] = arms
        meta = json.load(open(os.path.join(a.runs, cfg["meta"], "META_queries.json"))) if cfg["meta"] else {}
        groups_of[tag] = {int(k): v["group"] for k, v in meta.items()}
        for s in arms.values():
            for per in s.values():
                for v in per.values():
                    total[v["status"]] += 1
        subsets = cfg.get("subsets")
        parts = {tag: None} if not subsets else {
            f"{tag}_{s}": {int(k) for k, v in meta.items() if v.get("query_set") == s} for s in subsets}
        for ptag, qs in parts.items():
            rows = metric_table(arms, tag, qs)
            tables[ptag] = rows
            md = write_table(os.path.join(a.out, f"table_corrected_{ptag}"), HEAD, rows, NOTE_CORRECTED)
            readme += [f"### {ptag}", "", md, ""]
    readme.insert(readme.index("## A. Corrected AP and MRR") + 2,
                  f"All archived records: {dict(total)}.\n")
    # largest change of a mean, over every table
    dmax_ap = max(abs(r[6]) for rows in tables.values() for r in rows)
    dmax_rr = max(abs(r[10]) for rows in tables.values() for r in rows)
    wmax = max(r[7] for rows in tables.values() for r in rows)
    # corrected contrasts for the main sealed comparisons (as in the paper) and the decision check
    S = arms_of["sealed"]; gS = groups_of["sealed"]
    pairs = [("ECP-GBDT", b) for b in ("MiGCN-ID", "RWR", "Learned-fusion", "Resnik-BMA", "Exomiser-mouse+ppi",
                                       "LightGCN", "FeatSAGE", "ECP-linear")]
    pairs += [("C3_genebio_aug_rank", b) for b in ("ECP-GBDT", "MiGCN-ID", "RWR", "Learned-fusion", "LightGCN")]
    rows, flips = [], []
    for key_old, key_new, label in (("MAP_midrank", "AP", "AP"), ("mean_pos_RR", "RR", "MRR")):
        old = {(c["a"], c["b"]): c for c in contrasts(S, pairs, gS, key=key_old)}
        new = {(c["a"], c["b"]): c for c in contrasts(S, pairs, gS, key=key_new)}
        for k in new:
            o, n = old[k], new[k]
            sig_o = "CI excludes 0" if o["lo"] > 0 or o["hi"] < 0 else "CI includes 0"
            sig_n = "CI excludes 0" if n["lo"] > 0 or n["hi"] < 0 else "CI includes 0"
            if sig_o != sig_n or (np.sign(o["est"]) != np.sign(n["est"]) and "excludes" in sig_o + sig_n):
                flips.append(f"{label}: {name(k[0])} − {name(k[1])}")
            rows.append([label, f"{name(k[0])} − {name(k[1])}", n["n"],
                         f"{o['est']:+.4f} [{o['lo']:+.4f}, {o['hi']:+.4f}]",
                         f"{n['est']:+.4f} [{n['lo']:+.4f}, {n['hi']:+.4f}]", sig_o, sig_n])
    md = write_table(os.path.join(a.out, "contrasts_corrected_sealed"),
                     ["Metric", "Comparison", "n", "archived Δ [95% CI]", "corrected Δ [95% CI]", "archived", "corrected"], rows,
                     "Note. Corrected per-query AP / MRR of 'range' and 'bounded' records enter as interval midpoints "
                     "(see the corrected tables). These contrasts are descriptive; no decision used AP or MRR.")
    decision = [
        "## Decision impact", "",
        f"* Largest change of any reported mean: AP {dmax_ap:.4f}, MRR {dmax_rr:.4f}; widest reconstruction range of a "
        f"mean: {wmax:.2e}.",
        "* Decisions that used MAP or MRR: none. P3 froze ECP on validation R@15 (`protocol_P3_final.json`), the two P3 "
        "primary contrasts are R@15 differences with a profile-group bootstrap CI, and the P5 selection rule is "
        "'max mean dev R@15' (`10_ECPv2/SELECTION.json`). MAP and MRR were only reported as secondary metrics.",
        f"* Corrected sealed-test contrasts (cluster bootstrap) whose sign or CI status changed: "
        f"{', '.join(flips) if flips else 'none'}.", "", md, ""]
    readme += decision
    # ---------------- B. the two P3 primary contrasts + post-review supplementary analysis
    log("P3 primary contrasts and post-review supplementary analysis")
    fam = ["RWR", "Learned-fusion", "Exomiser-mouse+ppi", "LightGCN", "FeatSAGE"]
    prim = contrasts(S, [("ECP-GBDT", "MiGCN-ID")], gS)[0]
    p_prim = perm_test(prim["diff"], gS, B=a.perm)
    prim2 = contrasts(S, [("ECP-GBDT", "Learned-fusion")], gS)[0]
    p_prim2 = perm_test(prim2["diff"], gS, B=a.perm)
    sec = contrasts(S, [("ECP-GBDT", b) for b in fam], gS)
    psec = {c["b"]: perm_test(c["diff"], gS, B=a.perm) for c in sec}
    hsec = holm(psec)
    expl = contrasts(S, [("C3_genebio_aug_rank", "ECP-GBDT"), ("C3_genebio_aug_rank", "MiGCN-ID")], gS)
    pexp = {c["b"]: perm_test(c["diff"], gS, B=a.perm) for c in expl}
    # per-seed paired differences (same seed index)
    seeds = []
    for s in sorted(set(S["ECP-GBDT"]) & set(S["MiGCN-ID"])):
        x, y = S["ECP-GBDT"][s], S["MiGCN-ID"][s]
        diff = {d: x[d]["R@15"] - y[d]["R@15"] for d in x.keys() & y.keys()}
        e, lo, hi = boot(diff, gS)
        seeds.append([s, len(diff), f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", pfmt(perm_test(diff, gS, B=a.perm), a.perm)])
    P = lambda p: pfmt(p, a.perm)
    CI = lambda c: f"{c['est']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"
    rows = [["P3 primary contrast 1 (internal protocol P3)", "ECP (v1) − MiGCN", prim["n"], CI(prim), P(p_prim), "–"],
            ["P3 primary contrast 2 (internal protocol P3)", "ECP (v1) − Learned linear fusion", prim2["n"], CI(prim2),
             P(p_prim2), "–"]]
    rows += [["post-review supplementary family (P7, Holm over 5)", f"ECP (v1) − {name(c['b'])}", c["n"], CI(c),
              P(psec[c["b"]]), P(hsec[c["b"]])] for c in sec]
    rows += [["exploratory (second look)", f"ECP-v2 − {name(c['b'])}", c["n"], CI(c), P(pexp[c["b"]]), "–"] for c in expl]
    md1 = write_table(os.path.join(a.out, "primary_analysis"),
                      ["Role", "Comparison (sealed test, R@15)", "n", "Δ [95% cluster-bootstrap CI]",
                       "cluster permutation p (post-review)", "Holm p (post-review)"], rows,
                      "Note. The two P3 primary contrasts and their bootstrap CIs were fixed in the internal protocol P3 "
                      "before the sealed test was opened (not registered in a public registry). Every permutation p and "
                      "the Holm family of five were added in P7 after the external review, when the test had already "
                      "been opened: they are a post-review supplementary analysis. GNN rows use the P6 training length "
                      "(see secondary_gnn_rerun for the P7 re-runs).")
    md2 = write_table(os.path.join(a.out, "primary_per_seed"),
                      ["Seed (both arms)", "n", "ECP (v1) − MiGCN Δ [95% CI]", "cluster permutation p (post-review)"], seeds)
    readme += ["## B. P3 primary contrasts and post-review supplementary analysis (sealed test, Recall@15)", "",
               f"Clusters = HPO profile groups ({len(set(gS.values()))} clusters, 583 diseases). Permutation test: "
               f"two-sided cluster-level sign flips, {a.perm:,} draws, seed 0. Bootstrap: 10,000 cluster resamples, "
               "seed 0 (identical to P4).", "", md1, "", "Seed variability (each seed of ECP against the same seed of MiGCN):",
               "", md2, ""]
    json.dump(dict(roles="P3 primary contrasts 1 and 2: internally pre-specified in protocol P3 before the sealed test was "
                         "opened (bootstrap CI). All permutation p-values and the Holm family: post-review supplementary "
                         "analysis defined in P7 after the test was opened. Keys 'primary'/'secondary' kept for "
                         "compatibility: 'primary' = P3 primary contrast 1, 'secondary' = P7 supplementary family.",
                   primary=dict(comparison="ECP (v1) - MiGCN", n=prim["n"], estimate=prim["est"], ci=[prim["lo"], prim["hi"]],
                                perm_p=p_prim),
                   p3_primary_contrast_2=dict(comparison="ECP (v1) - Learned linear fusion", n=prim2["n"],
                                              estimate=prim2["est"], ci=[prim2["lo"], prim2["hi"]], perm_p=p_prim2),
                   secondary={name(c["b"]): dict(estimate=c["est"], ci=[c["lo"], c["hi"]], perm_p=psec[c["b"]], holm_p=hsec[c["b"]]) for c in sec},
                   exploratory={f"ECP-v2 - {name(c['b'])}": dict(estimate=c["est"], ci=[c["lo"], c["hi"]], perm_p=pexp[c["b"]]) for c in expl},
                   per_seed=seeds, records=dict(total), max_mean_change=dict(AP=dmax_ap, MRR=dmax_rr, range_width=wmax),
                   decision_flips=flips, perm_draws=a.perm),
              open(os.path.join(a.out, "SUMMARY_P7_local.json"), "w"), indent=1)
    # ---------------- B2. supplementary comparisons against the re-run GNNs (P7 part C1, baseline-favouring rule)
    rt = os.path.join(a.p7kaggle or "", "gnn_retest", "sealed")
    if a.p7kaggle and os.path.isdir(rt):
        R = load_setting(os.path.dirname(rt), a.out, dict(dirs=["sealed"]), "sealed_gnn_retest")
        both = dict(S); both.update(R)
        rows2 = []
        for arm in sorted(R):
            c = contrasts(both, [("ECP-GBDT", arm)], gS)[0]
            pp = perm_test(c["diff"], gS, B=a.perm)
            r15 = float(np.mean(list(pq(both, arm, "R@15").values())))
            ap_ = float(np.mean(list(pq(both, arm, "AP").values())))
            rows2.append([f"{arm} ({len(R[arm])} seeds)", r15, ap_,
                          f"{c['est']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]", pfmt(pp, a.perm)])
        md3 = write_table(os.path.join(a.out, "secondary_gnn_rerun"),
                          ["GNN at its P7 validation-best epoch", "sealed R@15", "AP (corrected)",
                           "ECP (v1) − GNN, ΔR@15 [95% CI]", "cluster permutation p (post-review)"], rows2,
                          "Note. Post-review supplementary analysis (P7). GraphSAGE here is the feature-based GraphSAGE "
                          "adaptation with gene-ID embeddings, trained transductively without the held-out labels.")
        readme += ["## B2. Post-review comparisons against the re-run GNNs (baseline-favouring rule, P7 C1)", "",
                   "Both GNNs had a new validation-best epoch when the grid was extended to 2,000, so each was re-run "
                   "once on the sealed test (3 seeds). The P6 results stay reported next to these.", "", md3, ""]
    open(os.path.join(a.out, "README_P7_local.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
    log("done")


if __name__ == "__main__":
    main()
