"""Protocol P7 part C (Kaggle): development-only controls requested by the external review of 2026-10-13.

python -m evical.p7_run --fw <final_workspace> --data data_gencc --out /kaggle/working/p7 --q1 <q1 dir> \
       --p5 <p5 dir> --p6 <p6 dir> --work /kaggle/working/p7_work [--mini]

Stages (configs/protocol_P7_review.json, part C):
  gnn_saturation  LightGCN and GraphSAGE epochs searched again on the validation split, grid 10..2000 (seed 2022)
  gnn_retest      only if a validation-best epoch changed: that baseline once more on the sealed test (3 seeds)
  gnn_info        GraphSAGE with the gene-level ECP-v2 biology added to its node features (validation split)
  dev_controls    C0 / C2 / C3 again (reproduction check against P5) and the new controls, on the P5 development
                  splits (5 grouped CV folds with clean + noisy queries, temporal-dev 2019)
  report          tables, figures, README_P7.md, SUMMARY_P7.json
Nothing here changes ECP v1 or ECP-v2. Every per-query result also stores the corrected AP / MRR (metrics_v2).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import ecp, ecp2, gnn_baselines, metrics_v2, q1_specs
from .gene_priors import GenePriors
from .p5_run import build, genes_by_disease, make_sims, temporal_dev_spec, with_aug, write_meta
from .q1_common import Status, done, log, save_arm, write_json_atomic, write_receipt
from .q1_data import RawStore
from .q1_sealed import sealed_B, write_query_meta

SEEDS = (2022, 2023, 2024)
DEV_SEED = 2022
GRID_MAX = 2000
N1 = len(ecp.FEATURES)
ALL = list(range(len(ecp2.ALL_FEATURES)))
MOUSE = set(ecp.GROUPS["phenotype"]) | {"has_mouse"}
CANDS = {
    # references: identical to P5 (reproduction check)
    "C0_v1": dict(cols=list(range(N1)), aug=False, model="gbdt"),
    "C2_genebio_aug": dict(cols=ALL, aug=True, model="gbdt"),
    "C3_genebio_aug_rank": dict(cols=ALL, aug=True, model="lambdarank"),
    # C2 same library: LightGBM with a classification objective on the C3 inputs
    "C3_lgbm_binary": dict(cols=ALL, aug=True, model="lgbm_binary"),
    # C3 leave-one-out
    "C3_minus_genebio": dict(cols=list(range(N1)), aug=True, model="lambdarank"),
    "C3_minus_aug": dict(cols=ALL, aug=False, model="lambdarank"),
    # C4a information matched to MiGCN: no mouse-phenotype information at all
    "C0_v1_no_mouse": dict(cols=[i for i, f in enumerate(ecp.FEATURES) if f not in MOUSE], aug=False, model="gbdt"),
}


def fit(c, X, y, q, n_real, seed):
    rows = slice(None) if c["aug"] else slice(0, n_real)
    Xc, yc, qc = X[rows][:, c["cols"]], y[rows], q[rows]
    if c["model"] == "gbdt":
        return HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(Xc, yc)
    import lightgbm as lgb
    if c["model"] == "lgbm_binary":
        params = {k: v for k, v in ecp2.RANKER.items() if k != "objective"}
        return lgb.LGBMClassifier(random_state=seed, objective="binary", **params).fit(Xc, yc)
    _, first, counts = np.unique(qc, return_index=True, return_counts=True)
    return lgb.LGBMRanker(random_state=seed, **ecp2.RANKER).fit(Xc, yc, group=counts[np.argsort(first)])


def save_v2(out, name, S, Q, pos):
    """Corrected per-query AP / MRR straight from the full score matrix (exact; no reconstruction needed)."""
    per = {}
    for i, d in enumerate(Q):
        m = metrics_v2.metrics_from_scores(S[i], [], sorted(pos[int(d)]))
        per[int(d)] = dict(AP=m["AP"], RR=m["RR"], **{f"R@{K}": m[f"R@{K}"] for K in metrics_v2.KS})
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ("AP", "RR", "R@15")}
    os.makedirs(os.path.join(out, "v2metrics"), exist_ok=True)       # subfolder: load_arms must not see these
    write_json_atomic(os.path.join(out, "v2metrics", f"{name}.json"), dict(name=name, n=len(per), mean=mean, per_query=per))


def save_both(out, name, S, Q, pos, **extra):
    """save_arm + save_v2, then one completion receipt over all three files (written last)."""
    save_arm(out, name, S, Q, pos, **extra)
    save_v2(out, name, S, Q, pos)
    write_receipt(out, name, (f"v2metrics/{name}.json",))


def complete(out, name, Q):
    """Resume check for P7 results: every check of done() for the expected queries, plus a receipt that covers the
    corrected-metric json. Results written by the archived P7 run (before receipts existed) are recomputed."""
    return done(out, name, expect_queries=Q, receipt=(f"v2metrics/{name}.json",))


def run_cands(B, gp, out, seed=DEV_SEED):
    names = {c: f"{c}_s{seed}" for c in CANDS}
    if all(complete(out, n, B.val_queries) for n in names.values()):
        return
    ctx = ecp2.Context2(B, gp)
    t = time.time()
    TS = ecp2.training_sets(ctx, (seed,), use_aug=True)
    X, y, q, n_real = TS[seed]
    log(f"training rows {len(y)} (real {n_real}) in {(time.time() - t) / 60:.1f} min")
    models = {}
    for c, n in names.items():
        if not complete(out, n, B.val_queries):
            models[n] = (fit(CANDS[c], X, y, q, n_real, seed), CANDS[c]["cols"])
    del TS, X, y, q
    S = ecp2.score_multi(ctx, models, B.val_queries)
    for n, M in S.items():
        save_both(out, n, M, B.val_queries, B.val_pos)


# ------------------------------------------------------------------------------------------------ GNN
def _val_r15(B):
    from .metrics import evaluate
    return lambda S: evaluate(S, B.val_queries, {}, B.val_pos)["mean"]["R@15"]


def gene_feature_matrix(gp):
    """Gene-level parts of the ECP-v2 biology (query-dependent features cannot be node attributes):
    LOEUF, pLI, missense z, log paralog degree, max expression, organ-system tissue profile; each column
    standardised, missing -> 0 with a missing-indicator column."""
    para_deg = np.log1p(gp.P.getnnz(1)).astype(np.float32)
    cols = [gp.loeuf, gp.pli, gp.mis_z, para_deg, gp.expr_max] + [gp.Sg[:, j] for j in range(gp.Sg.shape[1])]
    out = []
    for c in cols:
        c = np.asarray(c, np.float32)
        miss = ~np.isfinite(c)
        v = np.where(miss, np.nan, c)
        mu, sd = np.nanmean(v), np.nanstd(v) or 1.0
        out.append(np.where(miss, 0.0, (v - mu) / sd))
        if miss.any():
            out.append(miss.astype(np.float32))
    return np.stack(out, 1).astype(np.float32)


def gnn_curve(B, arch, epochs, gene_features=None):
    _, curve = gnn_baselines.train(B, arch, DEV_SEED, epochs, eval_every=10, eval_fn=_val_r15(B),
                                   gene_features=gene_features)
    best = max(curve, key=lambda t: (round(t[1], 6), -t[0]))
    return dict(epochs=best[0], val_R15=best[1], curve=curve)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--q1", required=True)
    ap.add_argument("--p5", required=True); ap.add_argument("--p6", required=True)
    ap.add_argument("--work", default="/kaggle/working/p7_work"); ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    pri = os.path.join(a.p5, "..", "p5_work", "gene_priors")
    if os.path.isdir(pri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        shutil.copytree(pri, os.path.join(a.work, "gene_priors"))       # identical priors files as P5
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = ["gnn_saturation", "gnn_retest", "gnn_info", "dev_controls", "report"] if a.stages == "all" else a.stages.split(",")
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    gp = None
    mini = a.mini
    grid = 30 if mini else GRID_MAX
    p6_epochs = json.load(open(os.path.join(a.p6, "gnn", "GNN_EPOCHS.json")))
    for stage in stages:
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        left = (a.deadline - time.time()) / 60
        if stage != "report" and left < 20 and not mini:
            st.set(stage, "skipped_time"); continue
        log(f"===== P7 stage {stage} (time left {left:.0f} min) =====")
        t = time.time()
        try:
            out = os.path.join(a.out, stage)
            os.makedirs(out, exist_ok=True)
            if stage == "gnn_saturation":
                from .gencc_data import GenCC
                B = GenCC(a.data)
                res = {arch: gnn_curve(B, arch, grid) for arch in gnn_baselines.HP}
                for arch, r in res.items():
                    r["p6_epochs"] = p6_epochs[arch]["epochs"]
                    log(f"{arch}: best {r['epochs']} epochs (val R@15 {r['val_R15']:.4f}); P6 used {r['p6_epochs']}")
                json.dump(res, open(os.path.join(out, "GNN_EPOCHS_P7.json"), "w"), indent=1)
            elif stage == "gnn_retest":
                res = json.load(open(os.path.join(a.out, "gnn_saturation", "GNN_EPOCHS_P7.json")))
                changed = {k: v for k, v in res.items() if v["epochs"] != v["p6_epochs"]}
                json.dump(dict(changed={k: v["epochs"] for k, v in changed.items()},
                               rule="baseline-favouring: re-evaluate on the sealed test only if the validation-best epoch changed"),
                          open(os.path.join(out, "RETEST.json"), "w"), indent=1)
                if changed:
                    B, Q, pos = sealed_B(store, a.data)
                    if mini:
                        B.val_queries = Q[:12]; B.val_pos = {int(x): pos[int(x)] for x in Q[:12]}
                    o = os.path.join(out, "sealed"); os.makedirs(o, exist_ok=True)
                    write_query_meta(store, B, o)
                    for arch, v in changed.items():
                        for s in (SEEDS[:1] if mini else SEEDS):
                            name = f"{arch}_e{v['epochs']}_s{s}"
                            if not complete(o, name, B.val_queries):
                                S, _ = gnn_baselines.train(B, arch, s, 2 if mini else v["epochs"])
                                save_both(o, name, S, B.val_queries, B.val_pos, epochs=v["epochs"])
            elif stage == "gnn_info":
                from .gencc_data import GenCC
                gp = gp or GenePriors(store, a.work, hpo)
                B = GenCC(a.data)
                G = gene_feature_matrix(gp)
                r = gnn_curve(B, "FeatSAGE", grid, gene_features=G)
                r["gene_feature_columns"] = int(G.shape[1])
                json.dump(dict(FeatSAGE_plus_gene_biology=r), open(os.path.join(out, "GNN_INFO.json"), "w"), indent=1)
                log(f"FeatSAGE + gene biology: best {r['epochs']} epochs (val R@15 {r['val_R15']:.4f})")
            elif stage == "dev_controls":
                gp = gp or GenePriors(store, a.work, hpo)
                year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
                splits = [(f"cv_fold{f}", s) for f, s in q1_specs.cv_specs(store)]
                splits.append(("temporal_dev2019", temporal_dev_spec(store, year)[0]))
                if mini:
                    splits = splits[:1] + splits[-1:]
                for name, spec in splits:
                    o = os.path.join(out, name)
                    if os.path.exists(os.path.join(o, "DONE")):
                        continue
                    if not mini and (a.deadline - time.time()) / 60 < 30:
                        log("dev_controls: stopping before", name, "(time)"); break
                    if name.startswith("cv"):                      # same noisy queries as P5 (seed 11)
                        eg = genes_by_disease(spec["eval_pairs"])
                        sims, sp_, qs = make_sims(store, hpo, eg, seed=11)
                        spec = dict(spec, extra=sims, eval_pairs=set(spec["eval_pairs"]) | set(sp_),
                                    query_set={**{d: "dev_clean" for d in eg}, **qs})
                    spec = with_aug(spec, store, hpo, mini)
                    vname = f"p7_{name}" + ("_mini" if mini else "")
                    B = build(store, a.work, vname, spec, mini)
                    os.makedirs(o, exist_ok=True)
                    write_meta(store, B, o, {e["id"]: e["id"].split(":", 1)[1].rsplit(":", 1)[0] for e in spec.get("extra", [])})
                    run_cands(B, gp, o)
                    open(os.path.join(o, "DONE"), "w").write("ok")
                    shutil.rmtree(os.path.join(a.work, "variants", vname), ignore_errors=True)
            elif stage == "report":
                from . import p7_report
                p7_report.main(a.out, a.p5, a.p6)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P7 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
