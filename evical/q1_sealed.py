"""Sealed-test analyses that need no new model decisions (protocol P4, items 2-3).

extended : re-scores the STORED sealed-test score matrices (from the opening run) with the extended metric set
           (R@1/5/10/15/50, MRR, MAP, NDCG@15, AUROC); missing non-neural/ECP arms are recomputed with the frozen
           code (labelled), checked against the published per-arm R@15.
seeds    : ECP-GBDT with 5 additional seeds (2025-2029), frozen settings (post hoc stability check).
importance: feature-group permutation importance of ECP-GBDT on the VALIDATION set (no test labels).
cards    : evidence cards for rule-selected sealed-test cases (feature values of the true gene).
predictions: per-query ranks of the true genes and top-20 genes for every arm (CSV).
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import ecp
from .gencc_data import GenCC
from .gencc_test import test_labels
from .q1_arms import run_baselines, run_ecp
from .q1_common import done, load_arms, log, pq, qmetrics, save_arm

EXPECTED = ["Popularity", "Phenotype-match", "DD-vote", "DD-vote+PPI", "RWR", "Resnik-BMA", "Learned-fusion"] + \
    [f"{a}_s{s}" for s in (2022, 2023, 2024) for a in
     ["ECP-GBDT", "ECP-linear", "MiGCN-ID", "PG-MiGCN", "PG-MiGCN-noEV"] +
     [f"ECP-GBDT_no-{d}" for d in ("neighbour", "phenotype", "bma", "ppi", "prior")]]


def find_prev_test():
    hits = glob.glob("/kaggle/input/**/B_TEST/ECP-GBDT_s2022_testscores.npz", recursive=True)
    hits.sort(key=lambda p: len(glob.glob(os.path.join(os.path.dirname(p), "*_testscores.npz"))))
    return os.path.dirname(hits[-1]) if hits else None


def sealed_B(store, data_dir):
    B = GenCC(data_dir)
    pos, _ = test_labels(store.fw, B)
    Q = np.array(sorted(pos), np.int64)
    B.val_queries, B.val_pos = Q, pos          # same swap as gencc_test.main
    return B, Q, pos


def extended(store, data_dir, prev_dir, out, mini=False):
    B, Q, pos = sealed_B(store, data_dir)
    check = {}
    if prev_dir:
        for p in sorted(glob.glob(os.path.join(prev_dir, "*_testscores.npz"))):
            name = os.path.basename(p)[:-len("_testscores.npz")]
            if done(out, name):
                continue
            z = np.load(p)
            q, S = z["queries"], z["scores"]
            if mini:
                q, S = q[:12], S[:12]
            m = save_arm(out, name, S, q, pos, source="stored sealed-test scores (opening run)")
            pj = os.path.join(prev_dir, f"{name}.json")
            if os.path.exists(pj) and not mini:
                old = json.load(open(pj))["test_mean"]["R@15"]
                check[name] = dict(published_R15=old, recomputed_R15=m["R@15"], abs_diff=abs(old - m["R@15"]))
    missing = [n for n in EXPECTED if not done(out, n)]
    log("sealed arms missing after stored scores:", missing)
    if mini:
        B.val_queries = Q[:12]; B.val_pos = {int(q): pos[int(q)] for q in Q[:12]}
    recomputed = []
    if any(n in missing for n in ["Popularity", "Phenotype-match", "DD-vote", "DD-vote+PPI", "RWR", "Resnik-BMA", "Learned-fusion"]):
        run_baselines(B, out); recomputed.append("non-neural references")
    if any(n.startswith(("ECP-GBDT", "ECP-linear")) for n in missing):
        run_ecp(B, out, drops=("neighbour", "phenotype", "bma", "ppi", "prior")); recomputed.append("ECP arms")
    still = [n for n in EXPECTED if not done(out, n)]
    json.dump(dict(prev_dir=prev_dir, consistency=check, recomputed=recomputed, missing=still,
                   max_abs_diff=max([c["abs_diff"] for c in check.values()] or [0.0])),
              open(os.path.join(out, "META_extended.json"), "w"), indent=1)
    return still


def extra_seeds(store, data_dir, out, seeds=(2025, 2026, 2027, 2028, 2029), mini=False):
    B, Q, pos = sealed_B(store, data_dir)
    if mini:
        B.val_queries = Q[:12]; B.val_pos = {int(q): pos[int(q)] for q in Q[:12]}; seeds = seeds[:1]
    run_ecp(B, out, seeds=seeds, linear=False)


def importance(data_dir, out, seed=2022, reps=3, mini=False):
    path = os.path.join(out, "importance_validation.json")
    if os.path.exists(path):
        return
    B = GenCC(data_dir)
    ctx = ecp.Context(B)
    X, y, _ = ecp.training_set(ctx, np.random.default_rng(seed))
    gb = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X, y)
    Q = B.val_queries[:24] if mini else B.val_queries
    groups = {k: [ecp.FEATURES.index(f) for f in v] for k, v in ecp.GROUPS.items() if v}
    groups.update({f"feature:{f}": [i] for i, f in enumerate(ecp.FEATURES)})
    res = {g: {"R@15": [], "MAP": []} for g in ["full"] + list(groups)}
    rng = np.random.default_rng(seed)
    for s in range(0, len(Q), 32):
        q = Q[s:s + 32]
        F = ctx.features(q, own_labels=False)
        n, ng, nf = F.shape
        Z = F.reshape(-1, nf)

        def evaluate(P):
            P = P.reshape(n, ng)
            ms = [qmetrics(P[i], B.val_pos[int(d)]) for i, d in enumerate(q)]
            return [m["R@15"] for m in ms], [m["MAP"] for m in ms]
        r, a = evaluate(gb.predict_proba(Z)[:, 1])
        res["full"]["R@15"] += r; res["full"]["MAP"] += a
        for g, cols in groups.items():
            rr, aa = np.zeros(len(q)), np.zeros(len(q))
            nrep = 1 if g.startswith("feature:") else reps
            for _ in range(nrep):
                Zp = Z.copy()
                perm = rng.permutation(len(Z))
                Zp[:, cols] = Z[perm][:, cols]
                r2, a2 = evaluate(gb.predict_proba(Zp)[:, 1])
                rr += np.array(r2) / nrep; aa += np.array(a2) / nrep
            res[g]["R@15"] += rr.tolist(); res[g]["MAP"] += aa.tolist()
        log(f"importance {s + len(q)}/{len(Q)}")
    full = {m: float(np.mean(res["full"][m])) for m in ("R@15", "MAP")}
    summ = {g: dict(R15=float(np.mean(v["R@15"])), MAP=float(np.mean(v["MAP"])),
                    dR15=float(np.mean(v["R@15"]) - full["R@15"]), dMAP=float(np.mean(v["MAP"]) - full["MAP"]))
            for g, v in res.items()}
    json.dump(dict(seed=seed, reps=reps, n_queries=len(Q), set="validation", summary=summ), open(path, "w"), indent=1)


def cards(store, data_dir, sealed_dir, out, n_best=8, n_worst=4):
    arms = load_arms(sealed_dir)
    if "ECP-GBDT" not in arms or "MiGCN-ID" not in arms:
        return
    e = pq(arms, "ECP-GBDT", "mean_rank"); m = pq(arms, "MiGCN-ID", "mean_rank")
    best = sorted([d for d in e if d in m and e[d] <= 10 and m[d] > 100], key=lambda d: e[d])[:n_best]
    worst = sorted([d for d in e if d in m and m[d] <= 10 and e[d] > 100], key=lambda d: m[d])[:n_worst]
    B, Q, pos = sealed_B(store, data_dir)
    ctx = ecp.Context(B)
    qs = np.array(best + worst, np.int64)
    if not len(qs):
        return
    F = ctx.features(qs, own_labels=False)
    Dx = B.tfidf(B.Df)
    dis = B.meta["diseases"]; genes = B.meta["genes"]
    res = []
    for i, d in enumerate(qs):
        sim = (Dx[int(d)] @ Dx[ctx.T].T).toarray().ravel()
        top = np.argsort(-sim)[:3]
        for g in sorted(pos[int(d)]):
            fv = {f: float(F[i, g, j]) for j, f in enumerate(ecp.FEATURES)}
            pct = {f: float((F[i, :, j] < F[i, g, j]).mean()) for j, f in enumerate(ecp.FEATURES)}
            res.append(dict(case="ECP wins" if int(d) in best else "MiGCN wins", disease=dis[int(d)],
                            title=store.title.get(dis[int(d)], ""), gene=store.symbol.get(genes[g], genes[g]),
                            ecp_rank=e[int(d)], migcn_rank=m[int(d)], features=fv, feature_percentile=pct,
                            nearest_training=[dict(disease=dis[ctx.T[t]], title=store.title.get(dis[ctx.T[t]], ""),
                                                   cosine=float(sim[t]),
                                                   genes=[store.symbol.get(x, x) for x in sorted(store.pairs.get(dis[ctx.T[t]], ()))])
                                              for t in top]))
    json.dump(res, open(os.path.join(out, "evidence_cards.json"), "w"), indent=1)


def predictions(store, run_dir, out_csv, arms_wanted=None):
    """One CSV per evaluation set: query, disease, true genes, expected rank per arm (seed-averaged), top-20 genes
    of the seed-2022 (or only) run of each arm."""
    if not os.path.isdir(run_dir):
        return
    files = sorted(f for f in os.listdir(run_dir) if f.endswith(".json") and not f.startswith(("META", "STATUS")))
    data = {}
    for f in files:
        r = json.load(open(os.path.join(run_dir, f)))
        if "per_query" not in r or (arms_wanted and r["arm"] not in arms_wanted):
            continue
        data.setdefault(r["arm"], {})[r["seed"]] = r
    meta_p = os.path.join(run_dir, "META_queries.json")
    qmeta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    rows = []
    for arm, seeds in sorted(data.items()):
        s0 = seeds.get(2022, next(iter(seeds.values())))
        tp = os.path.join(run_dir, f"{s0['name']}_top100.npz")
        top = {}
        if os.path.exists(tp):
            z = np.load(tp)
            top = {int(q): t[:20] for q, t in zip(z["queries"], z["top"])}
        for q in s0["per_query"]:
            ranks = [seeds[s]["per_query"][q]["ranks"] for s in seeds if q in seeds[s]["per_query"]]
            mr = np.mean(np.array(ranks, float), 0).tolist()
            qm = qmeta.get(str(q), {})
            rows.append(dict(arm=arm, seeds=len(seeds), query=q, disease=qm.get("disease", ""), title=qm.get("title", ""),
                             true_genes=";".join(qm.get("genes", [])), mean_rank_of_true_genes=";".join(f"{x:.1f}" for x in mr),
                             top20=";".join((store.symbol.get(store.genes[g], store.genes[g]) if g < len(store.genes) else str(g))
                                           for g in top.get(int(q), []))))
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


def write_query_meta(store, B, run_dir, extra_disease=None):
    """META_queries.json: query index -> disease id, title, true gene symbols, query set (for exports)."""
    dis = B.meta["diseases"]; genes = B.meta["genes"]
    extra_disease = extra_disease or {}
    qm = {}
    for q in B.val_queries:
        q = int(q)
        did = dis[q]
        base = extra_disease.get(did, did)
        qm[str(q)] = dict(disease=base, query_id=did, title=store.title.get(base, ""),
                          query_set=B.query_set.get(q, "") if hasattr(B, "query_set") else "",
                          group=B.meta["profile_group"][q],
                          genes=[store.symbol.get(genes[g], genes[g]) for g in sorted(B.val_pos[q])])
    os.makedirs(run_dir, exist_ok=True)
    json.dump(qm, open(os.path.join(run_dir, "META_queries.json"), "w"))
