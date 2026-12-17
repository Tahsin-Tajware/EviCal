"""Protocol P11 part A, the deposit: top-100 genes and scores of every frozen model for every registry disease.

python -m evical.p11_registry --fw <fw> --out <dir> --work <dir> --emb <embeddings dir> --frozen <FROZEN_ECPX.json>
       --registry <dir with QUERIES_R.json> [--device cpu] [--mini]
Written on 2026-10-18, before any prediction. Deployment setting (as P10a): every model is built from all Benchmark B
associations with its frozen recipe, seed 2022. Registry diseases are evaluation rows; because the pipeline only
scores rows that carry a label, each row gets one placeholder gene (the first of the universe) that no feature reads
and no metric is computed from. Output: REGISTRY_PREDICTIONS.npz (per model the top-100 gene indices and scores per
disease) and REGISTRY_SEAL.json (SHA-256 of the predictions and of the queries, models, counts, time).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import ecp, ecp2, ecpx, gencc_baselines, q1_specs
from . import p8_baselines as P8
from .gene_priors import GenePriors
from .p10_run import raw_terms_of
from .p5_run import build, with_aug
from .q1_common import log
from .q1_data import RawStore

SEED = 2022
TOP = 100
CARDIGAN = dict(alpha=0.8, scale=(0.6, 0.2))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def registry_spec(store, queries, mini=False):
    if mini:
        queries = queries[:20]
    split = {d: "train" for d in store.diseases if store.pairs.get(d)}
    tp = {(d, g) for d in split for g in store.pairs[d]}
    extra = [dict(id=q["id"], terms=q["terms"], raw=q["raw"], group="R:" + q["group"], split="validation") for q in queries]
    ep = {(q["id"], store.genes[0]) for q in queries}                 # placeholder label: makes the row a query
    return dict(split_of=split, train_pairs=tp, eval_pairs=ep, extra=extra)


def top(S, k=TOP):
    S = np.asarray(S, dtype=np.float64)
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    sc = np.take_along_axis(S, idx, 1)
    order = np.lexsort((idx, -sc), axis=1)                            # score desc, gene index asc on ties
    idx = np.take_along_axis(idx, order, 1); sc = np.take_along_axis(sc, order, 1)
    return idx.astype(np.int32), sc.astype(np.float32)


def deposit(B, gp, raw, emb, hpo, frozen, device=None):
    Q = B.val_queries
    out = {}
    t = time.time()
    base = gencc_baselines.scorers(B)
    for name in ("RWR", "DD-vote+PPI"):
        out[name] = top(base[name])
    del base
    log(f"baselines ({(time.time() - t) / 60:.1f} min)")
    ctx = ecp.Context(B)
    X, y, _ = ecp.training_set(ctx, np.random.default_rng(SEED))
    gb = HistGradientBoostingClassifier(random_state=SEED, **ecp.GBDT).fit(X, y)
    out["ECP-GBDT"] = top(ecp.score(ctx, gb, Q, list(range(len(ecp.FEATURES)))))
    del ctx, X, y
    log(f"ECP v1 ({(time.time() - t) / 60:.1f} min)")
    cand = frozen.get("candidate")
    if cand:
        cx = ecpx.ContextX(B, gp, raw, os.path.join(emb, "gene_esm.npz"), os.path.join(emb, "hpo_sapbert.npz"), hpo, device)
    else:
        cx = ecp2.Context2(B, gp)
    X, y, q, n_real = ecp2.training_sets(cx, (SEED,), True)[SEED]
    models = {"C3_genebio_aug_rank": (ecp2.fit("C3_genebio_aug_rank", X, y, q, n_real, SEED), ecp2.CANDIDATES["C3_genebio_aug_rank"]["cols"])}
    if cand:
        models[cand] = (ecpx.fit(cand, X, y, q, n_real, SEED), ecpx.ALL_MODELS[cand]["cols"])
    del X, y, q
    S = ecp2.score_multi(cx, models, Q)
    for name, M in S.items():
        out[name] = top(M)
    del S, cx
    log(f"ECP-v2{' + ' + cand if cand else ''} ({(time.time() - t) / 60:.1f} min)")
    out["Cardigan"] = top(P8.cardigan_scores(B, Q, CARDIGAN["alpha"], CARDIGAN["scale"], tie=P8.popularity_tie(B)))
    log(f"Cardigan ({(time.time() - t) / 60:.1f} min)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fw", "out", "work", "emb", "frozen", "registry"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--device", default=None); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    frozen = json.load(open(a.frozen))
    qpath = os.path.join(a.registry, "QUERIES_R.json")
    queries = json.load(open(qpath))
    for f in ("pmid_years.json", "hp.obo"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    gpri = os.path.join("p9_inputs", "gene_priors")
    if os.path.isdir(gpri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        from .p9_run import copy_gene_priors
        copy_gene_priors(gpri, os.path.join(a.work, "gene_priors"))
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    spec = with_aug(registry_spec(store, queries, a.mini), store, hpo, a.mini)
    B = build(store, a.work, "p11_registry" + ("_mini" if a.mini else ""), spec, a.mini)
    preds = deposit(B, GenePriors(store, a.work, hpo), raw_terms_of(store, spec), a.emb, hpo, frozen, a.device)
    ids = [B.meta["diseases"][int(q)] for q in B.val_queries]
    arrays = dict(query_ids=np.array(ids), genes=np.array(B.meta["genes"]))
    for name, (idx, sc) in preds.items():
        arrays[name + "__idx"] = idx; arrays[name + "__score"] = sc
    pp = os.path.join(a.out, "REGISTRY_PREDICTIONS.npz")
    np.savez_compressed(pp, **arrays)
    seal = dict(protocol="configs/protocol_P11_prospective.json", amendment="09_Q1_Enhancement/05_Prospective/P11_AMENDMENT_1.json",
                deposited=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), predictions_sha256=sha(pp),
                queries_sha256=sha(qpath), frozen_ecpx=frozen, models=sorted(preds), diseases=len(ids), top=TOP, seed=SEED,
                note="deployment models built from all Benchmark B associations; the placeholder label is never read")
    json.dump(seal, open(os.path.join(a.out, "REGISTRY_SEAL.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in seal.items() if k != "frozen_ecpx"}, indent=1, default=str))


if __name__ == "__main__":
    main()
