"""ECP-v2 candidates (protocol P5). Built ON TOP of the frozen ECP (ecp.py is imported, never modified).

v1 features (16, ecp.Context.features, unchanged) + 8 label-free gene-biology / propagation features:
  loeuf, pli, mis_z : gnomAD v2.1.1 constraint (NaN if unavailable)
  para_ev           : max over Ensembl paralogs g' of identity(g, g') * ev_max(d, g')   (locus heterogeneity)
  para_deg          : log(1 + number of paralogs)
  ev_rwr            : 2- and 3-hop propagation of the disease-neighbour evidence over PPI (>= 2 publications)
                      0.5 * P^2 ev + 0.25 * P^3 ev (the 1-hop term is v1's ev_ppi)
  tissue_match      : organ-system profile of the query (HPO) x GTEx tissue specificity of the gene
  expr_max          : max log2(TPM + 1) over GTEx tissues
Noise-augmented training (optional): 2 corrupted copies of every training disease profile (generic corruption,
different from the evaluation simulator) are added as training queries; they are never neighbours, never graph
labels and their own parent disease is masked as a neighbour (same profile group), popularity is leave-parent-out.

Candidates (fixed before any P5 result; selection rule in configs/protocol_P5_v2.json):
  C0_v1               : frozen ECP-GBDT (v1 features, real training queries)            [reference]
  C1_genebio          : + 8 features
  C2_genebio_aug      : + noise-augmented training queries
  C3_genebio_aug_rank : C2 with a LambdaMART ranking objective (LightGBM lambdarank)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier

from . import ecp
from .q1_common import log

NEW_FEATURES = ["loeuf", "pli", "mis_z", "para_ev", "para_deg", "ev_rwr", "tissue_match", "expr_max"]
ALL_FEATURES = ecp.FEATURES + NEW_FEATURES
N1 = len(ecp.FEATURES)
CANDIDATES = {
    "C0_v1": dict(cols=list(range(N1)), aug=False, model="gbdt"),
    "C1_genebio": dict(cols=list(range(len(ALL_FEATURES))), aug=False, model="gbdt"),
    "C2_genebio_aug": dict(cols=list(range(len(ALL_FEATURES))), aug=True, model="gbdt"),
    "C3_genebio_aug_rank": dict(cols=list(range(len(ALL_FEATURES))), aug=True, model="lambdarank"),
}
RANKER = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              reg_lambda=1.0, verbose=-1)


class Context2:
    def __init__(self, B, gp):
        self.B, self.gp = B, gp
        self.v1 = ecp.Context(B)
        T = json.load(open(os.path.join(B.root, "terms.json")))
        dterms = {int(k): v for k, v in T["disease_terms"].items()}
        self.W = gp.disease_weights([dterms.get(i, []) for i in range(B.nd)])
        self.Sg = np.nan_to_num(gp.Sg, nan=0.0).astype(np.float32)
        self.no_tissue = np.isnan(gp.Sg).all(1)
        self.para_deg = np.log1p(gp.P.getnnz(1)).astype(np.float32)
        self.aug_pos = {}
        for d, g in B.meta.get("aug_pairs", []):
            self.aug_pos.setdefault(int(d), set()).add(int(g))
        self.aug_users = np.array(sorted(self.aug_pos), np.int64)

    def features(self, queries, own_labels):
        B, gp = self.B, self.gp
        F1 = self.v1.features(queries, own_labels=own_labels)              # frozen v1 features
        for i, q in enumerate(queries):                                      # leave-parent-out popularity (aug)
            if int(q) in self.aug_pos:
                pop = self.v1.pop.copy(); pop[list(self.aug_pos[int(q)])] -= 1
                F1[i, :, 9] = np.log1p(np.clip(pop, 0, None))
        n, ng = len(queries), B.ng
        F2 = np.zeros((n, ng, len(NEW_FEATURES)), np.float32)
        F2[:, :, 0] = gp.loeuf; F2[:, :, 1] = gp.pli; F2[:, :, 2] = gp.mis_z
        ev_max, ev_sum = F1[:, :, 0], F1[:, :, 1]
        if gp.P.nnz:
            for i in range(n):
                F2[i, :, 3] = np.asarray(gp.P.multiply(ev_max[i][None, :]).max(axis=1).todense()).ravel()
        F2[:, :, 4] = self.para_deg
        X1 = self.v1.P2 @ ev_sum.T                                          # [ng, n] (1 hop = v1 ev_ppi)
        X2 = self.v1.P2 @ X1
        X3 = self.v1.P2 @ X2
        F2[:, :, 5] = (0.5 * X2 + 0.25 * X3).T
        Wq = self.W[np.asarray(queries)]
        den = Wq.sum(1, keepdims=True); den[den == 0] = 1.0
        TM = (Wq / den) @ self.Sg.T
        TM[:, self.no_tissue] = np.nan
        F2[:, :, 6] = TM
        F2[:, :, 7] = gp.expr_max
        return np.concatenate([F1, F2], axis=2)


def training_sets(ctx, seeds, use_aug, n_rand=200, chunk=128):
    """Per seed: (X, y, qid). The real-query part reproduces ecp.training_set exactly (same users, same per-seed
    RNG call order, same rows), so C0 trained on X[:, :16] IS the frozen v1 model. Aug rows use a separate RNG."""
    B = ctx.B
    out = {s: ([], [], []) for s in seeds}

    def collect(users, rngs, own):
        for s0 in range(0, len(users), chunk):
            q = users[s0:s0 + chunk]
            F = ctx.features(q, own_labels=own)
            for i, d in enumerate(q):
                pos = np.array(sorted(B.train_pos[int(d)] if own else ctx.aug_pos[int(d)]))
                for s in seeds:
                    neg = rngs[s].choice(np.setdiff1d(np.arange(B.ng), pos), n_rand, replace=False)
                    idx = np.concatenate([pos, neg])
                    out[s][0].append(F[i, idx]); out[s][1].append(np.r_[np.ones(len(pos)), np.zeros(n_rand)])
                    out[s][2].append(np.full(len(idx), int(d)))
    users = np.array([d for d in ctx.v1.T if int(d) in B.train_pos])
    collect(users, {s: np.random.default_rng(s) for s in seeds}, True)
    n_real = {s: sum(len(y) for y in out[s][1]) for s in seeds}
    if use_aug and len(ctx.aug_users):
        collect(ctx.aug_users, {s: np.random.default_rng(s + 100_000) for s in seeds}, False)
    res = {}
    for s in seeds:
        X = np.concatenate(out[s][0]).astype(np.float32); y = np.concatenate(out[s][1]); q = np.concatenate(out[s][2])
        res[s] = (X, y, q, n_real[s])
    return res


def fit(cand, X, y, q, n_real, seed):
    c = CANDIDATES[cand]
    rows = slice(None) if c["aug"] else slice(0, n_real)
    Xc, yc, qc = X[rows][:, c["cols"]], y[rows], q[rows]
    if c["model"] == "gbdt":
        return HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(Xc, yc)
    import lightgbm as lgb
    _, first, counts = np.unique(qc, return_index=True, return_counts=True)
    order = np.argsort(first)                       # groups in order of appearance (rows are contiguous per query)
    m = lgb.LGBMRanker(random_state=seed, **RANKER)
    m.fit(Xc, yc, group=counts[order])
    return m


def predict(model, Z):
    return model.predict_proba(Z)[:, 1] if hasattr(model, "predict_proba") else model.predict(Z)


def score_multi(ctx, models, queries, chunk=32):
    """models: {name: (model, cols)} -> {name: [Q, ng] scores}; features computed once per chunk."""
    out = {k: np.zeros((len(queries), ctx.B.ng), np.float32) for k in models}
    t = time.time()
    for s in range(0, len(queries), chunk):
        F = ctx.features(queries[s:s + chunk], own_labels=False)
        n = F.shape[0]
        for k, (m, cols) in models.items():
            out[k][s:s + n] = predict(m, F[:, :, cols].reshape(-1, len(cols))).reshape(n, -1)
        if (s // chunk) % 20 == 0:
            log(f"  scored {s + n}/{len(queries)} ({(time.time() - t) / 60:.1f} min)")
    return out
