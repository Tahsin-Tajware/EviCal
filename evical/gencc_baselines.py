"""Benchmark B non-neural references on validation (no tuning on validation; fixed a-priori constants).

Phenotype-match : IC-weighted cosine between disease HPO and gene mouse-phenotype profiles (uPheno space)
DD-vote         : genes of the k=20 most phenotype-similar TRAINING diseases, similarity-weighted
DD-vote+PPI     : DD-vote profile + 0.5 x one row-normalised PPI hop
RWR             : restart 0.3 on [DD-kNN | train DG ; DG^T | PPI]
Popularity      : training gene degree
python -m migcn_thesis.gencc_baselines data_gencc runs_gencc/baselines
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import scipy.sparse as sp

from .gencc_data import GenCC
from .metrics import evaluate


def _rn(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return sp.diags(1 / d) @ A


def scorers(B: GenCC):
    Q = B.val_queries
    Y = B.Y_train()
    pop = np.asarray(Y.sum(0)).ravel().astype(float)
    tie = 1e-9 * pop
    out = {"Popularity": np.tile(pop, (len(Q), 1))}
    Dx, Gx = B.tfidf(B.Df), B.tfidf(B.Gf)
    out["Phenotype-match"] = (Dx[Q] @ Gx.T).toarray() + tie
    K = B.dd_knn(20)
    prof = (_rn(K) @ Y).tocsr()[Q]
    out["DD-vote"] = prof.toarray() + tie
    P = _rn(B.ppi_adj())
    out["DD-vote+PPI"] = (prof + 0.5 * (prof @ P)).toarray() + tie
    nd, ng = B.nd, B.ng
    Ksym = ((K + K.T) > 0).astype(float)
    W = sp.bmat([[Ksym, Y], [Y.T, B.ppi_adj()]], format="csr")
    deg = np.asarray(W.sum(0)).ravel(); deg[deg == 0] = 1
    T = (W @ sp.diags(1 / deg)).tocsr()
    p0 = np.zeros((nd + ng, len(Q))); p0[Q, np.arange(len(Q))] = 1
    p = p0.copy()
    for _ in range(60):
        p = 0.7 * (T @ p) + 0.3 * p0
    out["RWR"] = p[nd:].T + tie
    return out


def main():
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    B = GenCC(root)
    for name, S in scorers(B).items():
        r = evaluate(S, B.val_queries, {}, B.val_pos)
        json.dump(dict(model=name, val_mean=r["mean"], val_per_query=r["per_query"]),
                  open(os.path.join(outdir, f"{name}.json"), "w"))
        np.savez_compressed(os.path.join(outdir, f"{name}_valscores.npz"), queries=B.val_queries,
                            scores=S.astype(np.float32))
        m = r["mean"]
        print(f"{name:16s} R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} "
              f"NDCG@15={m['NDCG@15']:.4f} AUROC={m['AUROC']:.4f}", flush=True)


if __name__ == "__main__":
    main()
