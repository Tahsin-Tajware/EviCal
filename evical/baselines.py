"""Non-neural reference scorers under protocol P1 (same candidates/metrics as MiGCN-R).

Popularity     : inner-fit gene degree.
DD-vote        : genes of DD neighbours (row-normalised), plus the query's own inner-fit genes.
DD-vote+GG     : DD-vote profile smoothed by one row-normalised GG hop (weight 0.5, fixed a priori).
RWR            : random walk with restart 0.3 on DG(inner-fit) + DD + GG, 60 iterations.
No parameter is tuned on validation.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import scipy.sparse as sp

from . import data as D
from .metrics import evaluate


def _rn(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return sp.diags(1 / d) @ A


def scorers(graph: D.Graph, fold: D.FoldData):
    nu, ni = D.N_DISEASES, D.N_GENES
    A = graph.csr()
    A_DD, A_GG = A[:nu, :nu], A[nu:, nu:]
    Y = sp.csr_matrix((np.ones(len(fold.inner_fit)), (fold.inner_fit[:, 0], fold.inner_fit[:, 1])), shape=(nu, ni))
    Q = fold.queries
    pop = np.asarray(Y.sum(0)).ravel()
    tie = 1e-6 * pop / max(pop.max(), 1)
    out = {"Popularity": np.tile(pop.astype(float), (len(Q), 1))}
    prof = (_rn(A_DD) @ Y + Y).tocsr()[Q]
    out["DD-vote"] = prof.toarray() + tie
    out["DD-vote+GG"] = (prof + 0.5 * (prof @ _rn(A_GG))).toarray() + tie
    W = sp.bmat([[A_DD, Y], [Y.T, A_GG]], format="csr")
    deg = np.asarray(W.sum(0)).ravel(); deg[deg == 0] = 1
    T = (W @ sp.diags(1 / deg)).tocsr()
    p0 = np.zeros((nu + ni, len(Q))); p0[Q, np.arange(len(Q))] = 1
    p = p0.copy()
    for _ in range(60):
        p = 0.7 * (T @ p) + 0.3 * p0
    out["RWR"] = p[nu:].T + tie
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="runs/baselines")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    summary = D.load_split_summary(a.split)
    for gg in ("test", "union"):
        graph = D.build_graph(a.author, gg=gg)
        for k in range(3):
            fold = D.load_fold(a.split, k, summary)
            for name, S in scorers(graph, fold).items():
                r = evaluate(S, fold.queries, fold.train_pos, fold.val_pos)
                tag = f"{name}_{gg}_f{k}"
                json.dump(dict(tag=tag, model=name, gg=gg, fold=k, val_mean=r["mean"], val_per_query=r["per_query"]),
                          open(os.path.join(a.out, tag + ".json"), "w"))
                np.savez_compressed(os.path.join(a.out, tag + "_valscores.npz"), queries=fold.queries,
                                    scores=S.astype(np.float32))
                print(tag, {m: round(v, 4) for m, v in r["mean"].items() if m in ("R@15", "MRR", "AUROC", "NDCG@15")},
                      flush=True)


if __name__ == "__main__":
    main()
