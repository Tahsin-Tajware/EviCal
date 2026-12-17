"""Benchmark B baseline: learned linear evidence fusion (logistic regression), fitted on TRAINING diseases only.

Features per (disease, gene): EV (disease-neighbour evidence, self excluded), phenotype-match cosine,
log(1 + training gene degree) -- the last is computed leave-self-out for training diseases.
Negatives: 20 uniformly sampled non-positive genes per training positive. sklearn defaults (C = 1).
No validation tuning. python -m migcn_thesis.gencc_fusion data_gencc runs_gencc/baselines
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from .gencc_data import GenCC
from .gencc_train import HP, build_graph, evidence
from .metrics import evaluate


def main():
    root, outdir = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(0)
    B = GenCC(root)
    _, _, K, pmask = build_graph(B, HP)
    EV = evidence(B, K, pmask, HP)
    Dx, Gx = B.tfidf(B.Df), B.tfidf(B.Gf)
    pop = np.asarray(B.Y_train().sum(0)).ravel().astype(float)
    Xs, ys = [], []
    for d, gs in B.train_pos.items():
        ph = (Dx[d] @ Gx.T).toarray().ravel()
        for g in gs:
            negs = []
            while len(negs) < 20:
                x = int(rng.integers(B.ng))
                if x not in gs:
                    negs.append(x)
            for gg, y in [(g, 1)] + [(n, 0) for n in negs]:
                lp = np.log1p(pop[gg] - (1 if gg in gs else 0))   # leave-self-out popularity
                Xs.append([EV[d, gg], ph[gg], lp]); ys.append(y)
    clf = LogisticRegression(max_iter=1000).fit(np.array(Xs), np.array(ys))
    Q = B.val_queries
    PH = (Dx[Q] @ Gx.T).toarray()
    S = clf.coef_[0, 0] * EV[Q] + clf.coef_[0, 1] * PH + clf.coef_[0, 2] * np.log1p(pop)[None, :]
    r = evaluate(S, Q, {}, B.val_pos)
    json.dump(dict(model="Learned-fusion", coef=clf.coef_.tolist(), val_mean=r["mean"], val_per_query=r["per_query"]),
              open(os.path.join(outdir, "Learned-fusion.json"), "w"))
    np.savez_compressed(os.path.join(outdir, "Learned-fusion_valscores.npz"), queries=Q, scores=S.astype(np.float32))
    m = r["mean"]
    print("coef(EV, pheno, logpop)", np.round(clf.coef_, 3),
          f"R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} NDCG@15={m['NDCG@15']:.4f} AUROC={m['AUROC']:.4f}")


if __name__ == "__main__":
    main()
