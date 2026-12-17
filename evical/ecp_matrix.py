"""ECP development matrix on validation: per seed, ONE training set, then GBDT, linear and 5 group ablations.
Identical model code to ecp.py (same features, sampling, GBDT settings); writes the same JSON schema.
python -m migcn_thesis.ecp_matrix --data data_gencc --out runs_gencc/ecp --seeds 2022 2023 2024
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import ecp
from .gencc_data import GenCC
from .metrics import evaluate


class Linear:
    def __init__(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.lr = LogisticRegression(max_iter=2000).fit((X - self.mu) / self.sd, y)

    def predict_proba(self, Z):
        z = ((Z - self.mu) / self.sd) @ self.lr.coef_[0] + self.lr.intercept_[0]
        return np.stack([-z, z], 1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_gencc"); p.add_argument("--out", default="runs_gencc/ecp")
    p.add_argument("--seeds", nargs="+", type=int, default=[2022, 2023, 2024])
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    B = GenCC(a.data)
    ctx = ecp.Context(B)
    for seed in a.seeds:
        t0 = time.time()
        X, y, _ = ecp.training_set(ctx, np.random.default_rng(seed))
        variants = [("gbdt", "none"), ("linear", "none")] + [("gbdt", d) for d in ("neighbour", "phenotype", "bma", "ppi", "prior")]
        for model, drop in variants:
            keep = [i for i, f in enumerate(ecp.FEATURES) if f not in ecp.GROUPS[drop]]
            clf = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X[:, keep], y) if model == "gbdt" \
                else Linear(X[:, keep], y)
            S = ecp.score(ctx, clf, B.val_queries, keep)
            r = evaluate(S, B.val_queries, {}, B.val_pos)
            tag = f"ecp_{model}" + ("" if drop == "none" else f"_no-{drop}") + f"_s{seed}"
            json.dump(dict(tag=tag, model=tag.rsplit("_s", 1)[0], args=dict(seed=seed, model=model, drop=drop),
                           kept=[ecp.FEATURES[i] for i in keep], gbdt=ecp.GBDT, n_train_rows=int(len(y)),
                           val_mean=r["mean"], val_per_query=r["per_query"]), open(os.path.join(a.out, tag + ".json"), "w"))
            m = r["mean"]
            print(f"{tag:30s} R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} AUROC={m['AUROC']:.4f}", flush=True)
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
