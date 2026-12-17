"""ECP: Evidence-Calibrated Prioritizer for unseen-disease gene ranking (benchmark B).

Relational evidence features per (disease d, gene g) -- no disease/gene identity features:
  ev_max   : max_{d' in N_k(d)} sim(d,d') * Y[d',g]          (closest phenotype-similar training disease)
  ev_sum   : sum_{d' in N_k(d)} sim(d,d') * Y[d',g]          (DD-vote, k = 20)
  ev_cnt   : #{d' in N_k(d): Y[d',g] = 1}
  ev_ppi   : ev_sum propagated one hop over PPI (>= 2 publications), row-normalised
  ev_ppi1  : ev_sum propagated one hop over full PPI weighted by log(1 + #publications)
  ph       : IC-weighted cosine of disease HPO profile and gene mouse-phenotype profile (uPheno space)
  ph_ppi   : ph averaged over PPI (>= 2 pubs) neighbours (phenotype evidence for genes lacking mouse data)
  ph_pct, ev_pct : within-query percentile ranks of ph and ev_sum + ev_ppi
  logpop   : log(1 + #training diseases of g)          (leave-self-out for training queries)
  has_mouse, log_ppi_deg : gene evidence availability
  s_max    : query-level similarity of d to its nearest admissible training disease
  bma, bma_ppi, bma_pct : Resnik best-match-average HPO-vs-MP similarity (phenosim.py), its PPI average, its rank
Admissible neighbours: training diseases, excluding d itself AND diseases in d's HPO profile group
(validation/test diseases never share a group with training diseases, so this matches deployment).
Ranker: sklearn HistGradientBoostingClassifier with fixed settings, trained on training diseases only
(positives + 200 uniformly sampled unlabelled genes per training disease). No validation tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .gencc_data import GenCC
from .metrics import evaluate
from .phenosim import PhenoSim

FEATURES = ["ev_max", "ev_sum", "ev_cnt", "ev_ppi", "ev_ppi1", "ph", "ph_ppi", "ph_pct", "ev_pct",
            "logpop", "has_mouse", "log_ppi_deg", "s_max", "bma", "bma_ppi", "bma_pct"]
K = 20
GROUPS = {"none": [],
          "neighbour": ["ev_max", "ev_sum", "ev_cnt", "ev_ppi", "ev_ppi1", "ev_pct", "s_max"],
          "phenotype": ["ph", "ph_ppi", "ph_pct", "bma", "bma_ppi", "bma_pct"],
          "bma": ["bma", "bma_ppi", "bma_pct"],
          "ppi": ["ev_ppi", "ev_ppi1", "ph_ppi", "bma_ppi", "log_ppi_deg"],
          "prior": ["logpop", "has_mouse", "log_ppi_deg"]}
GBDT = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
            early_stopping=False)


def _rn(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return (sp.diags(1 / d) @ A).tocsr()


class Context:
    def __init__(self, B: GenCC):
        self.B = B
        self.Dx, self.Gx = B.tfidf(B.Df), B.tfidf(B.Gf)
        self.T = B.train_d
        self.Yt = B.Y_train()[self.T].tocsr()
        self.pop = np.asarray(self.Yt.sum(0)).ravel().astype(np.float32)
        a, b = B.ppi[:, 0], B.ppi[:, 1]
        m = B.ppi_pubs >= 2
        P2 = sp.csr_matrix((np.ones(2 * m.sum()), (np.concatenate([a[m], b[m]]), np.concatenate([b[m], a[m]]))), shape=(B.ng, B.ng))
        w = np.log1p(B.ppi_pubs).astype(float)
        P1 = sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(B.ng, B.ng))
        self.P2, self.P1 = _rn(P2), _rn(P1)
        self.has_mouse = (B.Gf.getnnz(1) > 0).astype(np.float32)
        self.log_deg = np.log1p(np.asarray((P2 > 0).sum(1)).ravel()).astype(np.float32)
        self.group = np.array(B.meta["profile_group"])
        self.psim = PhenoSim(B, B.root)
        cache = os.path.join(B.root, "bma_cache_train_val.npz")
        ids = np.concatenate([B.train_d, B.val_d])
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=False); assert (z["ids"] == ids).all(); M = z["bma"]
        else:
            M = np.concatenate([self.psim.bma(ids[i:i + 256]) for i in range(0, len(ids), 256)])
            np.savez(cache, ids=ids, bma=M)
        self.bma_rows = dict(zip(ids.tolist(), range(len(ids)))); self.bma_M = M

    def features(self, queries: np.ndarray, own_labels: bool) -> np.ndarray:
        """Returns [len(queries), ng, F]. own_labels=True for training queries (leave-self-out popularity)."""
        B, T = self.B, self.T
        S = (self.Dx[queries] @ self.Dx[T].T).toarray().astype(np.float32)
        same = self.group[queries][:, None] == self.group[T][None, :]
        S[same] = -1.0                                    # excludes self and same-profile-group diseases
        idx = np.argpartition(-S, K, axis=1)[:, :K]
        sim = np.clip(np.take_along_axis(S, idx, 1), 0, None)
        nq = len(queries)
        F = np.zeros((nq, B.ng, len(FEATURES)), np.float32)
        ph = (self.Dx[queries] @ self.Gx.T).toarray().astype(np.float32)
        ph_ppi = (sp.csr_matrix(ph) @ self.P2.T).toarray().astype(np.float32)
        if all(int(q) in self.bma_rows for q in queries):
            bma = np.stack([self.bma_M[self.bma_rows[int(q)]] for q in queries])
        else:
            bma = self.psim.bma(queries)
        bma_ppi = (sp.csr_matrix(bma) @ self.P2.T).toarray().astype(np.float32)
        for i in range(nq):
            Ynb = self.Yt[idx[i]].toarray().astype(np.float32)          # [K, ng]
            wv = sim[i][:, None] * Ynb
            ev_sum = wv.sum(0); ev_max = wv.max(0); ev_cnt = Ynb.sum(0)
            ev_ppi = self.P2 @ ev_sum
            ev_ppi1 = self.P1 @ ev_sum
            pop = self.pop.copy()
            if own_labels:
                own = B.train_pos.get(int(queries[i]), ())
                pop[list(own)] -= 1
            F[i, :, 0] = ev_max; F[i, :, 1] = ev_sum; F[i, :, 2] = ev_cnt
            F[i, :, 3] = ev_ppi; F[i, :, 4] = ev_ppi1
            F[i, :, 5] = ph[i]; F[i, :, 6] = ph_ppi[i]
            F[i, :, 7] = rankdata(ph[i]) / B.ng
            F[i, :, 8] = rankdata(ev_sum + 0.5 * ev_ppi) / B.ng
            F[i, :, 9] = np.log1p(np.clip(pop, 0, None))
            F[i, :, 10] = self.has_mouse; F[i, :, 11] = self.log_deg
            F[i, :, 12] = sim[i].max()
            F[i, :, 13] = bma[i]; F[i, :, 14] = bma_ppi[i]
            F[i, :, 15] = rankdata(bma[i]) / B.ng
        return F


def training_set(ctx: Context, rng, n_rand=200, chunk=128):
    """Positives + n_rand uniformly sampled unlabelled genes per training disease (unbiased w.r.t. features)."""
    B = ctx.B
    users = np.array([d for d in ctx.T if int(d) in B.train_pos])
    X, y, qid = [], [], []
    for s in range(0, len(users), chunk):
        q = users[s:s + chunk]
        F = ctx.features(q, own_labels=True)
        for i, d in enumerate(q):
            pos = np.array(sorted(B.train_pos[int(d)]))
            neg = rng.choice(np.setdiff1d(np.arange(B.ng), pos), n_rand, replace=False)
            for g, lab in [(p, 1) for p in pos] + [(g, 0) for g in neg]:
                X.append(F[i, g]); y.append(lab); qid.append(int(d))
    return np.array(X, np.float32), np.array(y), np.array(qid)


def score(ctx: Context, model, queries, keep, chunk=32):
    out = np.zeros((len(queries), ctx.B.ng), np.float32)
    for s in range(0, len(queries), chunk):
        F = ctx.features(queries[s:s + chunk], own_labels=False)[:, :, keep]
        n = F.shape[0]
        out[s:s + n] = model.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(n, -1) \
            if hasattr(model, "predict_proba") else model(F)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_gencc"); p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--model", default="gbdt", choices=["gbdt", "linear"]); p.add_argument("--out", default="runs_gencc/ecp")
    p.add_argument("--drop", default="none", choices=list(GROUPS))
    a = p.parse_args(argv)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    B = GenCC(a.data)
    ctx = Context(B)
    keep = [i for i, f in enumerate(FEATURES) if f not in GROUPS[a.drop]]
    X, y, qid = training_set(ctx, rng)
    X = X[:, keep]
    if a.model == "gbdt":
        clf = HistGradientBoostingClassifier(random_state=a.seed, **GBDT).fit(X, y)
    else:
        mu, sd = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(max_iter=2000).fit((X - mu) / sd, y)
        class Lin:
            def predict_proba(self, Z):
                z = ((Z - mu) / sd) @ lr.coef_[0] + lr.intercept_[0]
                return np.stack([-z, z], 1)
        clf = Lin()
    S = score(ctx, clf, B.val_queries, keep)
    r = evaluate(S, B.val_queries, {}, B.val_pos)
    tag = f"ecp_{a.model}" + ("" if a.drop == "none" else f"_no-{a.drop}") + f"_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(tag=tag, model=tag.rsplit("_s", 1)[0], args=vars(a), kept=[FEATURES[i] for i in keep], n_train_rows=int(len(y)), n_pos=int(y.sum()),
                   features=FEATURES, gbdt=GBDT, val_mean=r["mean"], val_per_query=r["per_query"], wall_s=time.time() - t0),
              open(os.path.join(a.out, tag + ".json"), "w"))
    np.savez_compressed(os.path.join(a.out, tag + "_valscores.npz"), queries=B.val_queries, scores=S)
    m = r["mean"]
    print(tag, f"rows={len(y)} R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} "
               f"NDCG@15={m['NDCG@15']:.4f} AUROC={m['AUROC']:.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
