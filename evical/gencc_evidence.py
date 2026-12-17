"""Benchmark B: calibrated evidence propagation (low-capacity, inductive), trained on TRAINING diseases only.

score(d,g) = a1*EV1 + a2*EV2 + a3*PH + a4*logpop
  EV1(d,g) = sum_{d' in top-M phenotype neighbours of d among training diseases, d' != d} alpha_dd' * Y[d',g]
             alpha = softmax(sim(d,d') / tau)          (tau learned)
  EV2      = EV1 @ P   (one row-normalised PPI hop, >= 2 publications)
  PH       = phenotype cosine (disease HPO vs gene mouse profile), optionally with learned term weights
  logpop   = log(1 + training degree), leave-self-out for training queries
Trainable: log tau, a1..a4 (+ optional per-term weights). BPR on training positives vs uniform negatives,
full batch Adam; fixed number of steps (no validation selection).
python -m migcn_thesis.gencc_evidence --variant base --out runs_gencc/evidence
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .gencc_data import GenCC
from .metrics import evaluate

M_NEIGH = 50


def tensors(B: GenCC):
    Dx = B.tfidf(B.Df)
    T = B.train_d
    S = (Dx @ Dx[T].T).toarray().astype(np.float32)          # all diseases x training diseases
    S[T, np.arange(len(T))] = -np.inf                         # never use own labels
    idx = np.argpartition(-S, M_NEIGH, axis=1)[:, :M_NEIGH]
    sim = np.take_along_axis(S, idx, 1)
    Yt = B.Y_train()[T].toarray().astype(np.float32)          # training diseases x genes
    m = B.ppi_pubs >= 2
    a, b = B.ppi[m, 0], B.ppi[m, 1]
    P = sp.csr_matrix((np.ones(2 * len(a), np.float32), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(B.ng, B.ng))
    d = np.asarray(P.sum(1)).ravel(); d[d == 0] = 1
    P = (sp.diags(1 / d) @ P).tocoo()
    Pt = torch.sparse_coo_tensor(np.vstack([P.row, P.col]), P.data.astype(np.float32), P.shape).coalesce()
    return dict(idx=torch.as_tensor(idx), sim=torch.as_tensor(sim), Yt=torch.as_tensor(Yt), P=Pt,
                Dx=Dx, Gx=B.tfidf(B.Gf), pop=np.asarray(B.Y_train().sum(0)).ravel().astype(np.float32))


class Evidence(torch.nn.Module):
    def __init__(self, t, B, variant):
        super().__init__()
        self.t, self.B, self.variant = t, B, variant
        self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))
        self.a = torch.nn.Parameter(torch.tensor([1.0, 0.5, 0.1, 0.05]))
        V = B.Df.shape[1]
        if variant == "termw":
            self.term_logw = torch.nn.Parameter(torch.zeros(V))
        Dt = t["Dx"].tocoo(); Gt = t["Gx"].tocoo()
        self.Dsp = torch.sparse_coo_tensor(np.vstack([Dt.row, Dt.col]), Dt.data.astype(np.float32), Dt.shape).coalesce()
        self.Gdense = torch.as_tensor(t["Gx"].toarray().astype(np.float32))      # genes x V (19298 x 6450)

    def scores(self, q: torch.Tensor, self_labels: torch.Tensor | None):
        t = self.t
        alpha = torch.softmax(t["sim"][q] / self.log_tau.exp(), 1)               # [Q, M]
        nb = t["idx"][q]                                                          # [Q, M]
        EV1 = torch.einsum("qm,qmg->qg", alpha, t["Yt"][nb])
        EV2 = torch.sparse.mm(t["P"], EV1.T).T
        Dq = self.Dsp.index_select(0, q).to_dense()
        if self.variant == "termw":
            w = torch.exp(self.term_logw)
            Dq = F.normalize(Dq * w, dim=1); G = F.normalize(self.Gdense * w, dim=1)
        else:
            G = self.Gdense
        PH = Dq @ G.T
        pop = torch.as_tensor(t["pop"])[None, :].expand(len(q), -1)
        if self_labels is not None:
            pop = pop - self_labels
        lp = torch.log1p(pop.clamp(min=0))
        a = self.a
        return a[0] * EV1 + a[1] * EV2 + a[2] * PH + a[3] * lp


def run(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    B = GenCC(a.data)
    t = tensors(B)
    model = Evidence(t, B, a.variant)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    T = B.train_d
    users = np.array([d for d in T if int(d) in B.train_pos])
    Ytrain = B.Y_train()
    hist = []
    t0 = time.time()
    for step in range(a.steps):
        q = rng.choice(users, a.batch, replace=False)
        qt = torch.as_tensor(q)
        selfl = torch.as_tensor(Ytrain[q].toarray().astype(np.float32))
        S = model.scores(qt, selfl)
        pos = [int(rng.choice(sorted(B.train_pos[int(d)]))) for d in q]
        neg = rng.integers(0, B.ng, len(q))
        r = torch.arange(len(q))
        loss = F.softplus(-(S[r, torch.as_tensor(pos)] - S[r, torch.as_tensor(neg)])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            hist.append(dict(step=step, loss=float(loss), tau=float(model.log_tau.exp()), a=model.a.tolist()))
            if a.verbose:
                print(hist[-1], flush=True)
    with torch.no_grad():
        Q = torch.as_tensor(B.val_queries)
        S = torch.cat([model.scores(Q[i:i + 64], None) for i in range(0, len(Q), 64)]).numpy()
    r = evaluate(S, B.val_queries, {}, B.val_pos)
    tag = f"evidence_{a.variant}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(tag=tag, model=f"Evidence-{a.variant}", args=vars(a), hist=hist, tau=float(model.log_tau.exp()),
                   a=model.a.tolist(), val_mean=r["mean"], val_per_query=r["per_query"], wall_s=time.time() - t0),
              open(os.path.join(a.out, tag + ".json"), "w"))
    np.savez_compressed(os.path.join(a.out, tag + "_valscores.npz"), queries=B.val_queries, scores=S.astype(np.float32))
    m = r["mean"]
    print(tag, f"tau={model.log_tau.exp():.4f} a={np.round(model.a.tolist(), 3)}",
          f"R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} NDCG@15={m['NDCG@15']:.4f} AUROC={m['AUROC']:.4f}",
          flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_gencc"); p.add_argument("--variant", default="base", choices=["base", "termw"])
    p.add_argument("--seed", type=int, default=2022); p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=128); p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--threads", type=int, default=6); p.add_argument("--out", default="runs_gencc/evidence")
    p.add_argument("--verbose", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
