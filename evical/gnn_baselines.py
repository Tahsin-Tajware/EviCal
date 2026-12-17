"""Modern GNN baselines (protocol P6), pure PyTorch, on the SAME heterogeneous graph as MiGCN-R:
training disease-gene edges + phenotype DD-kNN (k = 20, training targets, symmetrised) + PPI (>= 2 publications).

LightGCN  (He et al., SIGIR 2020): ID embeddings (dim 64), 3 parameter-free propagation layers with symmetric
          normalisation, layer-mean read-out, BPR, Adam lr 1e-3, L2 1e-4 on the batch embeddings.
FeatSAGE  feature-based adaptation of GraphSAGE-mean (Hamilton et al., NeurIPS 2017) with gene-ID embeddings:
          input = IC-weighted uPheno phenotype features (diseases: HPO profile, no disease ID; genes: mouse-phenotype
          profile + a learned gene-ID embedding), 2 SAGE layers (dim 128, ReLU, dropout 0.1), dot-product scores, BPR,
          Adam lr 1e-3, weight decay 1e-5. Evaluated transductively: the held-out diseases are nodes of the graph
          (features and phenotype-kNN edges) but none of their gene labels is seen. Because genes carry ID embeddings
          it is not an inductive model in the strict sense (wording corrected after the review of 2026-10-14).
Hyper-parameters are the papers' defaults (no search). The number of epochs is chosen ONCE on the benchmark-B
validation split (grid 10..400 by 10, best validation R@15, seed 2022) and then fixed for every evaluation setting.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .q1_common import log

HP = {"LightGCN": dict(dim=64, layers=3, lr=1e-3, reg=1e-4, batch=2048),
      "FeatSAGE": dict(dim=128, layers=2, lr=1e-3, wd=1e-5, dropout=0.1, batch=1024)}


def _torch_sparse(M, dev):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape, device=dev).coalesce()


def graph(B):
    K = B.dd_knn(20)
    Ks = ((K + K.T) > 0).astype(np.float32)
    Y = B.Y_train().astype(np.float32)
    m = B.ppi_pubs >= 2
    a, b = B.ppi[m, 0], B.ppi[m, 1]
    P = sp.csr_matrix((np.ones(2 * m.sum(), np.float32), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(B.ng, B.ng))
    A = sp.bmat([[Ks, Y], [Y.T, P]], format="csr")
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    sym = (sp.diags(dinv) @ A @ sp.diags(dinv)).tocsr()
    row = (sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)) @ A).tocsr()
    return sym, row


class LightGCN(nn.Module):
    def __init__(self, n, hp):
        super().__init__()
        self.E = nn.Embedding(n, hp["dim"]); nn.init.normal_(self.E.weight, std=0.1)
        self.L = hp["layers"]

    def forward(self, A):
        h = self.E.weight; out = [h]
        for _ in range(self.L):
            h = torch.sparse.mm(A, h); out.append(h)
        return torch.stack(out).mean(0)


class FeatSAGE(nn.Module):
    def __init__(self, X, ng, hp):
        super().__init__()
        self.X = X                                     # sparse [nd + ng, V] phenotype features
        self.nd = X.shape[0] - ng
        self.W = nn.Linear(X.shape[1], hp["dim"], bias=False)
        self.gid = nn.Embedding(ng, hp["dim"]); nn.init.normal_(self.gid.weight, std=0.01)
        self.self_ = nn.ModuleList([nn.Linear(hp["dim"], hp["dim"]) for _ in range(hp["layers"])])
        self.nb = nn.ModuleList([nn.Linear(hp["dim"], hp["dim"], bias=False) for _ in range(hp["layers"])])
        self.dp = hp["dropout"]

    def forward(self, A):
        h = torch.sparse.mm(self.X, self.W.weight.T)
        h = torch.cat([h[:self.nd], h[self.nd:] + self.gid.weight], 0)
        for l in range(len(self.self_)):
            h = self.self_[l](h) + self.nb[l](torch.sparse.mm(A, h))
            if l < len(self.self_) - 1:
                h = F.dropout(F.relu(h), self.dp, self.training)
        return h


def train(B, arch, seed, epochs, eval_every=None, eval_fn=None, device="auto", gene_features=None):
    """Returns final [Q, ng] scores for B.val_queries, plus the validation curve if eval_fn is given.

    gene_features (P7, optional): dense [ng, k] matrix appended to the FeatSAGE input of the gene rows (disease rows
    get zeros). None reproduces P6 exactly."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    hp = HP[arch]
    sym, row = graph(B)
    nd, ng = B.nd, B.ng
    if arch == "LightGCN":
        A = _torch_sparse(sym, dev); model = LightGCN(nd + ng, hp).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    else:
        A = _torch_sparse(row, dev)
        X = sp.vstack([B.tfidf(B.Df), B.tfidf(B.Gf)]).tocsr()
        if gene_features is not None:
            G = np.asarray(gene_features, np.float32)
            X = sp.hstack([X, sp.vstack([sp.csr_matrix((nd, G.shape[1]), dtype=np.float32), sp.csr_matrix(G)])]).tocsr()
        model = FeatSAGE(_torch_sparse(X, dev), ng, hp).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    users = B.train_d[np.isin(B.train_d, list(B.train_pos))]
    pos_lists = {int(u): np.array(sorted(B.train_pos[int(u)])) for u in users}
    steps = max(1, len(B.train_pairs) // hp["batch"] + 1)
    Q = torch.as_tensor(B.val_queries, device=dev)
    curve, t0 = [], time.time()

    def scores():
        model.eval()
        with torch.no_grad():
            Z = model(A)
            S = (Z[Q] @ Z[nd:].T).cpu().numpy()
        model.train()
        return S
    for ep in range(1, epochs + 1):
        for _ in range(steps):
            us = rng.choice(users, hp["batch"], replace=len(users) < hp["batch"])
            ps = np.array([rng.choice(pos_lists[int(x)]) for x in us])
            ns = rng.integers(0, ng, len(us))
            bad = np.array([n in B.train_pos[int(x)] for x, n in zip(us, ns)])
            while bad.any():
                ns[bad] = rng.integers(0, ng, bad.sum())
                bad = np.array([n in B.train_pos[int(x)] for x, n in zip(us, ns)])
            Z = model(A)
            du = torch.as_tensor(us, device=dev); gp = torch.as_tensor(ps + nd, device=dev); gn = torch.as_tensor(ns + nd, device=dev)
            loss = F.softplus(-((Z[du] * Z[gp]).sum(-1) - (Z[du] * Z[gn]).sum(-1))).mean()
            if arch == "LightGCN":
                E = model.E.weight
                loss = loss + hp["reg"] * (E[du].pow(2).sum() + E[gp].pow(2).sum() + E[gn].pow(2).sum()) / len(us)
            opt.zero_grad(); loss.backward(); opt.step()
        if eval_every and ep % eval_every == 0:
            r = eval_fn(scores())
            curve.append((ep, r)); log(f"  {arch} s{seed} ep{ep} loss={float(loss):.4f} val R@15={r:.4f} ({(time.time() - t0) / 60:.1f} min)")
    return scores(), curve
