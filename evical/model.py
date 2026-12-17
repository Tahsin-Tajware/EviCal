"""MiGCN-R: independent, vectorised re-implementation of the author MiGCN (commit 645b2bd).

Equivalence target (tested in tests/test_parity.py against the author `model.py`):
  * summary  X2 = normalize(A X + X)                                   (model.py:237)
  * scores   pi = PReLU(sigmoid(Bilinear(X2[src], fc(X)[dst])))          (model.py:247-257)
  * MI loss  author `_agg_sc` per-node means + `MI_loss(js)`, summed over node batches of
             size mi_batch_size and multiplied by gamma                  (main.py:90-95)
  * sort_MI  top ceil(k*deg) per row, weights exp(pi)/sum exp(pi)        (model.py:172-195)
  * MsMPN    type 3, readout [2*h0, n(h1), n(h2)]                        (model.py:113-136)
  * BPR      sum over batches of mean softplus(-(s+ - s-)) + reg*(|u|+|p|+|n|)/bs
Parameter names mirror the author's state_dict so author weights can be loaded directly.

Optional module (off by default, `edge_prior='none'`): row-normalised edge priors
  A~_vu = deg(v) * softmax_{u in N(v)}(l_vu),  l_vu = theta^T s_vu + kappa * log m_vu
used wherever the author code uses the full neighbourhood A. At theta = kappa = 0, A~ = A.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_sum(values: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = values.new_zeros((n,) + values.shape[1:])
    return out.index_add_(0, index, values)


class Discriminator(nn.Module):
    def __init__(self, emb_dim, hid_dim):
        super().__init__()
        self.f = nn.Bilinear(hid_dim, emb_dim, 1)

    def edge_logits(self, S, P, src, dst):
        # x1^T W x2 + b computed as ((x1 @ W) * x2).sum(-1): identical value, O(E*d) memory
        SW = S @ self.f.weight[0]
        return (SW[src] * P[dst]).sum(-1) + self.f.bias[0]


class MsMPN(nn.Module):
    def __init__(self, emb_dim, layer_size, dropout, alpha, beta):
        super().__init__()
        ws = [emb_dim] + list(layer_size)
        n = len(layer_size)
        self.MLP1s = nn.ModuleList([nn.Linear(2 * ws[k], ws[k + 1]) for k in range(n)])  # unused (author)
        self.MLP2s = nn.ModuleList([nn.Linear(ws[k], ws[k + 1]) for k in range(n)])
        self.MLP3s = nn.ModuleList([nn.Linear(ws[k], ws[k + 1]) for k in range(n)])
        self.drop = nn.Dropout(p=dropout)
        self.alpha, self.beta = alpha, beta

    def forward(self, agg_all, agg_sub, X):
        pre = X
        out = [2 * pre]
        for k in range(len(self.MLP2s)):
            all_agg = agg_all(pre)
            sub_agg = agg_sub(pre)
            emb = torch.sigmoid(self.alpha * self.MLP2s[k](pre + all_agg)) + \
                F.leaky_relu(self.beta * self.MLP3s[k](pre * sub_agg))
            pre = self.drop(emb)
            out.append(F.normalize(emb, dim=1))
        return torch.cat(out, 1)


class MiGCNR(nn.Module):
    def __init__(self, n_users, n_items, rows, cols, emb_dim=200, hid_dim=200,
                 layer_size=(200, 200), dropout=0.3, alpha=3.0, beta=0.1, k=0.5,
                 mi_batch_size=1000, init_embedding=None, edge_sources=None,
                 edge_prior="none", fixed_logits=None):
        super().__init__()
        assert emb_dim == hid_dim, "author Bilinear usage requires emb_dim == hid_dim"
        self.n_users, self.n_items = n_users, n_items
        self.N = n_users + n_items
        self.k, self.mi_batch_size = k, mi_batch_size
        self.entity_embedding = nn.Embedding(self.N, emb_dim)
        if init_embedding is not None:
            self.entity_embedding.weight = nn.Parameter(init_embedding.clone())
        self.disc = Discriminator(emb_dim, hid_dim)
        self.msmpn = MsMPN(emb_dim, layer_size, dropout, alpha, beta)
        self.fc = nn.Linear(emb_dim, hid_dim)
        self.drop = nn.Dropout(0.3)
        self.act = nn.PReLU()
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Bilinear)):
                nn.init.xavier_uniform_(m.weight.data)
        # graph (CSR-ordered directed edges, both directions present)
        self.register_buffer("rows", torch.as_tensor(rows, dtype=torch.long))
        self.register_buffer("cols", torch.as_tensor(cols, dtype=torch.long))
        deg = torch.bincount(self.rows, minlength=self.N)
        self.register_buffer("deg", deg)
        self.register_buffer("indptr", torch.cat([deg.new_zeros(1), deg.cumsum(0)]))
        # optional edge-prior module
        self.edge_prior = edge_prior
        if edge_sources is not None:
            s = torch.as_tensor(np.asarray(edge_sources), dtype=torch.float32)
            self.register_buffer("src_mat", s)
            self.register_buffer("log_m", torch.log(s.sum(1).clamp(min=1)))
            self.register_buffer("is_gene_row", (self.rows >= n_users) & (s.sum(1) > 0))
        if edge_prior == "learned":
            self.theta = nn.Parameter(torch.zeros(self.src_mat.shape[1]))
            self.kappa = nn.Parameter(torch.zeros(()))
        if fixed_logits is not None:
            self.register_buffer("fixed_logits", torch.as_tensor(fixed_logits, dtype=torch.float32))
        # optional cold-start alignment: nodes in `cold_mask` (no inner-fit label) and nodes
        # sampled per epoch use a learned per-type token instead of their ID embedding
        self.cold_tokens = None

    def enable_cold_tokens(self, cold_mask: np.ndarray):
        self.cold_tokens = nn.Parameter(torch.zeros(2, self.entity_embedding.weight.shape[1]))
        self.register_buffer("cold_mask", torch.as_tensor(cold_mask, dtype=torch.bool))
        self.register_buffer("node_type", (torch.arange(self.N) >= self.n_users).long())

    def node_inputs(self, sim_cold=None):
        X = self.entity_embedding.weight
        if self.cold_tokens is None:
            return X
        mask = self.cold_mask if sim_cold is None else (self.cold_mask | sim_cold)
        return torch.where(mask.unsqueeze(1), self.cold_tokens[self.node_type], X)

    # ----- adjacency weights -----
    def edge_weights(self) -> torch.Tensor:
        if self.edge_prior == "none":
            return torch.ones(self.rows.numel(), device=self.rows.device)
        if self.edge_prior == "learned":
            logit = self.src_mat @ self.theta + self.kappa * self.log_m
        elif self.edge_prior == "count":
            logit = self.log_m
        elif self.edge_prior == "fixed":
            logit = self.fixed_logits
        else:
            raise ValueError(self.edge_prior)
        logit = torch.where(self.is_gene_row, logit, torch.zeros_like(logit))
        # numerically stable segment softmax
        rmax = torch.full((self.N,), -1e30, device=logit.device).scatter_reduce(
            0, self.rows, logit, reduce="amax", include_self=True)
        e = torch.exp(logit - rmax[self.rows])
        z = segment_sum(e, self.rows, self.N)
        return self.deg[self.rows].float() * e / z[self.rows]

    def _spmm(self, w, X, rows=None, cols=None):
        rows = self.rows if rows is None else rows
        cols = self.cols if cols is None else cols
        return segment_sum(w.unsqueeze(1) * X[cols], rows, self.N)

    # ----- MI part -----
    def summary(self, X, w):
        return F.normalize(self._spmm(w, X) + X, dim=1)

    def edge_scores(self, S, P, src, dst):
        return self.act(torch.sigmoid(self.disc.edge_logits(S, P, src, dst)))

    def mi_loss(self, X, w, negatives: torch.Tensor, gamma: float):
        """negatives: LongTensor [neg_num, E] aligned with CSR edges (author generate_batch)."""
        S, P = self.summary(X, w), self.fc(X)
        pos = self.edge_scores(S, P, self.rows, self.cols)                     # [E]
        neg = torch.stack([self.edge_scores(S, P, self.rows, negatives[j])
                           for j in range(negatives.shape[0])], 1)            # [E, J]
        cnt = self.deg.clamp(min=1).float()
        node_pos = segment_sum(pos, self.rows, self.N) / cnt
        node_neg = segment_sum(neg, self.rows, self.N) / cnt.unsqueeze(1)
        term = torch.log(1 + torch.exp(-node_pos)) + torch.log(1 + torch.exp(node_neg)).mean(1)
        has = self.deg > 0
        batch = torch.arange(self.N, device=X.device) // self.mi_batch_size
        nb = int(batch.max()) + 1
        bsum = segment_sum(term * has, batch, nb)
        bcnt = segment_sum(has.float(), batch, nb)
        valid = bcnt > 0
        return gamma * (bsum[valid] / bcnt[valid]).sum(), pos

    def sort_mi(self, pos: torch.Tensor):
        """Vectorised author sort_MI: per row keep top ceil(k*deg), weights exp/sum exp."""
        E = pos.numel()
        o1 = torch.argsort(-pos.detach(), stable=True)
        o2 = torch.argsort(self.rows[o1], stable=True)
        order = o1[o2]                                   # rows ascending, scores descending
        r = self.rows[order]
        rank = torch.arange(E, device=pos.device) - self.indptr[r]
        kk = torch.ceil(self.k * self.deg.float()).long()
        keep = order[rank < kk[r]]
        val = torch.exp(pos[keep])
        z = segment_sum(val, self.rows[keep], self.N)
        return self.rows[keep], self.cols[keep], val / z[self.rows[keep]]

    # ----- full forward -----
    def forward(self, negatives=None, gamma=0.1, sim_cold=None):
        X = self.node_inputs(sim_cold)
        w = self.edge_weights()
        if negatives is not None:
            mi, pos = self.mi_loss(X, w, negatives, gamma)
        else:
            S, P = self.summary(X, w), self.fc(X)
            pos, mi = self.edge_scores(S, P, self.rows, self.cols), None
        sr, sc, sv = self.sort_mi(pos)
        X2 = self.summary(X, w)
        emb = self.msmpn(lambda H: self._spmm(w, H),
                         lambda H: self._spmm(sv, H, sr, sc), X2)
        return emb[: self.n_users], emb[self.n_users:], mi


def bpr_loss(u_emb, i_emb, batches, reg, batch_size):
    total = 0.0
    for users, pos, neg in batches:
        u, p, n = u_emb[users], i_emb[pos], i_emb[neg]
        base = F.softplus(-((u * p).sum(1) - (u * n).sum(1))).mean()
        total = total + base + reg * (u.norm(2) + p.norm(2) + n.norm(2)) / batch_size
    return total
