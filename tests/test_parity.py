"""Parity of MiGCN-R against the author model.py (oracle), forward values and gradients.

Shared inputs: identical initial weights (author state_dict copied), identical MI negatives,
identical BPR samples, dropout disabled (p=0) so both sides are deterministic.
Run: python -m pytest tests/test_parity.py -q   (env AUTHOR_DIR = extracted MiGCN-main)
"""
import os
import sys
import types

import numpy as np
import pytest
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from author_oracle import load_author  # noqa: E402
from evical.model import MiGCNR, bpr_loss  # noqa: E402

AUTHOR_DIR = os.environ.get("AUTHOR_DIR")


def make_graph(nu, ni, rng, p_dd=0.15, p_gg=0.08, isolated_genes=5):
    def rand_sym(n, p, skip=()):
        E = set()
        for a in range(n):
            for b in range(a + 1, n):
                if a in skip or b in skip:
                    continue
                if rng.random() < p:
                    E.add((a, b))
        return E
    DD = rand_sym(nu, p_dd)
    GG = rand_sym(ni, p_gg, skip=set(range(ni - isolated_genes, ni)))
    # author construction: I (GG) + U (DD) from symmetric files, one direction each listed twice
    N = nu + ni
    r = [a for a, b in DD] + [b for a, b in DD] + [a + nu for a, b in GG] + [b + nu for a, b in GG]
    c = [b for a, b in DD] + [a for a, b in DD] + [b + nu for a, b in GG] + [a + nu for a, b in GG]
    adj = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)).tocsr()
    return adj


def run_case(nu, ni, mi_bs, seed=0, edge_prior=None):
    if AUTHOR_DIR is None:
        pytest.skip("set AUTHOR_DIR")
    am, _ = load_author(AUTHOR_DIR)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    adj = make_graph(nu, ni, rng)
    N = nu + ni
    train = sorted({(int(rng.integers(nu)), int(rng.integers(ni))) for _ in range(3 * nu)})
    R = sp.coo_matrix((np.ones(len(train)), ([d for d, _ in train], [g + nu for _, g in train])), shape=(N, N))
    A2 = (R + R.T).tocsr()
    args = types.SimpleNamespace(emb_dim=16, hid_dim=16, layer_size="[16,16]", dropout=0.0, type=3,
                                 alpha=3.0, beta=0.1, k=0.5, mi_batch_size=mi_bs)
    init = {"entity_embedding": torch.nn.init.xavier_uniform_(torch.empty(N, 16))}
    A = am.Model({"n_users": nu, "n_items": ni}, args, init)
    A.device = torch.device("cpu")
    coo = adj.tocoo()
    rows, cols = coo.row.astype(np.int64), coo.col.astype(np.int64)
    neg_num = 3
    nbrs = [set(adj.indices[adj.indptr[v]:adj.indptr[v + 1]]) for v in range(N)]
    negatives = np.zeros((neg_num, rows.size), np.int64)
    for j in range(neg_num):
        for e, s in enumerate(rows):
            while True:
                x = int(rng.integers(N))
                if x not in nbrs[s]:
                    negatives[j, e] = x
                    break
    R_ = MiGCNR(nu, ni, rows, cols, 16, 16, (16, 16), 0.0, 3.0, 0.1, 0.5, mi_bs,
                init_embedding=init["entity_embedding"])
    missing, unexpected = R_.load_state_dict(A.state_dict(), strict=False)
    assert not unexpected and set(missing) <= {"rows", "cols", "deg", "indptr"}, (missing, unexpected)
    # --- author computation ---
    gamma = 0.1
    ids = torch.arange(N)
    X = A.Encode(ids)
    mi_a, scs = 0.0, []
    indptr = adj.indptr
    for b in range(N // mi_bs + 1):
        start, end = b * mi_bs, min((b + 1) * mi_bs, N)
        if start >= N or indptr[end] == indptr[start]:
            continue
        src = torch.LongTensor(rows[indptr[start]:indptr[end]])
        pt = torch.LongTensor(cols[indptr[start]:indptr[end]])
        nt = torch.LongTensor(negatives[:, indptr[start]:indptr[end]])
        sc, pos, neg = A(adj, A2, X, batch=(b, src, pt, nt))
        mi_a = mi_a + gamma * am.MI_loss(pos, neg, 0.01, "js")
        scs.append(sc)
    sub = A.sort_MI(scs, adj)
    ua, ia = A(adj, A2, X, sub=sub)
    bs, reg = 8, 1e-3
    batches = []
    users = sorted({d for d, _ in train})
    tp = {}
    for d, g in train:
        tp.setdefault(d, []).append(g)
    for _ in range(len(train) // bs + 1):
        us = list(rng.choice(users, bs, replace=False))
        batches.append(([int(u) for u in us], [int(rng.choice(tp[u])) for u in us],
                        [int(rng.integers(ni)) for _ in us]))
    it = iter(batches)
    dg = types.SimpleNamespace(n_train=len(train), generate_train_batch=lambda: next(it))
    am.cmd_args.batch_size, am.cmd_args.reg = bs, reg
    bpr_a = am.BPR_loss(dg, ua, ia)
    (mi_a + bpr_a).backward()
    # --- MiGCN-R computation ---
    ur, ir, mi_r = R_(negatives=torch.as_tensor(negatives), gamma=gamma)
    bpr_r = bpr_loss(ur, ir, batches, reg, bs)
    (mi_r + bpr_r).backward()
    out = dict(mi=(float(mi_a), float(mi_r)), bpr=(float(bpr_a), float(bpr_r)),
               emb=float((torch.cat([ua, ia]) - torch.cat([ur, ir])).abs().max()))
    ga = dict(A.named_parameters()); gr = dict(R_.named_parameters())
    out["grad"] = {k: float((ga[k].grad - gr[k].grad).abs().max()) for k in ga if ga[k].grad is not None}
    out["grad_missing"] = [k for k in ga if (ga[k].grad is None) != (gr[k].grad is None)]
    return out


@pytest.mark.parametrize("nu,ni,mi_bs", [(40, 60, 16), (33, 71, 1000)])
def test_parity(nu, ni, mi_bs):
    out = run_case(nu, ni, mi_bs)
    print(out)
    assert abs(out["mi"][0] - out["mi"][1]) < 1e-5
    assert abs(out["bpr"][0] - out["bpr"][1]) < 1e-5
    assert out["emb"] < 1e-5
    assert not out["grad_missing"]
    assert max(out["grad"].values()) < 1e-5, out["grad"]
