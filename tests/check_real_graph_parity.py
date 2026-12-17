"""Full-size parity on the real OMIM kg/test graph (fold 0 inner-fit), dim 200, author HPs,
dropout disabled. One forward/backward step. Usage:
  python tests/check_real_graph_parity.py <author MiGCN-main> <inner_split_v1 dir> [gg]
"""
import os
import sys
import time
import types

import numpy as np
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from author_oracle import load_author  # noqa
from evical import data as D  # noqa
from evical.model import MiGCNR, bpr_loss  # noqa
from evical.samplers import mi_negatives, bpr_batches  # noqa

author_dir, split_dir = sys.argv[1], sys.argv[2]
gg = sys.argv[3] if len(sys.argv) > 3 else "test"
torch.manual_seed(0)
rng = np.random.default_rng(0)
g = D.build_graph(author_dir, gg=gg)
fold = D.load_fold(split_dir, 0, D.load_split_summary(split_dir))
nu, ni, N = D.N_DISEASES, D.N_GENES, D.N_DISEASES + D.N_GENES
adj = g.csr()
R = sp.coo_matrix((np.ones(len(fold.inner_fit)), (fold.inner_fit[:, 0], fold.inner_fit[:, 1] + nu)), shape=(N, N))
A2 = (R + R.T).tocsr()
am, _ = load_author(author_dir)
args = types.SimpleNamespace(emb_dim=200, hid_dim=200, layer_size="[200,200]", dropout=0.0, type=3,
                             alpha=3.0, beta=0.1, k=0.5, mi_batch_size=1000)
init = torch.nn.init.xavier_uniform_(torch.empty(N, 200))
A = am.Model({"n_users": nu, "n_items": ni}, args, {"entity_embedding": init}); A.device = torch.device("cpu")
M = MiGCNR(nu, ni, g.rows, g.cols, init_embedding=init, dropout=0.0)
M.load_state_dict(A.state_dict(), strict=False)
neg = mi_negatives(g.rows, g.cols, N, 5, rng)
batches = bpr_batches(fold, 512, rng)
t = time.time()
X = A.Encode(torch.arange(N)); mi_a, scs = 0.0, []
for b in range(N // 1000 + 1):
    s, e = b * 1000, min((b + 1) * 1000, N)
    lo, hi = adj.indptr[s], adj.indptr[e]
    if lo == hi:
        continue
    sc, p, n = A(adj, A2, X, batch=(b, torch.as_tensor(g.rows[lo:hi]), torch.as_tensor(g.cols[lo:hi]),
                                     torch.as_tensor(neg[:, lo:hi])))
    mi_a = mi_a + 0.1 * am.MI_loss(p, n, 0.01, "js"); scs.append(sc)
ua, ia = A(adj, A2, X, sub=A.sort_MI(scs, adj))
it = iter(batches)
am.cmd_args.batch_size, am.cmd_args.reg = 512, 1e-3
bpr_a = am.BPR_loss(types.SimpleNamespace(n_train=len(fold.inner_fit), generate_train_batch=lambda: next(it)), ua, ia)
(mi_a + bpr_a).backward()
ta = time.time() - t
t = time.time()
ur, ir, mi_r = M(negatives=torch.as_tensor(neg), gamma=0.1)
bpr_r = bpr_loss(ur, ir, batches, 1e-3, 512)
(mi_r + bpr_r).backward()
tr = time.time() - t
ga, gr = dict(A.named_parameters()), dict(M.named_parameters())
print(f"graph={gg} edges={g.num_edges} author_step={ta:.1f}s migcnr_step={tr:.1f}s")
print("mi", float(mi_a), float(mi_r), "bpr", float(bpr_a), float(bpr_r))
print("max|emb diff|", float((torch.cat([ua, ia]) - torch.cat([ur, ir])).abs().max()))
rel = {k: float((ga[k].grad - gr[k].grad).abs().max() / (ga[k].grad.abs().max() + 1e-12))
       for k in ga if ga[k].grad is not None}
print("max relative grad diff", max(rel.values()), max(rel, key=rel.get))

# ---- diagnostic: compare top-k neighbour selections ----
with torch.no_grad():
    ia_rows, ia_cols = A.sort_MI(scs, adj)[0]
    w = M.edge_weights()
    S_, P_ = M.summary(M.entity_embedding.weight, w), M.fc(M.entity_embedding.weight)
    pos_r = M.edge_scores(S_, P_, M.rows, M.cols)
    sr, sc_, sv = M.sort_mi(pos_r)
    ka = set(zip(ia_rows.tolist(), ia_cols.tolist())); kr = set(zip(sr.tolist(), sc_.tolist()))
    diff = ka ^ kr
    print("kept edges author/migcnr:", len(ka), len(kr), "symmetric diff:", len(diff),
          "rows affected:", len({a for a, b in diff}))
    pa = torch.cat(scs).squeeze(-1)
    print("max |pos score diff|:", float((pa - pos_r).abs().max()))
    vals = pos_r.numpy(); r = M.rows.numpy()
    ties = sum(1 for v in {a for a, b in diff} if len(np.unique(vals[r == v])) < (r == v).sum())
    print("affected rows that contain exactly tied scores:", ties)
