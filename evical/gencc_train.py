"""Benchmark B (GenCC unseen-disease) training under protocol P2.

Arms (--arm):
  migcn_id  : MiGCN-R exactly as author (free ID embeddings) on DD-kNN + PPI(>=2 pubs)      [principal baseline]
  pg_noev   : + C1 phenotype-grounded inductive inputs (diseases: W_D f_d, no ID; genes: W_G f_g + e_g)
  pg_full   : + C3 explicit disease-neighbour evidence channel  s = z_d.z_g + softplus(a) * EV(d,g)
  pg_full_k1: pg_full with MI neighbour selection disabled (k = 1, all neighbours kept)      [mechanism ablation]
python -m migcn_thesis.gencc_train --data data_gencc --arm pg_full --seed 2022 --out runs_gencc/dev
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gencc_data import GenCC
from .metrics import evaluate
from .model import MiGCNR
from .samplers import mi_negatives

HP = dict(emb_dim=200, hid_dim=200, layer_size=(200, 200), dropout=0.3, alpha=3.0, beta=0.1, k=0.5,
          mi_batch_size=1000, lr=0.005, reg=0.001, gamma=0.1, neg_num=5, batch_size=512,
          dd_k=20, ppi_min_pubs=2, ev_ppi_weight=0.5)


def _rn(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return sp.diags(1 / d) @ A


def build_graph(B: GenCC, hp):
    K = B.dd_knn(hp["dd_k"])
    Kb = ((K + K.T) > 0).tocoo()
    m = B.ppi_pubs >= hp["ppi_min_pubs"]
    a, b = B.ppi[m, 0] + B.nd, B.ppi[m, 1] + B.nd
    rows = np.concatenate([Kb.row, a, b]); cols = np.concatenate([Kb.col, b, a])
    order = np.lexsort((cols, rows))
    return rows[order].astype(np.int64), cols[order].astype(np.int64), K, m


def evidence(B: GenCC, K, ppi_mask, hp):
    """EV(d,g): genes of phenotype-similar TRAINING diseases (self excluded) + 0.5 x one PPI hop.
    Row-max normalised. Uses training labels only; for a training disease never its own labels."""
    Y = B.Y_train()
    prof = _rn(K) @ Y
    a, b = B.ppi[ppi_mask, 0], B.ppi[ppi_mask, 1]
    P = sp.csr_matrix((np.ones(2 * len(a)), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(B.ng, B.ng))
    E = (prof + hp["ev_ppi_weight"] * (prof @ _rn(P))).toarray().astype(np.float32)
    mx = E.max(1, keepdims=True); mx[mx == 0] = 1
    return E / mx


class PGMiGCN(MiGCNR):
    def setup_features(self, Fd: sp.csr_matrix, Fg: sp.csr_matrix, dim: int):
        def t(M):
            M = M.tocoo()
            return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()
        self.register_buffer("Fd", t(Fd)); self.register_buffer("Fg", t(Fg))
        self.W_D = nn.Linear(Fd.shape[1], dim, bias=False)
        self.W_G = nn.Linear(Fg.shape[1], dim, bias=False)
        nn.init.xavier_uniform_(self.W_D.weight); nn.init.xavier_uniform_(self.W_G.weight)
        self.use_feats = True

    def node_inputs(self, sim_cold=None):
        X = self.entity_embedding.weight
        if not getattr(self, "use_feats", False):
            return X
        Xd = torch.sparse.mm(self.Fd, self.W_D.weight.T)                  # diseases: features only (inductive)
        Xg = torch.sparse.mm(self.Fg, self.W_G.weight.T) + X[self.n_users:]  # genes: features + ID residual
        return torch.cat([Xd, Xg], 0)


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    B = GenCC(a.data)
    hp = dict(HP)
    if a.arm == "pg_full_k1":
        hp["k"] = 1.0
    rows, cols, K, pmask = build_graph(B, hp)
    nd, ng = B.nd, B.ng
    init = torch.cat([nn.init.xavier_uniform_(torch.empty(nd, 200)), nn.init.xavier_uniform_(torch.empty(ng, 200))])
    model = PGMiGCN(nd, ng, rows, cols, hp["emb_dim"], hp["hid_dim"], hp["layer_size"], hp["dropout"], hp["alpha"],
                    hp["beta"], hp["k"], hp["mi_batch_size"], init)
    if a.arm != "migcn_id":
        model.setup_features(B.tfidf(B.Df), B.tfidf(B.Gf), hp["emb_dim"])
    use_ev = a.arm in ("pg_full", "pg_full_k1")
    if use_ev:
        model.ev_logit = nn.Parameter(torch.zeros(()))
        model.emb_scale = nn.Parameter(torch.zeros(()))   # P2.1: residual on evidence, starts as pure EV
        EV = torch.as_tensor(evidence(B, K, pmask, hp))
    model.to(dev)
    if use_ev:
        EV = EV.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], amsgrad=True, weight_decay=hp["reg"])
    users_all = B.train_d[np.isin(B.train_d, list(B.train_pos))]
    pos_lists = {int(u): np.array(sorted(B.train_pos[int(u)])) for u in users_all}
    n_batch = len(B.train_pairs) // hp["batch_size"] + 1
    Q = torch.as_tensor(B.val_queries, device=dev)

    def scores(u, i, du, gi):
        s = (u[du] * i[gi]).sum(-1)
        if use_ev:
            s = model.emb_scale * s + F.softplus(model.ev_logit) * EV[du, gi]
        return s

    def full_scores():
        model.eval()
        with torch.no_grad():
            u, i, _ = model()
            S = u[Q] @ i.T
            if use_ev:
                S = model.emb_scale * S + F.softplus(model.ev_logit) * EV[Q]
        model.train()
        return S.cpu().numpy()

    hist, best, since, t0 = [], None, 0, time.time()
    for epoch in range(a.cap):
        te = time.time()
        neg = torch.as_tensor(mi_negatives(rows, cols, model.N, hp["neg_num"], rng)).to(dev)
        opt.zero_grad()
        u, i, mi = model(negatives=neg, gamma=hp["gamma"])
        bpr = 0.0
        for _ in range(n_batch):
            us = rng.choice(users_all, hp["batch_size"], replace=False)
            ps = np.array([rng.choice(pos_lists[int(x)]) for x in us])
            ns = rng.integers(0, ng, len(us))
            bad = np.array([n in B.train_pos[int(x)] for x, n in zip(us, ns)])
            while bad.any():
                ns[bad] = rng.integers(0, ng, bad.sum())
                bad = np.array([n in B.train_pos[int(x)] for x, n in zip(us, ns)])
            du = torch.as_tensor(us, device=dev); gp = torch.as_tensor(ps, device=dev); gn = torch.as_tensor(ns, device=dev)
            sp_, sn = scores(u, i, du, gp), scores(u, i, du, gn)
            bpr = bpr + F.softplus(-(sp_ - sn)).mean() + hp["reg"] * (u[du].norm(2) + i[gp].norm(2) + i[gn].norm(2)) / hp["batch_size"]
        (bpr + mi).backward()
        opt.step()
        S = full_scores()
        m = evaluate(S, B.val_queries, {}, B.val_pos)["mean"]
        row = dict(epoch=epoch, bpr=float(bpr), mi=float(mi), s=time.time() - te, **{f"val_{k}": v for k, v in m.items()})
        if use_ev:
            row["ev_gate"] = float(F.softplus(model.ev_logit)); row["emb_scale"] = float(model.emb_scale)
        hist.append(row)
        if best is None or m["MRR"] > best["val_MRR"]:
            best, since, best_S = row, 0, S.astype(np.float32)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if a.verbose and epoch % 10 == 0:
            print(f"ep{epoch} bpr={row['bpr']:.3f} R15={m['R@15']:.4f} MRR={m['MRR']:.4f} AUROC={m['AUROC']:.4f} "
                  f"({row['s']:.1f}s)" + (f" gate={row['ev_gate']:.3f}" if use_ev else ""), flush=True)
        if since >= a.patience and epoch + 1 >= a.min_epochs:
            break
    final = evaluate(best_S, B.val_queries, {}, B.val_pos)
    tag = f"{a.arm}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    rec = dict(tag=tag, args=vars(a), hp=hp, data_hashes=B.meta["source_hashes"], edges=int(len(rows)),
               best_epoch=best["epoch"], last_epoch=hist[-1]["epoch"], capped=hist[-1]["epoch"] == a.cap - 1,
               wall_s=time.time() - t0, device=str(dev), best=best, val_mean=final["mean"],
               val_per_query=final["per_query"], torch=torch.__version__)
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w"))
    json.dump(hist, open(os.path.join(a.out, tag + "_history.json"), "w"))
    np.savez_compressed(os.path.join(a.out, tag + "_valscores.npz"), queries=B.val_queries, scores=best_S)
    torch.save(best_state, os.path.join(a.out, tag + "_best.pt"))
    print(json.dumps({k: rec[k] for k in ("tag", "best_epoch", "last_epoch", "capped", "wall_s")}),
          json.dumps({k: round(v, 4) for k, v in final["mean"].items() if k in ("R@15", "R@50", "MRR", "NDCG@15", "AUROC")}),
          flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_gencc"); p.add_argument("--arm", default="pg_full")
    p.add_argument("--seed", type=int, default=2022); p.add_argument("--out", default="runs_gencc/dev")
    p.add_argument("--cap", type=int, default=400); p.add_argument("--patience", type=int, default=50)
    p.add_argument("--threads", type=int, default=6); p.add_argument("--device", default="auto")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--min_epochs", type=int, default=200)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
