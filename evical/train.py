"""Train/select one MiGCN-R cell under protocol P1 (inner-fit training, inner-validation selection).

python -m migcn_thesis.train --author <MiGCN-main> --split <inner_split_v1> --fold 0 --seed 2022 \
       --gg test --edge_prior none --out runs/
Outer test files are never opened (data._forbid_test).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from . import data as D
from .metrics import evaluate
from .model import MiGCNR, bpr_loss
from .samplers import bpr_batches, mi_negatives

AUTHOR_HP = dict(emb_dim=200, hid_dim=200, layer_size=(200, 200), dropout=0.3, alpha=3.0, beta=0.1,
                 k=0.5, mi_batch_size=1000, lr=0.005, reg=0.001, gamma=0.1, neg_num=5, batch_size=512)


def score_queries(model, queries):
    model.eval()
    with torch.no_grad():
        u, i, _ = model()
        S = (u[torch.as_tensor(queries, device=u.device)] @ i.T).cpu().numpy()
    model.train()
    return S


def calibrated_logits(graph, fold):
    """Control A2: fixed per-source-combination logit = log(label-consistency ratio), inner-fit only."""
    nu = D.N_DISEASES
    g2d = {}
    for d, g in fold.inner_fit:
        g2d.setdefault(int(g), set()).add(int(d))
    combos = {}
    for e in range(graph.num_edges):
        a, b = int(graph.rows[e]), int(graph.cols[e])
        if a < nu or a > b:
            continue
        key = tuple(graph.sources[e])
        ga, gb = g2d.get(a - nu), g2d.get(b - nu)
        if ga and gb:
            c = combos.setdefault(key, [0, 0]); c[0] += 1; c[1] += bool(ga & gb)
    warm = sorted(g2d)
    rng = np.random.default_rng(0)
    pa, pb = rng.choice(warm, 200000), rng.choice(warm, 200000)
    base = np.mean([bool(g2d[x] & g2d[y]) for x, y in zip(pa, pb) if x != y])
    shares = {k: (v[1] + 0.5) / (v[0] + 1.0) for k, v in combos.items()}
    default = float(np.log(max(base, 1e-6)))
    logit = np.zeros(graph.num_edges, np.float32)
    for e in range(graph.num_edges):
        if graph.rows[e] >= nu:
            logit[e] = np.log(shares.get(tuple(graph.sources[e]), max(base, 1e-6)) / max(base, 1e-6))
    return logit, {str(k): float(v) for k, v in shares.items()} | {"base": float(base), "default": default}


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    graph = D.build_graph(a.author, gg=a.gg)
    fold = D.load_fold(a.split, a.fold, D.load_split_summary(a.split))
    nu, ni = D.N_DISEASES, D.N_GENES
    init = torch.cat([torch.nn.init.xavier_uniform_(torch.empty(nu, 200)),
                      torch.nn.init.xavier_uniform_(torch.empty(ni, 200))])
    extra = {}
    fixed = None
    if a.edge_prior == "fixed":
        fixed, extra["calibration"] = calibrated_logits(graph, fold)
    hp = AUTHOR_HP
    model = MiGCNR(nu, ni, graph.rows, graph.cols, hp["emb_dim"], hp["hid_dim"], hp["layer_size"],
                   hp["dropout"], hp["alpha"], hp["beta"], hp["k"], hp["mi_batch_size"], init,
                   edge_sources=graph.sources, edge_prior=a.edge_prior if a.edge_prior != "shuffled" else "learned",
                   fixed_logits=fixed)
    if a.edge_prior == "shuffled":   # control: permute GG source labels across gene-row edges
        s = model.src_mat.clone(); idx = torch.nonzero(model.is_gene_row).squeeze(1)
        model.src_mat[idx] = s[idx[torch.randperm(idx.numel())]]
    warm_d = np.zeros(model.N, bool); warm_d[fold.train_users] = True
    warm_g = np.zeros(model.N, bool); warm_g[np.unique(fold.inner_fit[:, 1]) + nu] = True
    if a.cold_start != "none":
        cold = ~warm_d.copy(); cold[nu:] = False
        if a.cold_start == "both":
            cold[nu:] = ~warm_g[nu:]
        model.enable_cold_tokens(cold)
        extra["cold_start"] = dict(mode=a.cold_start, rate=a.cold_rate, cold_nodes=int(cold.sum()))
    dev = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev)
    extra["device"] = str(dev)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], amsgrad=True, weight_decay=hp["reg"])
    queries = fold.queries
    hist, best, best_state, since = [], None, None, 0
    t0 = time.time()
    for epoch in range(a.cap):
        te = time.time()
        neg = torch.as_tensor(mi_negatives(graph.rows, graph.cols, model.N, hp["neg_num"], rng)).to(dev)
        batches = bpr_batches(fold, hp["batch_size"], rng, ni)
        opt.zero_grad()
        sim = None
        if a.cold_start != "none":
            pool = warm_d.copy()
            if a.cold_start == "both":
                pool |= warm_g
            sim = torch.as_tensor(pool & (rng.random(model.N) < a.cold_rate)).to(dev)
        u, i, mi = model(negatives=neg, gamma=hp["gamma"], sim_cold=sim)
        bpr = bpr_loss(u, i, batches, hp["reg"], hp["batch_size"])
        (mi + bpr).backward()
        opt.step()
        tt = time.time() - te
        S = score_queries(model, queries)
        m = evaluate(S, queries, fold.train_pos, fold.val_pos)["mean"]
        row = dict(epoch=epoch, bpr=float(bpr), mi=float(mi), train_s=tt, **{f"val_{k}": v for k, v in m.items()})
        if a.edge_prior in ("learned", "shuffled"):
            row["theta"] = model.theta.detach().tolist(); row["kappa"] = float(model.kappa)
        hist.append(row)
        if best is None or m["MRR"] > best["val_MRR"]:
            best, since = row, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_scores = S.astype(np.float32)
        else:
            since += 1
        if a.verbose and epoch % 10 == 0:
            print(f"ep{epoch} bpr={row['bpr']:.4f} mi={row['mi']:.4f} R15={m['R@15']:.4f} MRR={m['MRR']:.4f} "
                  f"AUROC={m['AUROC']:.4f} ({tt:.1f}s)", flush=True)
        if since >= a.patience:
            break
    model.load_state_dict(best_state)
    final = evaluate(best_scores, queries, fold.train_pos, fold.val_pos)
    tag = f"{a.name}_f{a.fold}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    rec = dict(tag=tag, args=vars(a), hp=hp, graph=graph.name, edges=graph.num_edges, split_hashes=fold.hashes,
               best_epoch=best["epoch"], last_epoch=hist[-1]["epoch"], capped=hist[-1]["epoch"] == a.cap - 1,
               optimizer_steps=len(hist), wall_s=time.time() - t0, best=best, val_mean=final["mean"],
               val_per_query=final["per_query"], extra=extra, torch=torch.__version__)
    with open(os.path.join(a.out, tag + ".json"), "w") as fh:
        json.dump(rec, fh)
    with open(os.path.join(a.out, tag + "_history.json"), "w") as fh:
        json.dump(hist, fh)
    np.savez_compressed(os.path.join(a.out, tag + "_valscores.npz"), queries=queries, scores=best_scores)
    torch.save(best_state, os.path.join(a.out, tag + "_best.pt"))
    print(json.dumps({k: rec[k] for k in ("tag", "best_epoch", "last_epoch", "capped", "wall_s")}),
          json.dumps({k: round(v, 4) for k, v in final["mean"].items()}), flush=True)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--author", required=True); p.add_argument("--split", required=True)
    p.add_argument("--fold", type=int, default=0); p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--gg", default="test"); p.add_argument("--edge_prior", default="none")
    p.add_argument("--name", default=None); p.add_argument("--out", default="runs")
    p.add_argument("--cap", type=int, default=400); p.add_argument("--patience", type=int, default=50)
    p.add_argument("--threads", type=int, default=6); p.add_argument("--verbose", action="store_true")
    p.add_argument("--cold_start", default="none", choices=["none", "diseases", "both"])
    p.add_argument("--cold_rate", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    a.name = a.name or f"migcn_{a.gg}_{a.edge_prior}" + ("" if a.cold_start == "none" else f"_cs{a.cold_start}")
    run(a)


if __name__ == "__main__":
    main()
