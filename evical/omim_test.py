"""M6 for benchmark A (OMIM, protocol P1): evaluate frozen, validation-selected checkpoints ONCE on the
historical outer test folds (historically exposed -> reported as re-evaluation, not untouched holdout).

All arms use inner-fit training labels only; candidates exclude the query's outer-train positives
(inner-fit + validation). python -m migcn_thesis.omim_test --author <MiGCN-main> --split <inner_split_v1>
       --ckpt <dir with *_best.pt and run JSONs> --out runs/TEST_OMIM
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from . import data as D
from .baselines import scorers
from .metrics import evaluate
from .model import MiGCNR


def outer_test(author, k):
    pos = {}
    with open(os.path.join(author, "OMIM", "bigraph", f"cross{k}", "test.txt")) as fh:   # M6 only
        for line in fh:
            t = [int(x) for x in line.split()]
            for g in t[1:]:
                pos.setdefault(t[0], set()).add(g)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default="runs/TEST_OMIM")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "OPENED.json")):
        raise SystemExit("OMIM outer test already evaluated once; refusing to re-run.")
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), protocol="configs/protocol_P1.json",
                   note="historically exposed outer folds"), open(os.path.join(a.out, "OPENED.json"), "w"))
    summ = D.load_split_summary(a.split)
    graphs = {gg: D.build_graph(a.author, gg=gg) for gg in ("test", "union")}
    for k in range(3):
        fold = D.load_fold(a.split, k, summ)
        tpos = outer_test(a.author, k)
        known = {d: fold.train_pos.get(d, set()) | fold.val_pos.get(d, set()) for d in set(fold.train_pos) | set(fold.val_pos)}
        Q = np.array(sorted(tpos), np.int64)
        # non-neural references (inner-fit labels), scored on test queries
        tf = D.FoldData(k, fold.inner_fit, np.array([(d, g) for d in tpos for g in tpos[d]], np.int64))
        for gg, G in graphs.items():
            for name, S in scorers(G, tf).items():
                r = evaluate(S, Q, known, tpos)
                json.dump(dict(tag=f"{name}_{gg}_f{k}", model=name, gg=gg, fold=k, test_per_query=r["per_query"],
                               test_mean=r["mean"]), open(os.path.join(a.out, f"{name}_{gg}_f{k}.json"), "w"))
        # neural checkpoints
        for jp in sorted(glob.glob(os.path.join(a.ckpt, f"*_f{k}_s*.json"))):
            if jp.endswith("_history.json"):
                continue
            rec = json.load(open(jp)); ar = rec["args"]
            G = graphs[ar["gg"]]
            fixed = np.zeros(G.num_edges, np.float32) if ar["edge_prior"] == "fixed" else None
            prior = "learned" if ar["edge_prior"] == "shuffled" else ar["edge_prior"]
            m = MiGCNR(D.N_DISEASES, D.N_GENES, G.rows, G.cols, edge_sources=G.sources, edge_prior=prior,
                       fixed_logits=fixed, dropout=0.3)
            if ar.get("cold_start", "none") != "none":
                m.enable_cold_tokens(np.zeros(m.N, bool))
            state = torch.load(jp.replace(".json", "_best.pt"), weights_only=True, map_location="cpu")
            m.load_state_dict(state)
            m.eval()
            with torch.no_grad():
                u, i, _ = m()
                S = (u[torch.as_tensor(Q)] @ i.T).numpy()
            r = evaluate(S, Q, known, tpos)
            json.dump(dict(tag=rec["tag"], args=ar, test_per_query=r["per_query"], test_mean=r["mean"],
                           best_epoch=rec["best_epoch"]), open(os.path.join(a.out, os.path.basename(jp)), "w"))
            print(rec["tag"], {x: round(r["mean"][x], 4) for x in ("R@15", "MRR", "AUROC")}, flush=True)
    print("done")


if __name__ == "__main__":
    main()
