"""M6 - SEALED TEST evaluation for benchmark B (protocol P3). Run ONCE, after all development runs.

Extracts the 583 test diseases' labels from the Phase-4 cohort (only here), scores every frozen arm on
the test queries with exactly the development code paths, and writes per-query metrics + scores.
python -m migcn_thesis.gencc_test --fw <final_workspace> --out runs_gencc/TEST
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import ecp, gencc_baselines, gencc_fusion
from .gencc_data import GenCC
from .gencc_train import HP, PGMiGCN, build_graph
from .metrics import evaluate
from .phenosim import PhenoSim


def test_labels(fw, B):
    path = os.path.join(fw, "Phase4_Protocol", "derived", "cohort.json")
    assign = json.load(open(os.path.join(fw, "Phase4_Protocol", "derived", "disease_assignments.json")))
    didx = {d: i for i, d in enumerate(B.meta["diseases"])}
    gidx = {g: i for i, g in enumerate(B.meta["genes"])}
    pos = {}
    for r in json.load(open(path)):
        if r["disease"] in didx and r["gene"] in gidx and assign[r["disease"]]["split"] == "test":
            pos.setdefault(didx[r["disease"]], set()).add(gidx[r["gene"]])
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return pos, h


def learned_fusion(B, Q):
    """Same fitting as gencc_fusion.main (seed 0, training diseases only), scored on queries Q."""
    from .gencc_train import evidence
    rng = np.random.default_rng(0)
    _, _, K, pmask = build_graph(B, HP)
    EV = evidence(B, K, pmask, HP)
    Dx, Gx = B.tfidf(B.Df), B.tfidf(B.Gf)
    pop = np.asarray(B.Y_train().sum(0)).ravel().astype(float)
    Xs, ys = [], []
    for d, gs in B.train_pos.items():
        ph = (Dx[d] @ Gx.T).toarray().ravel()
        for g in gs:
            negs = []
            while len(negs) < 20:
                x = int(rng.integers(B.ng))
                if x not in gs:
                    negs.append(x)
            for gg, yv in [(g, 1)] + [(n, 0) for n in negs]:
                Xs.append([EV[d, gg], ph[gg], np.log1p(pop[gg] - (1 if gg in gs else 0))]); ys.append(yv)
    clf = LogisticRegression(max_iter=1000).fit(np.array(Xs), np.array(ys))
    PH = (Dx[Q] @ Gx.T).toarray()
    return clf.coef_[0, 0] * EV[Q] + clf.coef_[0, 1] * PH + clf.coef_[0, 2] * np.log1p(pop)[None, :]


def save(out, name, S, Q, pos, extra=None):
    r = evaluate(S, Q, {}, pos)
    arm, seed = (name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1])) if "_s20" in name else (name, 0)
    json.dump(dict(model=name, arm=arm, seed=seed, test_mean=r["mean"], test_per_query=r["per_query"], **(extra or {})),
              open(os.path.join(out, f"{name}.json"), "w"))
    np.savez_compressed(os.path.join(out, f"{name}_testscores.npz"), queries=Q, scores=S.astype(np.float32))
    m = r["mean"]
    print(f"{name:28s} R@15={m['R@15']:.4f} R@50={m['R@50']:.4f} MRR={m['MRR']:.4f} NDCG@15={m['NDCG@15']:.4f} "
          f"AUROC={m['AUROC']:.4f}", flush=True)


def neural_scores(B, dev_runs, Q):
    """Yield (name, test scores) for every saved MiGCN-ID / PG-MiGCN checkpoint."""
    # --- MiGCN-ID / PG-MiGCN: validation-selected checkpoints from development ---
    from .gencc_train import evidence
    import torch.nn as nn
    import torch.nn.functional as F
    rows, cols, K, pmask = build_graph(B, HP)
    EV = None
    for arm in ("migcn_id", "pg_noev", "pg_full"):
        for p in sorted(glob.glob(os.path.join(dev_runs, f"{arm}_s*_best.pt"))):
            seed = int(p.split("_s")[-1].split("_")[0])
            state = torch.load(p, weights_only=True, map_location="cpu")
            # Use the EXACT training graph stored in the checkpoint: rebuilding the phenotype kNN on other
            # hardware can flip near-tied neighbours (observed: 10 of 372,514 directed edges).
            m = PGMiGCN(B.nd, B.ng, state["rows"].numpy(), state["cols"].numpy(), HP["emb_dim"], HP["hid_dim"],
                        HP["layer_size"], HP["dropout"], HP["alpha"], HP["beta"], HP["k"], HP["mi_batch_size"], None)
            if arm != "migcn_id":
                m.setup_features(B.tfidf(B.Df), B.tfidf(B.Gf), HP["emb_dim"])
            if arm == "pg_full":
                m.ev_logit = nn.Parameter(torch.zeros(())); m.emb_scale = nn.Parameter(torch.zeros(()))
                if EV is None:
                    EV = torch.as_tensor(evidence(B, K, pmask, HP))
            m.load_state_dict(state)
            m.eval()
            with torch.no_grad():
                u, i, _ = m()
                S = u[torch.as_tensor(Q)] @ i.T
                if arm == "pg_full":
                    S = m.emb_scale * S + F.softplus(m.ev_logit) * EV[torch.as_tensor(Q)]
            name = {"migcn_id": "MiGCN-ID", "pg_noev": "PG-MiGCN-noEV", "pg_full": "PG-MiGCN"}[arm]
            yield f"{name}_s{seed}", S.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", default="runs_gencc/TEST"); ap.add_argument("--dev_runs", default="runs_gencc/dev")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted opening: compute only arms without a result file (same frozen models)")
    a = ap.parse_args()
    opened = os.path.join(a.out, "OPENED.json")
    if os.path.exists(opened) and not a.resume:
        raise SystemExit("Sealed test already opened once (OPENED.json exists). Refusing to re-open.")
    os.makedirs(a.out, exist_ok=True)
    B = GenCC(a.data)
    pos, h = test_labels(a.fw, B)
    Q = np.array(sorted(pos), np.int64)
    if a.resume:
        rec = json.load(open(opened)) if os.path.exists(opened) else {}
        rec.setdefault("resumes", []).append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"),
            reason="previous execution stopped (Kaggle 12 h limit); continuing with identical frozen code, only missing arms"))
        json.dump(rec, open(opened, "w"), indent=1)
    else:
        json.dump(dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), cohort_sha256=h, test_queries=len(Q),
                       test_pairs=sum(len(v) for v in pos.values()), protocol="configs/protocol_P3_final.json"),
                  open(opened, "w"), indent=1)
    done = lambda name: os.path.exists(os.path.join(a.out, f"{name}.json"))
    print("test queries", len(Q), "pairs", sum(len(v) for v in pos.values()), flush=True)
    # --- non-neural references (development code, evaluation target swapped to test) ---
    B.val_queries, B.val_pos = Q, pos
    if not all(done(n) for n in ("Popularity", "Phenotype-match", "DD-vote", "DD-vote+PPI", "RWR")):
        for name, S in gencc_baselines.scorers(B).items():
            save(a.out, name, S, Q, pos)
    if not done("Resnik-BMA"):
        save(a.out, "Resnik-BMA", PhenoSim(B, a.data).bma(Q) + 1e-9 * np.asarray(B.Y_train().sum(0)).ravel(), Q, pos)
    if not done("Learned-fusion"):
        save(a.out, "Learned-fusion", learned_fusion(B, Q), Q, pos)
    # --- ECP (identical training to development; scored on test) ---
    ctx = ecp.Context(B)
    drops = ("neighbour", "phenotype", "bma", "ppi", "prior")
    for seed in (2022, 2023, 2024):
        names = [f"ECP-GBDT_s{seed}", f"ECP-linear_s{seed}"] + [f"ECP-GBDT_no-{d}_s{seed}" for d in drops]
        if all(done(n) for n in names):
            print("skip (done)", seed, flush=True)
            continue
        rng = np.random.default_rng(seed)
        X, y, _ = ecp.training_set(ctx, rng)
        keep_all = list(range(len(ecp.FEATURES)))
        if not done(names[0]):
            gb = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X, y)
            save(a.out, names[0], ecp.score(ctx, gb, Q, keep_all), Q, pos)
        if not done(names[1]):
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lr = LogisticRegression(max_iter=2000).fit((X - mu) / sd, y)
            class Lin:
                def predict_proba(self, Z):
                    zz = ((Z - mu) / sd) @ lr.coef_[0] + lr.intercept_[0]
                    return np.stack([-zz, zz], 1)
            save(a.out, names[1], ecp.score(ctx, Lin(), Q, keep_all), Q, pos)
        for drop, name in zip(drops, names[2:]):
            if done(name):
                continue
            keep = [i for i, f in enumerate(ecp.FEATURES) if f not in ecp.GROUPS[drop]]
            gbd = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X[:, keep], y)
            save(a.out, name, ecp.score(ctx, gbd, Q, keep), Q, pos)
    for name, S in neural_scores(B, a.dev_runs, Q):
        if not done(name):
            save(a.out, name, S, Q, pos)
    print("done", flush=True)


if __name__ == "__main__":
    main()
