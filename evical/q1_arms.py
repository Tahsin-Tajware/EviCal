"""Run the frozen arms on a variant's evaluation queries (stored as its 'validation' split).

All model code is the frozen development code; the only new training routine is MiGCN with a FIXED number
of epochs (protocol P4: 45 = median validation-selected epoch on benchmark B), because in a variant the
'validation' split is an evaluation set and must not be used for checkpoint selection.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import ecp, gencc_baselines
from .gencc_test import learned_fusion
from .gencc_train import HP, PGMiGCN, build_graph
from .phenosim import PhenoSim
from .q1_common import done, log, save_arm
from .samplers import mi_negatives

MIGCN_FIXED_EPOCHS = 45
DROPS = ("neighbour", "phenotype", "bma", "ppi", "prior")


def run_baselines(B, out, skip=()):
    Q, pos = B.val_queries, B.val_pos
    names = ["Popularity", "Phenotype-match", "DD-vote", "DD-vote+PPI", "RWR"]
    if not all(done(out, n) for n in names):
        for name, S in gencc_baselines.scorers(B).items():
            if not done(out, name):
                save_arm(out, name, S, Q, pos)
    if not done(out, "Resnik-BMA") and "Resnik-BMA" not in skip:
        save_arm(out, "Resnik-BMA", PhenoSim(B, B.root).bma(Q) + 1e-9 * np.asarray(B.Y_train().sum(0)).ravel(), Q, pos)
    if not done(out, "Learned-fusion") and "Learned-fusion" not in skip:
        save_arm(out, "Learned-fusion", learned_fusion(B, Q), Q, pos)


class _Lin:
    def __init__(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.lr = LogisticRegression(max_iter=2000).fit((X - self.mu) / self.sd, y)

    def predict_proba(self, Z):
        z = ((Z - self.mu) / self.sd) @ self.lr.coef_[0] + self.lr.intercept_[0]
        return np.stack([-z, z], 1)


def run_ecp(B, out, seeds=(2022, 2023, 2024), linear=True, drops=(), ctx=None, return_models=False):
    """Identical to the sealed-test procedure in gencc_test.main (training diseases only, frozen settings)."""
    Q, pos = B.val_queries, B.val_pos
    models = {}
    for seed in seeds:
        names = [f"ECP-GBDT_s{seed}"] + ([f"ECP-linear_s{seed}"] if linear else []) + \
                [f"ECP-GBDT_no-{d}_s{seed}" for d in drops]
        if all(done(out, n) for n in names) and not return_models:
            continue
        ctx = ctx or ecp.Context(B)
        t = time.time()
        X, y, _ = ecp.training_set(ctx, np.random.default_rng(seed))
        keep_all = list(range(len(ecp.FEATURES)))
        gb = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X, y)
        models[seed] = gb
        if not done(out, names[0]):
            save_arm(out, names[0], ecp.score(ctx, gb, Q, keep_all), Q, pos, train_rows=int(len(y)))
        if linear and not done(out, f"ECP-linear_s{seed}"):
            save_arm(out, f"ECP-linear_s{seed}", ecp.score(ctx, _Lin(X, y), Q, keep_all), Q, pos)
        for d in drops:
            name = f"ECP-GBDT_no-{d}_s{seed}"
            if done(out, name):
                continue
            keep = [i for i, f in enumerate(ecp.FEATURES) if f not in ecp.GROUPS[d]]
            g2 = HistGradientBoostingClassifier(random_state=seed, **ecp.GBDT).fit(X[:, keep], y)
            save_arm(out, name, ecp.score(ctx, g2, Q, keep), Q, pos)
        log(f"ECP seed {seed} done ({(time.time() - t) / 60:.1f} min)")
    return (ctx, models) if return_models else ctx


def train_migcn_fixed(B, seed, epochs=MIGCN_FIXED_EPOCHS, device="auto", threads=4):
    """gencc_train.run (arm migcn_id) with a fixed epoch count and no evaluation-set checkpoint selection."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    hp = dict(HP)
    rows, cols, K, pmask = build_graph(B, hp)
    nd, ng = B.nd, B.ng
    init = torch.cat([nn.init.xavier_uniform_(torch.empty(nd, 200)), nn.init.xavier_uniform_(torch.empty(ng, 200))])
    model = PGMiGCN(nd, ng, rows, cols, hp["emb_dim"], hp["hid_dim"], hp["layer_size"], hp["dropout"], hp["alpha"],
                    hp["beta"], hp["k"], hp["mi_batch_size"], init).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], amsgrad=True, weight_decay=hp["reg"])
    users_all = B.train_d[np.isin(B.train_d, list(B.train_pos))]
    pos_lists = {int(u): np.array(sorted(B.train_pos[int(u)])) for u in users_all}
    n_batch = len(B.train_pairs) // hp["batch_size"] + 1
    t0 = time.time()
    for epoch in range(epochs):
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
            sp_ = (u[du] * i[gp]).sum(-1); sn = (u[du] * i[gn]).sum(-1)
            bpr = bpr + F.softplus(-(sp_ - sn)).mean() + hp["reg"] * (u[du].norm(2) + i[gp].norm(2) + i[gn].norm(2)) / hp["batch_size"]
        (bpr + mi).backward()
        opt.step()
        if epoch % 15 == 0:
            log(f"  MiGCN s{seed} ep{epoch} bpr={float(bpr):.3f} mi={float(mi):.3f}")
    model.eval()
    with torch.no_grad():
        u, i, _ = model()
        S = (u[torch.as_tensor(B.val_queries, device=dev)] @ i.T).cpu().numpy()
    return S, dict(epochs=epochs, wall_s=time.time() - t0, device=str(dev), edges=int(len(rows)))


def run_migcn(B, out, seeds=(2022, 2023, 2024), epochs=MIGCN_FIXED_EPOCHS):
    for seed in seeds:
        name = f"MiGCN-ID_s{seed}"
        if done(out, name):
            continue
        S, info = train_migcn_fixed(B, seed, epochs)
        save_arm(out, name, S, B.val_queries, B.val_pos, **info)
