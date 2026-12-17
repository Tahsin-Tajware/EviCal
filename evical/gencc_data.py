"""Loader for benchmark B (GenCC unseen-disease). Dev package only; no test labels exist in it."""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.sparse as sp


class GenCC:
    def __init__(self, root: str):
        self.root = root
        z = np.load(os.path.join(root, "dev.npz"), allow_pickle=False)
        self.meta = json.load(open(os.path.join(root, "dev.json")))
        self.Df = sp.csr_matrix((z["D_data"], z["D_indices"], z["D_indptr"]), shape=tuple(z["D_shape"]))
        self.Gf = sp.csr_matrix((z["G_data"], z["G_indices"], z["G_indptr"]), shape=tuple(z["G_shape"]))
        self.ppi, self.ppi_records, self.ppi_pubs = z["ppi"], z["ppi_records"], z["ppi_pubs"]
        self.split = np.array(self.meta["split"])
        self.nd, self.ng = len(self.meta["diseases"]), len(self.meta["genes"])
        self.train_d = np.where(self.split == "train")[0]
        self.val_d = np.where(self.split == "validation")[0]
        self.train_pairs = np.array(self.meta["train_pairs"], np.int64)
        self.val_pairs = np.array(self.meta["validation_pairs"], np.int64)
        self.train_pos, self.val_pos = {}, {}
        for d, g in self.train_pairs:
            self.train_pos.setdefault(int(d), set()).add(int(g))
        for d, g in self.val_pairs:
            self.val_pos.setdefault(int(d), set()).add(int(g))
        self.val_queries = np.array(sorted(self.val_pos), np.int64)
        # label-free IC weights over uPheno terms, from all disease + gene annotations (features only)
        df = np.asarray((self.Df > 0).sum(0)).ravel() + np.asarray((self.Gf > 0).sum(0)).ravel()
        n_ent = self.nd + self.ng
        self.ic = np.log((n_ent + 1) / (df + 1)).astype(np.float32)

    def tfidf(self, M):
        X = M.multiply(self.ic[None, :]).tocsr()
        n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); n[n == 0] = 1
        return sp.diags(1 / n) @ X

    def Y_train(self):
        return sp.csr_matrix((np.ones(len(self.train_pairs)), (self.train_pairs[:, 0], self.train_pairs[:, 1])),
                             shape=(self.nd, self.ng))

    def ppi_adj(self, weight="binary"):
        a, b = self.ppi[:, 0], self.ppi[:, 1]
        w = np.ones(len(a)) if weight == "binary" else np.log1p(self.ppi_pubs).astype(float)
        return sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                             shape=(self.ng, self.ng))

    def dd_knn(self, k=20, among="train"):
        """Phenotype-similarity kNN from every disease to TRAINING diseases (label-free features).
        Self-similarity excluded, so a training disease never votes for itself."""
        X = self.tfidf(self.Df)
        T = self.train_d
        S = (X @ X[T].T).toarray()
        S[T, np.arange(len(T))] = -1                       # no self-neighbour
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        rows = np.repeat(np.arange(self.nd), k)
        cols = T[idx.ravel()]
        vals = np.take_along_axis(S, idx, 1).ravel().clip(min=0)
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.nd, self.nd))
