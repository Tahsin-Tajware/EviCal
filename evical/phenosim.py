"""Resnik best-match-average (BMA) between disease HPO profiles and gene mouse-phenotype (MP) profiles,
computed in the shared uPheno space (PhenoDigm/Exomiser-style semantic similarity).

Resnik(t1, t2) = max IC over common uPheno ancestors. IC is label-free (GenCC.ic).
  d->g : mean over disease HP terms t of max_{t' in MP(g)} Resnik(t, t')
         = mean_t max_{a in anc(t)} IC[a] * [a in anc(MP(g))]
  g->d : mean over gene MP terms t' of max_{a in anc(t')} IC[a] * [a in anc(HP(d))]
  BMA  : (d->g + g->d) / 2 ; genes without mouse phenotypes get 0.
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.sparse as sp


class PhenoSim:
    def __init__(self, B, root):
        T = json.load(open(os.path.join(root, "terms.json")))
        self.B = B
        self.anc = {t: np.array(v, np.int64) for t, v in T["ancestors"].items()}
        self.dterms = {int(k): v for k, v in T["disease_terms"].items()}
        self.gterms = {int(k): v for k, v in T["gene_terms"].items()}
        self.ic = B.ic.astype(np.float32)
        self.Gc = (B.Gf > 0).tocsc()
        self.cache = {}
        mp = sorted({t for v in self.gterms.values() for t in v})
        self.mp_index = {t: i for i, t in enumerate(mp)}
        r, c = [], []
        for g, ts in self.gterms.items():
            for t in ts:
                r.append(g); c.append(self.mp_index[t])
        Gt = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(B.ng, len(mp)))
        n = np.asarray(Gt.sum(1)).ravel(); n[n == 0] = 1
        self.Gt_mean = (sp.diags(1 / n) @ Gt).tocsr()          # gene x MP-term averaging operator
        self.has_mouse = np.asarray(Gt.sum(1)).ravel() > 0

    def _hp_row(self, t):
        if t not in self.cache:
            row = np.zeros(self.B.ng, np.float32)
            for a in self.anc[t]:
                s, e = self.Gc.indptr[a], self.Gc.indptr[a + 1]
                idx = self.Gc.indices[s:e]
                row[idx] = np.maximum(row[idx], self.ic[a])
            self.cache[t] = row
        return self.cache[t]

    def bma(self, queries: np.ndarray) -> np.ndarray:
        B = self.B
        dg = np.zeros((len(queries), B.ng), np.float32)
        for i, d in enumerate(queries):
            ts = self.dterms.get(int(d), [])
            if ts:
                dg[i] = np.mean([self._hp_row(t) for t in ts], 0)
        # g->d: for each MP term, best match to each query disease's ancestor set
        Dq = (B.Df[queries] > 0).tocsc()
        M = np.zeros((len(self.mp_index), len(queries)), np.float32)
        for t, j in self.mp_index.items():
            row = M[j]
            for a in self.anc[t]:
                s, e = Dq.indptr[a], Dq.indptr[a + 1]
                idx = Dq.indices[s:e]
                row[idx] = np.maximum(row[idx], self.ic[a])
        gd = (self.Gt_mean @ M).T                                  # [Q, ng]
        out = 0.5 * (dg + gd)
        out[:, ~self.has_mouse] = 0.0
        return out
