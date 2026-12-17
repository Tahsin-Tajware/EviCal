"""ECP-X candidates (protocol P10b, configs/protocol_P10b_ecpx.json). Built on top of ECP-v2 (ecp2.Context2, which
builds on the frozen ECP v1); ecp.py and ecp2.py are imported, never modified.

New, label-free or leave-own-group-out feature groups per (query q, gene g):
  G_D  diff08, diff05 : Cardigan consistency diffusion F = (I - a S)^-1 Y of the query's sigmoid-scaled similarity
                        labels (P8 implementation; a = 0.8 / 0.5; midpoint 0.6, width 0.2), over BioGRID >= 2 pubs
       diff_pct       : within-query percentile rank of diff08
  G_E  esm_ev         : max over g's 20 ESM-2 nearest genes g' of cos(g, g') * ev_max(q, g')
       esm_ph         : cosine-weighted mean of ph(q, g') over those neighbours that have mouse phenotypes
       esm_has        : g has a protein embedding
  G_S  sem_ev_max, sem_ev_sum : ECP's ev_max / ev_sum over the 20 nearest admissible training diseases by SapBERT
                        semantic profile similarity
       sem_smax       : similarity to the nearest of them
Admissible training diseases for every neighbour-type feature (ECP's rule): training diseases outside the query's HPO
profile group (this excludes the query itself and, for noise-augmented copies, their parent).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

from . import ecp, ecp2, p8_baselines as P8

X_FEATURES = ["diff08", "diff05", "diff_pct", "esm_ev", "esm_ph", "esm_has", "sem_ev_max", "sem_ev_sum", "sem_smax"]
ALL_X = ecp2.ALL_FEATURES + X_FEATURES
N2 = len(ecp2.ALL_FEATURES)
GROUP_COLS = {"G_D": [N2 + 0, N2 + 1, N2 + 2], "G_E": [N2 + 3, N2 + 4, N2 + 5], "G_S": [N2 + 6, N2 + 7, N2 + 8]}
SCALE = (0.6, 0.2)                    # P8_SELECTED Cardigan sigmoid (midpoint, width)
ALPHAS = (0.8, 0.5)
K_ESM = 20


def _cols(*groups):
    return list(range(N2)) + [c for g in groups for c in GROUP_COLS[g]]


CANDIDATES = {
    "X0": dict(cols=_cols(), aug=True),
    "X1": dict(cols=_cols("G_D"), aug=True),
    "X2": dict(cols=_cols("G_E"), aug=True),
    "X3": dict(cols=_cols("G_S"), aug=True),
    "X4": dict(cols=_cols("G_D", "G_E", "G_S"), aug=True),
    "X5": dict(cols=_cols("G_D", "G_E", "G_S"), aug=False),
}
ABLATIONS = {f"{base}_no{g}": dict(cols=_cols(*[h for h in ("G_D", "G_E", "G_S") if h != g]), aug=CANDIDATES[base]["aug"])
             for base in ("X4", "X5") for g in ("G_D", "G_E", "G_S")}
ALL_MODELS = {**CANDIDATES, **ABLATIONS}


_LU_CACHE = {}                        # network hash -> LU factors; the 5 CV folds share one network


class Diffusion:
    """LU factorisations of (I - a S) for the ECP-X alphas; S is freed after factorising (memory). Factorisations
    are reused while the network is unchanged (only the latest network is kept)."""

    def __init__(self, B, device=None):
        import hashlib
        import torch
        self.torch = torch
        self.dev = P8.device_of(device)
        W = P8.ppi_matrix(B).tocoo()
        key = (hashlib.sha256(np.stack([W.row, W.col]).astype(np.int64).tobytes()).hexdigest(), B.ng, str(self.dev))
        if key not in _LU_CACHE:
            _LU_CACHE.clear()
            S = torch.tensor(P8.consistency_S(W.tocsr()).toarray(), dtype=torch.float64, device=self.dev)
            lu = {}
            for a in ALPHAS:
                A = -a * S
                A.diagonal().add_(1.0)
                lu[a] = torch.linalg.lu_factor(A)
                del A
            del S
            _LU_CACHE[key] = lu
        self.lu = _LU_CACHE[key]

    def solve(self, Y, a):
        R = self.torch.tensor(np.ascontiguousarray(Y.T), dtype=self.torch.float64, device=self.dev)
        return self.torch.linalg.lu_solve(*self.lu[a], R).T.cpu().numpy()


def esm_knn(B, esm_npz, k=K_ESM):
    """Sparse (ng, ng) matrix of cosine weights to each gene's k nearest genes (self excluded) + has-embedding flag."""
    z = np.load(esm_npz, allow_pickle=False)
    gidx = {g: i for i, g in enumerate(B.meta["genes"])}
    keep = [(i, gidx[h]) for i, h in enumerate(z["hgnc"].tolist()) if h in gidx]
    E = z["emb"][[i for i, _ in keep]].astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    rows, cols, vals = [], [], []
    gi = np.array([g for _, g in keep])
    for s in range(0, len(E), 1024):
        C = E[s:s + 1024] @ E.T
        for r in range(C.shape[0]):
            C[r, s + r] = -np.inf
        idx = np.argpartition(-C, k, axis=1)[:, :k]
        rows.append(np.repeat(gi[s:s + C.shape[0]], k)); cols.append(gi[idx].ravel())
        vals.append(np.clip(np.take_along_axis(C, idx, 1).ravel(), 0, None))
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(B.ng, B.ng))
    has = np.zeros(B.ng, np.float32); has[gi] = 1.0
    return K, has


def semantic_profiles(B, raw_terms, sap_npz, hpo=None):
    """L2-normalised IC-weighted mean of SapBERT term vectors per row of B (IC over the base disease profiles)."""
    z = np.load(sap_npz, allow_pickle=False)
    tid = {t: i for i, t in enumerate(z["ids"].tolist())}
    V = z["emb"].astype(np.float32)
    rows = B.meta["diseases"]; n_base = int(B.meta.get("ic_rows", len(rows)))

    def norm(t):
        if hpo is not None:
            t = hpo.alt.get(t, t); t = hpo.replaced.get(t, t)
        return t
    terms = [[tid[norm(t)] for t in raw_terms.get(r, ()) if norm(t) in tid] for r in rows]
    df = np.zeros(len(tid), np.float64)
    for ts in terms[:n_base]:
        df[list(set(ts))] += 1
    ic = np.log((n_base + 1) / (df + 1)).astype(np.float32)
    Z = np.zeros((len(rows), V.shape[1]), np.float32)
    for i, ts in enumerate(terms):
        if ts:
            w = ic[ts]
            v = (w[:, None] * V[ts]).sum(0)
            Z[i] = v / max(np.linalg.norm(v), 1e-12)
    return Z


class ContextX(ecp2.Context2):
    def __init__(self, B, gp, raw_terms, esm_npz, sap_npz, hpo=None, device=None):
        super().__init__(B, gp)
        self.diff = Diffusion(B, device)
        self.K, self.esm_has = esm_knn(B, esm_npz)
        self.Kd = self.K.tocsr()
        self.Z = semantic_profiles(B, raw_terms, sap_npz, hpo)
        self.has_mouse = self.v1.has_mouse
        self.Km = self.Kd.multiply(self.has_mouse[None, :]).tocsr()          # neighbours with mouse phenotypes
        self.Km_den = np.asarray(self.Km.sum(1)).ravel()
        self.Km_den[self.Km_den == 0] = 1.0

    def _masked_sim(self, S, queries):
        g = self.v1.group
        T = self.v1.T
        same = g[np.asarray(queries)][:, None] == g[T][None, :]
        return np.where(same, -1.0, S)

    def diffusion_labels(self, queries):
        """Cardigan labels of the queries from admissible training diseases only (own profile group masked)."""
        sim = P8.disease_similarity(self.B, queries)                       # (n, nd)
        T = self.v1.T
        st = self._masked_sim(sim[:, T], queries)
        sim_m = np.zeros_like(sim); sim_m[:, T] = np.clip(st, 0, None)
        return P8.cardigan_labels(self.B, sim_m, SCALE)

    def features(self, queries, own_labels):
        B = self.B
        queries = np.asarray(queries)
        F2 = super().features(queries, own_labels)                         # 24 ECP-v2 features
        n = len(queries)
        FX = np.zeros((n, B.ng, len(X_FEATURES)), np.float32)
        T = self.v1.T
        Y = self.diffusion_labels(queries)                                  # G_D
        for j, a in enumerate(ALPHAS):
            FX[:, :, j] = self.diff.solve(Y, a)
        FX[:, :, 2] = np.stack([rankdata(r) / B.ng for r in FX[:, :, 0]])
        # G_E: ESM neighbours
        ev_max, ph = F2[:, :, 0], F2[:, :, 5]
        for i in range(n):
            FX[i, :, 3] = np.asarray(self.Kd.multiply(ev_max[i][None, :]).max(axis=1).todense()).ravel()
            FX[i, :, 4] = (self.Km @ ph[i]) / self.Km_den
        FX[:, :, 5] = self.esm_has
        # G_S: semantic neighbours (ECP's neighbour transfer with a different similarity)
        Ssem = self.Z[queries] @ self.Z[T].T
        Ssem = self._masked_sim(Ssem, queries)
        k = ecp.K
        idx = np.argpartition(-Ssem, k, axis=1)[:, :k]
        w = np.clip(np.take_along_axis(Ssem, idx, 1), 0, None)
        for i in range(n):
            Ynb = self.v1.Yt[idx[i]].toarray().astype(np.float32)
            wv = w[i][:, None] * Ynb
            FX[i, :, 6] = wv.max(0); FX[i, :, 7] = wv.sum(0)
            FX[i, :, 8] = w[i].max()
        return np.concatenate([F2, FX], axis=2)


def fit(name, X, y, q, n_real, seed):
    """LightGBM LambdaMART with the P5 settings on the candidate's columns (and rows: aug or real only)."""
    import lightgbm as lgb
    c = ALL_MODELS[name]
    rows = slice(None) if c["aug"] else slice(0, n_real)
    Xc, yc, qc = X[rows][:, c["cols"]], y[rows], q[rows]
    _, first, counts = np.unique(qc, return_index=True, return_counts=True)
    order = np.argsort(first)
    m = lgb.LGBMRanker(random_state=seed, **ecp2.RANKER)
    m.fit(Xc, yc, group=counts[order])
    return m
