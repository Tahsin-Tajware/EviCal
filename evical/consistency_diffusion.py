"""Label diffusion for ECP's G_D features, written for the MIT code release (no third-party code).

ECP-X (ecpx.py) computes its diffusion features through five functions that currently live in p8_baselines.py,
the module that also holds the Cardigan port (CC BY-NC 4.0) and the IDLP port (no licence). This module gives the same
five functions under the same names, written from the published methods:

  * consistency method: F = (I - a S)^-1 Y with S = D^-1/2 W D^-1/2 (Zhou et al., NIPS 2003);
  * label construction for a query without known genes: each gene gets the largest logistic-scaled similarity of a
    training disease that lists it (Caceres & Paccanaro, PLoS Comput Biol 2019, Methods);
  * the network, disease similarity and device helpers are this project's own code.

The arithmetic order is that of the P8 module, so every value is identical bit for bit (tests/test_consistency_diffusion.py),
and ECP's frozen features, models and published numbers do not change. In the release a three-line p8_baselines.py
re-exports these names, so ecpx.py stays byte-identical to its frozen version.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

PPI_MIN_PUBS = 2
LABEL_HEIGHT = 0.5                    # the upper bound of a transferred label


def device_of(device=None):
    """The torch device to use: the one given, else CUDA when available, else the CPU."""
    if device:
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def ppi_matrix(B):
    """Symmetric 0/1 gene network: BioGRID physical interactions reported in at least PPI_MIN_PUBS publications."""
    keep = B.ppi_pubs >= PPI_MIN_PUBS
    u, v = B.ppi[keep, 0], B.ppi[keep, 1]
    rows, cols = np.concatenate([u, v]), np.concatenate([v, u])
    W = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(B.ng, B.ng))
    W.sum_duplicates()
    W.data[:] = 1.0                   # repeated interactions count once
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def disease_similarity(B, rows=None):
    """IC-weighted cosine similarity of HPO profiles, (len(rows) or nd) x nd, in float64."""
    X = B.tfidf(B.Df)
    left = X if rows is None else X[rows]
    return np.asarray((left @ X.T).toarray(), dtype=np.float64)


def consistency_S(W):
    """Symmetrically normalised network D^-1/2 W D^-1/2; a gene without neighbours keeps an all-zero row."""
    deg = np.asarray(W.sum(1)).ravel()
    scale = np.zeros_like(deg, dtype=np.float64)
    has = deg != 0
    scale[has] = 1.0 / np.sqrt(deg[has])
    return (sp.diags(scale) @ W @ sp.diags(scale)).tocsr()


def logistic_scale(s, mid, width, height=LABEL_HEIGHT):
    """Logistic map of a similarity: 10% of `height` at mid - width/2 and 90% at mid + width/2 (slope 4.4 / width)."""
    slope = 4.4 / width
    return height * expit(slope * s - slope * mid)


def cardigan_labels(B, sim_q, scale=None):
    """Label matrix (queries x genes) for queries without known genes.

    A training disease b passes its similarity to the query, logistic-scaled when `scale` = (mid, width) is given, to
    every gene it lists; a gene keeps the largest value it receives. A zero similarity passes nothing."""
    sim_q = np.asarray(sim_q)
    Y = np.zeros((sim_q.shape[0], B.ng), np.float64)
    for b in B.train_d:
        listed = B.train_pos.get(int(b))
        if not listed:
            continue
        s = sim_q[:, int(b)].astype(np.float64)
        weight = s if scale is None else logistic_scale(s, *scale)
        weight = np.where(s != 0, weight, 0.0)
        cols = np.fromiter(sorted(listed), np.int64)
        Y[:, cols] = np.maximum(Y[:, cols], weight[:, None])
    return Y
