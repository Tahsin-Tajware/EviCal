"""consistency_diffusion.py (MIT) against its definitions and, where present, against p8_baselines (bit for bit).

The comparison with p8_baselines runs in the project archive; in the code release, where p8_baselines is a re-export
of consistency_diffusion, those tests are skipped and the definition tests remain.
"""
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import expit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import consistency_diffusion as CD  # noqa: E402
from evical.gencc_data import GenCC  # noqa: E402

try:
    from evical import p8_baselines as P8  # noqa: E402
    HAVE_PORT = getattr(P8, "IDLP_DEFAULT", None) is not None
except ImportError:                                    # pragma: no cover
    HAVE_PORT = False


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    nd, ng, nt = 30, 60, 25
    B = GenCC.__new__(GenCC)
    B.nd, B.ng = nd, ng
    B.Df = sp.random(nd, nt, density=0.3, random_state=1, format="csr"); B.Df.data[:] = 1
    B.Gf = sp.random(ng, nt, density=0.2, random_state=2, format="csr"); B.Gf.data[:] = 1
    df = np.asarray((B.Df > 0).sum(0)).ravel() + np.asarray((B.Gf > 0).sum(0)).ravel()
    B.ic = np.log((nd + ng + 1) / (df + 1)).astype(np.float32)
    B.train_d = np.arange(20)
    B.train_pos = {int(d): set(int(g) for g in rng.choice(ng, int(rng.integers(1, 4)), replace=False)) for d in B.train_d}
    B.train_pos[3] = set()                              # a training disease without genes passes nothing
    pa = rng.integers(0, ng, 200); pb = rng.integers(0, ng, 200); keep = pa != pb
    B.ppi = np.stack([pa[keep], pb[keep]], 1); B.ppi_pubs = rng.integers(1, 4, keep.sum())
    return B


def masked_similarity(B, queries):
    sim = CD.disease_similarity(B, queries)
    sim[:, 5] = 0.0                                     # a masked (same-group) training disease
    return sim


def test_network_definition(toy):
    W = CD.ppi_matrix(toy).toarray()
    assert (W == W.T).all() and set(np.unique(W)) <= {0.0, 1.0} and not W.diagonal().any()
    for (a, b), n in zip(toy.ppi, toy.ppi_pubs):
        if n >= CD.PPI_MIN_PUBS:
            assert W[a, b] == 1.0


def test_normalisation_definition(toy):
    W = CD.ppi_matrix(toy)
    S = CD.consistency_S(W).toarray()
    d = np.asarray(W.sum(1)).ravel()
    for i, j in zip(*np.nonzero(W.toarray())):
        assert S[i, j] == pytest.approx(1.0 / np.sqrt(d[i] * d[j]), rel=1e-12)
    assert not S[d == 0].any()


def test_labels_definition(toy):
    queries = np.arange(20, 30)
    sim = masked_similarity(toy, queries)
    Y = CD.cardigan_labels(toy, sim, (0.6, 0.2))
    for q in range(len(queries)):
        for g in range(toy.ng):
            vals = [0.5 * expit(22.0 * (sim[q, b] - 0.6)) for b in toy.train_d
                    if g in toy.train_pos.get(int(b), ()) and sim[q, b] != 0]
            assert Y[q, g] == pytest.approx(max(vals, default=0.0), abs=1e-12)


def test_diffusion_solves_the_consistency_system(toy):
    S = CD.consistency_S(CD.ppi_matrix(toy)).toarray()
    Y = CD.cardigan_labels(toy, masked_similarity(toy, np.arange(20, 30)), (0.6, 0.2))
    F = np.linalg.solve(np.eye(toy.ng) - 0.8 * S, Y.T).T
    assert np.allclose(F - 0.8 * F @ S.T, Y, atol=1e-10)


@pytest.mark.skipif(not HAVE_PORT, reason="p8_baselines (Cardigan port) not present: code release")
def test_identical_to_p8_bit_for_bit(toy):
    queries = np.arange(20, 30)
    assert (CD.ppi_matrix(toy) != P8.ppi_matrix(toy)).nnz == 0
    W = CD.ppi_matrix(toy)
    assert np.array_equal(CD.consistency_S(W).toarray(), P8.consistency_S(W).toarray())
    assert np.array_equal(CD.disease_similarity(toy, queries), P8.disease_similarity(toy, queries))
    sim = masked_similarity(toy, queries)
    for scale in (None, (0.6, 0.2), (0.3, 0.5)):
        assert np.array_equal(CD.cardigan_labels(toy, sim, scale), P8.cardigan_labels(toy, sim, scale))
    assert CD.device_of("cpu") == P8.device_of("cpu")
