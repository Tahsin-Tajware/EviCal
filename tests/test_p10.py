"""ECP-X (protocol P10b) on the small synthetic store of test_pipeline: features, leakage control, reproduction of
ECP-v2 by X0, diffusion = P8 Cardigan, selection rule. Embeddings are random (no model download)."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from test_pipeline import Store, gp, small_k, store  # noqa: F401,E402  (fixtures)

from evical import ecp2, ecpx, p10_run, p5_run, q1_specs  # noqa: E402
from evical import p8_baselines as P8  # noqa: E402
from evical.q1_common import load_arms  # noqa: E402


def variant(store, root):
    f, spec = next(q1_specs.cv_specs(store))
    eg = p5_run.genes_by_disease(spec["eval_pairs"])
    sims, sp_, qs = p5_run.make_sims(store, None, eg, seed=11)
    spec = dict(spec, extra=sims, eval_pairs=set(spec["eval_pairs"]) | set(sp_), query_set={**{d: "dev_clean" for d in eg}, **qs})
    spec = p5_run.with_aug(spec, store, None)
    return p5_run.build(store, root, "p10cv0", spec, False), spec


def fake_emb(store, d):
    rng = np.random.default_rng(5)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "gene_esm.npz"), hgnc=np.array(store.genes[:700]),
                        emb=rng.normal(size=(700, 8)).astype(np.float16))
    ids = [f"HP:{i:07d}" for i in range(60)]
    np.savez_compressed(os.path.join(d, "hpo_sapbert.npz"), ids=np.array(ids), emb=rng.normal(size=(60, 6)).astype(np.float16))
    return d


@pytest.fixture(scope="module")
def setup(store, gp, tmp_path_factory):
    root = str(tmp_path_factory.mktemp("p10"))
    B, spec = variant(store, root)
    emb = fake_emb(store, os.path.join(root, "emb"))
    raw = p10_run.raw_terms_of(store, spec)
    ctx = ecpx.ContextX(B, gp, raw, os.path.join(emb, "gene_esm.npz"), os.path.join(emb, "hpo_sapbert.npz"), None, "cpu")
    return B, spec, emb, raw, ctx, root


def test_features_extend_ecp2_exactly(setup, gp):
    B, _, _, _, ctx, _ = setup
    q = np.asarray(B.val_queries[:5])
    F = ctx.features(q, own_labels=False)
    F2 = ecp2.Context2(B, gp).features(q, own_labels=False)
    assert F.shape == (5, B.ng, len(ecpx.ALL_X))
    assert np.array_equal(F[:, :, :ecpx.N2], F2, equal_nan=True)
    assert np.isfinite(F[:, :, ecpx.N2:]).all()
    assert set(np.unique(F[0, :, ecpx.N2 + 5])) <= {0.0, 1.0} and F[0, :, ecpx.N2 + 5].sum() == 700


@pytest.mark.skipif(getattr(P8, "IDLP_DEFAULT", None) is None,
                    reason="the Cardigan port is not part of the code release")
def test_diffusion_equals_p8_cardigan(setup):
    B, _, _, _, ctx, _ = setup
    q = np.asarray(B.val_queries[:4])
    F = ctx.features(q, own_labels=False)
    for j, a in enumerate(ecpx.ALPHAS):
        ref = P8.cardigan_scores(B, q, a, ecpx.SCALE, tie=np.zeros(B.ng))
        assert np.allclose(F[:, :, ecpx.N2 + j], ref, atol=1e-5)


def test_training_query_never_sees_its_own_labels(setup):
    B, _, _, _, ctx, _ = setup
    T = ctx.v1.T
    owners = {}
    for d in T:
        for g in B.train_pos.get(int(d), ()):
            owners.setdefault(g, set()).add(int(d))
    q = [int(d) for d in T if any(len(owners[g]) == 1 for g in B.train_pos.get(int(d), ()))][:6]
    Y = ctx.diffusion_labels(np.asarray(q))
    F = ctx.features(np.asarray(q), own_labels=True)
    for i, d in enumerate(q):
        uniq = [g for g in B.train_pos[d] if len(owners[g]) == 1]
        assert (Y[i, uniq] == 0).all()                                    # diffusion labels: own genes not seeded
        assert (F[i, uniq, ecpx.N2 + 6] == 0).all() and (F[i, uniq, ecpx.N2 + 7] == 0).all()   # semantic neighbours


def test_x0_reproduces_ecp2_and_selection(setup, gp, store, monkeypatch):
    B, spec, emb, raw, ctx, root = setup
    out = os.path.join(root, "out"); dev = os.path.join(out, "dev")
    names = ["X0", "X1", "X4", "X5", "X4_noG_D"]
    for fold in ("cv_fold0", "temporal_dev2019"):
        o = os.path.join(dev, fold)
        p5_run.write_meta(store, B, o, {e["id"]: e["id"].split(":", 1)[1].rsplit(":", 1)[0] for e in spec["extra"]})
        p10_run.run_models(B, gp, raw, emb, None, o, names, (2022,), "cpu")
    arms = load_arms(os.path.join(dev, "cv_fold0"))
    assert set(arms) == set(names)
    ref = os.path.join(root, "ref")
    p5_run.write_meta(store, B, ref, {})
    p5_run.run_candidates(B, gp, ref, ["C3_genebio_aug_rank"], (2022,))
    c3 = load_arms(ref)["C3_genebio_aug_rank"][2022]
    x0 = arms["X0"][2022]
    assert all(abs(c3[q]["R@15"] - x0[q]["R@15"]) < 1e-12 and abs(c3[q]["AUROC"] - x0[q]["AUROC"]) < 1e-9 for q in c3)
    rec = p10_run.select(out)
    assert os.path.exists(os.path.join(out, "FROZEN_ECPX.json")) and set(rec["table"]) == set(names)
    assert rec["adopted"] in (None, "X1", "X4", "X5")
