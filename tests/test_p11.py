"""P11 registry deposit on the synthetic store: every frozen model deposits a sorted top-k, the run is deterministic,
and the placeholder label does not influence any score."""
import os

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from test_p10 import fake_emb  # noqa: E402
from test_pipeline import Store, gp, small_k, store  # noqa: F401,E402  (fixtures)

from evical import p5_run, p10_run, p11_registry  # noqa: E402
from evical import p8_baselines as P8  # noqa: E402


def registry(store):
    tests = [d for d in store.diseases if store.split_of(d) == "test"][:6]
    return [dict(id=f"OMIM:9{i:05d}", raw=list(store.hp_raw[d]), terms=sorted(t for t in store.hp_raw[d] if t in store.proj),
                 group=f"rg{i}") for i, d in enumerate(tests)]


def run(store, gp, root, frozen, placeholder=0):
    q = registry(store)
    spec = p11_registry.registry_spec(store, q)
    if placeholder:
        spec["eval_pairs"] = {(e["id"], store.genes[placeholder]) for e in q}
    spec = p5_run.with_aug(spec, store, None)
    B = p5_run.build(store, root, f"p11_{placeholder}", spec, False)
    emb = fake_emb(store, os.path.join(root, "emb"))
    return p11_registry.deposit(B, gp, p10_run.raw_terms_of(store, spec), emb, None, frozen, "cpu")


def test_top_sorts_with_ties():
    idx, sc = p11_registry.top(np.array([[0.1, 0.5, 0.5, 0.2]]), k=3)
    assert idx.tolist() == [[1, 2, 3]] and np.allclose(sc, [[0.5, 0.5, 0.2]])


@pytest.mark.skipif(getattr(P8, "IDLP_DEFAULT", None) is None,
                    reason="the registry deposit includes Cardigan, whose port is not part of the code release")
def test_deposit_complete_sorted_deterministic(store, gp, tmp_path):
    a = run(store, gp, str(tmp_path / "a"), {"candidate": "X4"})
    assert set(a) == {"RWR", "DD-vote+PPI", "ECP-GBDT", "C3_genebio_aug_rank", "X4", "Cardigan"}
    for idx, sc in a.values():
        assert idx.shape == (6, 100) and (np.diff(sc, axis=1) <= 1e-7).all() and len(set(idx[0])) == 100
    b = run(store, gp, str(tmp_path / "b"), {"candidate": "X4"})
    assert all(np.array_equal(a[k][0], b[k][0]) and np.allclose(a[k][1], b[k][1]) for k in a)


@pytest.mark.skipif(getattr(P8, "IDLP_DEFAULT", None) is None,
                    reason="the registry deposit includes Cardigan, whose port is not part of the code release")
def test_placeholder_label_is_not_read(store, gp, tmp_path):
    a = run(store, gp, str(tmp_path / "p0"), {"candidate": None}, placeholder=0)
    b = run(store, gp, str(tmp_path / "p5"), {"candidate": None}, placeholder=5)
    assert set(a) == {"RWR", "DD-vote+PPI", "ECP-GBDT", "C3_genebio_aug_rank", "Cardigan"}
    assert all(np.array_equal(a[k][0], b[k][0]) for k in a)
