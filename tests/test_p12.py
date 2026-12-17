"""P12 (INDIGENA adapter) on synthetic data: input export and block-wise BMA scoring. INDIGENA's code is not needed:
a reference BMA with the same contract (padded gene phenotype tensor, counts) stands in for compare_vectorized."""
import csv
import os
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evical import p12_indigena as P  # noqa: E402


def ref_compare(genes, dis, counts, criterion="bma"):
    """Best-match average of sigmoid(dot) between each gene's real phenotype vectors and the disease's."""
    out = []
    for i in range(genes.shape[0]):
        g = genes[i, :int(counts[i])]
        s = torch.sigmoid(g @ dis.T)
        out.append((s.max(1).values.mean() + s.max(0).values.mean()) / 2)
    return torch.stack(out)


def test_blocks_equal_one_call():
    rng = np.random.default_rng(0)
    vecs = [rng.normal(size=(int(n), 6)).astype(np.float32) for n in rng.integers(1, 9, size=23)]
    counts = np.array([len(v) for v in vecs], np.float32)
    dis = rng.normal(size=(4, 6)).astype(np.float32)
    whole = P.bma_blocks(ref_compare, vecs, counts, dis, block=10_000)
    for b in (1, 5, 7):
        assert np.allclose(P.bma_blocks(ref_compare, vecs, counts, dis, block=b), whole, atol=1e-6)


def test_export_keeps_test_diseases_out_of_training(tmp_path):
    ents = [P.iri("MP:1"), P.iri("MP:2"), P.iri("HP:1"), P.iri("HP:2")]
    edges = tmp_path / "edges.tsv"
    edges.write_text("".join(f"{e}\tsubclassof\t{P.OBO}UPHENO_0\n" for e in ents))
    store = types.SimpleNamespace(
        genes=["HGNC:1", "HGNC:2", "HGNC:3"], diseases=["MONDO:1", "MONDO:2"],
        mouse=[(0, "MP:1", ()), (1, "MP:2", ()), (1, "MP:9", ())],
        hp_raw={"MONDO:1": ["HP:1"], "MONDO:2": ["HP:2", "HP:9"]},
        pairs={"MONDO:1": {"HGNC:1"}, "MONDO:2": {"HGNC:2", "HGNC:3"}})
    queries = [dict(id="ORPHA:7", raw=["HP:2"]), dict(id="ORPHA:8", raw=["HP:99"])]
    labels = {"positives": {"ORPHA:7": ["HGNC:2"], "ORPHA:8": ["HGNC:1"]}}
    data = tmp_path / "data"
    info = P.export(store, queries, labels, str(data), str(edges))
    rows = lambda f: list(csv.DictReader(open(os.path.join(data, f))))
    train = rows("gene_disease_folds/fold_0/train.csv")
    assert {(r["Gene"], r["Disease"]) for r in train} == {(P.node("HGNC:1"), P.node("MONDO:1")), (P.node("HGNC:2"), P.node("MONDO:2"))}
    assert not any("ORPHA" in r["Disease"] for r in train)                         # no benchmark-C label in training
    test = rows("gene_disease_folds/fold_0/test.csv")
    assert [(r["Gene"], r["Disease"]) for r in test] == [(P.node("HGNC:2"), P.node("ORPHA:7"))]
    assert all(r["Phenotype"] in ents for r in rows("gene_phenotypes.csv") + rows("disease_phenotypes.csv"))
    assert info["queries_without_terms"] == 1 and info["training_pairs"] == 2 and info["genes_with_mp"] == 2
