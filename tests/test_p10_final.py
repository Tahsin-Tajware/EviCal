"""P10b final step on synthetic data: the seal check, the deployment spec, and the local analysis (families, subsets)."""
import hashlib
import json
import os

import pytest

from evical import p10_final, p10_local


def _arm(d, arm, seed, per):
    name = f"{arm}_s{seed}"
    json.dump(dict(name=name, arm=arm, seed=seed, n=len(per), mean={}, per_query={str(q): {"R@15": v} for q, v in per.items()}),
              open(os.path.join(d, name + ".json"), "w"))
    os.makedirs(os.path.join(d, "v2metrics"), exist_ok=True)
    json.dump(dict(name=name, mean={}, per_query={str(q): {"AP": v / 2, "RR": v / 2} for q, v in per.items()}),
              open(os.path.join(d, "v2metrics", name + ".json"), "w"))


def _sealed(tmp_path):
    d = tmp_path / "sealed"; d.mkdir()
    q = [dict(id=f"ORPHA:{i}", terms=["HP:1"], raw=["HP:1"], group=f"g{i}", strict=i % 2 == 0) for i in range(4)]
    lab = dict(positives={f"ORPHA:{i}": ["HGNC:1"] for i in range(4)}, C_novel_gene=["ORPHA:1", "ORPHA:2"])
    json.dump(q, open(d / "QUERIES_C.json", "w")); json.dump(lab, open(d / "LABELS_C.json", "w"))
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    json.dump(dict(queries_sha256=h(d / "QUERIES_C.json"), labels_sha256=h(d / "LABELS_C.json")), open(d / "SEAL.json", "w"))
    return d, q, lab


def test_seal_is_enforced(tmp_path):
    d, q, lab = _sealed(tmp_path)
    q2, lab2, _ = p10_final.load_sealed(str(d))
    assert q2 == q and lab2 == lab
    lab["positives"]["ORPHA:0"] = ["HGNC:2"]
    json.dump(lab, open(d / "LABELS_C.json", "w"))
    with pytest.raises(AssertionError):
        p10_final.load_sealed(str(d))


def test_deployment_spec():
    class St:
        diseases = ["MONDO:1", "MONDO:2", "MONDO:3"]
        pairs = {"MONDO:1": {"HGNC:5"}, "MONDO:2": {"HGNC:6"}}
    q = [dict(id="ORPHA:9", terms=["HP:1"], raw=["HP:1"], group="x", strict=True)]
    spec = p10_final.benchC_spec(St(), q, dict(positives={"ORPHA:9": ["HGNC:7", "HGNC:8"]}))
    assert spec["split_of"] == {"MONDO:1": "train", "MONDO:2": "train"}            # every labelled B disease trains
    assert spec["train_pairs"] == {("MONDO:1", "HGNC:5"), ("MONDO:2", "HGNC:6")}
    assert spec["eval_pairs"] == {("ORPHA:9", "HGNC:7"), ("ORPHA:9", "HGNC:8")}
    assert spec["extra"][0]["group"] == "C:x" and spec["query_set"]["ORPHA:9"] == "C_strict"


@pytest.mark.parametrize("adopted", ["X4", None])
def test_local_analysis_families(tmp_path, adopted):
    sd, q, lab = _sealed(tmp_path)
    out = tmp_path / "p10c"; d = out / "benchC"; d.mkdir(parents=True)
    json.dump({str(10 + i): dict(query_id=e["id"], disease=e["id"], group=e["group"],
                                 query_set="C_strict" if e["strict"] else "C_not_strict", genes=[]) for i, e in enumerate(q)},
              open(d / "META_queries.json", "w"))
    per = lambda vals: {10 + i: v for i, v in enumerate(vals)}
    _arm(str(d), "ECP-GBDT", 2022, per([1, 0, 1, 0])); _arm(str(d), "C3_genebio_aug_rank", 2022, per([1, 1, 1, 0]))
    _arm(str(d), "Cardigan", 2022, per([0, 0, 1, 0])); _arm(str(d), "MiGCN-ID", 2022, per([0, 0, 0, 0]))
    if adopted:
        _arm(str(d), adopted, 2022, per([1, 1, 1, 1]))
    json.dump(dict(candidate=adopted), open(out / "FROZEN_ECPX_used.json", "w"))
    res = tmp_path / "res"
    p10_local.main(["--p10c", str(out), "--benchC", str(sd), "--out", str(res), "--perm", "200"])
    s = json.load(open(res / "SUMMARY_P10_local.json"))
    assert s["n"] == {"C_all": 4, "C_strict": 2, "C_novel_gene": 2}
    allc = {(c["a"], c["b"]): c for c in s["contrasts"] if c["set"] == "C_all"}
    if adopted:
        assert set(allc) == {("X4", "Cardigan"), ("X4", "ECP-GBDT"), ("C3_genebio_aug_rank", "Cardigan"), ("X4", "MiGCN-ID")}
        assert allc[("X4", "Cardigan")]["delta"] == pytest.approx(0.75) and allc[("X4", "MiGCN-ID")]["holm"] is None
    else:
        assert set(allc) == {("C3_genebio_aug_rank", "Cardigan"), ("ECP-GBDT", "Cardigan")}
        assert allc[("ECP-GBDT", "Cardigan")]["delta"] == pytest.approx(0.25)
    assert all(c["holm"] >= c["p"] for c in allc.values() if c["holm"] is not None)
    assert (res / "table_C_strict.md").exists()
