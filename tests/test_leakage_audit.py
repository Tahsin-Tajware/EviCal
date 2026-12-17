"""Generic leakage audit (leakage_audit.py) on tiny hand-made benchmarks: clean -> PASS, each direct leak -> FAIL,
indirect properties counted."""
import csv
import json

from evical import leakage_audit as LA


def _tsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    return str(path)


DIS = [dict(disease_id="D1", split="train", hpo_terms="HP:1;HP:2;HP:3", title="Foo syndrome type 1"),
       dict(disease_id="D2", split="train", hpo_terms="HP:4;HP:5", title="Bar disease"),
       dict(disease_id="T1", split="test", hpo_terms="HP:1;HP:2;HP:9", title="Foo syndrome type 2"),
       dict(disease_id="T2", split="test", hpo_terms="HP:6", title="Baz anomaly")]
PAIRS = [dict(disease_id="D1", gene_id="G1", support_pmids="1"), dict(disease_id="D2", gene_id="G2", support_pmids="2"),
         dict(disease_id="T1", gene_id="G1", support_pmids="11"), dict(disease_id="T2", gene_id="G3", support_pmids="12;13")]
EV = [dict(kind="ppi", gene_id="G3", pmids="13"), dict(kind="mouse", gene_id="G1", pmids="99")]


def status(rep):
    return {c["id"]: c["status"] for c in rep["checks"]}


def test_clean_benchmark_passes_and_discloses(tmp_path):
    rep, strata = LA.audit(DIS, PAIRS, evidence=EV)
    assert rep["overall"] == "PASS (with disclosures)" and status(rep)["L1"] == "PASS"
    ev = {c["id"]: c["evidence"] for c in rep["checks"]}
    assert ev["L5"]["test_diseases_with_seen_gene"] == 1                       # T1 has G1, seen in D1
    assert ev["L6"]["test_diseases_same_family"] == 1                          # "foo syndrome" stem
    assert ev["L7"]["test_diseases_affected_by_kind"] == {"ppi": 1}            # G3 PPI record cites PMID 13
    s = {r["disease_id"]: r for r in strata}
    assert s["T1"]["nn_train"] == "D1" and s["T1"]["nn_cosine"] > 0 and s["T2"]["nn_cosine"] == 0
    rc = LA.main(["--diseases", _tsv(tmp_path / "d.tsv", DIS), "--pairs", _tsv(tmp_path / "p.tsv", PAIRS),
                  "--evidence", _tsv(tmp_path / "e.tsv", EV), "--out", str(tmp_path / "out")])
    assert rc == 0 and json.load(open(tmp_path / "out" / "LEAKAGE_AUDIT.json"))["overall"].startswith("PASS")
    assert (tmp_path / "out" / "test_strata.tsv").read_text().count("\n") == 3


def test_each_direct_leak_fails():
    leak = LA.audit(DIS, PAIRS, train_labels=[dict(disease_id="D1", gene_id="G1"), dict(disease_id="T1", gene_id="G1")])[0]
    assert status(leak)["L1"] == "FAIL" and leak["overall"] == "FAIL"
    dup = LA.audit(DIS + [dict(disease_id="T1", split="train", hpo_terms="HP:7", title="")], PAIRS)[0]
    assert status(dup)["L2"] == "FAIL"
    same = LA.audit(DIS + [dict(disease_id="T3", split="test", hpo_terms="HP:3;HP:2;HP:1", title="")], PAIRS)[0]
    assert status(same)["L3"] == "FAIL"
