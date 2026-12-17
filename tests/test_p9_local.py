"""p9_local on a small synthetic result tree: patient-id alignment, pooled sets, contrasts, P4 reproducibility."""
import json
import os

import pytest

from evical import p9_local


def _arm(d, arm, seed, per):
    name = f"{arm}_s{seed}" if seed is not None else arm
    json.dump(dict(name=name, arm=arm, seed=seed, n=len(per), mean={}, per_query={str(q): {"R@15": v} for q, v in per.items()}),
              open(os.path.join(d, name + ".json"), "w"))


def _meta(d, rows):
    json.dump({str(q): dict(disease=dis, query_id=pid, query_set=qs, group=g, genes=[]) for q, (pid, dis, qs, g) in rows.items()},
              open(os.path.join(d, "META_queries.json"), "w"))


def test_p9_local_synthetic(tmp_path):
    p9 = tmp_path / "p9" / "patients_ext"; p9.mkdir(parents=True)
    p4 = tmp_path / "runs" / "P5_ECPv2" / "q1" / "patients"; p4.mkdir(parents=True)
    # P9: indices differ from P4 on purpose, so alignment must go through the patient id
    rows = {10: ("PATIENT:0", "D1", "pp_test_old", "g1"), 11: ("PATIENT:1", "D2", "pp_test_old", "g2"),
            12: ("PATIENT:2", "D3", "pp_test_new", "g3"), 13: ("PATIENT:3", "D4", "rb_HMS_test", "g4"),
            14: ("PATIENT:4", "D5", "pp_val_old", "g5")}
    _meta(p9, rows)
    _arm(p9, "ECP-GBDT", 2022, {10: 1, 11: 1, 12: 1, 13: 0, 14: 1})
    _arm(p9, "ECP-GBDT", 2023, {10: 1, 11: 0, 12: 1, 13: 0, 14: 1})
    _arm(p9, "MiGCN-ID", 2022, {10: 0, 11: 0, 12: 1, 13: 0, 14: 0})
    _arm(p9, "Cardigan", 2022, {10: 1, 11: 1, 12: 0, 13: 0, 14: 1})
    _arm(p9, "RWR", None, {10: 0, 11: 0, 12: 0, 13: 0, 14: 0})
    # P4: PATIENT:0 same disease, PATIENT:1 a different disease (must be excluded from the check)
    _meta(p4, {3953: ("PATIENT:0", "D1", "patient_test", "g1"), 3954: ("PATIENT:1", "DX", "patient_test", "g2")})
    _arm(p4, "ECP-GBDT", 2022, {3953: 1, 3954: 1})
    _arm(p4, "ECP-GBDT", 2023, {3953: 1, 3954: 1})
    _arm(p4, "MiGCN-ID", 2022, {3953: 1, 3954: 0})
    out = tmp_path / "out"
    p9_local.main(["--runs", str(tmp_path / "runs"), "--p9", str(tmp_path / "p9"), "--out", str(out), "--perm", "200"])
    s = json.load(open(out / "SUMMARY_P9_local.json"))
    assert s["n_test_patients"] == 4 and s["n_val_patients"] == 1
    # ECP seed means on test: 1, .5, 1, 0 -> .625; MiGCN 0, 0, 1, 0 -> .25
    assert s["primary"]["n"] == 4 and s["primary"]["delta"] == pytest.approx(0.375)
    assert s["secondary_Cardigan"]["delta"] == pytest.approx(0.625 - 0.5)
    assert s["secondary_RWR"]["delta"] == pytest.approx(0.625)
    assert s["secondary_RWR"]["holm"] >= s["secondary_RWR"]["p"]
    rep = {r["method"]: r for r in s["reproducibility"]["rows"]}
    assert s["reproducibility"]["same_id_and_disease"] == 1 and s["reproducibility"]["pp_test_old"] == 2
    assert rep["ECP (v1)"]["n"] == 1 and rep["ECP (v1)"]["identical"] == "1.000"
    assert rep["MiGCN"]["max_abs"] == "1.0000"
    assert (out / "README_P9_local.md").exists() and (out / "table_by_source.md").exists()


def test_copy_gene_priors_restores_names(tmp_path):
    from evical.p9_run import copy_gene_priors
    src = tmp_path / "src"; src.mkdir()
    (src / "gtex.gct.gz.bin").write_bytes(b"\x1f\x8bdata"); (src / "lof.txt.bgz").write_bytes(b"x"); (src / "META.json").write_text("{}")
    copy_gene_priors(str(src), str(tmp_path / "dst"))
    assert sorted(os.listdir(tmp_path / "dst")) == ["META.json", "gtex.gct.gz", "lof.txt.bgz"]
    assert (tmp_path / "dst" / "gtex.gct.gz").read_bytes() == b"\x1f\x8bdata"
