"""Protocol P13: the run refuses anything but the frozen X4, and the integrity control compares per query and seed."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import p13_local, p13_run  # noqa: E402


def test_run_refuses_other_candidates(tmp_path):
    fz = tmp_path / "FROZEN_ECPX.json"
    fz.write_text(json.dumps({"candidate": "X3"}))
    args = ["--fw", "x", "--out", str(tmp_path / "o"), "--work", str(tmp_path / "w"), "--emb", "x", "--frozen", str(fz),
            "--pp_main", "x", "--rarebench", "x"]
    with pytest.raises(AssertionError):
        p13_run.main(args)
    assert not (tmp_path / "o").exists()                 # refused before anything was written


def test_integrity_counts_identical_and_differences():
    old = {2022: {"a": {"R@15": 0.5}, "b": {"R@15": 0.0}, "c": {"R@15": 1.0}}}
    new = {2022: {"a": {"R@15": 0.5}, "b": {"R@15": 0.25}, "c": {"R@15": 1.0}, "d": {"R@15": 0.0}}}
    r = p13_local.integrity(new, old)[2022]
    assert r["n"] == 3 and r["n_new"] == 4 and r["n_old"] == 3
    assert r["identical"] == pytest.approx(2 / 3) and r["max_abs"] == pytest.approx(0.25)


def test_settings_cover_the_p10b_list():
    assert p13_run.SETTINGS == ("sealed", "temporal", "patients")
    assert set(p13_local.ARCHIVE) == set(p13_run.SETTINGS)
