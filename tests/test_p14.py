"""Protocol P14: the case draw follows the rule, the evidence families cover every ECP feature once, helpers parse."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import ecpx, p14_local, p14_run, p14_select  # noqa: E402


def test_families_cover_every_feature_once():
    feats = [f for v in p14_run.FAMILY.values() for f in v]
    assert len(feats) == len(set(feats)) and set(feats) == set(ecpx.ALL_X)


def test_draw_respects_strata_and_is_deterministic():
    pool = [f"D{i:03d}" for i in range(60)]
    rank = {d: [1, 40, None][i % 3] for i, d in enumerate(pool)}
    novel = {d for i, d in enumerate(pool) if i % 5 == 0}
    c1, sizes = p14_select.draw(pool, rank, novel)
    c2, _ = p14_select.draw(pool, rank, novel)
    assert c1 == c2 and sizes == {"success": 20, "near_miss": 20, "failure": 20}
    for d, s, role in c1:
        assert p14_select.stratum(rank[d]) == s
        if role == "novel_gene":
            assert d in novel
    assert len({d for d, _, _ in c1}) == len(c1) == 11


def test_ranks_in_top_lists():
    top = np.array([[5, 7, 9], [1, 2, 3]])
    r = p14_select.ranks(["a", "b"], {"a": ["G9"], "b": ["G8"]}, {"a": 0, "b": 1}, top, {"G9": 9, "G8": 8})
    assert r == {"a": 3, "b": None}
    assert p14_local.rank_in(np.array([4, 5]), 5) == 2 and p14_local.rank_in(None, 5) is None


def test_hpo_names(tmp_path):
    p = tmp_path / "hp.obo"
    p.write_text("[Term]\nid: HP:0000001\nname: All\n\n[Term]\nid: HP:0000118\nname: Phenotypic abnormality\n")
    assert p14_run.hpo_names(str(p)) == {"HP:0000001": "All", "HP:0000118": "Phenotypic abnormality"}


def test_run_refuses_other_candidates(tmp_path):
    fz = tmp_path / "FROZEN_ECPX.json"
    fz.write_text(json.dumps({"candidate": "X3"}))
    args = ["--fw", "x", "--out", str(tmp_path / "o"), "--work", str(tmp_path / "w"), "--emb", "x", "--frozen", str(fz),
            "--benchC", "x", "--cases", "x", "--archived", "x"]
    with pytest.raises(AssertionError):
        p14_run.main(args)
