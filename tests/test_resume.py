"""Resume safety (second external review, 2026-10-14): done() must refuse every incomplete or damaged result,
including the reviewer's case (empty mean + NaN per-query value + corrupt npz), and accept complete ones,
with or without a completion receipt (archived runs predate receipts)."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import q1_common as C  # noqa: E402

N_GENES = 150
Q = [3, 7, 11, 20]


def _scores(seed=0):
    rng = np.random.default_rng(seed)
    S = rng.random((len(Q), N_GENES))
    pos = {q: [int(g) for g in rng.choice(N_GENES, 3, replace=False)] for q in Q}
    return S, pos


@pytest.fixture
def good(tmp_path):
    out = str(tmp_path / "arms")
    S, pos = _scores()
    C.save_arm(out, "ARM_s2022", S, Q, pos)
    return out


def _edit_json(out, name, fn):
    p = os.path.join(out, f"{name}.json")
    r = json.load(open(p))
    fn(r)
    json.dump(r, open(p, "w"))


def test_complete_result_accepted(good):
    assert C.done(good, "ARM_s2022")
    assert C.done(good, "ARM_s2022", expect_n=len(Q), expect_queries=Q, receipt=())
    assert not C.done(good, "missing_arm")


def test_reviewer_case_rejected(good):
    """Empty mean + NaN per-query value + corrupt npz: passed the 2026-10-13 version of done()."""
    def damage(r):
        r["mean"] = {}
        r["per_query"]["3"]["R@15"] = float("nan")
    _edit_json(good, "ARM_s2022", damage)
    open(os.path.join(good, "ARM_s2022_top100.npz"), "wb").write(b"not a zip file")
    assert not C.done(good, "ARM_s2022")


@pytest.mark.parametrize("damage, reason", [
    (lambda r: r.update(mean={}), "mean metrics"),
    (lambda r: r["mean"].pop("MAP"), "mean metrics"),
    (lambda r: r["mean"].update({"R@15": float("inf")}), "mean metrics"),
    (lambda r: r["per_query"]["7"].update({"MRR": float("nan")}), "per-query"),
    (lambda r: r["per_query"]["7"].pop("AUROC"), "per-query"),
    (lambda r: r["per_query"]["7"].update({"R@15": None}), "per-query"),
    (lambda r: r.update(per_query={}), "no per-query"),
    (lambda r: r.update(n=99), "number of queries"),
])
def test_each_damage_rejected(good, damage, reason):
    _edit_json(good, "ARM_s2022", damage)
    why = C.why_incomplete(good, "ARM_s2022")
    assert reason in why
    assert not C.done(good, "ARM_s2022")


def test_unreadable_json_rejected(good):
    open(os.path.join(good, "ARM_s2022.json"), "w").write('{"name": "ARM_s2022", "per_query": {')
    assert not C.done(good, "ARM_s2022")


def test_npz_problems_rejected(good, tmp_path):
    npz = os.path.join(good, "ARM_s2022_top100.npz")
    keep = str(tmp_path / "keep.npz")
    shutil.copy(npz, keep)
    os.remove(npz)                                                    # missing
    assert "top-100" in C.why_incomplete(good, "ARM_s2022")
    open(npz, "wb").write(open(keep, "rb").read()[:200])             # truncated
    assert "top-100" in C.why_incomplete(good, "ARM_s2022")
    np.savez_compressed(npz, queries=np.asarray(Q[:-1]), top=np.zeros((3, 100), np.int32))   # wrong queries
    assert "top-100" in C.why_incomplete(good, "ARM_s2022")
    np.savez_compressed(npz, other=np.zeros(3))                      # wrong content
    assert "top-100" in C.why_incomplete(good, "ARM_s2022")


def test_expected_queries_and_fingerprint(tmp_path):
    out = str(tmp_path / "arms")
    S, pos = _scores()
    C.save_arm(out, "ARM_s2022", S, Q, pos, config="abc")
    assert C.done(out, "ARM_s2022", expect_queries=list(reversed(Q)), expect={"config": "abc"})
    assert not C.done(out, "ARM_s2022", expect_queries=Q[:-1] + [99])
    assert not C.done(out, "ARM_s2022", expect_n=len(Q) + 1)
    assert not C.done(out, "ARM_s2022", expect={"config": "other"})


def test_receipt(good):
    # a valid edit after the receipt was written (e.g. a later partial overwrite) breaks the receipt
    _edit_json(good, "ARM_s2022", lambda r: r.update(note="changed"))
    assert "receipt" in C.why_incomplete(good, "ARM_s2022")
    # no receipt at all: accepted by default (archived runs), refused when a receipt is required
    shutil.rmtree(os.path.join(good, C.RECEIPTS))
    assert C.done(good, "ARM_s2022")
    assert not C.done(good, "ARM_s2022", receipt=())
    # a receipt that names extra files must cover them
    C.write_receipt(good, "ARM_s2022")
    assert not C.done(good, "ARM_s2022", receipt=("v2metrics/ARM_s2022.json",))
    os.makedirs(os.path.join(good, "v2metrics"))
    C.write_json_atomic(os.path.join(good, "v2metrics", "ARM_s2022.json"), {"n": 4})
    C.write_receipt(good, "ARM_s2022", ("v2metrics/ARM_s2022.json",))
    assert C.done(good, "ARM_s2022", receipt=("v2metrics/ARM_s2022.json",))
    os.remove(os.path.join(good, "v2metrics", "ARM_s2022.json"))     # crash after the receipt cannot happen, but
    assert not C.done(good, "ARM_s2022", receipt=("v2metrics/ARM_s2022.json",))   # deletion is caught anyway


def test_receipts_invisible_to_load_arms(good):
    assert set(C.load_arms(good)) == {"ARM"}
    assert not [f for f in os.listdir(good) if f.endswith(".tmp")]


def test_nonfinite_scores_still_raise(tmp_path):
    S, pos = _scores()
    S[1, 5] = np.nan
    with pytest.raises(ValueError):
        C.save_arm(str(tmp_path / "x"), "ARM_s2022", S, Q, pos)
    assert not C.done(str(tmp_path / "x"), "ARM_s2022")
