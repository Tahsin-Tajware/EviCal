"""Protocol P15b, Kaggle run (configs/protocol_P15b_historical_current_profiles.json): P15's run (p15_run, unchanged)
with the P15b evaluation set (p15b_build, variant V3, NCBI dating of PMIDs missing from pmid_years.json).

python -m evical.p15b_run <p15_run arguments>   (use a work directory of its own, e.g. p15b_work)
The build must reproduce the 256 diseases of the count run; otherwise the run stops before any model is scored, so the
difference can be logged in INCIDENTS.md first (protocol expected_size).
"""
from __future__ import annotations

import types

from . import p15_build, p15_run, p15b_build

EXPECTED = 256


def _build(ns):
    seal = p15b_build.build(types.SimpleNamespace(**vars(ns), orphanet=None, variant="V3", ncbi=True))
    if seal["counts"]["P15_all"] != EXPECTED:
        raise RuntimeError(f"P15b build gave {seal['counts']['P15_all']} diseases, the count run {EXPECTED}: stop and log")
    return seal


def main():
    p15_build.build = _build                       # p15_run's prepare step calls p15_build.build(ns)
    p15_run.main()


if __name__ == "__main__":
    main()
