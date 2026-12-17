"""Protocol P13 (configs/protocol_P13_ecp_exploratory.json): the frozen final ECP (ECP-X, candidate X4) on the three
sets that P10b pre-specified as exploratory: the Benchmark B sealed test, the temporal set and the P9 patients.

python -m evical.p13_run --fw <fw> --out p13 --work p13_work --emb <embeddings dir> --frozen <FROZEN_ECPX.json>
       --pp_main <zip> --rarebench <zip> [--settings sealed,temporal,patients] [--device cpu] [--mini]
Per setting: the archived specification (P5 eval for sealed and temporal, P9 for the patients) with its noise-augmented
copies; first ECP-GB (C3) is recomputed as an integrity control against its archived result, then ECP-X is scored with
its frozen recipe. Nothing is trained on evaluation queries, nothing is selected.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback

from . import q1_specs
from .p5_run import build, run_candidates, with_aug, write_meta
from .q1_common import Status, log
from .q1_data import RawStore

SEEDS = (2022, 2023, 2024)
SETTINGS = ("sealed", "temporal", "patients")
C3, X = "C3_genebio_aug_rank", "X4"


def setting_spec(name, store, work, a):
    """(spec, query id -> disease map, info) of one setting, built exactly as the archived run built it."""
    if name == "sealed":
        return q1_specs.sealed_spec(store), {}, {}
    if name == "temporal":
        year, _ = q1_specs.pmid_years(store, os.path.join(work, "pmid_years.json"), fetch=False)
        spec, info = q1_specs.temporal_spec(store, year, T=2021)
        return spec, {}, info
    if name == "patients":
        from .p9_run import patients_ext_spec
        spec, info = patients_ext_spec(store, work, a.pp_main, a.rarebench, a.mini)
        return spec, {e["id"]: e["disease"] for e in spec["extra"]}, info
    raise ValueError(name)


def prepare_work(work):
    """The archived input files (P4 PMID years, hp.obo, phenopackets; P5 gene priors), as P9 and the P10 final run."""
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(work, f)):
                shutil.copy(src, os.path.join(work, f))
    gpri = os.path.join("p9_inputs", "gene_priors")
    if os.path.isdir(gpri) and not os.path.isdir(os.path.join(work, "gene_priors")):
        from .p9_run import copy_gene_priors
        copy_gene_priors(gpri, os.path.join(work, "gene_priors"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fw", "out", "work", "emb", "frozen", "pp_main", "rarebench"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--settings", default=",".join(SETTINGS)); ap.add_argument("--device", default="cpu")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args(argv)
    fz = json.load(open(a.frozen))
    assert fz.get("candidate") == X, "P13 evaluates the frozen ECP-X candidate X4 only"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    shutil.copy(a.frozen, os.path.join(a.out, "FROZEN_ECPX_used.json"))
    prepare_work(a.work)
    from . import p5_run as _p5, p10_run as _p10
    from .p7_run import save_both
    for m in (_p5, _p10):                                            # every arm also writes tie-aware AP / MRR
        m.save_arm = save_both
    from .gene_priors import GenePriors
    st = Status(os.path.join(a.out, "STATUS.json"))
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    gp = GenePriors(store, a.work, hpo)
    seeds = SEEDS[:1] if a.mini else SEEDS
    tag = "_mini" if a.mini else ""
    for name in a.settings.split(","):
        for stage, arm in ((f"{name}_c3_check", C3), (f"{name}_ecpx", X)):
            if st.get(stage) == "done":
                log("skip (done):", stage); continue
            if not a.mini and (a.deadline - time.time()) / 60 < 30:
                st.set(stage, "skipped_time"); continue
            log(f"===== P13 stage {stage} =====")
            t = time.time()
            try:
                spec, emap, info = setting_spec(name, store, a.work, a)
                spec = with_aug(spec, store, hpo, a.mini)
                o = os.path.join(a.out, name)
                os.makedirs(o, exist_ok=True)
                json.dump(info, open(os.path.join(o, "SETTING_INFO.json"), "w"), indent=1, default=str)
                B = build(store, a.work, f"p13_{name}{tag}", spec, a.mini)
                write_meta(store, B, o, emap)
                if arm == C3:
                    run_candidates(B, gp, o, [C3], seeds, tag="")
                else:
                    _p10.run_models(B, gp, _p10.raw_terms_of(store, spec), a.emb, hpo, o, [X], seeds, a.device)
                st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P13 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
