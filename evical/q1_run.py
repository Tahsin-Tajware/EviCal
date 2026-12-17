"""Protocol P4 driver: runs every Q1-completion analysis in priority order with a time budget and resume.

python -m evical.q1_run --fw <final_workspace> --data data_gencc --out /kaggle/working/q1 \
       --stages all --deadline <unix time>          [--mini for the smoke test]
Each stage is independent: a failure is recorded in STATUS.json and the next stage runs.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from . import q1_audit, q1_sealed, q1_specs
from .q1_arms import run_baselines, run_ecp, run_migcn
from .q1_common import Status, done, log, save_arm
from .q1_data import GenCCv, RawStore, build_variant, same_as_dev
from .q1_external import Exomiser, Phen2Gene, score_queries

STAGES = ["env", "selftest", "audit", "sealed", "tools_sealed", "years", "temporal", "patients", "sens_pmid", "importance",
          "seeds", "cv", "report"]
EST_MIN = dict(env=1, selftest=5, audit=5, sealed=15, tools_sealed=60, years=35, temporal=70, patients=110, sens_pmid=45,
               importance=25, seeds=45, cv=150, report=5)
TOOL_NAMES = ["Phen2Gene", "Exomiser-mouse+ppi", "Exomiser-human+mouse+fish+ppi"]
TOOLS = {}


def get_tool(name):
    if name not in TOOLS:
        try:
            TOOLS[name] = Phen2Gene() if name == "Phen2Gene" else \
                Exomiser("mouse,ppi" if name == "Exomiser-mouse+ppi" else "human,mouse,fish,ppi")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            TOOLS[name] = e
    return TOOLS[name]


def run_tools(store, B, out, hp_of, limit=None, names=TOOL_NAMES):
    Q = B.val_queries[:limit] if limit else B.val_queries
    metap = os.path.join(out, "META_tools.json")
    meta = json.load(open(metap)) if os.path.exists(metap) else {}
    for name in names:
        if done(out, name):
            continue
        t = get_tool(name)
        if isinstance(t, Exception):
            meta[name] = dict(status="not run", reason=repr(t)[:500]); json.dump(meta, open(metap, "w"), indent=1)
            continue
        try:
            S, st = score_queries(t, [hp_of(int(q)) for q in Q], store, store.gidx, fallback_terms=store.proj)
            save_arm(out, name, S, Q, {int(q): B.val_pos[int(q)] for q in Q}, tool_info=st,
                     tool_version=getattr(t, "version", "exomiser-rest-prioritiser 14.0.0 / data 2406"))
            meta[name] = dict(status="ok", **{k: v for k, v in st.items() if k != "failures"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            meta[name] = dict(status="failed", reason=repr(e)[:500])
        json.dump(meta, open(metap, "w"), indent=1)


def variant(store, root, name, spec, mini, extra_info=None):
    d = os.path.join(root, "variants", name)
    if not os.path.exists(os.path.join(d, "dev.json")):
        if mini:
            spec = q1_specs.shrink(spec)
        build_variant(store, d, split_of=spec["split_of"], train_pairs=spec["train_pairs"], eval_pairs=spec["eval_pairs"],
                      extra=spec.get("extra", ()), ppi_filter=spec.get("ppi_filter"), mouse_filter=spec.get("mouse_filter"),
                      tag=name, query_set=spec.get("query_set"))
    B = GenCCv(d)
    if extra_info:
        json.dump(extra_info, open(os.path.join(d, "SPEC_INFO.json"), "w"), indent=1, default=str)
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600)
    ap.add_argument("--prev", default=None, help="B_TEST dir of the opening run (stored sealed-test scores)")
    ap.add_argument("--mini", action="store_true"); ap.add_argument("--work", default="/kaggle/working/q1_work")
    ap.add_argument("--force", default="", help="comma list of stages to re-enter although marked done "
                    "(arms that already have a result file are skipped inside the stage)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = STAGES if a.stages == "all" else a.stages.split(",")
    code_dir = os.getcwd()
    prev = a.prev or q1_sealed.find_prev_test()
    mini = a.mini
    seeds3 = (2022,) if mini else (2022, 2023, 2024)
    epochs = 2 if mini else 45
    lim = 3 if mini else None
    store = None
    for stage in stages:
        if st.get(stage) == "done" and stage not in a.force.split(","):
            log("skip (done):", stage); continue
        left = (a.deadline - time.time()) / 60
        if stage != "report" and left < EST_MIN[stage] and not mini:
            st.set(stage, "skipped_time", minutes_left=round(left)); log("skip (time):", stage); continue
        log(f"===== stage {stage} (time left {left:.0f} min) =====")
        t = time.time()
        try:
            if store is None and stage not in ("env", "report"):
                store = RawStore(a.fw)
            out = os.path.join(a.out, {"tools_sealed": "sealed", "seeds": "sealed_seeds"}.get(stage, stage))
            os.makedirs(out, exist_ok=True)
            if stage == "env":
                info = dict(python=sys.version, platform=platform.platform(), prev_test_dir=prev, mini=mini,
                            pip=subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines())
                try:
                    import torch
                    info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
                except Exception:  # noqa: BLE001
                    pass
                json.dump(info, open(os.path.join(out, "ENVIRONMENT.json"), "w"), indent=1)
            elif stage == "selftest":
                if not mini:
                    st.set(stage, "done", note="smoke only"); continue
                d = os.path.join(a.work, "variants", "identity_check")
                sp = q1_specs.sealed_spec(store)
                build_variant(store, d, split_of=sp["split_of"], train_pairs=sp["train_pairs"], eval_pairs=sp["eval_pairs"], tag="identity")
                ok = same_as_dev(d, a.data, len(store.diseases))
                json.dump(dict(builder_reproduces_frozen_dev_package=ok), open(os.path.join(out, "SELFTEST.json"), "w"))
                assert ok, "variant builder does not reproduce data_gencc/dev.npz"
                log("selftest: builder reproduces the frozen dev package exactly")
            elif stage == "audit":
                q1_audit.run(store, a.data, code_dir, prev, out)
            elif stage == "sealed":
                missing = q1_sealed.extended(store, a.data, prev, out, mini=mini)
                B, Q, pos = q1_sealed.sealed_B(store, a.data)
                q1_sealed.write_query_meta(store, B, out)
                if not mini:
                    q1_sealed.cards(store, a.data, out, out)
                log("missing sealed arms:", missing)
            elif stage == "tools_sealed":
                B, Q, pos = q1_sealed.sealed_B(store, a.data)
                dis = B.meta["diseases"]
                run_tools(store, B, out, lambda q: store.hp_raw.get(dis[q], []), limit=lim)
            elif stage == "years":
                year, info = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), cap_s=60 if mini else 1800)
                shutil.copy(os.path.join(a.work, "pmid_years.json"), os.path.join(out, "pmid_years.json"))
                json.dump(info, open(os.path.join(out, "PMID_YEARS_INFO.json"), "w"), indent=1)
            elif stage == "temporal":
                cache = os.path.join(a.work, "pmid_years.json")
                if not os.path.exists(cache) and os.path.exists(os.path.join(a.out, "years", "pmid_years.json")):
                    shutil.copy(os.path.join(a.out, "years", "pmid_years.json"), cache)   # identical temporal split on resume
                year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
                spec, info = q1_specs.temporal_spec(store, year, T=2021)
                json.dump(info, open(os.path.join(out, "META_temporal.json"), "w"), indent=1)
                B = variant(store, a.work, "temporal_T2021" + ("_mini" if mini else ""), spec, mini, info)
                q1_sealed.write_query_meta(store, B, out)
                run_baselines(B, out)
                run_ecp(B, out, seeds=seeds3)
                run_tools(store, B, out, lambda q: B.query_hp.get(q, []), limit=lim)
                run_migcn(B, out, seeds=seeds3, epochs=epochs)
            elif stage == "patients":
                spec, info = q1_specs.patient_spec(store, a.work, mini=mini)
                json.dump(info, open(os.path.join(out, "META_patients.json"), "w"), indent=1, default=str)
                B = variant(store, a.work, "patients" + ("_mini" if mini else ""), spec, mini, info)
                n_base = len(store.diseases)
                if not mini:
                    info["base_rows_identical_to_dev_package"] = same_as_dev(os.path.join(a.work, "variants", "patients"), a.data, n_base)
                    json.dump(info, open(os.path.join(out, "META_patients.json"), "w"), indent=1, default=str)
                    log("patients variant base rows identical to frozen dev package:", info["base_rows_identical_to_dev_package"])
                q1_sealed.write_query_meta(store, B, out, {e["id"]: e["disease"] for e in spec["extra"]})
                run_baselines(B, out)
                run_ecp(B, out, seeds=seeds3)
                run_tools(store, B, out, lambda q: B.query_hp.get(q, []), limit=lim)
                run_migcn(B, out, seeds=seeds3, epochs=epochs)
            elif stage == "sens_pmid":
                spec, info = q1_specs.sens_pmid_spec(store)
                json.dump(info, open(os.path.join(out, "META_sens_pmid.json"), "w"), indent=1)
                B = variant(store, a.work, "sens_pmid" + ("_mini" if mini else ""), spec, mini, info)
                q1_sealed.write_query_meta(store, B, out)
                run_baselines(B, out)
                run_ecp(B, out, seeds=seeds3, linear=True)
            elif stage == "importance":
                q1_sealed.importance(a.data, out, mini=mini)
            elif stage == "seeds":
                q1_sealed.extra_seeds(store, a.data, out, mini=mini)
            elif stage == "cv":
                for f, spec in q1_specs.cv_specs(store):
                    if mini and f > 0:
                        break
                    fo = os.path.join(out, f"fold{f}")
                    if os.path.exists(os.path.join(fo, "FOLD_DONE")):
                        continue
                    if not mini and (a.deadline - time.time()) / 60 < 30:
                        log("cv: stopping before fold", f, "(time)"); break
                    B = variant(store, a.work, f"cv_fold{f}" + ("_mini" if mini else ""), spec, mini)
                    q1_sealed.write_query_meta(store, B, fo)
                    run_baselines(B, fo)
                    run_ecp(B, fo, seeds=(2022,))
                    run_migcn(B, fo, seeds=(2022,), epochs=epochs)
                    open(os.path.join(fo, "FOLD_DONE"), "w").write("ok")
                    shutil.rmtree(os.path.join(a.work, "variants", f"cv_fold{f}"), ignore_errors=True)
            elif stage == "report":
                from . import q1_report
                q1_report.main(a.out, a.data, a.fw)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
