"""Protocol P10b driver, development part: ECP-X candidates on Benchmark B development data only -> selection -> freeze.

python -m evical.p10_run --fw <fw> --out p10 --work p10_work --emb <dir with gene_esm.npz, hpo_sapbert.npz> \
       [--stages dev,select] [--mini]
Development data, query generators and folds are exactly P5's (p5_run): 5 grouped CV folds over train + validation
diseases with clean and simulated-noisy held-out queries, and the temporal development split (2019). Sealed-test
diseases and benchmark C are never used here. All candidates and ablations (ecpx.ALL_MODELS) are trained on one
shared feature pass per fold (seed 2022). The benchmark-C evaluation is a separate stage, run only after
FROZEN_ECPX.json exists.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import time
import traceback

import numpy as np

from . import ecp2, ecpx, q1_specs
from .gene_priors import GenePriors
from .p5_run import DEV_SEED, MARGIN, build, genes_by_disease, make_sims, temporal_dev_spec, with_aug, write_meta
from .q1_common import Status, done, log, save_arm
from .q1_data import RawStore


def raw_terms_of(store, spec):
    r = {d: list(store.hp_raw.get(d, ())) for d in store.diseases}
    r.update({e["id"]: list(e.get("raw") or e.get("terms") or ()) for e in spec.get("extra", [])})
    return r


def run_models(B, gp, raw, emb, hpo, out, names, seeds, device=None):
    want = {(m, s): f"{m}_s{s}" for m in names for s in seeds}
    if all(done(out, n) for n in want.values()):
        return
    t = time.time()
    ctx = ecpx.ContextX(B, gp, raw, os.path.join(emb, "gene_esm.npz"), os.path.join(emb, "hpo_sapbert.npz"), hpo, device)
    log(f"ContextX ready ({(time.time() - t) / 60:.1f} min)")
    TS = ecp2.training_sets(ctx, seeds, any(ecpx.ALL_MODELS[m]["aug"] for m in names))
    log(f"training rows ({(time.time() - t) / 60:.1f} min):", {s: (len(v[1]), v[3]) for s, v in TS.items()})
    models = {}
    for (m, s), n in want.items():
        if not done(out, n):
            X, y, q, n_real = TS[s]
            models[n] = (ecpx.fit(m, X, y, q, n_real, s), ecpx.ALL_MODELS[m]["cols"])
    del TS
    S = ecp2.score_multi(ctx, models, B.val_queries)
    for n, M in S.items():
        save_arm(out, n, M, B.val_queries, B.val_pos)


def dev_stage(store, hpo, gp, a, mini):
    year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
    splits = [(f"cv_fold{f}", s) for f, s in q1_specs.cv_specs(store)]
    tdev, tinfo = temporal_dev_spec(store, year)
    json.dump(tinfo, open(os.path.join(a.out, "TEMPORAL_DEV_INFO.json"), "w"), indent=1)
    splits.append(("temporal_dev2019", tdev))
    if mini:
        splits = splits[:1] + splits[-1:]
    for name, spec in splits:
        o = os.path.join(a.out, "dev", name)
        if os.path.exists(os.path.join(o, "DONE")):
            continue
        if not mini and (a.deadline - time.time()) / 60 < 75:
            raise TimeoutError(f"stopping before {name}: under 75 min left (resume from this output)")
        if name.startswith("cv"):
            eg = genes_by_disease(spec["eval_pairs"])
            sims, sp_, qs = make_sims(store, hpo, eg, seed=11)
            spec = dict(spec, extra=sims, eval_pairs=set(spec["eval_pairs"]) | set(sp_),
                        query_set={**{d: "dev_clean" for d in eg}, **qs})
        spec = with_aug(spec, store, hpo, mini)
        vname = f"p10_{name}" + ("_mini" if mini else "")
        B = build(store, a.work, vname, spec, mini)
        write_meta(store, B, o, {e["id"]: e["id"].split(":", 1)[1].rsplit(":", 1)[0] for e in spec.get("extra", [])})
        run_models(B, gp, raw_terms_of(store, spec), a.emb, hpo, o, list(ecpx.ALL_MODELS), (DEV_SEED,), a.device)
        open(os.path.join(o, "DONE"), "w").write("ok")
        shutil.rmtree(os.path.join(a.work, "variants", vname), ignore_errors=True)


def dev_table(out):
    """{model: {dev_clean, dev_noisy, temporal_dev, score}} from the development folders."""
    from .q1_common import load_arms
    comp = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in sorted(os.listdir(os.path.join(out, "dev"))):
        dd = os.path.join(out, "dev", d)
        qm = json.load(open(os.path.join(dd, "META_queries.json")))
        for arm, seeds in load_arms(dd).items():
            pq = next(iter(seeds.values()))
            if d.startswith("cv"):
                for part in ("dev_clean", "dev_noisy"):
                    comp[arm][part].append(float(np.mean([m["R@15"] for q, m in pq.items() if qm[str(q)]["query_set"] == part])))
            else:
                comp[arm]["temporal_dev"].append(float(np.mean([m["R@15"] for m in pq.values()])))
    table = {}
    for arm, c in comp.items():
        parts = {k: float(np.mean(v)) for k, v in c.items()}
        table[arm] = dict(parts, score=float(np.mean([parts.get(k, np.nan) for k in ("dev_clean", "dev_noisy", "temporal_dev")])))
    return table


def select(out):
    """Rule of configs/protocol_P10b_ecpx.json: highest score among X1-X5; adopt if score >= X0 + 0.005 and
    temporal_dev >= X0 - 0.005; ties -> fewer feature groups (candidate order X1..X3 < X4 < X5 by groups, then order)."""
    table = dev_table(out)
    base = table["X0"]
    order = ["X1", "X2", "X3", "X4", "X5"]
    ngroups = {"X1": 1, "X2": 1, "X3": 1, "X4": 3, "X5": 3}
    sc = lambda c: round(table[c]["score"], 6) if c in table and np.isfinite(table[c]["score"]) else -1.0
    best = max(order, key=lambda c: (sc(c), -ngroups[c], -order.index(c)))
    ok = table[best]["score"] >= base["score"] + MARGIN and table[best].get("temporal_dev", 0) >= base.get("temporal_dev", 0) - MARGIN
    chosen = best if ok else None
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rule="max mean dev R@15 over X1-X5; adopt if >= X0 + 0.005 and "
               "temporal-dev >= X0 - 0.005; ties -> fewer feature groups", table=table, best=best, adopted=chosen,
               config=ecpx.ALL_MODELS[chosen] if chosen else None,
               features=[ecpx.ALL_X[i] for i in ecpx.ALL_MODELS[chosen]["cols"]] if chosen else None,
               ablation={k: v for k, v in table.items() if "_no" in k},
               note="frozen BEFORE any benchmark-C evaluation; benchmark C and the sealed test were never used for this choice")
    json.dump(rec, open(os.path.join(out, "SELECTION_X.json"), "w"), indent=1)
    json.dump(dict(candidate=chosen, frozen=rec["time"], config=rec["config"]), open(os.path.join(out, "FROZEN_ECPX.json"), "w"), indent=1)
    log("SELECTION_X:", json.dumps({k: round(v["score"], 4) for k, v in table.items()}), "->", chosen)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--emb", required=True); ap.add_argument("--stages", default="dev,select")
    ap.add_argument("--device", default=None); ap.add_argument("--mini", action="store_true")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    for f in ("pmid_years.json", "hp.obo"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    gpri = os.path.join("p9_inputs", "gene_priors")
    if os.path.isdir(gpri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        from .p9_run import copy_gene_priors
        copy_gene_priors(gpri, os.path.join(a.work, "gene_priors"))
    st = Status(os.path.join(a.out, "STATUS.json"))
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    gp = GenePriors(store, a.work, hpo)
    for stage in a.stages.split(","):
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        log(f"===== P10 stage {stage} =====")
        t = time.time()
        try:
            if stage == "dev":
                dev_stage(store, hpo, gp, a, a.mini)
            elif stage == "select":
                if st.get("dev") != "done":
                    raise RuntimeError("development not complete; selection not run")
                select(a.out)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P10 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
