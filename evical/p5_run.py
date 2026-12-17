"""Protocol P5 driver: ECP-v2 development on development data only -> internally pre-specified selection -> freeze ->
one evaluation on every P4 setting (second look, labelled) with paired comparison against frozen ECP-v1.

python -m evical.p5_run --fw <final_workspace> --data data_gencc --out /kaggle/working/p5 \
       --q1 /kaggle/working/q1 --work /kaggle/working/p5_work --deadline <unix time> [--mini]
Stages: priors -> dev (5 CV folds with clean + noisy held-out queries, temporal-dev 2019) -> select -> eval
(sealed, temporal_T2021, patients, sens_pmid) -> report. Development never touches sealed-test diseases.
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

from . import ecp2, q1_specs
from .gene_priors import GenePriors
from .q1_common import Status, done, log, save_arm
from .q1_data import GenCCv, RawStore, build_variant

DEV_SEED = 2022
EVAL_SEEDS = (2022, 2023, 2024)
MARGIN = 0.005


# ------------------------------------------------------------------------------------------------ query generators
def _pool(store):
    pool = sorted({t for d in store.diseases for t in store.hp_raw.get(d, ()) if t in store.proj})
    freq = collections.Counter(t for d in store.diseases for t in store.hp_raw.get(d, ()) if t in store.proj)
    w = np.array([freq[t] for t in pool], float)
    return pool, w / w.sum()


def make_aug(store, hpo, train_genes: dict, k=2, seed=7):
    """Generic training-time corruption: keep U(0.3, 0.9) of terms, parent replacement p = 0.2, Poisson(1) noise."""
    rng = np.random.default_rng(seed)
    pool, w = _pool(store)
    extra, pairs = [], []
    for d in sorted(train_genes):
        R = sorted(t for t in store.hp_raw.get(d, ()) if t in store.proj)
        if not R:
            continue
        for j in range(k):
            keep = list(rng.choice(R, max(1, int(round(rng.uniform(0.3, 0.9) * len(R)))), replace=False))
            out = []
            for t in keep:
                par = [p for p in (hpo.parents.get(t, []) if hpo else []) if p in store.proj]
                out.append(par[rng.integers(len(par))] if par and rng.random() < 0.2 else t)
            nn = rng.poisson(1.0)
            if nn:
                out += list(rng.choice(pool, nn, replace=False, p=w))
            aid = f"AUG:{d}:{j}"
            extra.append(dict(id=aid, terms=sorted(set(out)), raw=sorted(set(out)), group=store.group_of(d), split="aug"))
            pairs += [(aid, g) for g in train_genes[d]]
    return extra, pairs


def make_sims(store, hpo, eval_genes: dict, seed, k=2):
    """P4 patient simulator (50% of terms, parent replacement 0.3, 2 frequency-weighted noise terms)."""
    rng = np.random.default_rng(seed)
    pool, w = _pool(store)
    extra, pairs, qset = [], [], {}
    for d in sorted(eval_genes):
        R = sorted(t for t in store.hp_raw.get(d, ()) if t in store.proj)
        if not R:
            continue
        for j in range(k):
            keep = list(rng.choice(R, max(2, int(round(0.5 * len(R)))), replace=False)) if len(R) > 2 else list(R)
            out = []
            for t in keep:
                par = [p for p in (hpo.parents.get(t, []) if hpo else []) if p in store.proj]
                out.append(par[rng.integers(len(par))] if par and rng.random() < 0.3 else t)
            out = sorted(set(out + list(rng.choice(pool, 2, replace=False, p=w))))
            sid = f"DEVSIM:{d}:{j}"
            extra.append(dict(id=sid, terms=out, raw=out, group=store.group_of(d), split="validation"))
            pairs += [(sid, g) for g in eval_genes[d]]
            qset[sid] = "dev_noisy"
    return extra, pairs, qset


def genes_by_disease(pairs):
    g = collections.defaultdict(set)
    for d, x in pairs:
        g[d].add(x)
    return g


def with_aug(spec, store, hpo, mini=False):
    """Adds aug rows (corrupted copies of the spec's training diseases, labels = their TRAINING genes)."""
    tg = genes_by_disease(spec["train_pairs"])
    aug, ap = make_aug(store, hpo, tg)
    s = dict(spec)
    s["extra"] = list(spec.get("extra", [])) + aug          # evaluation rows first: indices match P4 variants
    s["aug_pairs"] = ap
    return s


def temporal_dev_spec(store, year, T=2019, T_end=2021):
    """Pseudo-prospective split INSIDE development diseases (train + validation; sealed-test diseases unused)."""
    dev = {d for d in store.diseases if store.split_of(d) in ("train", "validation")}
    py = {}
    for (d, g), pm in store.support_pmids.items():
        if d in dev:
            ys = [y for y in (year(p) for p in pm) if y]
            if ys:
                py[(d, g)] = min(ys)
    tp = {k for k, y in py.items() if y < T}
    td = {d for d, _ in tp}
    by = collections.defaultdict(list)
    for (d, g), y in py.items():
        by[d].append((g, y))
    und = {d for d in dev for g in store.pairs.get(d, ()) if (d, g) not in py}
    tg = {store.group_of(d) for d in td}
    ev = [d for d, v in by.items() if all(T <= y < T_end for _, y in v) and d not in td and d not in und
          and store.group_of(d) not in tg]
    split = {d: "train" for d in td}; split.update({d: "validation" for d in ev})
    keep = lambda p: (year(p) or 9999) < T
    return dict(split_of=split, train_pairs=tp, eval_pairs={(d, g) for d in ev for g, _ in by[d]},
                ppi_filter=(keep, False), mouse_filter=(keep, False)), \
        dict(T=T, T_end=T_end, train_pairs=len(tp), train_diseases=len(td), eval_diseases=len(ev))


# ------------------------------------------------------------------------------------------------ helpers
def build(store, work, name, spec, mini):
    d = os.path.join(work, "variants", name)
    if not os.path.exists(os.path.join(d, "dev.json")):
        if mini:
            aug = [e for e in spec.get("extra", []) if e.get("split") == "aug"]
            spec = q1_specs.shrink(dict(spec, extra=[e for e in spec.get("extra", []) if e.get("split") != "aug"]),
                                   n_train=700, n_eval=15)
            tr = {x for x, _ in spec["train_pairs"]}
            aug = [e for e in aug if e["id"][4:].rsplit(":", 1)[0] in tr]
            ids = {e["id"] for e in aug}
            spec["extra"] = list(spec.get("extra", [])) + aug
            spec["aug_pairs"] = [p for p in spec.get("aug_pairs", []) if p[0] in ids]
        build_variant(store, d, split_of=spec["split_of"], train_pairs=spec["train_pairs"], eval_pairs=spec["eval_pairs"],
                      extra=spec.get("extra", ()), ppi_filter=spec.get("ppi_filter"), mouse_filter=spec.get("mouse_filter"),
                      tag=name, query_set=spec.get("query_set"), aug_pairs=spec.get("aug_pairs", ()))
    return GenCCv(d)


def write_meta(store, B, out, extra_disease=None):
    from .q1_sealed import write_query_meta
    write_query_meta(store, B, out, extra_disease)


def run_candidates(B, gp, out, cands, seeds, tag=""):
    """Train every candidate for every seed on one shared feature pass; score the evaluation queries once."""
    names = {(c, s): f"{c}{tag}_s{s}" for c in cands for s in seeds}
    if all(done(out, n) for n in names.values()):
        return
    ctx = ecp2.Context2(B, gp)
    use_aug = any(ecp2.CANDIDATES[c]["aug"] for c in cands)
    t = time.time()
    TS = ecp2.training_sets(ctx, seeds, use_aug)
    log(f"training rows built ({(time.time() - t) / 60:.1f} min):", {s: (len(v[1]), v[3]) for s, v in TS.items()})
    models = {}
    for (c, s), n in names.items():
        if done(out, n):
            continue
        X, y, q, n_real = TS[s]
        try:
            models[n] = (ecp2.fit(c, X, y, q, n_real, s), ecp2.CANDIDATES[c]["cols"])
        except ImportError as e:
            log("candidate", c, "unavailable:", repr(e)); continue
    del TS
    if not models:
        return
    S = ecp2.score_multi(ctx, models, B.val_queries)
    for n, M in S.items():
        save_arm(out, n, M, B.val_queries, B.val_pos)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--q1", required=True)
    ap.add_argument("--work", default="/kaggle/working/p5_work"); ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 10 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    # reuse the exact P4 inputs (PMID years, hp.obo, phenopackets) so P5 queries match P4 queries
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        src = [p for p in (os.path.join(a.q1, "..", "q1_work", f), os.path.join(a.q1, "years", f), os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin"))
               if os.path.exists(p)]
        if src and not os.path.exists(os.path.join(a.work, f)):
            shutil.copy(src[0], os.path.join(a.work, f))
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = ["priors", "dev", "select", "eval", "report"] if a.stages == "all" else a.stages.split(",")
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    gp = None
    mini = a.mini
    seeds = (DEV_SEED,) if mini else EVAL_SEEDS
    for stage in stages:
        if st.get(stage) == "done":
            log("skip (done):", stage)
            if stage == "priors":
                gp = GenePriors(store, a.work, hpo)
            continue
        log(f"===== P5 stage {stage} (time left {(a.deadline - time.time()) / 60:.0f} min) =====")
        t = time.time()
        try:
            if gp is None and stage in ("priors", "dev", "eval"):
                gp = GenePriors(store, a.work, hpo)
            if stage == "priors":
                shutil.copy(os.path.join(a.work, "gene_priors", "PRIORS_META.json"), os.path.join(a.out, "PRIORS_META.json"))
            elif stage == "dev":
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
                    if name.startswith("cv"):
                        eg = genes_by_disease(spec["eval_pairs"])
                        sims, sp_, qs = make_sims(store, hpo, eg, seed=11)
                        spec = dict(spec, extra=sims, eval_pairs=set(spec["eval_pairs"]) | set(sp_),
                                    query_set={**{d: "dev_clean" for d in eg}, **qs})
                    spec = with_aug(spec, store, hpo, mini)
                    B = build(store, a.work, f"p5_{name}" + ("_mini" if mini else ""), spec, mini)
                    write_meta(store, B, o, {e["id"]: e["id"].split(":", 1)[1].rsplit(":", 1)[0] for e in spec.get("extra", [])})
                    run_candidates(B, gp, o, list(ecp2.CANDIDATES), (DEV_SEED,))
                    open(os.path.join(o, "DONE"), "w").write("ok")
                    shutil.rmtree(os.path.join(a.work, "variants", f"p5_{name}" + ("_mini" if mini else "")), ignore_errors=True)
            elif stage == "select":
                select(a.out)
            elif stage == "eval":
                fz = json.load(open(os.path.join(a.out, "FROZEN_ECPv2.json")))
                cand = fz["candidate"]
                if mini:
                    cand = "C3_genebio_aug_rank"           # smoke test exercises the most complex path
                if cand == "C0_v1":
                    log("selection kept v1: no ECP-v2 evaluation needed"); st.set(stage, "done", note="v1 retained"); continue
                year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
                settings = [("sealed", q1_specs.sealed_spec(store), {}),
                            ("temporal", q1_specs.temporal_spec(store, year, T=2021)[0], {}),
                            ("sens_pmid", q1_specs.sens_pmid_spec(store)[0], {})]
                pspec, pinfo = q1_specs.patient_spec(store, a.work, mini=mini)
                settings.append(("patients", pspec, {e["id"]: e["disease"] for e in pspec["extra"]}))
                for name, spec, emap in settings:
                    o = os.path.join(a.out, "eval", name)
                    if os.path.exists(os.path.join(o, "DONE")):
                        continue
                    if not mini and (a.deadline - time.time()) / 60 < 40:
                        log("eval: stopping before", name, "(time)"); break
                    spec = with_aug(spec, store, hpo, mini)
                    B = build(store, a.work, f"p5_eval_{name}" + ("_mini" if mini else ""), spec, mini)
                    write_meta(store, B, o, emap)
                    run_candidates(B, gp, o, [cand], seeds, tag="")
                    open(os.path.join(o, "DONE"), "w").write("ok")
                    shutil.rmtree(os.path.join(a.work, "variants", f"p5_eval_{name}" + ("_mini" if mini else "")), ignore_errors=True)
            elif stage == "report":
                from . import p5_report
                p5_report.main(a.out, a.q1)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P5 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


def select(out):
    """Internally pre-specified rule (configs/protocol_P5_v2.json): score = mean R@15 over [CV clean, CV noisy, temporal-dev];
    adopt the best candidate only if score >= C0 + 0.005 and temporal-dev >= C0 - 0.005; ties -> simpler."""
    from .q1_common import load_arms
    comp = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in sorted(os.listdir(os.path.join(out, "dev"))):
        dd = os.path.join(out, "dev", d)
        qm = json.load(open(os.path.join(dd, "META_queries.json")))
        arms = load_arms(dd)
        for arm, seeds in arms.items():
            pq = next(iter(seeds.values()))
            if d.startswith("cv"):
                for part in ("dev_clean", "dev_noisy"):
                    v = [m["R@15"] for q, m in pq.items() if qm[str(q)]["query_set"] == part]
                    comp[arm][part].append(float(np.mean(v)))
            else:
                comp[arm]["temporal_dev"].append(float(np.mean([m["R@15"] for m in pq.values()])))
    table = {}
    for arm, c in comp.items():
        parts = {k: float(np.mean(v)) for k, v in c.items()}
        table[arm] = dict(parts, score=float(np.mean([parts.get(k, np.nan) for k in ("dev_clean", "dev_noisy", "temporal_dev")])))
    base = table["C0_v1"]
    order = list(ecp2.CANDIDATES)
    sc = lambda c: table.get(c, {}).get("score", -1.0)
    best = max(order, key=lambda c: (round(sc(c), 6) if np.isfinite(sc(c)) else -1.0, -order.index(c)))
    ok = best != "C0_v1" and table[best]["score"] >= base["score"] + MARGIN and \
        table[best].get("temporal_dev", 0) >= base.get("temporal_dev", 0) - MARGIN
    chosen = best if ok else "C0_v1"
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rule="max mean dev R@15; adopt if >= C0 + 0.005 and "
               "temporal-dev >= C0 - 0.005", table=table, best=best, candidate=chosen,
               config=ecp2.CANDIDATES[chosen], features=[ecp2.ALL_FEATURES[i] for i in ecp2.CANDIDATES[chosen]["cols"]],
               note="frozen BEFORE any P5 evaluation run; evaluation sets were never used for this choice")
    json.dump(rec, open(os.path.join(out, "SELECTION.json"), "w"), indent=1)
    json.dump(dict(candidate=chosen, frozen=rec["time"], config=rec["config"]), open(os.path.join(out, "FROZEN_ECPv2.json"), "w"), indent=1)
    log("SELECTION:", json.dumps({k: round(v["score"], 4) for k, v in table.items()}), "->", chosen)


if __name__ == "__main__":
    main()
