"""Protocol P6 driver: (1) modern GNN baselines, (2) prospective GenCC check, (3) hyper-parameter sensitivity.

python -m evical.p6_run --fw <final_workspace> --data data_gencc --out /kaggle/working/p6 --q1 <q1 dir> \
       --p5 <p5 dir> --work /kaggle/working/p6_work [--mini]
No ECP / ECP-v2 setting is changed; every analysis is reported whatever its direction.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import shutil
import time
import traceback
import urllib.parse
import urllib.request

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import ecp, ecp2, gnn_baselines, q1_common, q1_specs
from .gene_priors import GenePriors
from .p5_run import build, run_candidates, with_aug, write_meta
from .q1_arms import run_baselines, run_ecp, run_migcn
from .q1_common import Status, done, log, save_arm
from .q1_data import GenCCv, RawStore
from .q1_external import download
from .q1_sealed import sealed_B

GENCC_NOW = "https://thegencc.org/download/action/submissions-export-csv?format=new"
HPOA = ["https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa",
        "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa"]
SEEDS = (2022, 2023, 2024)
GNN_ARCHS = ("LightGCN", "FeatSAGE")


# ------------------------------------------------------------------------------------------------ GNN baselines
def gnn_select(data_dir, out, mini):
    """Epoch selection on the benchmark-B validation split only (seed 2022)."""
    p = os.path.join(out, "GNN_EPOCHS.json")
    if os.path.exists(p):
        return json.load(open(p))
    from .gencc_data import GenCC
    from .metrics import evaluate
    B = GenCC(data_dir)
    res = {}
    for arch in GNN_ARCHS:
        f = lambda S: evaluate(S, B.val_queries, {}, B.val_pos)["mean"]["R@15"]
        _, curve = gnn_baselines.train(B, arch, 2022, 20 if mini else 400, eval_every=10, eval_fn=f)
        best = max(curve, key=lambda t: (round(t[1], 6), -t[0]))
        res[arch] = dict(epochs=best[0], val_R15=best[1], curve=curve)
        log(f"{arch}: selected {best[0]} epochs (validation R@15 {best[1]:.4f})")
    json.dump(res, open(p, "w"), indent=1)
    return res


def gnn_eval(B, out, epochs, seeds):
    for arch in GNN_ARCHS:
        for s in seeds:
            name = f"{arch}_s{s}"
            if not done(out, name):
                S, _ = gnn_baselines.train(B, arch, s, epochs[arch]["epochs"])
                save_arm(out, name, S, B.val_queries, B.val_pos, epochs=epochs[arch]["epochs"])


# ------------------------------------------------------------------------------------------------ prospective
def _pmids(text):
    return sorted({"PMID:" + m for m in re.findall(r"(?<!\d)(\d{5,9})(?!\d)", text or "")})


def _years(pmids):
    out = {}
    for s in range(0, len(pmids), 200):
        ids = [p[5:] for p in pmids[s:s + 200]]
        try:
            data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "json"}).encode()
            res = json.loads(urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                                                    data=data, timeout=60).read())["result"]
            for u in res.get("uids", []):
                d = res[u].get("sortpubdate") or res[u].get("pubdate") or ""
                if d[:4].isdigit():
                    out["PMID:" + u] = int(d[:4])
        except Exception as e:  # noqa: BLE001
            log("esummary failed:", repr(e)[:120])
        time.sleep(0.4)
    return out


def prospective_spec(store, work, hpo):
    snap = os.path.join(store.fw, "Phase4_Data_Gate", "raw", "gencc.csv")
    seen = set()
    with open(snap, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            seen.add((r["disease_curie"], r["gene_curie"]))
    now = download(GENCC_NOW, os.path.join(work, "gencc_now.csv"), 1_000_000)
    new, pm, dates = collections.defaultdict(set), collections.defaultdict(set), {}
    rows_now = 0
    with open(now, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows_now += 1
            d, g = r.get("disease_curie", ""), r.get("gene_curie", "")
            if r.get("classification_title") not in ("Definitive", "Strong") or not d.startswith("MONDO:"):
                continue
            if g not in store.gidx or (d, g) in seen:
                continue
            new[d].add(g); pm[(d, g)].update(_pmids(r.get("submitted_as_pmids", "")))
            dates[(d, g)] = max(dates.get((d, g), ""), r.get("submitted_as_date", "") or r.get("submitted_run_date", ""))
    years = _years(sorted({p for v in pm.values() for p in v}))
    # phenotypes: cohort diseases keep their snapshot profile; new diseases use the current HPO annotation file
    hpoa_terms = collections.defaultdict(set)
    if any(d not in store.didx for d in new):
        try:
            p = download(HPOA, os.path.join(work, "phenotype.hpoa"), 1_000_000)
            for line in open(p, encoding="utf-8"):
                if line.startswith("#") or line.startswith("database_id"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) > 10 and f[10] == "P" and f[2] != "NOT":
                    hpoa_terms[f[0]].add(f[3])
        except Exception as e:  # noqa: BLE001
            log("phenotype.hpoa unavailable:", repr(e)[:200])
    m2x = collections.defaultdict(set)
    for x, ms in q1_specs.omim_to_mondo(store).items():
        for m in ms:
            m2x[m].add(x)
    extra, eval_pairs, qset, excl, stats = [], set(), {}, {}, collections.Counter()
    for d in sorted(new):
        known = d in store.didx
        raw = store.hp_raw.get(d, []) if known else sorted({t for x in m2x.get(d, ()) for t in hpoa_terms.get(x, ())})
        terms, _ = q1_specs.project_terms(raw, store.proj, hpo)
        if not terms:
            stats["no_phenotype"] += 1; continue
        qid = f"PROSP:{d}"
        extra.append(dict(id=qid, terms=terms, raw=raw, group=store.group_of(d) if known else qid))
        for g in new[d]:
            eval_pairs.add((qid, g))
        recent = all((min([years.get(p, 9999) for p in pm[(d, g)]] or [9999]) >= 2024) for g in new[d])
        qset[qid] = ("known_disease" if known else "new_disease") + ("_recent" if recent else "")
        if known:
            excl[qid] = sorted(store.pairs.get(d, ()))
        stats[qset[qid]] += 1
    split = {d: "train" for d in store.diseases if store.pairs.get(d)}
    tp = {(d, g) for d in split for g in store.pairs[d]}
    info = dict(stats, gencc_now_rows=rows_now, new_pairs=sum(len(v) for v in new.values()), new_diseases=len(new),
                queries=len(extra), dated_pmids=len(years),
                note="deployment model: trained on ALL snapshot associations; snapshot evidence only; known genes of a "
                     "known disease are excluded from its candidate list; '_recent' = every new pair's earliest "
                     "publication is 2024 or later (after Exomiser data 2406 and Phen2Gene KB 2021)")
    return dict(split_of=split, train_pairs=tp, eval_pairs=eval_pairs, extra=extra, query_set=qset), info, excl


def run_prospective(store, a, gp, hpo, out, mini):
    spec, info, excl = prospective_spec(store, a.work, hpo)
    json.dump(info, open(os.path.join(out, "META_prospective.json"), "w"), indent=1)
    log("prospective:", json.dumps(info))
    if not spec["extra"]:
        log("no new evaluable GenCC associations since the snapshot; nothing to evaluate"); return
    spec = with_aug(spec, store, hpo, mini)
    B = build(store, a.work, "p6_prospective" + ("_mini" if mini else ""), spec, mini)
    dis = B.meta["diseases"]; didx = {d: i for i, d in enumerate(dis)}
    q1_common.EXCLUDE.clear()
    q1_common.EXCLUDE.update({didx[q]: [store.gidx[g] for g in gs] for q, gs in excl.items() if q in didx})
    write_meta(store, B, out, {e["id"]: e["id"][6:] for e in spec["extra"]})
    json.dump({str(k): v for k, v in q1_common.EXCLUDE.items()}, open(os.path.join(out, "EXCLUDED_KNOWN_GENES.json"), "w"))
    seeds = SEEDS[:1] if mini else SEEDS
    run_baselines(B, out)
    run_ecp(B, out, seeds=seeds, linear=False)
    fz = json.load(open(os.path.join(a.p5, "FROZEN_ECPv2.json")))
    if fz["candidate"] != "C0_v1":
        run_candidates(B, gp, out, [fz["candidate"]], seeds)
    run_migcn(B, out, seeds=seeds, epochs=2 if mini else 45)
    from .q1_run import run_tools
    run_tools(store, B, out, lambda q: B.query_hp.get(q, []), limit=3 if mini else None)
    q1_common.EXCLUDE.clear()


# ------------------------------------------------------------------------------------------------ sensitivity
V1_GRID = {"K": [10, 40], "n_neg": [100, 400], "max_iter": [150, 600], "learning_rate": [0.025, 0.1],
           "max_leaf_nodes": [15, 63], "min_samples_leaf": [20, 100]}
V2_GRID = {"n_estimators": [150, 600], "learning_rate": [0.025, 0.1], "num_leaves": [15, 63]}


def _score_multi_v1(ctx, models, Q, chunk=32):
    out = {k: np.zeros((len(Q), ctx.B.ng), np.float32) for k in models}
    for s in range(0, len(Q), chunk):
        F = ctx.features(Q[s:s + chunk], own_labels=False); n = F.shape[0]
        for k, m in models.items():
            out[k][s:s + n] = m.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(n, -1)
    return out


def sens_v1(B, out):
    names = ["v1_default"] + [f"v1_{k}={v}" for k, vs in V1_GRID.items() for v in vs]
    if all(done(out, n + "_s2022") for n in names):
        return
    ctx = ecp.Context(B)
    Q = B.val_queries
    X, y, _ = ecp.training_set(ctx, np.random.default_rng(2022))
    models = {"v1_default": HistGradientBoostingClassifier(random_state=2022, **ecp.GBDT).fit(X, y)}
    for k in ("max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf"):
        for v in V1_GRID[k]:
            models[f"v1_{k}={v}"] = HistGradientBoostingClassifier(random_state=2022, **dict(ecp.GBDT, **{k: v})).fit(X, y)
    for n, S in _score_multi_v1(ctx, models, Q).items():
        save_arm(out, n + "_s2022", S, Q, B.val_pos)
    for nn_ in V1_GRID["n_neg"]:
        X2, y2, _ = ecp.training_set(ctx, np.random.default_rng(2022), n_rand=nn_)
        m = HistGradientBoostingClassifier(random_state=2022, **ecp.GBDT).fit(X2, y2)
        save_arm(out, f"v1_n_neg={nn_}_s2022", _score_multi_v1(ctx, {"m": m}, Q)["m"], Q, B.val_pos)
    k0 = ecp.K
    for k in V1_GRID["K"]:
        ecp.K = k
        try:
            X3, y3, _ = ecp.training_set(ctx, np.random.default_rng(2022))
            m = HistGradientBoostingClassifier(random_state=2022, **ecp.GBDT).fit(X3, y3)
            save_arm(out, f"v1_K={k}_s2022", _score_multi_v1(ctx, {"m": m}, Q)["m"], Q, B.val_pos)
        finally:
            ecp.K = k0


def sens_v2(B, gp, out):
    names = ["v2_default"] + [f"v2_{k}={v}" for k, vs in V2_GRID.items() for v in vs]
    if all(done(out, n + "_s2022") for n in names):
        return
    import lightgbm as lgb
    ctx = ecp2.Context2(B, gp)
    X, y, q, n_real = ecp2.training_sets(ctx, (2022,), True)[2022]
    _, first, counts = np.unique(q, return_index=True, return_counts=True)
    grp = counts[np.argsort(first)]
    models = {}
    for n in names:
        kw = dict(ecp2.RANKER)
        if n != "v2_default":
            k, v = n[3:].split("="); kw[k] = type(kw[k])(float(v)) if k != "learning_rate" else float(v)
        models[n + "_s2022"] = (lgb.LGBMRanker(random_state=2022, **kw).fit(X, y, group=grp), list(range(X.shape[1])))
    for n, S in ecp2.score_multi(ctx, models, B.val_queries).items():
        save_arm(out, n, S, B.val_queries, B.val_pos)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--q1", required=True); ap.add_argument("--p5", required=True)
    ap.add_argument("--work", default="/kaggle/working/p6_work"); ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    pri = os.path.join(a.p5, "..", "p5_work", "gene_priors")
    if os.path.isdir(pri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        shutil.copytree(pri, os.path.join(a.work, "gene_priors"))       # identical priors files as P5
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = ["gnn_select", "gnn_eval", "prospective", "sens_v1", "sens_v2", "report"] if a.stages == "all" else a.stages.split(",")
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    gp = None
    mini = a.mini
    seeds = SEEDS[:1] if mini else SEEDS
    for stage in stages:
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        left = (a.deadline - time.time()) / 60
        if stage != "report" and left < 20 and not mini:
            st.set(stage, "skipped_time"); continue
        log(f"===== P6 stage {stage} (time left {left:.0f} min) =====")
        t = time.time()
        try:
            out = os.path.join(a.out, stage.replace("_select", "").replace("_eval", ""))
            os.makedirs(out, exist_ok=True)
            if stage == "gnn_select":
                gnn_select(a.data, out, mini)
            elif stage == "gnn_eval":
                ep = json.load(open(os.path.join(out, "GNN_EPOCHS.json")))
                if mini:
                    ep = {k: dict(v, epochs=2) for k, v in ep.items()}
                year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
                B, Q, pos = sealed_B(store, a.data)
                if mini:
                    B.val_queries = Q[:12]; B.val_pos = {int(x): pos[int(x)] for x in Q[:12]}
                o = os.path.join(out, "sealed"); os.makedirs(o, exist_ok=True)
                q1_common_meta(store, B, o)
                gnn_eval(B, o, ep, seeds)
                for name, spec, emap in (("temporal", q1_specs.temporal_spec(store, year, T=2021)[0], {}),
                                         ("patients",) + _patients(store, a.work, mini)):
                    Bv = build(store, a.work, f"p6_{name}" + ("_mini" if mini else ""), spec, mini)
                    o = os.path.join(out, name); os.makedirs(o, exist_ok=True)
                    write_meta(store, Bv, o, emap)
                    gnn_eval(Bv, o, ep, seeds)
            elif stage == "prospective":
                gp = gp or GenePriors(store, a.work, hpo)
                run_prospective(store, a, gp, hpo, out, mini)
            elif stage in ("sens_v1", "sens_v2"):
                if stage == "sens_v2":
                    gp = gp or GenePriors(store, a.work, hpo)
                for f, spec in q1_specs.cv_specs(store):
                    if mini and f > 0:
                        break
                    fo = os.path.join(out, f"fold{f}")
                    if os.path.exists(os.path.join(fo, "DONE")):
                        continue
                    if not mini and (a.deadline - time.time()) / 60 < 25:
                        log(stage, ": stopping before fold", f, "(time)"); break
                    os.makedirs(fo, exist_ok=True)
                    if stage == "sens_v2":
                        spec = with_aug(spec, store, hpo, mini)
                    B = build(store, a.work, f"p6_{stage}_fold{f}" + ("_mini" if mini else ""), spec, mini)
                    write_meta(store, B, fo)
                    sens_v1(B, fo) if stage == "sens_v1" else sens_v2(B, gp, fo)
                    open(os.path.join(fo, "DONE"), "w").write("ok")
                    shutil.rmtree(os.path.join(a.work, "variants", f"p6_{stage}_fold{f}" + ("_mini" if mini else "")), ignore_errors=True)
            elif stage == "report":
                from . import p6_report
                p6_report.main(a.out, a.q1, a.p5)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P6 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


def _patients(store, work, mini):
    spec, _ = q1_specs.patient_spec(store, work, mini=mini)
    return spec, {e["id"]: e["disease"] for e in spec["extra"]}


def q1_common_meta(store, B, out):
    from .q1_sealed import write_query_meta
    write_query_meta(store, B, out)


if __name__ == "__main__":
    main()
