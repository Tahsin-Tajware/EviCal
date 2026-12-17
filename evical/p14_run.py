"""Protocol P14 (configs/protocol_P14_case_studies.json), Kaggle part: rebuild the final ECP with seed 2022 in the
benchmark-C deployment setting (as P10 final) and in the temporal setting (as P13), score the case-study queries, check
them against the archived results, and explain them with the ranker's feature contributions.

python -m evical.p14_run --fw <fw> --out p14 --work p14_work --emb <emb dir> --frozen <FROZEN_ECPX.json>
       --benchC <sealed dir> --cases <CASES_P14_A.json> --archived <dir> [--device cpu] [--mini]
--archived holds the archived ECP seed-2022 results: benchC/X4_s2022{.json,_top100.npz} (P10 final) and
temporal/X4_s2022{.json,_top100.npz} (P13). Nothing is selected here except by the protocol's rules.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time
import traceback

import numpy as np

from . import ecp2, ecpx, q1_specs
from .q1_common import Status, log

SEED = 2022
X = "X4"
FAMILY = {  # the protocol's evidence families
    "neighbour transfer": ["ev_max", "ev_sum", "ev_cnt", "ev_pct", "s_max"],
    "network propagation": ["ev_ppi", "ev_ppi1", "ev_rwr", "ph_ppi", "bma_ppi", "log_ppi_deg"],
    "mouse phenotype match": ["ph", "ph_pct", "bma", "bma_pct", "has_mouse"],
    "gene biology": ["loeuf", "pli", "mis_z", "para_ev", "para_deg", "tissue_match", "expr_max"],
    "popularity prior": ["logpop"],
    "diffusion (stage 3)": ["diff08", "diff05", "diff_pct"],
    "protein-embedding neighbours (stage 3)": ["esm_ev", "esm_ph", "esm_has"],
    "semantic phenotype neighbours (stage 3)": ["sem_ev_max", "sem_ev_sum", "sem_smax"],
}
FAMILY_OF = {f: k for k, v in FAMILY.items() for f in v}


def hpo_names(path):
    names, cur = {}, None
    for line in open(path, encoding="utf-8"):
        if line.startswith("id: "):
            cur = line[4:].strip()
        elif line.startswith("name: ") and cur:
            names[cur] = line[6:].strip()
    return names


def recent_temporal(store, work, spec, since=2025):
    """Temporal evaluation diseases whose evaluation pairs were all first published in `since` or later."""
    year, _ = q1_specs.pmid_years(store, os.path.join(work, "pmid_years.json"), fetch=False)
    first = collections.defaultdict(list)
    for d, g in spec["eval_pairs"]:
        ys = [y for y in (year(p) for p in store.support_pmids.get((d, g), ())) if y]
        first[d].append(min(ys) if ys else None)
    return sorted(d for d, ys in first.items() if ys and all(y is not None and y >= since for y in ys)), \
        {d: ys for d, ys in first.items()}


def fit_seed(ctx):
    TS = ecp2.training_sets(ctx, (SEED,), True)
    Xm, y, q, n_real = TS[SEED]
    return ecpx.fit(X, Xm, y, q, n_real, SEED)


def archived(path):
    r = json.load(open(path + ".json"))["per_query"]
    z = np.load(path + "_top100.npz", allow_pickle=False)
    return r, {int(q): z["top"][i] for i, q in enumerate(z["queries"])}


def explain(ctx, model, store, B, qs, raw, titles, names, arch, n_top=10):
    """Per query: integrity against the archive, ranks, top genes, family contributions, nearest training diseases."""
    cols = ecpx.ALL_MODELS[X]["cols"]
    feats = [ecpx.ALL_X[c] for c in cols]
    F = ctx.features(np.asarray(qs, np.int64), own_labels=False)
    S = model.predict(F[:, :, cols].reshape(-1, len(cols))).reshape(len(qs), -1)
    booster = model.booster_
    genes, dis = B.meta["genes"], B.meta["diseases"]
    sym = lambda g: store.symbol.get(genes[g], genes[g])
    T = np.asarray(ctx.v1.T)
    Dx = B.tfidf(B.Df)
    df = collections.Counter(t for d in store.diseases for t in set(store.hp_raw.get(d, ())))
    n_b = len(store.diseases)
    arch_pq, arch_top = arch
    out = []
    for i, q in enumerate(qs):
        q = int(q)
        order = np.argsort(-S[i], kind="stable")
        rank = np.empty(B.ng, np.int64); rank[order] = np.arange(1, B.ng + 1)
        pos = sorted(int(g) for g in B.val_pos[q])
        r15 = float(np.mean([rank[g] <= 15 for g in pos]))
        a_r15 = arch_pq.get(str(q), {}).get("R@15")
        a_top = arch_top.get(q)
        integrity = dict(r15_recomputed=r15, r15_archived=a_r15, r15_equal=a_r15 is not None and abs(r15 - a_r15) < 1e-12,
                         top100_equal=a_top is not None and bool(np.array_equal(order[:100], a_top)))
        show = list(dict.fromkeys(pos + [int(g) for g in order[:3]]))
        C = booster.predict(F[i, show][:, cols], pred_contrib=True)
        contrib = []
        for k, g in enumerate(show):
            fam = collections.defaultdict(float)
            for j, f in enumerate(feats):
                fam[FAMILY_OF[f]] += float(C[k, j])
            big = sorted(range(len(feats)), key=lambda j: -abs(C[k, j]))[:5]
            contrib.append(dict(gene=sym(g), true=g in pos, rank=int(rank[g]), score=float(S[i, g]), bias=float(C[k, -1]),
                                families={f: round(v, 4) for f, v in sorted(fam.items(), key=lambda kv: -abs(kv[1]))},
                                top_features=[dict(feature=feats[j], value=float(F[i, g, cols[j]]), contribution=round(float(C[k, j]), 4))
                                              for j in big]))
        sim = (Dx[q] @ Dx[T].T).toarray().ravel()
        sem = ctx.Z[T] @ ctx.Z[q]
        pos_ids = {genes[g] for g in pos}

        def nearest(v):
            return [dict(disease=dis[T[t]], title=store.title.get(dis[T[t]], ""), similarity=round(float(v[t]), 4),
                         genes=[store.symbol.get(x, x) for x in sorted(store.pairs.get(dis[T[t]], ()))],
                         carries_true_gene=bool(pos_ids & set(store.pairs.get(dis[T[t]], ()))))
                    for t in np.argsort(-v)[:3]]
        terms = list(raw.get(dis[q], ()))
        ic = {t: math.log((n_b + 1) / (df.get(t, 0) + 1)) for t in terms}
        out.append(dict(query=dis[q], index=q, title=titles.get(dis[q], store.title.get(dis[q], "")), n_terms=len(terms),
                        top_terms=[dict(id=t, name=names.get(t, ""), ic=round(ic[t], 3)) for t in sorted(terms, key=lambda t: -ic[t])[:5]],
                        true_genes=[dict(gene=sym(g), hgnc=genes[g], index=g, rank=int(rank[g]),
                                         has_mouse=bool(ctx.has_mouse[g]), ppi_degree=int(round(math.exp(float(F[i, g, ecpx.ALL_X.index("log_ppi_deg")])) - 1)))
                                    for g in pos],
                        integrity=integrity, top10=[sym(int(g)) for g in order[:n_top]], contributions=contrib,
                        nearest_by_hpo_cosine=nearest(sim), nearest_by_semantic=nearest(sem)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fw", "out", "work", "emb", "frozen", "benchC", "cases", "archived"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args(argv)
    fz = json.load(open(a.frozen))
    assert fz.get("candidate") == X, "P14 explains the frozen ECP-X candidate X4 only"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    from .gene_priors import GenePriors
    from .p10_final import benchC_spec, load_sealed
    from .p10_run import raw_terms_of
    from .p13_run import prepare_work
    from .p5_run import build, with_aug
    from .q1_data import RawStore
    prepare_work(a.work)
    st = Status(os.path.join(a.out, "STATUS.json"))
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    names = hpo_names(os.path.join(a.work, "hp.obo"))
    gp = GenePriors(store, a.work, hpo)
    cases = json.load(open(a.cases))["cases"]
    tag = "_mini" if a.mini else ""
    for stage in ("benchC", "temporal"):
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        log(f"===== P14 stage {stage} =====")
        t = time.time()
        try:
            if stage == "benchC":
                queries, labels, _ = load_sealed(a.benchC)
                want = [c["id"] for c in cases]
                if a.mini:                                            # smoke: a few queries only (never used for results)
                    queries = queries[:25]
                titles = {q["id"]: q.get("name", "") for q in queries}
                spec = with_aug(benchC_spec(store, queries, labels, False), store, hpo, a.mini)
                B = build(store, a.work, "p10_benchC" + tag, spec, a.mini)
                arch = archived(os.path.join(a.archived, "benchC", "X4_s2022"))
                info = {}
            else:
                spec, _ = q1_specs.temporal_spec(store, q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)[0], T=2021)
                want, years = recent_temporal(store, a.work, spec)
                spec = with_aug(spec, store, hpo, a.mini)
                B = build(store, a.work, "p13_temporal" + tag, spec, a.mini)
                titles = {}
                arch = archived(os.path.join(a.archived, "temporal", "X4_s2022"))
                info = dict(rule="all evaluation pairs first published in 2025 or later", selected=want,
                            first_years={d: years.get(d) for d in want})
            if a.mini:                                                # smoke: the first two evaluation queries of the small variant
                want = [B.meta["diseases"][int(q)] for q in B.val_queries[:2]]
            idx = {d: i for i, d in enumerate(B.meta["diseases"])}
            qs = [idx[d] for d in want if d in idx]
            raw = raw_terms_of(store, spec)
            ctx = ecpx.ContextX(B, gp, raw, os.path.join(a.emb, "gene_esm.npz"), os.path.join(a.emb, "hpo_sapbert.npz"), hpo, a.device)
            model = fit_seed(ctx)
            res = explain(ctx, model, store, B, qs, raw, titles, names, arch)
            json.dump(dict(stage=stage, info=info, cases=res), open(os.path.join(a.out, f"CASES_{stage}.json"), "w"), indent=1)
            bad = [r["query"] for r in res if not (r["integrity"]["r15_equal"] and r["integrity"]["top100_equal"])]
            log(f"{stage}: {len(res)} cases explained; integrity failures: {bad}")
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1), integrity_failures=len(bad))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P14 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
