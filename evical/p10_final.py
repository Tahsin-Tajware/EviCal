"""Protocol P10b, final step: the one evaluation on the sealed benchmark C (configs/protocol_P10b_ecpx.json).

python -m evical.p10_final --fw <fw> --out p10c --work p10c_work --emb <embeddings dir> --frozen <FROZEN_ECPX.json>
       --benchC <dir with QUERIES_C.json, LABELS_C.json, SEAL.json> [--mini]
Written on 2026-10-17, before any development result of ECP-X existed. It refuses to run unless FROZEN_ECPX.json
exists and both benchmark-C files match the SHA-256 recorded in SEAL.json. Deployment setting (P10a): every model is
built from all Benchmark B associations (3,953 diseases) with its frozen recipe; benchmark-C diseases are evaluation
rows only. Arms: baselines, ECP v1, ECP-v2 (C3), ECP-X (frozen candidate, if adopted), Cardigan and IDLP (P8
settings; IDLP seed 2022 only, gamma = 0 makes the random start irrelevant), MiGCN (45 epochs). Contrasts are
computed locally (p10_local).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import traceback

from . import ecpx, q1_specs
from . import p8_baselines as P8
from .gene_priors import GenePriors
from .p10_run import raw_terms_of, run_models
from .p5_run import build, run_candidates, with_aug, write_meta
from .p7_run import complete, save_both
from .q1_common import Status, log
from .q1_data import RawStore

SEEDS = (2022, 2023, 2024)
CARDIGAN = dict(alpha=0.8, scale=(0.6, 0.2))
IDLP = dict(alpha=0.1, gamma=0.0)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_sealed(d):
    seal = json.load(open(os.path.join(d, "SEAL.json")))
    q, lab = os.path.join(d, "QUERIES_C.json"), os.path.join(d, "LABELS_C.json")
    assert sha(q) == seal["queries_sha256"] and sha(lab) == seal["labels_sha256"], "benchmark C files differ from SEAL.json"
    return json.load(open(q)), json.load(open(lab)), seal


def benchC_spec(store, queries, labels, mini=False):
    """Deployment spec: all Benchmark B associations train; benchmark-C diseases are evaluation rows."""
    if mini:
        queries = queries[:25]
    split = {d: "train" for d in store.diseases if store.pairs.get(d)}
    tp = {(d, g) for d in split for g in store.pairs[d]}
    extra, ep, qset = [], set(), {}
    for q in queries:
        extra.append(dict(id=q["id"], terms=q["terms"], raw=q["raw"], group="C:" + q["group"], split="validation"))
        ep |= {(q["id"], g) for g in labels["positives"][q["id"]]}
        qset[q["id"]] = "C_strict" if q["strict"] else "C_not_strict"
    return dict(split_of=split, train_pairs=tp, eval_pairs=ep, extra=extra, query_set=qset)


def run_cardigan_idlp(B, o, mini):
    Q = B.val_queries
    pos = {int(q): B.val_pos[int(q)] for q in Q}
    tie = P8.popularity_tie(B)
    if not complete(o, "Cardigan_s2022", Q):
        S = P8.cardigan_scores(B, Q, CARDIGAN["alpha"], CARDIGAN["scale"], tie=tie)
        save_both(o, "Cardigan_s2022", S, Q, pos, config=CARDIGAN); del S
    if not complete(o, "IDLP_s2022", Q):
        S, info = P8.idlp_scores(B, Q, IDLP["alpha"], IDLP["gamma"], 2022, max_ite=2 if mini else 20, tie=tie)
        if info["finite"]:
            save_both(o, "IDLP_s2022", S, Q, pos, config=dict(IDLP, seed=2022), idlp=info)
        else:
            os.makedirs(os.path.join(o, "failed"), exist_ok=True)
            json.dump(dict(name="IDLP_s2022", failed=info), open(os.path.join(o, "failed", "IDLP_s2022.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--emb", required=True); ap.add_argument("--frozen", required=True); ap.add_argument("--benchC", required=True)
    ap.add_argument("--device", default=None); ap.add_argument("--mini", action="store_true")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    fz = json.load(open(a.frozen))                                   # must exist: selection happened before this step
    shutil.copy(a.frozen, os.path.join(a.out, "FROZEN_ECPX_used.json"))
    queries, labels, seal = load_sealed(a.benchC)
    json.dump(dict(seal=seal, opened=time.strftime("%Y-%m-%d %H:%M:%S"), frozen=fz), open(os.path.join(a.out, "OPENED_C.json"), "w"), indent=1)
    for f in ("pmid_years.json", "hp.obo"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    gpri = os.path.join("p9_inputs", "gene_priors")
    if os.path.isdir(gpri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        from .p9_run import copy_gene_priors
        copy_gene_priors(gpri, os.path.join(a.work, "gene_priors"))
    from . import p10_run as _p10, p5_run as _p5, q1_arms
    for m in (q1_arms, _p5, _p10):                                   # every arm also writes tie-aware AP / MRR
        m.save_arm = save_both
    st = Status(os.path.join(a.out, "STATUS.json"))
    store = RawStore(a.fw)
    hpo = q1_specs.load_hpo(a.work)
    spec = with_aug(benchC_spec(store, queries, labels, a.mini), store, hpo, a.mini)
    seeds = SEEDS[:1] if a.mini else SEEDS
    o = os.path.join(a.out, "benchC")
    B = None
    for stage in ("baselines", "ecp", "ecpv2", "ecpx", "cardigan_idlp", "migcn"):
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        if not a.mini and (a.deadline - time.time()) / 60 < 30:
            st.set(stage, "skipped_time"); continue
        log(f"===== P10 final stage {stage} =====")
        t = time.time()
        try:
            if B is None:
                B = build(store, a.work, "p10_benchC" + ("_mini" if a.mini else ""), spec, a.mini)
                write_meta(store, B, o, {e["id"]: e["id"] for e in spec["extra"]})
            if stage == "baselines":
                from .q1_arms import run_baselines
                run_baselines(B, o)
            elif stage == "ecp":
                from .q1_arms import run_ecp
                run_ecp(B, o, seeds=seeds)
            elif stage == "ecpv2":
                run_candidates(B, GenePriors(store, a.work, hpo), o, ["C3_genebio_aug_rank"], seeds, tag="")
            elif stage == "ecpx":
                if fz.get("candidate"):
                    run_models(B, GenePriors(store, a.work, hpo), raw_terms_of(store, spec), a.emb, hpo, o,
                               [fz["candidate"]], seeds, a.device)
                else:
                    log("ECP-X not adopted (FROZEN_ECPX.json): nothing to score")
            elif stage == "cardigan_idlp":
                run_cardigan_idlp(B, o, a.mini)
            elif stage == "migcn":
                from .q1_arms import run_migcn
                run_migcn(B, o, seeds=seeds, epochs=2 if a.mini else 45)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P10 final STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
