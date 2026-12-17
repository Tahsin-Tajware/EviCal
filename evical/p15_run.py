"""Protocol P15, Kaggle run: download the 2019 sources, build the 2019 workspace and the sealed set, then the one
historical evaluation (configs/protocol_P15_historical.json, frozen 2026-10-20 12:12 +06).

python -m evical.p15_run --pkg <package code dir> --fw <current final workspace> --out p15 --work p15_work [--mini]
Steps (each resumable): fetch (four approved files, SHA-256 checked against the inspection), dump (Exomiser H2 tables to
CSV), build (p15_build: fw2019 + sealed), sapbert (2019 HPO term names, SapBERT revision of P10), evaluate. Deployment
as benchmark C: every model is built from all 2019 training diseases with its frozen recipe; P15 diseases are evaluation
rows only. Arms: baselines, ECP-core, ECP-GB (C3), ECP (X4, FROZEN_ECPX.json), Cardigan (P8 setting), MiGCN (45 epochs);
IDLP and INDIGENA are not run (protocol). Contrasts are computed locally (p15_local).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
import types
import urllib.request
import zipfile

from . import p15_build, q1_specs
from . import p8_baselines as P8
from .gene_priors import GenePriors
from .p10_run import raw_terms_of, run_models
from .p5_run import build, run_candidates, with_aug, write_meta
from .p7_run import complete, save_both
from .q1_common import Status, log
from .q1_data import RawStore

SEEDS = (2022, 2023, 2024)
CARDIGAN = dict(alpha=0.8, scale=(0.6, 0.2))
SOURCES = {   # protocol P15 knowledge_state_2019; hashes recorded by the inspection runs before the freeze
    "exomiser": ("https://data.monarchinitiative.org/exomiser/data/1909_phenotype.zip",
                 "3dbd9f85360e5757bbcbca323a65748633e5e4cb2018e1cd3ca48d91c3776367"),
    "hp_obo": ("https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/v2019-09-06/hp.obo",
               "128ceb286df38adf37d631ca765d392e50b1830049306a9d369619eade18debb"),
    "biogrid": ("https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-3.5.176/BIOGRID-ALL-3.5.176.tab2.zip",
                "5baf77d56d4871236c5c166f675e210fb42d40ebf543cb7b5a32614656289d79"),
    "h2": ("https://repo1.maven.org/maven2/com/h2database/h2/1.4.199/h2-1.4.199.jar",
           "3125a16743bc6b4cfbb61abba783203f1fb68230aa0fdc97898f796f99a5d42e"),
}
SAP, SAP_REV = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "090663c3ae57bf35ffe4d0d468a2a88d03051a4d"


def fetch(dl):
    os.makedirs(dl, exist_ok=True)
    got = {}
    for k, (url, want) in SOURCES.items():
        p = os.path.join(dl, os.path.basename(url))
        if not (os.path.exists(p) and p15_build.sha(p) == want):
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research; P15)"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(p, "wb") as fh:
                        shutil.copyfileobj(r, fh, 1 << 22)
                    break
                except Exception as e:  # noqa: BLE001
                    log("download failed", k, attempt, repr(e)[:200])
                    if attempt == 2:
                        raise
                    time.sleep(15)
        h = p15_build.sha(p)
        if h != want:
            raise RuntimeError(f"{k}: SHA-256 {h} differs from the inspected file {want}")
        got[k] = p
    return got


def ensure_java():
    if shutil.which("java") is None:
        subprocess.run(["bash", "-c", "apt-get update -qq && (apt-get install -y -qq openjdk-17-jre-headless || "
                                      "apt-get install -y -qq openjdk-21-jre-headless)"], check=True)
    v = subprocess.run(["java", "-version"], capture_output=True, text=True)
    return (v.stderr or v.stdout).strip().splitlines()[0]


def sapbert_2019(hp_obo, out_dir):
    """SapBERT embeddings of the 2019 HPO term names (embed_x's text model, tokenizer settings and revision)."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    from .embed_x import hpo_names, text_embed
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = hpo_names(hp_obo)
    ids = sorted(names)
    tok = AutoTokenizer.from_pretrained(SAP, revision=SAP_REV)
    model = AutoModel.from_pretrained(SAP, revision=SAP_REV).to(dev).eval()
    T = text_embed([names[i] for i in ids], model, tok, dev)
    np.savez_compressed(os.path.join(out_dir, "hpo_sapbert.npz"), ids=np.array(ids), emb=T.astype(np.float16))
    return dict(device=dev, hpo_terms=len(ids), sap=SAP, sap_rev=SAP_REV, torch=torch.__version__)


def load_sealed(d):
    seal = json.load(open(os.path.join(d, "SEAL.json")))
    q, lab = os.path.join(d, "QUERIES_P15.json"), os.path.join(d, "LABELS_P15.json")
    assert p15_build.sha(q) == seal["queries_sha256"] and p15_build.sha(lab) == seal["labels_sha256"], "P15 files differ from SEAL.json"
    return json.load(open(q)), json.load(open(lab)), seal


def p15_spec(store, queries, labels, mini=False):
    """Deployment spec: all 2019 training associations train; P15 diseases are evaluation rows."""
    if mini:
        queries = queries[:25]
    split = {d: "train" for d in store.diseases if store.pairs.get(d)}
    tp = {(d, g) for d in split for g in store.pairs[d]}
    extra, ep, qset = [], set(), {}
    for q in queries:
        assert q["id"] not in store.didx, "an evaluation disease is a training disease"
        extra.append(dict(id=q["id"], terms=q["terms"], raw=q["raw"], group="P15:" + q["group"], split="validation"))
        ep |= {(q["id"], g) for g in labels["positives"][q["id"]]}
        qset[q["id"]] = "P15_strict" if q["strict"] else "P15_not_strict"
    return dict(split_of=split, train_pairs=tp, eval_pairs=ep, extra=extra, query_set=qset)


def run_cardigan(B, o):
    Q = B.val_queries
    pos = {int(q): B.val_pos[int(q)] for q in Q}
    if not complete(o, "Cardigan_s2022", Q):
        S = P8.cardigan_scores(B, Q, CARDIGAN["alpha"], CARDIGAN["scale"], tie=P8.popularity_tie(B))
        save_both(o, "Cardigan_s2022", S, Q, pos, config=CARDIGAN); del S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True); ap.add_argument("--fw", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--device", default=None); ap.add_argument("--mini", action="store_true")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600)
    a = ap.parse_args()
    for d in (a.out, a.work):
        os.makedirs(d, exist_ok=True)
    st = Status(os.path.join(a.out, "STATUS.json"))
    dl, tables, built = os.path.join(a.work, "dl"), os.path.join(a.work, "tables"), os.path.join(a.work, "build")
    emb = os.path.join(a.work, "emb2019")
    t = time.time()
    if st.get("prepare") != "done":
        java = ensure_java()
        got = fetch(dl)
        db = os.path.join(a.work, "db")
        if not os.path.exists(os.path.join(tables, "MGI_MP.csv")):
            with zipfile.ZipFile(got["exomiser"]) as z:
                z.extract("1909_phenotype/1909_phenotype.h2.db", db)
            table_hashes = p15_build.dump_tables(os.path.join(db, "1909_phenotype", "1909_phenotype"), got["h2"], tables)
            shutil.rmtree(db, ignore_errors=True)
        else:
            table_hashes = {k: p15_build.sha(os.path.join(tables, k + ".csv")) for k in p15_build.TABLES}
        pkg = a.pkg
        if not os.path.exists(os.path.join(built, "sealed", "SEAL.json")):
            ns = types.SimpleNamespace(tables=tables, biogrid=got["biogrid"], hp_obo=got["hp_obo"],
                                       upheno=os.path.join(pkg, "p15_inputs", "upheno.obo"),
                                       mondo_obo=os.path.join(pkg, "p15_inputs", "mondo.obo"), fw=a.fw,
                                       pmid_years=os.path.join(pkg, "p4_inputs", "pmid_years.json"), out=built)
            seal = p15_build.build(ns)
            log("P15 sealed counts:", json.dumps(seal["counts"]))
        os.makedirs(emb, exist_ok=True)
        if not os.path.exists(os.path.join(emb, "hpo_sapbert.npz")):
            sm = sapbert_2019(got["hp_obo"], emb)
            json.dump(sm, open(os.path.join(emb, "SAPBERT_2019_META.json"), "w"), indent=1)
        src = os.path.join(pkg, "emb", "gene_esm.npz.bin")
        if not os.path.exists(os.path.join(emb, "gene_esm.npz")):
            shutil.copy(src, os.path.join(emb, "gene_esm.npz"))
        shutil.copy(got["hp_obo"], os.path.join(a.work, "hp.obo"))                     # the 2019 ontology for every arm
        gpri = os.path.join(pkg, "p9_inputs", "gene_priors")
        if os.path.isdir(gpri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
            from .p9_run import copy_gene_priors
            copy_gene_priors(gpri, os.path.join(a.work, "gene_priors"))
        for f in ("SEAL.json", "QUERIES_P15.json"):
            shutil.copy(os.path.join(built, "sealed", f), os.path.join(a.out, f))
        json.dump(dict(java=java, tables=table_hashes, sources={k: v[1] for k, v in SOURCES.items()}),
                  open(os.path.join(a.out, "PREPARE.json"), "w"), indent=1)
        st.set("prepare", "done", minutes=round((time.time() - t) / 60, 1))
    fz = json.load(open(os.path.join(a.pkg, "frozen", "FROZEN_ECPX.json")))
    shutil.copy(os.path.join(a.pkg, "frozen", "FROZEN_ECPX.json"), os.path.join(a.out, "FROZEN_ECPX_used.json"))
    queries, labels, seal = load_sealed(os.path.join(built, "sealed"))
    n_all = len(queries)
    json.dump(dict(seal_counts=seal["counts"], opened=time.strftime("%Y-%m-%d %H:%M:%S"), frozen=fz,
                   descriptive_only=n_all < 100), open(os.path.join(a.out, "OPENED_P15.json"), "w"), indent=1)
    from . import p10_run as _p10, p5_run as _p5, q1_arms
    for m in (q1_arms, _p5, _p10):                                   # every arm also writes tie-aware AP / MRR
        m.save_arm = save_both
    assert p15_build.sha(os.path.join(a.work, "hp.obo")) == SOURCES["hp_obo"][1], "work/hp.obo is not the 2019 ontology"
    store = RawStore(os.path.join(built, "fw2019"))
    hpo = q1_specs.load_hpo(a.work)
    spec = with_aug(p15_spec(store, queries, labels, a.mini), store, hpo, a.mini)
    seeds = SEEDS[:1] if a.mini else SEEDS
    o = os.path.join(a.out, "p15")
    B = None
    for stage in ("baselines", "ecp", "ecpv2", "ecpx", "cardigan", "migcn"):
        if st.get(stage) == "done":
            log("skip (done):", stage); continue
        if not a.mini and (a.deadline - time.time()) / 60 < 30:
            st.set(stage, "skipped_time"); continue
        log(f"===== P15 stage {stage} =====")
        t = time.time()
        try:
            if B is None:
                B = build(store, a.work, "p15_hist" + ("_mini" if a.mini else ""), spec, a.mini)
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
                run_models(B, GenePriors(store, a.work, hpo), raw_terms_of(store, spec), emb, hpo, o,
                           [fz["candidate"]], seeds, a.device)
            elif stage == "cardigan":
                run_cardigan(B, o)
            elif stage == "migcn":
                from .q1_arms import run_migcn
                run_migcn(B, o, seeds=seeds, epochs=2 if a.mini else 45)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P15 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
