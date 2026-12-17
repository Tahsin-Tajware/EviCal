"""Protocol P9 driver (configs/protocol_P9_patients_ext.json): extended real-patient evaluation, frozen models only.

python -m evical.p9_run --fw <fw> --data data_gencc --out p9 --work p9_work --pp_main <zip> --rarebench <zip>
Stages: build -> baselines -> ecp -> migcn -> cardigan_idlp -> ecpv2 -> report.
Patients: phenopacket-store 0.1.27 (the P4 set, matched in the same order, so its patients keep their P4 ids),
phenopacket-store main (new ids only) and RareBench (disease label only). No model is trained or selected here.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import time
import traceback
import zipfile

import numpy as np

from . import p8_baselines as P8
from . import q1_specs
from .p5_run import build, run_candidates, with_aug, write_meta
from .p7_run import complete, save_both
from .q1_common import Status, load_arms, log
from .q1_data import RawStore

SEEDS = (2022, 2023, 2024)
CARDIGAN = dict(alpha=0.8, scale=(0.6, 0.2))      # P8_SELECTED.json, fixed in protocol P9
IDLP = dict(alpha=0.1, gamma=0.0)


def load_pp_zip(path, only_dir=None):
    """Phenopackets of a zip, parsed exactly like q1_specs.load_phenopackets."""
    z = zipfile.ZipFile(path)
    out = []
    for n in z.namelist():
        if not n.endswith(".json") or (only_dir and only_dir not in n):
            continue
        try:
            j = json.loads(z.read(n))
        except Exception:  # noqa: BLE001
            continue
        if "phenotypicFeatures" not in j:
            continue
        hp = [f["type"]["id"] for f in j.get("phenotypicFeatures", [])
              if not f.get("excluded") and str(f.get("type", {}).get("id", "")).startswith("HP:")]
        genes = set(); q1_specs._find_hgnc(j.get("interpretations", []), genes)
        dis = {i.get("diagnosis", {}).get("disease", {}).get("id") for i in j.get("interpretations", [])}
        dis |= {d.get("term", {}).get("id") for d in j.get("diseases", [])}
        out.append(dict(id=j.get("id", n), file=n, hp=sorted(set(hp)), genes=genes, diseases={d for d in dis if d}))
    return out


def load_rarebench(path):
    z = zipfile.ZipFile(path)
    out = []
    for n in sorted(z.namelist()):
        if not n.endswith(".jsonl"):
            continue
        src = os.path.basename(n)[:-len(".jsonl")]
        for i, line in enumerate(z.read(n).decode("utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                out.append(dict(id=f"RB:{src}:{i}", source=src, codes=[str(c) for c in r.get("RareDisease", [])],
                                hp=sorted({t for t in r.get("Phenotype", []) if str(t).startswith("HP:")})))
    return out


def patients_ext_spec(store, work, pp_main, rarebench, mini=False):
    hpo = q1_specs.load_hpo(work)
    old, url = q1_specs.load_phenopackets(work)                  # 0.1.27, identical to P4
    old_ids = {p["id"] for p in old}
    new = [p for p in load_pp_zip(pp_main, "/phenopackets/") if p["id"] not in old_ids]
    o2m = q1_specs.omim_to_mondo(store)
    extra, eval_pairs, qset, stats, seen = [], set(), {}, collections.Counter(), set()
    for tag, pps in (("old", old), ("new", new)):
        for p in pps:
            cands = set()
            for d in p["diseases"]:
                cands |= {d} if d.startswith("MONDO:") else o2m.get(d.replace("Orphanet:", "ORPHA:"), set())
            cands = {d for d in cands if d in store.didx}
            hits = sorted((d, g) for d in cands for g in p["genes"] if g in store.pairs.get(d, ()))
            if not hits:
                stats[f"pp_{tag}_unmatched"] += 1
                continue
            d, g = hits[0]
            sp = store.split_of(d)
            if sp == "train":
                stats[f"pp_{tag}_disease_in_training"] += 1
                continue
            terms, unm = q1_specs.project_terms(p["hp"], store.proj, hpo)
            if not terms:
                stats[f"pp_{tag}_no_projectable_terms"] += 1
                continue
            seen.add((d, tuple(p["hp"])))
            pid = f"PATIENT:{len(extra)}"
            extra.append(dict(id=pid, terms=terms, raw=p["hp"], group=store.group_of(d), disease=d, source=p["file"]))
            eval_pairs.add((pid, g))
            qset[pid] = f"pp_{'test' if sp == 'test' else 'val'}_{tag}"
            stats[qset[pid]] += 1
    for r in load_rarebench(rarebench):
        key = f"rb_{r['source']}"
        cands = set()
        for c in r["codes"]:
            cands |= o2m.get(c.replace("Orphanet:", "ORPHA:"), set())
        cands = sorted(d for d in cands if d in store.didx and store.pairs.get(d))
        if not cands or not r["hp"]:
            stats[f"{key}_unmatched"] += 1
            continue
        d = cands[0]
        sp = store.split_of(d)
        if sp == "train":
            stats[f"{key}_disease_in_training"] += 1
            continue
        if (d, tuple(r["hp"])) in seen:
            stats[f"{key}_duplicate_of_phenopacket"] += 1
            continue
        terms, unm = q1_specs.project_terms(r["hp"], store.proj, hpo)
        if not terms:
            stats[f"{key}_no_projectable_terms"] += 1
            continue
        pid = f"PATIENT:{len(extra)}"
        extra.append(dict(id=pid, terms=terms, raw=r["hp"], group=store.group_of(d), disease=d, source=r["id"]))
        for g in store.pairs[d]:
            eval_pairs.add((pid, g))
        qset[pid] = f"{key}_{'test' if sp == 'test' else 'val'}"
        stats[qset[pid]] += 1
    if mini:
        keep = {e["id"] for e in extra[:10]} | {e["id"] for e in extra if qset[e["id"]].startswith(("pp_test_new", "rb_"))}
        keep = set(sorted(keep, key=lambda x: int(x.split(":")[1]))[:25])
        extra = [e for e in extra if e["id"] in keep]
        eval_pairs = {(p, g) for p, g in eval_pairs if p in keep}
    split = {d: "train" for d in store.diseases if store.split_of(d) == "train"}
    tp = {(d, g) for d in split for g in store.pairs.get(d, ())}
    info = dict(stats, phenopacket_old=url, phenopackets_old=len(old), phenopackets_new=len(new),
                patient_diseases={s: len({e["disease"] for e in extra if qset[e["id"]].startswith(s)})
                                  for s in ("pp_test", "pp_val", "rb_")})
    return dict(split_of=split, train_pairs=tp, eval_pairs=eval_pairs, extra=extra, query_set=qset), info


def run_cardigan_idlp(B, o, mini):
    Q = B.val_queries
    pos = {int(q): B.val_pos[int(q)] for q in Q}
    tie = P8.popularity_tie(B)
    if not complete(o, "Cardigan_s2022", Q):
        S = P8.cardigan_scores(B, Q, CARDIGAN["alpha"], CARDIGAN["scale"], tie=tie)
        save_both(o, "Cardigan_s2022", S, Q, pos, config=CARDIGAN)
        del S
    inputs = None
    for s in (SEEDS[:1] if mini else SEEDS):
        name = f"IDLP_s{s}"
        if complete(o, name, Q):
            continue
        inputs = inputs or P8.idlp_inputs(B)
        S, info = P8.idlp_scores(B, Q, IDLP["alpha"], IDLP["gamma"], s, inputs=inputs, max_ite=2 if mini else 20, tie=tie)
        if not info["finite"]:
            os.makedirs(os.path.join(o, "failed"), exist_ok=True)
            json.dump(dict(name=name, failed=info), open(os.path.join(o, "failed", f"{name}.json"), "w"), indent=1)
            continue
        save_both(o, name, S, Q, pos, config=dict(IDLP, seed=s), idlp=info)


def copy_gene_priors(src, dst):
    """Copy the shipped gene-priors files; "x.gz.bin" -> "x.gz" (Kaggle unpacks .gz and .zip inputs, incident 15)."""
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f[:-4] if f.endswith(".bin") else f))


def report(out):
    lines = ["# P9: extended real-patient evaluation (Kaggle part)", "",
             "Protocol `configs/protocol_P9_patients_ext.json`. Contrasts are computed locally (p9_local).", ""]
    mp = os.path.join(out, "patients_ext", "META_patients_ext.json")
    if os.path.exists(mp):
        lines += ["## Patient counts", "", "```json", open(mp).read(), "```", ""]
    lines += ["## Mean Recall@15 by query set", "", "| arm | set | n | R@15 |", "|---|---|---|---|"]
    for d in ("patients_ext", "patients_ext_ecpv2"):
        p = os.path.join(out, d)
        if not os.path.exists(os.path.join(p, "META_queries.json")):
            continue
        meta = json.load(open(os.path.join(p, "META_queries.json")))
        for arm, seeds in sorted(load_arms(p).items()):
            by = collections.defaultdict(list)
            for q in set.intersection(*[set(v) for v in seeds.values()]):
                by[meta[str(q)].get("query_set", "")].append(np.mean([seeds[s][q]["R@15"] for s in seeds]))
            for qs, v in sorted(by.items()):
                lines.append(f"| {arm} | {qs} | {len(v)} | {np.mean(v):.4f} |")
    open(os.path.join(out, "README_P9.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--work", default="/kaggle/working/p9_work")
    ap.add_argument("--pp_main", required=True); ap.add_argument("--rarebench", required=True)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    gpri = os.path.join("p9_inputs", "gene_priors")
    if os.path.isdir(gpri) and not os.path.isdir(os.path.join(a.work, "gene_priors")):
        copy_gene_priors(gpri, os.path.join(a.work, "gene_priors"))   # the P5 gene-priors files, unchanged bytes
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = (["build", "baselines", "ecp", "migcn", "cardigan_idlp", "ecpv2", "report"] if a.stages == "all"
              else a.stages.split(","))
    store = RawStore(a.fw)
    mini = a.mini
    spec, info = patients_ext_spec(store, a.work, a.pp_main, a.rarebench, mini)
    emap = {e["id"]: e["disease"] for e in spec["extra"]}
    o = os.path.join(a.out, "patients_ext"); os.makedirs(o, exist_ok=True)
    json.dump(info, open(os.path.join(o, "META_patients_ext.json"), "w"), indent=1, default=str)
    B = None
    for stage in stages:
        if st.get(stage) == "done" and stage != "report":
            log("skip (done):", stage); continue
        left = (a.deadline - time.time()) / 60
        if stage != "report" and left < 20 and not mini:
            st.set(stage, "skipped_time"); continue
        log(f"===== P9 stage {stage} (time left {left:.0f} min) =====")
        t = time.time()
        try:
            if stage in ("build", "baselines", "ecp", "migcn", "cardigan_idlp") and B is None:
                B = build(store, a.work, "p9_patients_ext" + ("_mini" if mini else ""), spec, mini)
                write_meta(store, B, o, emap)
            if stage == "baselines":
                from .q1_arms import run_baselines
                run_baselines(B, o)
            elif stage == "ecp":
                from .q1_arms import run_ecp
                run_ecp(B, o, seeds=SEEDS[:1] if mini else SEEDS)
            elif stage == "migcn":
                from .q1_arms import run_migcn
                run_migcn(B, o, seeds=SEEDS[:1] if mini else SEEDS, epochs=2 if mini else 45)
            elif stage == "cardigan_idlp":
                run_cardigan_idlp(B, o, mini)
            elif stage == "ecpv2":
                from .gene_priors import GenePriors
                hpo = q1_specs.load_hpo(a.work)
                o2 = os.path.join(a.out, "patients_ext_ecpv2"); os.makedirs(o2, exist_ok=True)
                B2 = build(store, a.work, "p9_ecpv2" + ("_mini" if mini else ""), with_aug(spec, store, hpo, mini), mini)
                write_meta(store, B2, o2, emap)
                gp = GenePriors(store, a.work, hpo)
                run_candidates(B2, gp, o2, ["C3_genebio_aug_rank"], SEEDS[:1] if mini else SEEDS, tag="")
            elif stage == "report":
                report(a.out)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
    log("P9 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
