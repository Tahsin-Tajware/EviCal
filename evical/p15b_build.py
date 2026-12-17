"""Protocol P15b, build step: P15's 2019 workspace with a wider evaluation set (GenCC Strong/Definitive plus Orphanet's
assessed disease-causing genes, dated by their cited PMIDs). The variant (V1 or V2, p15b_count.py) is fixed by the
P15b protocol, which is chosen by the rule in 09_Q1_Enhancement/12_P15_Historical/P15B_PLAN_BN.md (counts only).

python -m evical.p15b_build <p15_build arguments> [--orphanet <en_product6.xml>] --variant V1|V2|V3 [--ncbi]
Writes <out>/fw2019 exactly as p15_build (P15's own sealed set goes to <out>/sealed_P15 for reference) and
<out>/sealed with QUERIES_P15.json, LABELS_P15.json and SEAL.json for the P15b set, so that p15_run can evaluate it.
Evaluation rules: P15's rules 1, 2 and 5 unchanged; rule 3 = the disease has a current label (Benchmark B or Orphanet);
rule 4 = V1: every association first published from 2020 on (undated -> excluded); V2: at least one association first
published from 2020 on, positives = those associations only (undated ones ignored).
V3 (protocol P15b, configs/protocol_P15b_historical_current_profiles.json): Benchmark B diseases unknown to the 2019
database (not training, no 2019 gene row of any type), with their CURRENT HPO profile projected through the 2019
ontology; every association first published from 2020 on; P15's rule 5 (identical profile) unchanged.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import shutil

from . import p15_build as P
from .p15b_count import YEAR_FROM, ncbi_years, orphanet_pairs
from .q1_specs import HPO, project_terms

_P15_BUILD = P.build          # captured at import: p15b_run replaces p15_build.build with the P15b build


def build(a):
    seal15 = _P15_BUILD(a)                                                # fw2019 + P15's sealed set (unchanged code)
    if os.path.isdir(os.path.join(a.out, "sealed_P15")):
        shutil.rmtree(os.path.join(a.out, "sealed_P15"))
    os.rename(os.path.join(a.out, "sealed"), os.path.join(a.out, "sealed_P15"))
    n = collections.Counter()
    G = os.path.join(a.fw, "Phase4_Data_Gate"); D = os.path.join(a.fw, "Phase4_Protocol", "derived")
    fw = os.path.join(a.out, "fw2019")
    U = set(json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json"))))
    canon = P.canonical_entrez(os.path.join(G, "raw", "hgnc.tsv"))
    hp2019 = HPO(a.hp_obo); hp2019.parents_set = {k: set(v) for k, v in hp2019.parents.items()}
    active, names, mparents = P.mondo_active_and_isa(a.mondo_obo)
    mapping, reverse = P.exact_profiles(os.path.join(G, "raw", "mondo.sssom.tsv"), active)
    prof_id, memo = {}, {}
    for r in P.read_table(a.tables, "DISEASE_HP"):
        ts = P.phenotype_terms_2019(hp2019, [x.strip() for x in (r["HP_ID"] or "").split(",") if x.strip()], memo)
        if ts:
            prof_id[r["DISEASE_ID"]] = ts
    known_any, genes_d = set(), collections.defaultdict(set)
    for r in P.read_table(a.tables, "DISEASE"):
        known_any.add(r["DISEASE_ID"])
        h = canon.get((r["GENE_ID"] or "").split(".")[0])
        if r["TYPE"] == "D" and h in U:
            genes_d[r["DISEASE_ID"]].add(h)
    usable = {m: c[0] for m in active for c in [sorted(p for p in mapping[m] if p in prof_id)] if len(c) == 1 and len(reverse[c[0]]) == 1}
    train = set(json.load(open(os.path.join(fw, "Phase4_Protocol", "derived", "disease_assignments.json"))))
    proj = json.load(open(os.path.join(fw, "Phase4_Protocol", "derived", "phenotype_projection.json")))
    labB = collections.defaultdict(lambda: collections.defaultdict(list))
    labO = collections.defaultdict(lambda: collections.defaultdict(list))
    b_assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    for r in json.load(open(os.path.join(D, "cohort.json"))):
        if r["disease"] in b_assign and r["gene"] in U:
            labB[r["disease"]][r["gene"]] += [p for s in r.get("supports", []) for p in (s.get("pmids") or [])]
    for code, gp in (orphanet_pairs(a.orphanet, U) if a.variant != "V3" else {}).items():
        ms = [m for m in reverse.get(code, ()) if m in active]
        if len(ms) == 1:
            for g, pm in gp.items():
                labO[ms[0]][g] += pm
    lab = collections.defaultdict(dict)
    for src in (labB, labO):
        for m, gp in src.items():
            for g, pm in gp.items():
                lab[m].setdefault(g, []).extend(pm)
    years = dict(json.load(open(a.pmid_years)))
    cur = collections.defaultdict(set)
    if a.variant == "V3":                                               # current profiles of Benchmark B diseases
        for line in open(os.path.join(G, "derived", "disease_phenotype_evidence.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            cur[r["disease"]].add(r["term"])
        cand = sorted(b_assign)
    else:
        cand = [m for m in sorted(usable) if m not in train]
    need = {p for m in cand for pm in lab.get(m, {}).values() for p in pm if p not in years}
    fetched = ncbi_years(need) if a.ncbi and need else {}
    years.update(fetched)
    first = lambda pm: min([years[p] for p in pm if p in years], default=None)
    train_profiles = {frozenset(t for t in prof_id[usable[m]] if t in proj) for m in train}
    tgenes = set().union(*(set().union(*(genes_d.get(i, set()) for i in mapping[m])) for m in train))
    kids = collections.defaultdict(set)
    for c, ps in mparents.items():
        for p in ps:
            kids[p].add(c)
    rel = train | P.closure(train, mparents) | P.closure(train, kids)
    queries, labels, novel = [], {}, []
    for m in cand:
        if a.variant == "V3":
            n["eval_0_benchmark_B_diseases"] += 1
            if m in train or any(i in known_any for i in mapping.get(m, ())):
                n["excl_2_known_to_2019_database"] += 1; continue
            raw = sorted(cur.get(m, ()))
        else:
            n["eval_1_candidates_with_2019_profile_not_training"] += 1
            raw = sorted(prof_id[usable[m]])
        qterms, _ = project_terms(raw, proj, hp2019)
        if not qterms:
            n["excl_1_no_projectable_term"] += 1; continue
        if a.variant != "V3" and any(i in known_any for i in mapping[m]):
            n["excl_2_gene_known_2019_any_type"] += 1; continue
        if not lab.get(m):
            n["excl_3_no_current_label"] += 1; continue
        fy = {g: first(pm) for g, pm in lab[m].items()}
        if a.variant in ("V1", "V3"):
            if any(y is None for y in fy.values()):
                n["excl_4_undated_association"] += 1; continue
            if min(fy.values()) < YEAR_FROM:
                n["excl_4_association_before_2020"] += 1; continue
            pos = sorted(fy)
        else:
            pos = sorted(g for g, y in fy.items() if y is not None and y >= YEAR_FROM)
            if not pos:
                n["excl_4_no_association_from_2020"] += 1; continue
        if frozenset(qterms) in train_profiles:
            n["excl_5_profile_identical_to_training"] += 1; continue
        queries.append(dict(id=m, mondo=m, name=names.get(m, ""), profile_id=usable.get(m, "current") if a.variant != "V3" else "current",
                            raw=raw, terms=qterms,
                            group=P.signature(qterms), strict=m not in rel, label_source="B" if m in b_assign else "Orphanet"))
        labels[m] = pos
        if not set(pos) & tgenes:
            novel.append(m)
    sd = os.path.join(a.out, "sealed"); os.makedirs(sd, exist_ok=True)
    qp, lp = os.path.join(sd, "QUERIES_P15.json"), os.path.join(sd, "LABELS_P15.json")
    json.dump(queries, open(qp, "w"), indent=1)
    json.dump(dict(positives=labels, P15_novel_gene=sorted(novel)), open(lp, "w"), indent=1)
    json.dump(fetched, open(os.path.join(sd, "NCBI_YEARS.json"), "w"), indent=0)
    seal = dict(protocol="configs/protocol_P15b_historical_current_profiles.json" if a.variant == "V3" else "P15b feasibility variant",
                variant=a.variant,
                built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                inputs=dict(seal15["inputs"], **({"orphanet": P.sha(a.orphanet)} if a.variant != "V3" else {})),
                tables=seal15["tables"], fw2019=seal15["fw2019"],
                queries_sha256=P.sha(qp), labels_sha256=P.sha(lp), ncbi_years_sha256=P.sha(os.path.join(sd, "NCBI_YEARS.json")),
                counts=dict(n, P15_all=len(queries), P15_strict=sum(q["strict"] for q in queries), P15_novel_gene=len(novel),
                            pairs=sum(len(v) for v in labels.values()), profile_groups=len({q["group"] for q in queries}),
                            orphanet_only=sum(q["label_source"] == "Orphanet" for q in queries),
                            training_diseases=seal15["counts"]["training_diseases"], training_pairs=seal15["counts"]["training_pairs"]),
                note="sealed: only these counts are inspected before the evaluation; LABELS_P15.json is read only by the evaluation step")
    json.dump(seal, open(os.path.join(sd, "SEAL.json"), "w"), indent=1)
    return seal


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("tables", "biogrid", "hp_obo", "upheno", "mondo_obo", "fw", "pmid_years", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--orphanet", default=None)
    ap.add_argument("--variant", choices=("V1", "V2", "V3"), required=True); ap.add_argument("--ncbi", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    print(json.dumps(build(a)["counts"], indent=1))


if __name__ == "__main__":
    main()
