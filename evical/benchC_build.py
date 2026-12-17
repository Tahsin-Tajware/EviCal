"""Build and seal benchmark C (protocol P10a, configs/protocol_P10a_benchmarkC.json). No model is run.

python -m evical.benchC_build --fw <final_workspace> --orphanet <en_product6.xml> --hpoa <phenotype.hpoa> \
       --mondo_obo <mondo.obo> --hp_obo <hp.obo> --out <dir>
Writes QUERIES_C.json (ids, names, MONDO terms, HPO terms; no genes), LABELS_C.json (positives and the label-dependent
subset) and SEAL.json (SHA-256 of both, counts per rule). Only light files are read (no PPI or mouse records).
Rule 3 is applied in two ways: the ORPHA code is not mapped (exact/close) to a Benchmark B disease, and it is not
the phenotype source ('profile') of a Benchmark B disease.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os

from defusedxml import ElementTree as ET

from .q1_specs import HPO, project_terms

CAUSAL = {"Disease-causing germline mutation(s) in", "Disease-causing germline mutation(s) (loss of function) in",
          "Disease-causing germline mutation(s) (gain of function) in"}
GROUPS = {"Disorder", "Subtype of disorder"}            # protocol: 'Subtype of a disorder' (incident 16)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_b(fw):
    D = os.path.join(fw, "Phase4_Protocol", "derived"); G = os.path.join(fw, "Phase4_Data_Gate")
    assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    genes = set(json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json"))))
    proj = json.load(open(os.path.join(D, "phenotype_projection.json")))
    hp_raw, profile_src = collections.defaultdict(set), collections.defaultdict(set)
    for line in open(os.path.join(G, "derived", "disease_phenotype_evidence.jsonl")):
        r = json.loads(line)
        if r["disease"] in assign:
            hp_raw[r["disease"]].add(r["term"])
            profile_src[r["disease"]].add(r.get("profile", ""))
    pairs = collections.defaultdict(set)
    for r in json.load(open(os.path.join(D, "cohort.json"))):
        if r["disease"] in assign and r["gene"] in genes:
            pairs[r["disease"]].add(r["gene"])
    b_profiles = {frozenset(t for t in ts if t in proj) for ts in hp_raw.values()}
    b_profile_orpha = {p for ps in profile_src.values() for p in ps if p.startswith("ORPHA:")}
    return dict(diseases=set(assign), genes=genes, proj=proj, profiles=b_profiles, profile_orpha=b_profile_orpha,
                b_genes={g for gs in pairs.values() for g in gs})


def sssom(fw):
    """ORPHA code -> {predicate: set(MONDO)} from mondo.sssom.tsv."""
    out = collections.defaultdict(lambda: collections.defaultdict(set))
    header = None
    for line in open(os.path.join(fw, "Phase4_Data_Gate", "raw", "mondo.sssom.tsv"), encoding="utf-8"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if header is None:
            header = {k: i for i, k in enumerate(f)}; continue
        s, o, p = f[header["subject_id"]], f[header["object_id"]], f[header["predicate_id"]]
        if s.startswith("MONDO:") and o.startswith("Orphanet:"):
            out[o.replace("Orphanet:", "ORPHA:")][p].add(s)
    return out


def mondo_isa(path):
    parents = collections.defaultdict(set); cur = None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: MONDO:"):
            cur = line[4:]
        elif cur and line.startswith("is_a: MONDO:"):
            parents[cur].add(line[6:].split("!")[0].split("{")[0].strip())
    return parents


def closure(start, nbrs):
    seen, stack = set(), list(start)
    while stack:
        x = stack.pop()
        for y in nbrs.get(x, ()):
            if y not in seen:
                seen.add(y); stack.append(y)
    return seen


def parse_orphanet(path):
    root = ET.parse(path).getroot()
    out = []
    for d in root.iter("Disorder"):
        code = d.findtext("OrphaCode"); name = d.findtext("Name")
        group = d.findtext("DisorderGroup/Name")
        assoc = []
        for a in d.iter("DisorderGeneAssociation"):
            hg = [r.findtext("Reference") for r in a.iter("ExternalReference") if r.findtext("Source") == "HGNC"]
            assoc.append(dict(type=a.findtext("DisorderGeneAssociationType/Name"),
                              status=a.findtext("DisorderGeneAssociationStatus/Name"),
                              hgnc=["HGNC:" + h for h in hg if h]))
        out.append(dict(orpha=f"ORPHA:{code}", name=name, group=group, assoc=assoc))
    return root.get("date"), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fw", "orphanet", "hpoa", "mondo_obo", "hp_obo", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    B = load_b(a.fw)
    sm = sssom(a.fw)
    isa = mondo_isa(a.mondo_obo)
    kids = collections.defaultdict(set)
    for c, ps in isa.items():
        for p in ps:
            kids[p].add(c)
    b_rel = set(B["diseases"]) | closure(B["diseases"], isa) | closure(B["diseases"], kids)   # B, ancestors, descendants
    hpo = HPO(a.hp_obo)
    hpoa = collections.defaultdict(set)
    for line in open(a.hpoa, encoding="utf-8"):
        if line.startswith("#") or line.startswith("database_id"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) > 10 and f[10] == "P" and f[2] != "NOT" and f[0].startswith("ORPHA:"):
            hpoa[f[0]].add(f[3])
    date, dis = parse_orphanet(a.orphanet)
    n = collections.Counter(); queries, labels, novel = [], {}, []
    for d in dis:
        n["orphanet_disorders"] += 1
        if d["group"] not in GROUPS:
            n["excl_1_group"] += 1; continue
        pos = sorted({g for x in d["assoc"] if x["type"] in CAUSAL and x["status"] == "Assessed" for g in x["hgnc"]
                      if g in B["genes"]})
        if not pos:
            n["excl_2_no_assessed_causal_gene_in_universe"] += 1; continue
        m = sm.get(d["orpha"], {})
        exact = m.get("skos:exactMatch", set()) | m.get("skos:closeMatch", set())
        if exact & B["diseases"] or d["orpha"] in B["profile_orpha"]:
            n["excl_3_benchmark_B_disease"] += 1; continue
        raw = sorted(hpoa.get(d["orpha"], ()))
        terms, _ = project_terms(raw, B["proj"], hpo)
        if not terms:
            n["excl_4_no_projectable_hpo"] += 1; continue
        if frozenset(terms) in B["profiles"]:
            n["excl_5_profile_identical_to_B"] += 1; continue
        broad = m.get("skos:broadMatch", set()) | m.get("skos:narrowMatch", set())
        strict = not (exact & b_rel) and not (broad & B["diseases"])
        group = hashlib.sha256("|".join(terms).encode()).hexdigest()
        queries.append(dict(id=d["orpha"], name=d["name"], orphanet_group=d["group"], mondo=sorted(exact), raw=raw,
                            terms=terms, group=group, strict=strict))
        labels[d["orpha"]] = pos
        if not set(pos) & B["b_genes"]:
            novel.append(d["orpha"])
    qp, lp = os.path.join(a.out, "QUERIES_C.json"), os.path.join(a.out, "LABELS_C.json")
    json.dump(queries, open(qp, "w"), indent=1)
    json.dump(dict(positives=labels, C_novel_gene=sorted(novel)), open(lp, "w"), indent=1)
    seal = dict(protocol="configs/protocol_P10a_benchmarkC.json", built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                orphanet_release=date, inputs={k: sha(getattr(a, k)) for k in ("orphanet", "hpoa", "mondo_obo", "hp_obo")},
                queries_sha256=sha(qp), labels_sha256=sha(lp),
                counts=dict(n, C_all=len(queries), C_strict=sum(q["strict"] for q in queries), C_novel_gene=len(novel),
                            pairs=sum(len(v) for v in labels.values()), profile_groups=len({q["group"] for q in queries})),
                note="sealed: only these counts were inspected; the label file is read only by the final P10b evaluation")
    json.dump(seal, open(os.path.join(a.out, "SEAL.json"), "w"), indent=1)
    print(json.dumps(seal["counts"], indent=1))


if __name__ == "__main__":
    main()
