"""Protocol P11 part A: the diseases of the prospective prediction registry (no model is run here).

python -m evical.registry_build --fw <final_workspace> --hpoa <phenotype.hpoa> --hp_obo <hp.obo>
       --orphanet <en_product6.xml> --benchC <sealed dir> --out <dir>
A disease enters the registry when it has positive HPO annotations and, at the snapshot, no gene anywhere: no GenCC
row of any classification (its own id or any MONDO term mapped to it), no Orphanet product-6 association of any type or
status (its own ORPHA code or one linked through MONDO), not a Benchmark B or benchmark C disease. DECIPHER entries
whose name contains an HGNC symbol are dropped. Entries sharing a MONDO term form one disease cluster (P11
amendment 1). Writes QUERIES_R.json and REGISTRY_BUILD.json (counts).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import re

from defusedxml import ElementTree as ET

from .q1_specs import HPO, project_terms


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def norm_id(x):
    x = x.strip()
    return x.replace("Orphanet:", "ORPHA:").replace("ORPHANET:", "ORPHA:")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fw", "hpoa", "hp_obo", "orphanet", "benchC", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    G = os.path.join(a.fw, "Phase4_Data_Gate")
    D = os.path.join(a.fw, "Phase4_Protocol", "derived")
    b_dis = set(json.load(open(os.path.join(D, "disease_assignments.json"))))
    proj = json.load(open(os.path.join(D, "phenotype_projection.json")))
    symbols = set()
    with open(os.path.join(G, "raw", "hgnc.tsv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if len(r["symbol"]) >= 3:
                symbols.add(r["symbol"].upper())
    # MONDO <-> other ids (exact / close), both directions
    m2x, x2m = collections.defaultdict(set), collections.defaultdict(set)
    header = None
    for line in open(os.path.join(G, "raw", "mondo.sssom.tsv"), encoding="utf-8"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if header is None:
            header = {k: i for i, k in enumerate(f)}; continue
        s, o, p = f[header["subject_id"]], norm_id(f[header["object_id"]]), f[header["predicate_id"]]
        if s.startswith("MONDO:") and p in ("skos:exactMatch", "skos:closeMatch"):
            m2x[s].add(o); x2m[o].add(s)
    # every id that has a gene somewhere at the snapshot
    with_gene = set()
    with open(os.path.join(G, "raw", "gencc.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for k in ("disease_curie", "disease_original_curie", "submitted_as_disease_id"):
                if r.get(k):
                    with_gene.add(norm_id(r[k]))
    root = ET.parse(a.orphanet).getroot()
    for d in root.iter("Disorder"):
        if any(True for _ in d.iter("DisorderGeneAssociation")):
            with_gene.add(f"ORPHA:{d.findtext('OrphaCode')}")
    c_ids = {q["id"] for q in json.load(open(os.path.join(a.benchC, "QUERIES_C.json")))}

    def linked(x):
        """x, its MONDO terms and every id those MONDO terms map to."""
        ms = x2m.get(x, set())
        return {x} | ms | {y for m in ms for y in m2x.get(m, ())}

    hpo = HPO(a.hp_obo)
    terms, names = collections.defaultdict(set), {}
    for line in open(a.hpoa, encoding="utf-8"):
        if line.startswith("#") or line.startswith("database_id"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) > 10 and f[10] == "P" and f[2] != "NOT":
            terms[f[0]].add(f[3]); names[f[0]] = f[1]
    n = collections.Counter(); out = []
    for x in sorted(terms):
        n["hpoa_diseases"] += 1
        L = linked(x)
        if L & with_gene:
            n["excl_has_gene"] += 1; continue
        if L & b_dis or x in c_ids or L & c_ids:
            n["excl_benchmark_B_or_C"] += 1; continue
        if x.startswith("DECIPHER:") and set(re.findall(r"[A-Za-z0-9-]+", names[x].upper())) & symbols:
            n["excl_decipher_gene_in_name"] += 1; continue
        t, _ = project_terms(sorted(terms[x]), proj, hpo)
        if not t:
            n["excl_no_projectable_hpo"] += 1; continue
        out.append(dict(id=x, name=names[x], mondo=sorted(x2m.get(x, ())), raw=sorted(terms[x]), terms=t,
                        group=hashlib.sha256("|".join(t).encode()).hexdigest()))
        n["registry_" + x.split(":")[0]] += 1
    # disease clusters (amendment 1 of P11): entries that share a MONDO term are one disease under two ids
    parent = {e["id"]: e["id"] for e in out}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_m = collections.defaultdict(list)
    for e in out:
        for m in e["mondo"]:
            by_m[m].append(e["id"])
    for ids in by_m.values():
        for y in ids[1:]:
            ra, rb = find(ids[0]), find(y)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    for e in out:
        e["cluster"] = find(e["id"])
    n["disease_clusters"] = len({e["cluster"] for e in out})
    qp = os.path.join(a.out, "QUERIES_R.json")
    json.dump(out, open(qp, "w"), indent=1)
    rec = dict(protocol="configs/protocol_P11_prospective.json", built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               inputs={k: sha(getattr(a, k)) for k in ("hpoa", "hp_obo", "orphanet")}, queries_sha256=sha(qp),
               counts=dict(n, registry=len(out), profile_groups=len({q["group"] for q in out})))
    json.dump(rec, open(os.path.join(a.out, "REGISTRY_BUILD.json"), "w"), indent=1)
    print(json.dumps(rec["counts"], indent=1))


if __name__ == "__main__":
    main()
