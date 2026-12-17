"""Q1 task 2, screening only (no model): how many additional real patients would a larger patient set add?

python -m evical.p9_screen --fw <final_workspace> --old <phenopacket-store 0.1.27 zip> \
       --new <phenopacket-store main zip> --rarebench <RareBench data.zip> --out <dir>
Matching follows q1_specs.patient_spec exactly for phenopackets (diagnosis -> MONDO via mondo.sssom, the causal gene
must be a GenCC pair of that disease, disease not in training). RareBench cases carry a disease label but no gene:
they are matched by disease only and would be evaluated against all GenCC genes of that disease (like the simulated
patients). Terms are counted before the uPheno projection, so the final numbers can be slightly lower.
Duplicates: phenopacket ids already in 0.1.27; RareBench cases whose (disease, HPO set) equals a phenopacket's.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import zipfile

from .q1_specs import _find_hgnc


def store_lite(fw):
    D = os.path.join(fw, "Phase4_Protocol", "derived")
    assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    pairs = collections.defaultdict(set)
    for r in json.load(open(os.path.join(D, "cohort.json"))):
        pairs[r["disease"]].add(r["gene"])
    o2m = collections.defaultdict(set)
    header = None
    for line in open(os.path.join(fw, "Phase4_Data_Gate", "raw", "mondo.sssom.tsv"), encoding="utf-8"):
        if line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if header is None:
            header = {k: i for i, k in enumerate(parts)}
            continue
        s, o, pred = parts[header["subject_id"]], parts[header["object_id"]], parts[header.get("predicate_id", 0)]
        if s.startswith("MONDO:") and pred in ("skos:exactMatch", "skos:closeMatch") and o.startswith(("OMIM:", "ORPHA:", "Orphanet:")):
            o2m[o.replace("Orphanet:", "ORPHA:")].add(s)
    return assign, pairs, o2m


def phenopackets(path, only_dir="/phenopackets/"):
    out = {}
    z = zipfile.ZipFile(path)
    for n in z.namelist():
        if not n.endswith(".json") or (only_dir and only_dir not in n and not n.startswith("0.1")):
            continue
        try:
            j = json.loads(z.read(n))
        except ValueError:
            continue
        if "phenotypicFeatures" not in j:
            continue
        hp = sorted({f["type"]["id"] for f in j.get("phenotypicFeatures", [])
                     if not f.get("excluded") and str(f.get("type", {}).get("id", "")).startswith("HP:")})
        genes = set(); _find_hgnc(j.get("interpretations", []), genes)
        dis = {i.get("diagnosis", {}).get("disease", {}).get("id") for i in j.get("interpretations", [])}
        dis |= {d.get("term", {}).get("id") for d in j.get("diseases", [])}
        out[j.get("id", n)] = dict(hp=hp, genes=genes, diseases={d for d in dis if d})
    return out


def match_pp(p, assign, pairs, o2m):
    cands = set()
    for d in p["diseases"]:
        cands |= {d} if d.startswith("MONDO:") else o2m.get(d.replace("Orphanet:", "ORPHA:"), set())
    cands = {d for d in cands if d in assign}
    hits = sorted((d, g) for d in cands for g in p["genes"] if g in pairs.get(d, ()))
    if not hits or not p["hp"]:
        return None
    d, g = hits[0]
    return d, g, assign[d]["split"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--rarebench", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    assign, pairs, o2m = store_lite(a.fw)
    old = phenopackets(a.old, only_dir=None)
    new = phenopackets(a.new)
    res = {}
    seen_sets = set()
    for tag, pp in (("phenopacket_store_0.1.27", old), ("phenopacket_store_main", new)):
        c, dis = collections.Counter(), collections.defaultdict(set)
        for pid, p in pp.items():
            m = match_pp(p, assign, pairs, o2m)
            if not m:
                c["unmatched_or_no_terms"] += 1
                continue
            d, g, sp = m
            seen_sets.add((d, tuple(p["hp"])))
            if sp == "train":
                c["disease_in_training"] += 1
                continue
            c[sp] += 1; dis[sp].add(d)
            if tag.endswith("main") and pid not in old:
                c[f"new_{sp}"] += 1; dis[f"new_{sp}"].add(d)
        res[tag] = dict(files=len(pp), **c, **{f"diseases_{k}": len(v) for k, v in dis.items()})
    # RareBench: disease label only
    z = zipfile.ZipFile(a.rarebench)
    rb = collections.Counter(); rbd = collections.defaultdict(set)
    for n in z.namelist():
        if not n.endswith(".jsonl"):
            continue
        src = os.path.basename(n)[:-6]
        for line in z.read(n).decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            hp = sorted({t for t in r.get("Phenotype", []) if str(t).startswith("HP:")})
            cands = set()
            for code in r.get("RareDisease", []):
                cands |= o2m.get(str(code).replace("Orphanet:", "ORPHA:"), set())
            cands = {d for d in cands if d in assign and pairs.get(d)}
            rb[f"{src}_cases"] += 1
            if not cands or not hp:
                rb[f"{src}_unmatched"] += 1
                continue
            d = sorted(cands)[0]
            sp = assign[d]["split"]
            if (d, tuple(hp)) in seen_sets:
                rb[f"{src}_duplicate_of_phenopacket"] += 1
                continue
            rb[f"{src}_{sp}"] += 1; rbd[f"{src}_{sp}"].add(d); rbd[f"all_{sp}"].add(d)
    res["rarebench"] = dict(**rb, **{f"diseases_{k}": len(v) for k, v in rbd.items()})
    json.dump(res, open(os.path.join(a.out, "PATIENT_SCREEN.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
