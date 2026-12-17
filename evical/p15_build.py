"""Protocol P15, build step: the 2019 workspace and the sealed historical evaluation set
(configs/protocol_P15_historical.json, frozen 2026-10-20 12:12 +06, SHA-256 c2b9e146...).

  python -m evical.p15_build --tables <dir with DISEASE.csv, DISEASE_HP.csv, MGI_MP.csv, HUMAN2MOUSE_ORTHOLOGS.csv>
         --biogrid <BIOGRID-ALL-3.5.176.tab2.zip> --hp_obo <hp.obo 2019-09-06> --upheno <upheno.obo> --mondo_obo <mondo.obo>
         --fw <current final workspace (Benchmark B)> --pmid_years <pmid_years.json> --out <dir>

The CSV tables are dumped from the Exomiser 1909 H2 database by dump_tables() (Kaggle only: needs Java and the H2 jar).
Writes <out>/fw2019 in the final_workspace layout read by q1_data.RawStore (training diseases only) and <out>/sealed
with QUERIES_P15.json (no genes), LABELS_P15.json and SEAL.json (hashes and counts). Written before any 2019
workspace existed; the rules are the protocol's, and the Benchmark B rules are re-implemented here from the
Phase-4 data gate and prepare step (exact_profiles, one_to_one, ontology, projector, split signature).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from functools import lru_cache

from .q1_specs import HPO, project_terms

PROTOCOL = "configs/protocol_P15_historical.json"
TABLES = ("DISEASE", "DISEASE_HP", "MGI_MP", "HUMAN2MOUSE_ORTHOLOGS")
PHENOTYPE_ROOT = "HP:0000118"
NORMAL = "MP:0002873"
YEAR_FROM = 2020
csv.field_size_limit(sys.maxsize if sys.maxsize < 2 ** 31 else 2 ** 31 - 1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- 2019 database
def dump_tables(db_base, jar, out):
    """Exomiser 1909 H2 database (opened read-only) -> one CSV per table (H2 CSVWRITE, UTF-8, header row)."""
    os.makedirs(out, exist_ok=True)
    url = "jdbc:h2:file:%s;ACCESS_MODE_DATA=r;IFEXISTS=TRUE" % db_base
    for t in TABLES:
        p = os.path.join(out, t + ".csv")
        sql = "CALL CSVWRITE('%s', 'SELECT * FROM EXOMISER.%s', 'charset=UTF-8')" % (p, t)
        r = subprocess.run(["java", "-cp", jar, "org.h2.tools.Shell", "-url", url, "-user", "sa", "-password", "", "-sql", sql],
                           capture_output=True, text=True, timeout=3600)
        if r.returncode != 0 or not os.path.exists(p):
            raise RuntimeError("CSVWRITE failed for %s: %s" % (t, r.stderr[-1500:]))
    return {t: sha(os.path.join(out, t + ".csv")) for t in TABLES}


def read_table(d, t):
    with open(os.path.join(d, t + ".csv"), encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


# --------------------------------------------------------------------------------- Benchmark B rules (Phase 4)
def canonical_entrez(hgnc_tsv):
    """Approved HGNC ids with a unique Entrez id (data gate rule)."""
    by = collections.defaultdict(set)
    with open(hgnc_tsv, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["status"] == "Approved" and r["entrez_id"].split(".")[0].isdigit():
                by[r["entrez_id"].split(".")[0]].add(r["hgnc_id"])
    return {e: next(iter(h)) for e, h in by.items() if len(h) == 1}


def one_to_one(rows):
    by_mouse, by_human = collections.defaultdict(set), collections.defaultdict(set)
    for m, h in rows:
        by_mouse[m].add(h); by_human[h].add(m)
    return {m: next(iter(hs)) for m, hs in by_mouse.items() if len(hs) == 1 and len(by_human[next(iter(hs))]) == 1}


def mondo_active_and_isa(path):
    active, names, parents, cur, obs = set(), {}, collections.defaultdict(set), None, False

    def close():
        if cur and not obs:
            active.add(cur)
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("["):
            close(); cur, obs = None, False
        elif line.startswith("id: MONDO:"):
            cur = line[4:]
        elif cur and line.startswith("name: "):
            names[cur] = line[6:]
        elif cur and line == "is_obsolete: true":
            obs = True
        elif cur and line.startswith("is_a: MONDO:"):
            parents[cur].add(line[6:].split("!")[0].split("{")[0].strip())
    close()
    return active, names, parents


def exact_profiles(sssom_tsv, active):
    """MONDO -> exact-matched OMIM/ORPHA ids, and the reverse (data gate rule)."""
    result, reverse = collections.defaultdict(set), collections.defaultdict(set)
    with open(sssom_tsv, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader((x for x in fh if not x.startswith("#")), delimiter="\t"):
            if row["predicate_id"] != "skos:exactMatch":
                continue
            m, p = row["subject_id"], row["object_id"]
            if p.startswith("MONDO:"):
                m, p = p, m
            if m not in active:
                continue
            if p.startswith(("OMIM:", "Orphanet:", "ORPHA:")):
                p = p.replace("Orphanet:", "ORPHA:")
                result[m].add(p); reverse[p].add(m)
    return result, reverse


def ontology(path):
    """The Phase-4 prepare step's OBO reader (is_a parents, alt_id aliases, obsolete flag)."""
    terms, current = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("["):
                current = None
            elif line.startswith("id: "):
                current = {"parents": [], "aliases": [], "obsolete": False, "name": ""}
                terms[line[4:]] = current
            elif current is not None:
                if line.startswith("is_a: "):
                    current["parents"].append(line[6:].split()[0])
                elif line.startswith("alt_id: "):
                    current["aliases"].append(line[8:])
                elif line.startswith("name: "):
                    current["name"] = line[6:]
                elif line == "is_obsolete: true":
                    current["obsolete"] = True
    aliases = {}
    for identifier, term in terms.items():
        if not term["obsolete"]:
            for alias in term["aliases"]:
                if alias in aliases and aliases[alias] != identifier:
                    raise ValueError("Ambiguous alias")
                aliases[alias] = identifier
    return terms, aliases


def projector(terms, aliases):
    visiting = set()

    @lru_cache(None)
    def ancestors(identifier):
        identifier = aliases.get(identifier, identifier)
        if identifier not in terms or terms[identifier]["obsolete"]:
            return frozenset()
        if identifier in visiting:
            raise ValueError("Ontology is_a cycle")
        visiting.add(identifier)
        result = {identifier}
        for parent in terms[identifier]["parents"]:
            result.update(ancestors(parent))
        visiting.remove(identifier)
        return frozenset(result)
    return ancestors


def signature(terms):
    return hashlib.sha256("|".join(sorted(terms)).encode()).hexdigest()


def closure(start, nbrs):
    seen, stack = set(), list(start)
    while stack:
        x = stack.pop()
        for y in nbrs.get(x, ()):
            if y not in seen:
                seen.add(y); stack.append(y)
    return seen


# ------------------------------------------------------------------------------------------------- the build
def phenotype_terms_2019(hp2019, terms, memo):
    """Terms of a DISEASE_HP row that descend from Phenotypic abnormality in the 2019 hp.obo (aspect P)."""
    out = set()
    for t in terms:
        t = hp2019.alt.get(t, t)
        if t in hp2019.obsolete:
            continue
        if t not in memo:
            memo[t] = t == PHENOTYPE_ROOT or PHENOTYPE_ROOT in closure([t], hp2019.parents_set)
        if memo[t]:
            out.add(t)
    return out


def build(a):
    n = collections.Counter()
    G = os.path.join(a.fw, "Phase4_Data_Gate"); D = os.path.join(a.fw, "Phase4_Protocol", "derived")
    universe = json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json")))
    U = set(universe)
    canon = canonical_entrez(os.path.join(G, "raw", "hgnc.tsv"))
    hp2019 = HPO(a.hp_obo)
    hp2019.parents_set = {k: set(v) for k, v in hp2019.parents.items()}
    active, mondo_names, mondo_parents = mondo_active_and_isa(a.mondo_obo)
    mapping, reverse = exact_profiles(os.path.join(G, "raw", "mondo.sssom.tsv"), active)

    # 2019 phenotype profiles per OMIM/ORPHA/DECIPHER id
    prof_id, memo = {}, {}
    for r in read_table(a.tables, "DISEASE_HP"):
        n["disease_hp_rows"] += 1
        ts = phenotype_terms_2019(hp2019, [x.strip() for x in (r["HP_ID"] or "").split(",") if x.strip()], memo)
        if ts:
            prof_id[r["DISEASE_ID"]] = ts
    # 2019 disease-gene rows per id: any type (gene known) and TYPE 'D' with a universe gene (labels)
    known_any, genes_d = set(), collections.defaultdict(set)
    for r in read_table(a.tables, "DISEASE"):
        n["disease_rows"] += 1
        known_any.add(r["DISEASE_ID"])
        if r["TYPE"] == "D":
            h = canon.get((r["GENE_ID"] or "").split(".")[0])
            if h in U:
                genes_d[r["DISEASE_ID"]].add(h)
            else:
                n["disease_D_rows_gene_not_in_universe"] += 1

    # MONDO diseases with a single exact 2019 profile (data gate rule)
    usable = {}
    for m in sorted(active):
        cands = sorted(p for p in mapping[m] if p in prof_id)
        if len(cands) == 1 and len(reverse[cands[0]]) == 1:
            usable[m] = cands[0]
    n["mondo_with_2019_profile"] = len(usable)
    train = {}
    for m, p in usable.items():
        gs = set().union(*(genes_d.get(i, set()) for i in mapping[m]))
        if gs:
            train[m] = gs
    n["training_diseases"] = len(train)

    # projection (prepare step): HP terms of every 2019 profile, MP terms of the 2019 mouse records
    terms, aliases = ontology(a.upheno)
    ancestors = projector(terms, aliases)
    if terms[NORMAL]["name"] != "normal phenotype":
        raise ValueError("Unexpected normal phenotype root")
    hp = set().union(*(prof_id[p] for p in usable.values()))
    orth = one_to_one([(r["MGI_GENE_ID"], canon.get(str(r["ENTREZ_ID"]).split(".")[0]))
                       for r in read_table(a.tables, "HUMAN2MOUSE_ORTHOLOGS")
                       if canon.get(str(r["ENTREZ_ID"]).split(".")[0]) in U])
    mouse_rows = []
    for r in read_table(a.tables, "MGI_MP"):
        n["mgi_mp_rows"] += 1
        g = orth.get(r["MGI_GENE_ID"])
        if g is None:
            n["mgi_mp_rows_no_unique_ortholog"] += 1; continue
        for t in (x for x in (r["MP_ID"] or "").split(",") if x):
            mouse_rows.append(dict(source="MGI-2019", gene=g, mouse_gene=r["MGI_GENE_ID"], model=r["MOUSE_MODEL_ID"],
                                   term=t, pmids=[]))
    mp = {r["term"] for r in mouse_rows}
    projection = {t: sorted(x for x in ancestors(t) if x.startswith("UPHENO:")) for t in sorted(hp | mp)}
    hp_space = set().union(*(set(projection[t]) for t in hp))
    mp_space = set().union(*(set(projection[t]) for t in mp if NORMAL not in ancestors(t)))
    shared = hp_space & mp_space
    proj = {t: [x for x in v if x in shared] for t, v in projection.items()}

    fw = os.path.join(a.out, "fw2019")
    for sub in ("Phase4_Data_Gate/derived", "Phase4_Data_Gate/raw", "Phase4_Protocol/derived"):
        os.makedirs(os.path.join(fw, sub), exist_ok=True)
    W = lambda *p: os.path.join(fw, *p)
    json.dump(universe, open(W("Phase4_Data_Gate", "derived", "candidate_gene_universe.json"), "w"))
    for f in ("hgnc.tsv", "mondo.sssom.tsv"):
        shutil.copy(os.path.join(G, "raw", f), W("Phase4_Data_Gate", "raw", f))
    with open(W("Phase4_Data_Gate", "derived", "disease_phenotype_evidence.jsonl"), "w") as fh:
        for m in sorted(train):
            for t in sorted(prof_id[usable[m]]):
                fh.write(json.dumps(dict(disease=m, profile=usable[m], term=t, source="Exomiser-1909")) + "\n")
    json.dump([dict(disease=m, gene=g, supports=[], source="Exomiser-1909 DISEASE TYPE D") for m in sorted(train)
               for g in sorted(train[m])], open(W("Phase4_Protocol", "derived", "cohort.json"), "w"))
    json.dump({m: dict(split="train", profile_group=signature(prof_id[usable[m]])) for m in sorted(train)},
              open(W("Phase4_Protocol", "derived", "disease_assignments.json"), "w"), indent=1, sort_keys=True)
    json.dump(proj, open(W("Phase4_Protocol", "derived", "phenotype_projection.json"), "w"))
    with open(W("Phase4_Protocol", "derived", "mouse_records.jsonl"), "w") as fh:
        for r in mouse_rows:
            if not ancestors(r["term"]):
                n["mouse_missing_or_obsolete"] += 1; continue
            if NORMAL in ancestors(r["term"]):
                n["mouse_normal_excluded"] += 1; continue
            if not (set(projection[r["term"]]) & shared):
                n["mouse_no_shared_ancestor"] += 1; continue
            fh.write(json.dumps(r) + "\n"); n["mouse_records"] += 1
    with zipfile.ZipFile(a.biogrid) as z, open(W("Phase4_Protocol", "derived", "ppi_records.jsonl"), "w") as fh:
        members = [x for x in z.infolist() if x.filename.endswith(".tab2.txt")]
        if len(members) != 1:
            raise ValueError("Unexpected BioGRID archive")
        with z.open(members[0]) as raw:
            for lineno, r in enumerate(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t"), 2):
                n["biogrid_rows"] += 1
                if r["Experimental System Type"] != "physical" or any(r[k] != "9606" for k in ("Organism Interactor A", "Organism Interactor B")):
                    continue
                x, y = (canon.get(r[k]) for k in ("Entrez Gene Interactor A", "Entrez Gene Interactor B"))
                if x not in U or y not in U or x == y:
                    n["ppi_mapping_or_self"] += 1; continue
                p = (r["Pubmed ID"] or "").strip()
                if not p.isdigit() or int(p) <= 0:
                    n["ppi_nonpubmed"] += 1; continue
                x, y = sorted((x, y))
                fh.write(json.dumps(dict(source="BioGRID-3.5.176", record_id=r["#BioGRID Interaction ID"], raw_line=lineno,
                                         gene_a=x, gene_b=y, pmids=["PMID:" + p], experimental_system=r["Experimental System"])) + "\n")
                n["ppi_records"] += 1

    # ------------------------------------------------------------------------- evaluation set (protocol rules 1-5)
    cohort = json.load(open(os.path.join(D, "cohort.json")))
    b_assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    years = json.load(open(a.pmid_years))
    year = lambda p: years.get(p)
    b_pairs = collections.defaultdict(dict)       # MONDO -> gene -> earliest dated supporting year (None: undated)
    for r in cohort:                                # one record per Benchmark B pair
        if r["disease"] in b_assign and r["gene"] in U:
            ys = [year(p) for s in r.get("supports", []) for p in (s.get("pmids") or []) if year(p)]
            b_pairs[r["disease"]][r["gene"]] = min(ys) if ys else None
    train_profiles = {frozenset(t for t in prof_id[usable[m]] if t in proj) for m in train}
    train_genes = set().union(*train.values()) if train else set()
    kids = collections.defaultdict(set)
    for c, ps in mondo_parents.items():
        for p in ps:
            kids[p].add(c)
    tm = set(train)
    t_rel = tm | closure(tm, mondo_parents) | closure(tm, kids)
    queries, labels, novel = [], {}, []
    for m in sorted(usable):
        if m in train:
            continue
        n["eval_1_candidates_with_2019_profile_not_training"] += 1
        raw = sorted(prof_id[usable[m]])
        qterms, _ = project_terms(raw, proj, hp2019)
        if not qterms:
            n["excl_1_no_projectable_term"] += 1; continue
        if any(i in known_any for i in mapping[m]):
            n["excl_2_gene_known_2019_any_type"] += 1; continue
        if m not in b_pairs or not b_pairs[m]:
            n["excl_3_not_benchmark_B"] += 1; continue
        ys = b_pairs[m]
        if any(y is None for y in ys.values()):
            n["excl_4_undated_association"] += 1; continue
        if min(ys.values()) < YEAR_FROM:
            n["excl_4_association_before_2020"] += 1; continue
        if frozenset(qterms) in train_profiles:
            n["excl_5_profile_identical_to_training"] += 1; continue
        pos = sorted(ys)
        queries.append(dict(id=m, mondo=m, name=mondo_names.get(m, ""), profile_id=usable[m], raw=raw, terms=qterms,
                            group=signature(qterms), strict=m not in t_rel))
        labels[m] = pos
        if not set(pos) & train_genes:
            novel.append(m)
    sd = os.path.join(a.out, "sealed"); os.makedirs(sd, exist_ok=True)
    qp, lp = os.path.join(sd, "QUERIES_P15.json"), os.path.join(sd, "LABELS_P15.json")
    json.dump(queries, open(qp, "w"), indent=1)
    json.dump(dict(positives=labels, P15_novel_gene=sorted(novel)), open(lp, "w"), indent=1)
    fw_hashes = {os.path.relpath(os.path.join(r, f), fw).replace(os.sep, "/"): sha(os.path.join(r, f))
                 for r, _, fs in os.walk(fw) for f in fs}
    seal = dict(protocol=PROTOCOL, built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                inputs={k: sha(getattr(a, k)) for k in ("biogrid", "hp_obo", "upheno", "mondo_obo", "pmid_years")},
                tables={t: sha(os.path.join(a.tables, t + ".csv")) for t in TABLES}, fw2019=fw_hashes,
                queries_sha256=sha(qp), labels_sha256=sha(lp),
                counts=dict(n, P15_all=len(queries), P15_strict=sum(q["strict"] for q in queries), P15_novel_gene=len(novel),
                            pairs=sum(len(v) for v in labels.values()), profile_groups=len({q["group"] for q in queries}),
                            training_pairs=sum(len(v) for v in train.values()), projected_terms=len(proj),
                            shared_upheno=len(shared)),
                note="sealed: only these counts are inspected before the evaluation; LABELS_P15.json is read only by the evaluation step")
    json.dump(seal, open(os.path.join(sd, "SEAL.json"), "w"), indent=1)
    return seal


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("tables", "biogrid", "hp_obo", "upheno", "mondo_obo", "fw", "pmid_years", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    seal = build(a)
    print(json.dumps(seal["counts"], indent=1))


if __name__ == "__main__":
    main()
