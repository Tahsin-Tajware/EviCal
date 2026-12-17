"""P15b feasibility counts (before any P15b protocol is written): how many diseases a historical test from the knowledge
of October 2019 would have under wider label rules. Counts only: no model is built or scored, no gene is listed.

python -m evical.p15b_count --tables <Exomiser 1909 CSV dir> --hp_obo <hp.obo 2019> --upheno <upheno.obo>
       --mondo_obo <mondo.obo> --fw <current final workspace> --pmid_years <pmid_years.json> --orphanet <en_product6.xml>
       --out <dir> [--ncbi]
Variants (all keep P15's 2019 knowledge state and its rule "no 2019 gene row of any type"):
  V0  P15 as frozen: GenCC Strong/Definitive (Benchmark B) labels; every association first published from 2020 on
  V1  labels = Benchmark B pairs plus Orphanet's assessed disease-causing genes (dated by the PMIDs Orphanet cites);
      every association of the disease first published from 2020 on
  V2  same labels; the disease qualifies if at least one association is first published from 2020 on; positives are only
      those associations (older ones are left unlabelled)
  V3  P15's 2019 knowledge for everything except the query profile: Benchmark B diseases that were not 2019 training
      diseases and had no 2019 gene row of any type (including diseases absent from the 2019 database), with their
      CURRENT HPO profile projected through the 2019 ontology; every association first published from 2020 on
  V4  as V3, but at least one association first published from 2020 on (positives = those associations)
Undated associations: V0/V1/V3 exclude the disease; V2/V4 ignore them. With --ncbi, PMIDs missing from pmid_years.json are
dated with NCBI esummary (Kaggle); otherwise they count as undated.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
import urllib.parse
import urllib.request

from . import p15_build as P
from .q1_specs import HPO, project_terms

CAUSAL = {"Disease-causing germline mutation(s) in", "Disease-causing germline mutation(s) (loss of function) in",
          "Disease-causing germline mutation(s) (gain of function) in"}
GROUPS = {"Disorder", "Subtype of disorder"}
YEAR_FROM = 2020


def orphanet_pairs(path, universe):
    """ORPHA code -> {HGNC: [PMIDs]} for assessed disease-causing germline associations (benchmark C's rule)."""
    from defusedxml import ElementTree as ET        # only needed for the Orphanet variants (V1, V2)
    out = collections.defaultdict(dict)
    for d in ET.parse(path).getroot().iter("Disorder"):
        if d.findtext("DisorderGroup/Name") not in GROUPS:
            continue
        code = "ORPHA:" + d.findtext("OrphaCode")
        for a in d.iter("DisorderGeneAssociation"):
            if a.findtext("DisorderGeneAssociationType/Name") not in CAUSAL or a.findtext("DisorderGeneAssociationStatus/Name") != "Assessed":
                continue
            pm = ["PMID:" + x for x in re.findall(r"(\d+)\[PMID\]", a.findtext("SourceOfValidation") or "")]
            for r in a.iter("ExternalReference"):
                if r.findtext("Source") == "HGNC" and ("HGNC:" + (r.findtext("Reference") or "")) in universe:
                    out[code].setdefault("HGNC:" + r.findtext("Reference"), []).extend(pm)
    return out


def ncbi_years(pmids):
    years, url = {}, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    pmids = sorted(pmids)
    for s in range(0, len(pmids), 200):
        ids = [p[5:] for p in pmids[s:s + 200]]
        for attempt in range(4):
            try:
                data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "json"}).encode()
                with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=60) as r:
                    res = json.loads(r.read())["result"]
                for u in res.get("uids", []):
                    d = res[u].get("sortpubdate") or res[u].get("pubdate") or ""
                    if d[:4].isdigit():
                        years["PMID:" + u] = int(d[:4])
                break
            except Exception:  # noqa: BLE001
                time.sleep(2 + 3 * attempt)
        time.sleep(0.4)
    return years


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("tables", "hp_obo", "upheno", "mondo_obo", "fw", "pmid_years", "orphanet", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ncbi", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    G = os.path.join(a.fw, "Phase4_Data_Gate"); D = os.path.join(a.fw, "Phase4_Protocol", "derived")
    U = set(json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json"))))
    canon = P.canonical_entrez(os.path.join(G, "raw", "hgnc.tsv"))
    hp2019 = HPO(a.hp_obo); hp2019.parents_set = {k: set(v) for k, v in hp2019.parents.items()}
    active, _, mparents = P.mondo_active_and_isa(a.mondo_obo)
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
    train = {m for m, p in usable.items() if set().union(*(genes_d.get(i, set()) for i in mapping[m]))}
    terms, aliases = P.ontology(a.upheno); anc = P.projector(terms, aliases)
    hp = set().union(*(prof_id[p] for p in usable.values()))
    proj = {t: [x for x in anc(t) if x.startswith("UPHENO:")] for t in hp}
    cand = [m for m in sorted(usable) if m not in train and project_terms(sorted(prof_id[usable[m]]), proj, hp2019)[0]
            and not any(i in known_any for i in mapping[m])]
    # current labels with their evidence PMIDs: Benchmark B (GenCC supports) and Orphanet (cited PMIDs)
    labB = collections.defaultdict(lambda: collections.defaultdict(list))
    labO = collections.defaultdict(lambda: collections.defaultdict(list))
    b_assign = json.load(open(os.path.join(D, "disease_assignments.json")))
    for r in json.load(open(os.path.join(D, "cohort.json"))):
        if r["disease"] in b_assign and r["gene"] in U:
            labB[r["disease"]][r["gene"]] += [p for s in r.get("supports", []) for p in (s.get("pmids") or [])]
    for code, gp in orphanet_pairs(a.orphanet, U).items():
        ms = [m for m in reverse.get(code, ()) if m in active]
        if len(ms) == 1:
            for g, pm in gp.items():
                labO[ms[0]][g] += pm

    def labels_of(m, v):
        gp = {g: list(pm) for g, pm in labB.get(m, {}).items()}
        if v != "V0":
            for g, pm in labO.get(m, {}).items():
                gp.setdefault(g, []).extend(pm)
        return gp
    years = {k: v for k, v in json.load(open(a.pmid_years)).items()}
    need = {p for m in cand for pm in labels_of(m, "V1").values() for p in pm if p not in years}
    if a.ncbi and need:
        years.update(ncbi_years(need))
    first = lambda pm: min([years[p] for p in pm if p in years], default=None)
    tm = set(train); kids = collections.defaultdict(set)
    for c, ps in mparents.items():
        for p in ps:
            kids[p].add(c)
    rel = tm | P.closure(tm, mparents) | P.closure(tm, kids)
    tgenes = set().union(*(set().union(*(genes_d.get(i, set()) for i in mapping[m])) for m in train))
    out = dict(candidates_gene_unknown_2019=len(cand), pmids_missing_before_ncbi=len(need), ncbi=a.ncbi, variants={})
    for v in ("V0", "V1", "V2"):
        n = collections.Counter(); pos_total = 0
        for m in cand:
            gp = labels_of(m, v)
            if not gp:
                n["no_current_gene"] += 1; continue
            fy = {g: first(pm) for g, pm in gp.items()}
            if v in ("V0", "V1"):
                if any(y is None for y in fy.values()):
                    n["undated"] += 1; continue
                if min(fy.values()) < YEAR_FROM:
                    n["before_2020"] += 1; continue
                pos = list(fy)
            else:
                pos = [g for g, y in fy.items() if y is not None and y >= YEAR_FROM]
                if not pos:
                    n["no_association_from_2020"] += 1; continue
            n["eligible"] += 1; pos_total += len(pos)
            n["strict"] += m not in rel
            n["novel_gene"] += not set(pos) & tgenes
            n["source_B"] += m in b_assign
            n["source_orphanet_only"] += m not in b_assign
        out["variants"][v] = dict(n, positives=pos_total)
    # V3 / V4: current profiles of Benchmark B diseases unknown to the 2019 database
    cur = collections.defaultdict(set)
    for line in open(os.path.join(G, "derived", "disease_phenotype_evidence.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        cur[r["disease"]].add(r["term"])
    train_profiles = {frozenset(project_terms(sorted(prof_id[usable[m]]), proj, hp2019)[0]) for m in train}
    years_needed = {p for m in b_assign for pm in labB.get(m, {}).values() for p in pm if p not in years}
    if a.ncbi and years_needed:
        years.update(ncbi_years(years_needed))
    out["pmids_missing_B_before_ncbi"] = len(years_needed)
    for v in ("V3", "V4"):
        n = collections.Counter(); pos_total = 0; groups = set()
        for m in sorted(b_assign):
            if m in train or any(i in known_any for i in mapping.get(m, ())):
                n["known_2019"] += 1; continue
            q, _ = project_terms(sorted(cur.get(m, ())), proj, hp2019)
            if not q:
                n["no_projectable_term_2019"] += 1; continue
            fy = {g: first(pm) for g, pm in labB.get(m, {}).items()}
            if not fy:
                n["no_current_gene"] += 1; continue
            if v == "V3":
                if any(y is None for y in fy.values()):
                    n["undated"] += 1; continue
                if min(fy.values()) < YEAR_FROM:
                    n["before_2020"] += 1; continue
                pos = list(fy)
            else:
                pos = [g for g, y in fy.items() if y is not None and y >= YEAR_FROM]
                if not pos:
                    n["no_association_from_2020"] += 1; continue
            if frozenset(q) in train_profiles:
                n["profile_identical_to_training"] += 1; continue
            n["eligible"] += 1; pos_total += len(pos)
            n["strict"] += m not in rel
            n["novel_gene"] += not set(pos) & tgenes
            n["had_2019_profile"] += m in usable
            groups.add(frozenset(q))
        out["variants"][v] = dict(n, positives=pos_total, profile_groups=len(groups))
    json.dump(out, open(os.path.join(a.out, "P15B_COUNTS.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
