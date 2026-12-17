"""Generic leakage audit for disease-gene benchmarks with held-out diseases (stand-alone; numpy + scipy only).

python -m evical.leakage_audit --diseases diseases.tsv --pairs pairs.tsv [--train_labels train_labels.tsv]
       [--evidence evidence.tsv] --out <dir>

Inputs (tab-separated, header row):
  diseases.tsv     disease_id, split (train | validation | test), hpo_terms (';'-separated), title (optional)
  pairs.tsv        disease_id, gene_id, support_pmids (optional, ';'-separated): every known association
  train_labels.tsv disease_id, gene_id: the labels a model may see (default: the pairs of training diseases)
  evidence.tsv     kind, gene_id, pmids (';'-separated): label-free evidence records a model may use (PPI, mouse ...)

Direct checks (FAIL when violated):
  L1  no test or validation association is among the labels a model may see
  L2  every disease id is in exactly one split
  L3  no identical HPO profile (same term set) occurs in two splits
Indirect properties (DISCLOSE; report them and stratify results by them):
  L4  near-duplicate profiles: IC-weighted cosine of each test disease to its nearest training disease
  L5  test genes already associated with a training disease (allelic series, locus heterogeneity)
  L6  test diseases whose name stem (numbers, "type 2", inheritance removed) matches a training disease
  L7  evidence records of a test gene that cite a publication supporting that test association
Writes LEAKAGE_AUDIT.json, LEAKAGE_AUDIT.md and test_strata.tsv (one row per test disease, for stratified results).
This tool generalises the audit of protocol P4 (q1_audit.py) to any benchmark given as these files.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re

import numpy as np
import scipy.sparse as sp


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def split_list(x):
    return [t.strip() for t in (x or "").split(";") if t.strip()]


def stem(title):
    t = (title or "").lower().strip()
    for _ in range(3):
        t = re.sub(r"[\s,;:-]*(type|group|class|form)?\s*[0-9ivx]+[a-z]?$", "", t).strip()
        t = re.sub(r"[\s,;:-]*(autosomal|x-linked)\s+(dominant|recessive)$", "", t).strip()
    return t


def ic_cosine(terms_q, terms_t, all_terms):
    """IC-weighted cosine between two lists of term sets (IC from term frequency over all diseases)."""
    vocab = {t: i for i, t in enumerate(sorted({t for ts in all_terms for t in ts}))}
    df = np.zeros(len(vocab))
    for ts in all_terms:
        for t in set(ts):
            df[vocab[t]] += 1
    ic = np.log((len(all_terms) + 1) / (df + 1))

    def mat(L):
        r, c = [], []
        for i, ts in enumerate(L):
            for t in set(ts):
                if t in vocab:
                    r.append(i); c.append(vocab[t])
        M = sp.csr_matrix((ic[c], (r, c)), shape=(len(L), len(vocab)))
        n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); n[n == 0] = 1
        return sp.diags(1 / n) @ M
    return (mat(terms_q) @ mat(terms_t).T).toarray()


def audit(diseases, pairs, train_labels=None, evidence=None):
    checks, strata = [], []

    def add(cid, title, status, evidence_):
        checks.append(dict(id=cid, title=title, status=status, evidence=evidence_))
    split_of = collections.defaultdict(set)
    for r in diseases:
        split_of[r["disease_id"]].add(r["split"].strip().lower())
    multi = sorted(d for d, s in split_of.items() if len(s) > 1)
    add("L2", "Every disease id is in exactly one split", "FAIL" if multi else "PASS",
        dict(diseases=len(split_of), in_several_splits=len(multi), examples=multi[:5]))
    sp_ = {d: next(iter(s)) for d, s in split_of.items()}
    terms = {r["disease_id"]: frozenset(split_list(r.get("hpo_terms"))) for r in diseases}
    title = {r["disease_id"]: r.get("title", "") for r in diseases}
    genes_of = collections.defaultdict(set); support = {}
    for r in pairs:
        genes_of[r["disease_id"]].add(r["gene_id"])
        support[(r["disease_id"], r["gene_id"])] = set(split_list(r.get("support_pmids")))
    seen = {(r["disease_id"], r["gene_id"]) for r in train_labels} if train_labels is not None else \
        {(d, g) for d, gs in genes_of.items() if sp_.get(d) == "train" for g in gs}
    held = {(d, g) for d, gs in genes_of.items() if sp_.get(d) in ("test", "validation") for g in gs}
    leaked = sorted(seen & held)
    leaked_dis = sorted({d for d, _ in seen if sp_.get(d) in ("test", "validation")})
    add("L1", "No test or validation association is among the labels a model may see",
        "FAIL" if leaked or leaked_dis else "PASS",
        dict(visible_labels=len(seen), held_out_pairs=len(held), leaked_pairs=len(leaked),
             held_out_diseases_with_visible_labels=len(leaked_dis), examples=[list(p) for p in leaked[:5]]))
    prof_splits = collections.defaultdict(set)
    for d, ts in terms.items():
        if ts:
            prof_splits[ts].add(sp_[d])
    cross = [p for p, s in prof_splits.items() if len(s) > 1]
    add("L3", "No identical HPO profile occurs in two splits", "FAIL" if cross else "PASS",
        dict(profiles=len(prof_splits), profiles_in_several_splits=len(cross)))
    train = sorted(d for d in sp_ if sp_[d] == "train")
    test = sorted(d for d in sp_ if sp_[d] == "test")
    if train and test:
        S = ic_cosine([terms[d] for d in test], [terms[d] for d in train], [terms[d] for d in sp_])
        nn = S.max(1); nn_id = [train[i] for i in S.argmax(1)]
    else:
        nn, nn_id = np.zeros(len(test)), [""] * len(test)
    train_genes = {g for d in train for g in genes_of.get(d, ())}
    stems = {stem(title[d]) for d in train if title[d]}
    ev_by_gene = collections.defaultdict(list)
    for r in evidence or []:
        ev_by_gene[r["gene_id"]].append((r.get("kind", ""), set(split_list(r.get("pmids")))))
    l7 = collections.Counter()
    for i, d in enumerate(test):
        gs = genes_of.get(d, set())
        shared = collections.Counter()
        for g in gs:
            for kind, pm in ev_by_gene.get(g, ()):
                if pm & support.get((d, g), set()):
                    shared[kind] += 1
        for k in shared:
            l7[k] += 1
        strata.append(dict(disease_id=d, nn_train=nn_id[i], nn_cosine=round(float(nn[i]), 4),
                           gene_seen_in_training=bool(gs & train_genes),
                           same_name_family=bool(title[d]) and stem(title[d]) in stems,
                           evidence_citing_support=";".join(f"{k}:{v}" for k, v in sorted(shared.items()))))
    add("L4", "Near-duplicate phenotype profiles between test and training (IC-weighted cosine)", "DISCLOSE",
        dict(test_diseases=len(test), cosine_ge_0_9=int((nn >= 0.9).sum()),
             quantiles={p: round(float(np.percentile(nn, p)), 3) for p in (50, 90, 99)} if len(nn) else {}))
    add("L5", "Test genes already associated with a training disease", "DISCLOSE",
        dict(test_diseases_with_seen_gene=sum(s["gene_seen_in_training"] for s in strata)))
    add("L6", "Test diseases whose name stem matches a training disease", "DISCLOSE",
        dict(test_diseases_same_family=sum(s["same_name_family"] for s in strata),
             note="needs the title column" if not any(title.values()) else ""))
    add("L7", "Evidence records of a test gene citing a publication that supports the test association", "DISCLOSE",
        dict(test_diseases_affected_by_kind=dict(l7), note="" if evidence else "no evidence file given"))
    overall = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS (with disclosures)"
    checks.sort(key=lambda c: int(c["id"][1:]))
    return dict(overall=overall, checks=checks), strata


def write(out, rep, strata):
    os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, "LEAKAGE_AUDIT.json"), "w"), indent=1)
    md = ["# Leakage audit", "", f"**Overall: {rep['overall']}**", "", "| ID | Check | Status | Key numbers |", "|---|---|---|---|"]
    for c in rep["checks"]:
        ev = {k: v for k, v in c["evidence"].items() if k not in ("note", "examples")}
        md.append(f"| {c['id']} | {c['title']} | {c['status']} | `{json.dumps(ev)}` |")
    md += ["", "L1–L3 are direct leakage (FAIL when violated). L4–L7 are not label leakage but can inflate results; "
           "report them and stratify results by the columns of `test_strata.tsv`."]
    open(os.path.join(out, "LEAKAGE_AUDIT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    with open(os.path.join(out, "test_strata.tsv"), "w", encoding="utf-8", newline="") as fh:
        cols = ["disease_id", "nn_train", "nn_cosine", "gene_seen_in_training", "same_name_family", "evidence_citing_support"]
        w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(strata)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diseases", required=True); ap.add_argument("--pairs", required=True)
    ap.add_argument("--train_labels"); ap.add_argument("--evidence"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep, strata = audit(read_tsv(a.diseases), read_tsv(a.pairs), read_tsv(a.train_labels) if a.train_labels else None,
                        read_tsv(a.evidence) if a.evidence else None)
    write(a.out, rep, strata)
    print(rep["overall"])
    return 0 if not rep["overall"].startswith("FAIL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
