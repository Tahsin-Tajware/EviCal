"""Build benchmark B (GenCC Mendelian cohort, unseen-disease gene ranking) from Phase-4 raw derived files.

Outputs (dev package; NO test labels):
  data_gencc/dev.npz   : sparse feature matrices (disease x uPheno, gene x uPheno), PPI edges + record counts
  data_gencc/dev.json  : ids, splits, train/validation positive pairs, hashes, counts
Test-split disease ids are kept (they are nodes with phenotype features, which are available at
inference), but their gene labels are never written. `python -m migcn_thesis.gencc_build <final_workspace> <out>`
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys

import numpy as np
import scipy.sparse as sp


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(fw: str, out: str):
    os.makedirs(out, exist_ok=True)
    P = lambda *a: os.path.join(fw, *a)
    files = {k: P(*v) for k, v in {
        "cohort": ("Phase4_Protocol", "derived", "cohort.json"),
        "assign": ("Phase4_Protocol", "derived", "disease_assignments.json"),
        "proj": ("Phase4_Protocol", "derived", "phenotype_projection.json"),
        "mouse": ("Phase4_Protocol", "derived", "mouse_records.jsonl"),
        "ppi": ("Phase4_Protocol", "derived", "ppi_records.jsonl"),
        "dpheno": ("Phase4_Data_Gate", "derived", "disease_phenotype_evidence.jsonl"),
        "genes": ("Phase4_Data_Gate", "derived", "candidate_gene_universe.json"),
    }.items()}
    hashes = {k: sha(v) for k, v in files.items()}
    genes = json.load(open(files["genes"]))
    gidx = {g: i for i, g in enumerate(genes)}
    assign = json.load(open(files["assign"]))
    diseases = sorted(assign)
    didx = {d: i for i, d in enumerate(diseases)}
    split = np.array([assign[d]["split"] for d in diseases])
    group = [assign[d]["profile_group"] for d in diseases]
    # labels: train + validation only (test labels never leave this function)
    pos = {"train": set(), "validation": set()}
    n_test_pairs = 0
    for rec in json.load(open(files["cohort"])):
        d, g = rec["disease"], rec["gene"]
        if d not in didx or g not in gidx:
            continue
        s = assign[d]["split"]
        if s == "test":
            n_test_pairs += 1
            continue
        pos[s].add((didx[d], gidx[g]))
    proj = json.load(open(files["proj"]))
    # disease phenotypes (HP) -> uPheno ancestors (asserted is_a projection from Phase 4)
    d_terms = collections.defaultdict(set)
    for line in open(files["dpheno"]):
        r = json.loads(line)
        if r["disease"] in didx and r["term"] in proj:
            d_terms[didx[r["disease"]]].add(r["term"])
    g_terms = collections.defaultdict(set)
    for line in open(files["mouse"]):
        r = json.loads(line)
        if r["gene"] in gidx and r["term"] in proj:
            g_terms[gidx[r["gene"]]].add(r["term"])
    vocab = {}
    def rows(term_sets, n):
        r, c = [], []
        for i in range(n):
            anc = set()
            for t in term_sets.get(i, ()):
                anc.update(proj[t])
            for a in sorted(anc):
                c.append(vocab.setdefault(a, len(vocab))); r.append(i)
        return r, c
    dr, dc = rows(d_terms, len(diseases))
    gr, gc = rows(g_terms, len(genes))
    V = len(vocab)
    Dm = sp.csr_matrix((np.ones(len(dr), np.float32), (dr, dc)), shape=(len(diseases), V))
    Gm = sp.csr_matrix((np.ones(len(gr), np.float32), (gr, gc)), shape=(len(genes), V))
    # PPI: undirected gene pairs with record and publication counts
    cnt, pubs = collections.Counter(), collections.defaultdict(set)
    for line in open(files["ppi"]):
        r = json.loads(line)
        a, b = gidx.get(r["gene_a"]), gidx.get(r["gene_b"])
        if a is None or b is None or a == b:
            continue
        k = (a, b) if a < b else (b, a)
        cnt[k] += 1; pubs[k].update(r["pmids"])
    pk = sorted(cnt)
    ppi = np.array(pk, np.int64)
    ppi_rec = np.array([cnt[k] for k in pk], np.int32)
    ppi_pub = np.array([len(pubs[k]) for k in pk], np.int32)
    np.savez_compressed(os.path.join(out, "dev.npz"),
                        D_data=Dm.data, D_indices=Dm.indices, D_indptr=Dm.indptr, D_shape=Dm.shape,
                        G_data=Gm.data, G_indices=Gm.indices, G_indptr=Gm.indptr, G_shape=Gm.shape,
                        ppi=ppi, ppi_records=ppi_rec, ppi_pubs=ppi_pub)
    meta = dict(source_hashes=hashes, diseases=diseases, genes=genes, split=split.tolist(), profile_group=group,
                train_pairs=sorted(pos["train"]), validation_pairs=sorted(pos["validation"]),
                n_test_pairs_withheld=n_test_pairs, vocab_size=V,
                counts=dict(diseases=len(diseases), genes=len(genes),
                            split={s: int((split == s).sum()) for s in ("train", "validation", "test")},
                            diseases_with_phenotype=int(np.diff(Dm.indptr).astype(bool).sum()),
                            genes_with_mouse=int(np.diff(Gm.indptr).astype(bool).sum()),
                            ppi_pairs=len(pk), train_pairs=len(pos["train"]), validation_pairs=len(pos["validation"])))
    json.dump(meta, open(os.path.join(out, "dev.json"), "w"))
    vlist = [None] * len(vocab)
    for t, i in vocab.items():
        vlist[i] = t
    used = set().union(*d_terms.values(), *g_terms.values())
    json.dump(dict(vocab=vlist,
                   disease_terms={str(k): sorted(v) for k, v in d_terms.items()},
                   gene_terms={str(k): sorted(v) for k, v in g_terms.items()},
                   ancestors={t: [vocab[x] for x in proj[t]] for t in sorted(used)}),
              open(os.path.join(out, "terms.json"), "w"))
    meta["out_hashes"] = {f: sha(os.path.join(out, f)) for f in ("dev.npz", "dev.json", "terms.json")}
    json.dump({k: v for k, v in meta.items() if k in ("source_hashes", "counts", "n_test_pairs_withheld",
                                                       "vocab_size", "out_hashes")},
              open(os.path.join(out, "BUILD_SUMMARY.json"), "w"), indent=1)
    print(json.dumps(meta["counts"], indent=1), "test pairs withheld:", n_test_pairs)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
