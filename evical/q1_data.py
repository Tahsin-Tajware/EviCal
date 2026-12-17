"""Variant builder for benchmark B (protocol P4): same construction as gencc_build.py, but with configurable
splits/labels, optional evidence filters (by publication) and appended query rows (patients, simulated).

The evaluation queries of a variant are stored as the "validation" split, so every frozen development code
path (gencc_baselines.scorers, ecp.Context, learned fusion, MiGCN graph) evaluates them unchanged.
With no filters and no extra rows the base rows reproduce data_gencc/dev.npz exactly (checked in smoke).
"""
from __future__ import annotations

import collections
import csv
import json
import os

import numpy as np
import scipy.sparse as sp

from .gencc_data import GenCC
from .q1_common import log


class GenCCv(GenCC):
    """GenCC loader whose label-free IC weights come from the first `ic_rows` disease rows (base diseases),
    so appended query rows (patients) never change the features of the frozen model."""

    def __init__(self, root):
        super().__init__(root)
        n = int(self.meta.get("ic_rows", self.nd))
        df = np.asarray((self.Df[:n] > 0).sum(0)).ravel() + np.asarray((self.Gf > 0).sum(0)).ravel()
        self.ic = np.log((n + self.ng + 1) / (df + 1)).astype(np.float32)
        self.query_hp = {int(k): v for k, v in self.meta.get("query_hp", {}).items()}
        self.query_set = {int(k): v for k, v in self.meta.get("query_set", {}).items()}

    def groups(self):
        g = self.meta["profile_group"]
        return {i: g[i] for i in range(self.nd)}


class RawStore:
    """Phase-4 derived files loaded once (final_workspace layout)."""

    def __init__(self, fw):
        D = os.path.join(fw, "Phase4_Protocol", "derived")
        G = os.path.join(fw, "Phase4_Data_Gate")
        self.fw = fw
        self.assign = json.load(open(os.path.join(D, "disease_assignments.json")))
        self.diseases = sorted(self.assign)
        self.didx = {d: i for i, d in enumerate(self.diseases)}
        self.genes = json.load(open(os.path.join(G, "derived", "candidate_gene_universe.json")))
        self.gidx = {g: i for i, g in enumerate(self.genes)}
        self.cohort = json.load(open(os.path.join(D, "cohort.json")))
        self.proj = json.load(open(os.path.join(D, "phenotype_projection.json")))
        self.hp_raw = collections.defaultdict(list)          # all annotated HP terms (for external tools)
        for line in open(os.path.join(G, "derived", "disease_phenotype_evidence.jsonl")):
            r = json.loads(line)
            if r["disease"] in self.didx and r["term"] not in self.hp_raw[r["disease"]]:
                self.hp_raw[r["disease"]].append(r["term"])
        self.mouse = []                                      # (gene index, MP term, pmids)
        for line in open(os.path.join(D, "mouse_records.jsonl")):
            r = json.loads(line)
            if r["gene"] in self.gidx and r["term"] in self.proj:
                self.mouse.append((self.gidx[r["gene"]], r["term"], tuple(r.get("pmids") or ())))
        pa, pb, pp = [], [], []
        for line in open(os.path.join(D, "ppi_records.jsonl")):
            r = json.loads(line)
            a, b = self.gidx.get(r["gene_a"]), self.gidx.get(r["gene_b"])
            if a is None or b is None or a == b:
                continue
            pa.append(min(a, b)); pb.append(max(a, b)); pp.append(tuple(r.get("pmids") or ()))
        self.ppi_a, self.ppi_b, self.ppi_pmids = np.array(pa), np.array(pb), pp
        self.pairs = collections.defaultdict(set)            # disease -> genes (all splits; labels)
        self.support_pmids = collections.defaultdict(set)    # (d, g) -> GenCC support PMIDs
        for r in self.cohort:
            if r["disease"] in self.didx and r["gene"] in self.gidx:
                self.pairs[r["disease"]].add(r["gene"])
                for s in r.get("supports", []):
                    self.support_pmids[(r["disease"], r["gene"])].update(s.get("pmids") or [])
        self.entrez2hgnc, self.symbol = {}, {}
        with open(os.path.join(G, "raw", "hgnc.tsv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                self.symbol[r["hgnc_id"]] = r["symbol"]
                if r.get("entrez_id"):
                    self.entrez2hgnc[str(r["entrez_id"]).split(".")[0]] = r["hgnc_id"]
        self.title = {}
        p = os.path.join(G, "raw", "gencc.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.title.setdefault(r["disease_curie"], r["disease_title"])
        log("RawStore:", len(self.diseases), "diseases,", len(self.genes), "genes,", len(self.mouse), "mouse records,",
            len(pa), "PPI records")

    def split_of(self, d):
        return self.assign[d]["split"]

    def group_of(self, d):
        return self.assign[d]["profile_group"]


def build_variant(store: RawStore, out, *, split_of: dict, train_pairs, eval_pairs, extra=(), ppi_filter=None,
                  mouse_filter=None, tag="variant", query_set=None, aug_pairs=()):
    """split_of: base disease -> 'train' | 'validation' | 'none'. train_pairs/eval_pairs: (disease id, HGNC id).
    extra: [{'id', 'terms' (projectable HP terms), 'raw' (HP terms for external tools), 'group'}] appended as
    evaluation rows (or, with e['split'] == 'aug', as label-carrying augmented TRAINING queries that are never
    neighbours, never labels of the graph and never in IC). aug_pairs: (extra id, HGNC id) labels of 'aug' rows.
    *_filter: (keep_pmid(pmid) -> bool, keep_records_without_pmids)."""
    os.makedirs(out, exist_ok=True)
    proj = store.proj
    base = store.diseases
    diseases = base + [e["id"] for e in extra]
    didx = {d: i for i, d in enumerate(diseases)}
    gidx = store.gidx
    split = [split_of.get(d, "none") for d in base] + [e.get("split", "validation") for e in extra]
    group = [store.group_of(d) for d in base] + [e["group"] for e in extra]
    d_terms = {}
    for d in base:
        ts = {t for t in store.hp_raw.get(d, ()) if t in proj}
        if ts:
            d_terms[didx[d]] = ts

    def keep(pmids, flt):
        if flt is None:
            return True
        fn, keep_empty = flt
        return keep_empty if not pmids else any(fn(p) for p in pmids)

    g_terms = collections.defaultdict(set)
    for g, t, pm in store.mouse:
        if keep(pm, mouse_filter):
            g_terms[g].add(t)
    vocab = {}

    def rows(term_sets, idxs, grow=True):
        r, c = [], []
        for i in idxs:
            anc = set()
            for t in term_sets.get(i, ()):
                anc.update(proj[t])
            for a in sorted(anc):
                if a in vocab or grow:
                    c.append(vocab.setdefault(a, len(vocab))); r.append(i)
        return r, c

    dr, dc = rows(d_terms, range(len(base)))
    gr, gc = rows(g_terms, range(len(store.genes)))
    ex_terms = {len(base) + j: {t for t in e["terms"] if t in proj} for j, e in enumerate(extra)}
    er, ec = rows(ex_terms, range(len(base), len(diseases)), grow=False)
    d_terms.update({k: v for k, v in ex_terms.items() if v})
    V = len(vocab)
    Dm = sp.csr_matrix((np.ones(len(dr) + len(er), np.float32), (dr + er, dc + ec)), shape=(len(diseases), V))
    Gm = sp.csr_matrix((np.ones(len(gr), np.float32), (gr, gc)), shape=(len(store.genes), V))
    cnt, pubs = collections.Counter(), collections.defaultdict(set)
    for a, b, pm in zip(store.ppi_a, store.ppi_b, store.ppi_pmids):
        if not keep(pm, ppi_filter):
            continue
        k = (int(a), int(b))
        cnt[k] += 1
        if ppi_filter is None:
            pubs[k].update(pm)
        else:
            pubs[k].update(p for p in pm if ppi_filter[0](p))
    pk = sorted(cnt)
    np.savez_compressed(os.path.join(out, "dev.npz"),
                        D_data=Dm.data, D_indices=Dm.indices, D_indptr=Dm.indptr, D_shape=Dm.shape,
                        G_data=Gm.data, G_indices=Gm.indices, G_indptr=Gm.indptr, G_shape=Gm.shape,
                        ppi=np.array(pk, np.int64).reshape(-1, 2), ppi_records=np.array([cnt[k] for k in pk], np.int32),
                        ppi_pubs=np.array([len(pubs[k]) for k in pk], np.int32))
    tp = sorted({(didx[d], gidx[g]) for d, g in train_pairs if d in didx and g in gidx})
    ep = sorted({(didx[d], gidx[g]) for d, g in eval_pairs if d in didx and g in gidx})
    assert all(split[d] == "train" for d, _ in tp), "train pair on non-train disease"
    assert all(split[d] == "validation" for d, _ in ep), "eval pair on non-eval disease"
    assert not ({d for d, _ in tp} & {d for d, _ in ep}), "disease is both train and eval"
    ap = sorted({(didx[d], gidx[g]) for d, g in aug_pairs if d in didx and g in gidx})
    assert all(split[d] == "aug" for d, _ in ap), "aug pair on non-aug row"
    qhp = {}
    for d, _ in ep:
        qhp[str(d)] = extra[d - len(base)]["raw"] if d >= len(base) else store.hp_raw.get(base[d], [])
    meta = dict(source_hashes={}, variant=tag, diseases=diseases, genes=store.genes, split=split, profile_group=group,
                train_pairs=tp, validation_pairs=ep, aug_pairs=ap, ic_rows=len(base), query_hp=qhp,
                query_set={str(didx[k]): v for k, v in (query_set or {}).items() if k in didx},
                counts=dict(diseases=len(diseases), extra_rows=len(extra), aug_rows=len({d for d, _ in ap}),
                            train_diseases=len({d for d, _ in tp}),
                            train_pairs=len(tp), eval_queries=len({d for d, _ in ep}), eval_pairs=len(ep),
                            genes_with_mouse=int(np.diff(Gm.indptr).astype(bool).sum()), ppi_pairs=len(pk),
                            ppi_pairs_ge2pubs=int(sum(len(pubs[k]) >= 2 for k in pk)), vocab=V))
    json.dump(meta, open(os.path.join(out, "dev.json"), "w"))
    vlist = [None] * V
    for t, i in vocab.items():
        vlist[i] = t
    used = set().union(*d_terms.values(), *g_terms.values()) if (d_terms or g_terms) else set()
    json.dump(dict(vocab=vlist, disease_terms={str(k): sorted(v) for k, v in d_terms.items()},
                   gene_terms={str(k): sorted(v) for k, v in g_terms.items()},
                   ancestors={t: [vocab[x] for x in proj[t] if x in vocab] for t in sorted(used)}),
              open(os.path.join(out, "terms.json"), "w"))
    log(f"variant {tag}:", json.dumps(meta["counts"]))
    return meta["counts"]


def same_as_dev(variant_dir, dev_dir, n_base):
    """Smoke check: base rows of an unfiltered variant equal the frozen dev package."""
    a = np.load(os.path.join(variant_dir, "dev.npz")); b = np.load(os.path.join(dev_dir, "dev.npz"))
    Da = sp.csr_matrix((a["D_data"], a["D_indices"], a["D_indptr"]), shape=tuple(a["D_shape"]))[:n_base]
    Db = sp.csr_matrix((b["D_data"], b["D_indices"], b["D_indptr"]), shape=tuple(b["D_shape"]))
    ok = Da.shape == Db.shape and (Da != Db).nnz == 0
    for k in ("G_data", "G_indices", "G_indptr", "ppi", "ppi_records", "ppi_pubs"):
        ok = ok and np.array_equal(a[k], b[k])
    return bool(ok)
