"""Label-free gene-level biology for ECP-v2 (protocol P5). None of these resources uses disease-gene labels.

constraint : gnomAD v2.1.1 loss-of-function metrics (LOEUF = oe_lof_upper, pLI, missense Z); released 2019
paralogs   : Ensembl BioMart human paralogues (sequence-based gene trees); weight = max(%id both directions)/100
tissue     : GTEx v8 median TPM (2019). Per gene: z-score of log2(TPM+1) across tissues, max per organ system.
             Disease side: fraction of its HPO terms below each organ system (HPO top level, hp.obo); the
             organ-system -> tissue map below was fixed a priori (P5) and never tuned.
All tables are cached in <work>/gene_priors/ with source URL, size and SHA-256 (PRIORS_META.json).
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import scipy.sparse as sp

from .q1_common import log
from .q1_external import download

GNOMAD = "https://storage.googleapis.com/gcp-public-data--gnomad/release/2.1.1/constraint/gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz"
GTEX = "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
BIOMART_HOSTS = ["https://useast.ensembl.org", "https://asia.ensembl.org", "https://www.ensembl.org"]
BIOMART_QUERY = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" '
                 'header="1" uniqueRows="1" datasetConfigVersion="0.6"><Dataset name="hsapiens_gene_ensembl" interface="default">'
                 '<Attribute name="ensembl_gene_id"/><Attribute name="hsapiens_paralog_ensembl_gene"/>'
                 '<Attribute name="hsapiens_paralog_perc_id"/><Attribute name="hsapiens_paralog_perc_id_r1"/></Dataset></Query>')
# HPO organ system (child of HP:0000118) -> GTEx tissue-name prefixes. Fixed a priori; systems without a GTEx
# tissue (eye, ear, limbs, growth, ...) carry no tissue signal.
SYSTEM_TISSUES = {
    "HP:0000707": ["Brain", "Nerve", "Pituitary"],                                    # nervous system
    "HP:0001626": ["Heart", "Artery"],                                                # cardiovascular
    "HP:0002086": ["Lung"],                                                           # respiratory
    "HP:0025031": ["Colon", "Esophagus", "Stomach", "Small Intestine", "Liver", "Pancreas"],  # digestive
    "HP:0000119": ["Kidney", "Bladder", "Testis", "Ovary", "Uterus", "Prostate", "Vagina", "Cervix", "Fallopian"],  # genitourinary
    "HP:0003011": ["Muscle"],                                                         # musculature
    "HP:0000924": ["Cells - Cultured fibroblasts"],                                   # skeletal (connective proxy)
    "HP:0001574": ["Skin"],                                                           # integument
    "HP:0001871": ["Whole Blood", "Spleen", "Cells - EBV"],                           # blood
    "HP:0002715": ["Spleen", "Whole Blood", "Cells - EBV"],                           # immune
    "HP:0000818": ["Thyroid", "Adrenal", "Pituitary", "Pancreas"],                    # endocrine
    "HP:0001939": ["Liver", "Kidney"],                                                # metabolism / homeostasis
    "HP:0000769": ["Breast"],                                                         # breast
}
SYSTEMS = sorted(SYSTEM_TISSUES)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class GenePriors:
    """Arrays aligned to store.genes: loeuf, pli, mis_z (NaN if missing), paralog matrix P (ng x ng, weights),
    system scores Sg (ng x S, NaN if gene absent from GTEx), expr_max (ng). Also hp_systems(term) -> set."""

    def __init__(self, store, work, hpo):
        self.dir = os.path.join(work, "gene_priors"); os.makedirs(self.dir, exist_ok=True)
        self.store, self.hpo = store, hpo
        ng = len(store.genes)
        self.meta = {}
        ens2g, sym2g = {}, {}
        import csv
        with open(os.path.join(store.fw, "Phase4_Data_Gate", "raw", "hgnc.tsv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                gi = store.gidx.get(r["hgnc_id"])
                if gi is None:
                    continue
                if r.get("ensembl_gene_id"):
                    ens2g[r["ensembl_gene_id"]] = gi
                sym2g[r["symbol"]] = gi
        self.ens2g, self.sym2g = ens2g, sym2g
        self.loeuf = np.full(ng, np.nan, np.float32); self.pli = np.full(ng, np.nan, np.float32)
        self.mis_z = np.full(ng, np.nan, np.float32)
        self._constraint()
        self.P = sp.csr_matrix((ng, ng), dtype=np.float32)
        self._paralogs()
        self.Sg = np.full((ng, len(SYSTEMS)), np.nan, np.float32); self.expr_max = np.full(ng, np.nan, np.float32)
        self._gtex()
        self._sys_cache = {}
        json.dump(self.meta, open(os.path.join(self.dir, "PRIORS_META.json"), "w"), indent=1)
        log("gene priors:", json.dumps({k: v.get("genes_covered") for k, v in self.meta.items()}))

    def _constraint(self):
        try:
            p = download(GNOMAD, os.path.join(self.dir, "gnomad_v2.1.1_lof_metrics.txt.bgz"), 1_000_000)
            n = 0
            with gzip.open(p, "rt") as fh:
                head = fh.readline().rstrip("\n").split("\t"); H = {k: i for i, k in enumerate(head)}
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    gi = self.ens2g.get(f[H["gene_id"]]) if "gene_id" in H else None
                    gi = gi if gi is not None else self.sym2g.get(f[H["gene"]])
                    if gi is None or not np.isnan(self.loeuf[gi]):
                        continue

                    def num(k):
                        try:
                            return float(f[H[k]])
                        except (ValueError, KeyError):
                            return np.nan
                    self.loeuf[gi], self.pli[gi], self.mis_z[gi] = num("oe_lof_upper"), num("pLI"), num("mis_z"); n += 1
            self.meta["constraint"] = dict(url=GNOMAD, sha256=_sha(p), genes_covered=int(n))
        except Exception as e:  # noqa: BLE001
            self.meta["constraint"] = dict(url=GNOMAD, error=repr(e)[:300], genes_covered=0)

    def _paralogs(self):
        p = os.path.join(self.dir, "ensembl_paralogs.tsv")
        err = None
        if not (os.path.exists(p) and os.path.getsize(p) > 1_000_000):
            for host in BIOMART_HOSTS:
                try:
                    log("BioMart paralogs from", host)
                    data = urllib.parse.urlencode({"query": BIOMART_QUERY}).encode()
                    req = urllib.request.Request(host + "/biomart/martservice", data=data,
                                                 headers={"User-Agent": "Mozilla/5.0 (thesis-benchmark)"})
                    with urllib.request.urlopen(req, timeout=900) as r, open(p + ".part", "wb") as fh:
                        fh.write(r.read())
                    txt = open(p + ".part", encoding="utf-8", errors="ignore").read(2000)
                    if "Gene stable ID" in txt and os.path.getsize(p + ".part") > 1_000_000:
                        os.replace(p + ".part", p); break
                    err = "unexpected BioMart response: " + txt[:200]
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:300]
        if not os.path.exists(p):
            self.meta["paralogs"] = dict(source="Ensembl BioMart", error=err, genes_covered=0); return
        r, c, w = [], [], []
        with open(p, encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) < 4 or not f[1]:
                    continue
                a, b = self.ens2g.get(f[0]), self.ens2g.get(f[1])
                if a is None or b is None or a == b:
                    continue
                try:
                    wt = max(float(f[2] or 0), float(f[3] or 0)) / 100.0
                except ValueError:
                    continue
                r.append(a); c.append(b); w.append(wt)
        ng = len(self.store.genes)
        M = sp.csr_matrix((np.array(w, np.float32), (r, c)), shape=(ng, ng))
        M.sum_duplicates()
        self.P = M.maximum(M.T).tocsr()
        self.P.data = np.minimum(self.P.data, 1.0)
        self.meta["paralogs"] = dict(source="Ensembl BioMart hsapiens_paralog (current release)", sha256=_sha(p),
                                     pairs=int(self.P.nnz // 2), genes_covered=int((self.P.getnnz(1) > 0).sum()))

    def _gtex(self):
        try:
            p = download(GTEX, os.path.join(self.dir, "gtex_v8_median_tpm.gct.gz"), 1_000_000)
            with gzip.open(p, "rt") as fh:
                fh.readline(); fh.readline()
                head = fh.readline().rstrip("\n").split("\t")
                tissues = head[2:]
                cols = {s: [i for i, t in enumerate(tissues) if any(t.startswith(px) for px in SYSTEM_TISSUES[s])] for s in SYSTEMS}
                n = 0
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    gi = self.ens2g.get(f[0].split(".")[0])
                    if gi is None:
                        continue
                    x = np.log2(np.array(f[2:], float) + 1.0)
                    sd = x.std()
                    z = (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
                    self.Sg[gi] = [z[cols[s]].max() if cols[s] else np.nan for s in SYSTEMS]
                    self.expr_max[gi] = x.max(); n += 1
            self.meta["tissue"] = dict(url=GTEX, sha256=_sha(p), genes_covered=int(n),
                                       system_tissues={s: [tissues[i] for i in cols[s]] for s in SYSTEMS})
        except Exception as e:  # noqa: BLE001
            self.meta["tissue"] = dict(url=GTEX, error=repr(e)[:300], genes_covered=0)

    # ---------------------------------------------------------------------------------------------- disease side
    def systems_of(self, term):
        if term not in self._sys_cache:
            out, seen, frontier = set(), set(), [term]
            while frontier and self.hpo is not None:
                nxt = []
                for t in frontier:
                    if t in seen:
                        continue
                    seen.add(t)
                    if t in SYSTEM_TISSUES:
                        out.add(t)
                    nxt += self.hpo.parents.get(t, [])
                frontier = nxt
            self._sys_cache[term] = out
        return self._sys_cache[term]

    def disease_weights(self, term_lists):
        """[n, S] fraction of each query's HPO terms under each organ system (rows may be all zero)."""
        W = np.zeros((len(term_lists), len(SYSTEMS)), np.float32)
        si = {s: i for i, s in enumerate(SYSTEMS)}
        for k, ts in enumerate(term_lists):
            if not ts:
                continue
            for t in ts:
                for s in self.systems_of(t):
                    W[k, si[s]] += 1.0 / len(ts)
        return W
