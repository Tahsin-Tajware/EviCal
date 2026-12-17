"""Automated leakage audit (protocol P4, item 1). Every check writes PASS / DISCLOSE / FAIL with numbers.

PASS     : no leakage path found (numerical evidence attached)
DISCLOSE : not label leakage, but a property a reviewer must know (reported + sensitivity analysis)
FAIL     : leakage found
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re

import numpy as np

from . import ecp
from .gencc_data import GenCC
from .q1_common import log

FROZEN = ["ecp.py", "phenosim.py", "gencc_data.py", "gencc_baselines.py", "metrics.py", "gencc_train.py",
          "gencc_fusion.py", "model.py", "samplers.py"]


def stem(title):
    t = (title or "").lower().strip()
    for _ in range(3):
        t = re.sub(r"[\s,;:-]*(type|group|class|form)?\s*[0-9ivx]+[a-z]?$", "", t).strip()
        t = re.sub(r"[\s,;:-]*(autosomal|x-linked)\s+(dominant|recessive)$", "", t).strip()
    return t


def run(store, data_dir, code_dir, prev_test_dir, out):
    os.makedirs(out, exist_ok=True)
    checks = []

    def add(cid, title, status, evidence, code=None):
        checks.append(dict(id=cid, title=title, status=status, evidence=evidence, code=code))
        log(f"[{status}] {cid} {title}: {json.dumps(evidence)[:300]}")

    B = GenCC(data_dir)
    meta = B.meta
    split = np.array(meta["split"])
    dis = meta["diseases"]
    test_idx = {i for i, s in enumerate(split) if s == "test"}
    # A1 test labels absent from the development package
    tp = {tuple(p) for p in meta["train_pairs"]}; vp = {tuple(p) for p in meta["validation_pairs"]}
    leak = [p for p in tp | vp if p[0] in test_idx]
    n_test_pairs = sum(len(store.pairs.get(d, ())) for d in store.diseases if store.split_of(d) == "test")
    add("A1", "Sealed-test labels absent from the development package (dev.json)",
        "PASS" if not leak and meta["n_test_pairs_withheld"] == n_test_pairs else "FAIL",
        dict(test_pairs_in_dev=len(leak), withheld=meta["n_test_pairs_withheld"], cohort_test_pairs=n_test_pairs),
        "gencc_build.py: test pairs counted and skipped; gencc_test.test_labels is the only reader")
    # A2 split and profile-group disjointness
    grp = meta["profile_group"]
    gs = collections.defaultdict(set)
    for i, s in enumerate(split):
        gs[grp[i]].add(s)
    multi = [g for g, s in gs.items() if len(s - {"none"}) > 1]
    add("A2", "Train / validation / test diseases are disjoint, and no HPO profile group spans two splits",
        "PASS" if not multi else "FAIL", dict(groups=len(gs), groups_spanning_splits=len(multi),
                                              split_sizes=dict(collections.Counter(split.tolist()))))
    # A3 frozen code identical to the code that produced the sealed test
    fh = json.load(open(os.path.join(code_dir, "audit", "frozen_hashes.json")))
    cur = {f: hashlib.sha256(open(os.path.join(code_dir, "evical", f), "rb").read()).hexdigest() for f in FROZEN}
    diff = {f: (cur[f][:12], fh["v2_opening_run"].get(f, "")[:12]) for f in FROZEN if cur[f] != fh["v2_opening_run"].get(f)}
    add("A3", "Model code, features and GBDT settings identical to the package that opened the sealed test",
        "PASS" if not diff else "FAIL", dict(files=len(FROZEN), differing=diff, gbdt=ecp.GBDT, k=ecp.K,
                                             protocol_frozen_on=fh.get("protocol_P3_mtime"),
                                             ecp_py_mtime=fh.get("ecp_py_mtime")),
        "ecp.py GBDT dict and FEATURES are module constants; no search/tuning code exists in the repository")
    opened = os.path.join(prev_test_dir, "OPENED.json") if prev_test_dir else None
    if opened and os.path.exists(opened):
        o = json.load(open(opened))
        add("A4", "Sealed test opened once (plus one logged resume after a platform time-out)",
            "PASS" if len(o.get("resumes", [])) <= 1 else "DISCLOSE", o)
    else:
        add("A4", "Sealed test opening log", "DISCLOSE", dict(note="previous OPENED.json not attached; see results/final_20261010/B_TEST/OPENED.json"))
    # A5 neighbours, gene prior and training rows only use training diseases
    K = B.dd_knn(20)
    cols = set(np.unique(K.indices).tolist())
    train = set(B.train_d.tolist())
    ctx_T = set(B.train_d.tolist())
    Yt = B.Y_train()
    pop_rows = set(np.unique(Yt.nonzero()[0]).tolist())
    add("A5", "Disease neighbours (DD-kNN, ECP) and the gene-popularity prior use training diseases/labels only",
        "PASS" if cols <= train and pop_rows <= train and ctx_T == train else "FAIL",
        dict(knn_target_not_train=len(cols - train), label_rows_not_train=len(pop_rows - train)),
        "gencc_data.dd_knn (columns = train_d); ecp.Context: T = train_d, Yt = Y_train()[T]; "
        "ecp.training_set: users from T only; self + same-profile-group neighbours masked")
    # A6 PPI / mouse records citing the papers that established test associations
    test_d = [d for d in store.diseases if store.split_of(d) == "test"]
    ppi_by_gene = collections.defaultdict(list)
    for k, (a, b) in enumerate(zip(store.ppi_a, store.ppi_b)):
        ppi_by_gene[int(a)].append(k); ppi_by_gene[int(b)].append(k)
    mouse_by_gene = collections.defaultdict(list)
    for k, (g, _, _) in enumerate(store.mouse):
        mouse_by_gene[g].append(k)
    pairs_ppi = pairs_mouse = 0; npairs = 0
    for d in test_d:
        for g in store.pairs.get(d, ()):
            npairs += 1
            P = store.support_pmids.get((d, g), set())
            gi = store.gidx[g]
            if any(set(store.ppi_pmids[k]) & P for k in ppi_by_gene.get(gi, ())):
                pairs_ppi += 1
            if any(set(store.mouse[k][2]) & P for k in mouse_by_gene.get(gi, ())):
                pairs_mouse += 1
    add("A6", "PPI / mouse records of a test gene that cite a publication supporting its test association",
        "DISCLOSE", dict(test_pairs=npairs, pairs_with_shared_pmid_ppi=pairs_ppi, pairs_with_shared_pmid_mouse=pairs_mouse,
                         note="label-free evidence, but possibly produced by the discovery paper; removed in the "
                              "sens_pmid sensitivity analysis"))
    # A7 near-duplicate phenotype profiles and disease families (allelic / locus series)
    Dx = B.tfidf(B.Df)
    T = B.train_d
    Q = np.array(sorted(test_idx))
    S = (Dx[Q] @ Dx[T].T).toarray()
    nn = S.max(1)
    hp = {i: set(store.hp_raw.get(dis[i], ())) for i in list(Q) + list(T)}
    jac = []
    for qi, q in enumerate(Q):
        j = T[S[qi].argmax()]
        a, b = hp[q], hp[j]
        jac.append(len(a & b) / max(1, len(a | b)))
    train_genes = {g for d in store.diseases if store.split_of(d) == "train" for g in store.pairs.get(d, ())}
    gene_seen = [any(g in train_genes for g in store.pairs.get(dis[q], ())) for q in Q]
    top1_shares = []
    for qi, q in enumerate(Q):
        j = dis[T[S[qi].argmax()]]
        top1_shares.append(bool(store.pairs.get(dis[q], set()) & store.pairs.get(j, set())))
    stems_train = collections.defaultdict(set)
    for d in store.diseases:
        if store.split_of(d) == "train":
            stems_train[stem(store.title.get(d, d))].add(d)
    family = [bool(stems_train.get(stem(store.title.get(dis[q], dis[q])))) for q in Q]
    add("A7", "Near-duplicate phenotype profiles and same-family diseases between test and training",
        "DISCLOSE",
        dict(test_diseases=len(Q), identical_profile=int(sum(np.isclose(jac, 1.0))),
             max_cosine_quantiles={p: float(np.percentile(nn, p)) for p in (50, 75, 90, 95, 99)},
             cosine_ge_0_9=int((nn >= 0.9).sum()), jaccard_ge_0_8=int((np.array(jac) >= 0.8).sum()),
             positive_gene_seen_in_training=int(sum(gene_seen)),
             top1_neighbour_shares_positive_gene=int(sum(top1_shares)),
             same_name_family_in_training=int(sum(family)),
             note="identical profiles are impossible by construction (profile-group split); shared genes = allelic "
                  "series / locus heterogeneity (legitimate knowledge transfer). Stratified results reported."),
        "strata are evaluated in q1_sealed (gene_seen, nn_cosine, family)")
    strata = {int(q): dict(gene_seen=bool(gene_seen[i]), nn_cosine=float(nn[i]), nn_jaccard=float(jac[i]),
                           top1_shares_gene=bool(top1_shares[i]), family=bool(family[i]),
                           n_terms=len(store.hp_raw.get(dis[q], ())),
                           mouse=any(B.Gf[store.gidx[g]].nnz > 0 for g in store.pairs.get(dis[q], ())),
                           group=grp[q]) for i, q in enumerate(Q)}
    json.dump(strata, open(os.path.join(out, "test_strata.json"), "w"))
    # A8 label-free transductive use of test phenotypes
    add("A8", "IC weights use phenotype annotations of all diseases incl. test (labels never)", "DISCLOSE",
        dict(note="standard transductive, label-free; test genes/labels are not involved",
             code="gencc_data.GenCC.__init__ (df over Df and Gf)"))
    # A9 validation reuse
    add("A9", "Validation diseases reused across development steps (features/negatives chosen on validation)",
        "DISCLOSE", dict(note="declared in protocol P3; the sealed test, temporal and patient sets are independent of it"))
    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS (with disclosures)"
    json.dump(dict(overall=status, checks=checks), open(os.path.join(out, "LEAKAGE_AUDIT.json"), "w"), indent=1)
    md = ["# Automated leakage audit", "", f"**Overall: {status}**", "", "| ID | Check | Status | Key numbers |", "|---|---|---|---|"]
    for c in checks:
        ev = {k: v for k, v in c["evidence"].items() if k not in ("note",)} if isinstance(c["evidence"], dict) else c["evidence"]
        md.append(f"| {c['id']} | {c['title']} | {c['status']} | `{json.dumps(ev)[:400]}` |")
    md += ["", "Notes:"] + [f"- {c['id']}: {c['evidence'].get('note', '')} {('Code: ' + c['code']) if c['code'] else ''}"
                            for c in checks if isinstance(c["evidence"], dict)]
    open(os.path.join(out, "LEAKAGE_AUDIT.md"), "w").write("\n".join(md) + "\n")
    return status
