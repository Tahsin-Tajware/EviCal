"""Protocol P12 (exploratory): INDIGENA (Zhapa-Camacho & Hoehndorf, 2026) on benchmark C (configs/protocol_P12_indigena.json).

python -m evical.p12_indigena --stage export|score --repo <INDIGENA checkout> --fw <fw> --work <dir> --out <dir>
       --benchC <sealed dir> [--mini]
INDIGENA's own code (no licence, not redistributed) runs unchanged through indigena_runner.py (stages project, train).
This module writes INDIGENA's input files from our data (export) and, after training, scores every benchmark-C query
over the 19,298-gene universe with INDIGENA's inductive BMA (score), saving the arm like every P10 arm.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil

import numpy as np

BORG = "http://mowl.borg/"
OBO = "http://purl.obolibrary.org/obo/"


def iri(term):
    return OBO + term.replace(":", "_")


def node(curie):
    return BORG + curie.replace(":", "_")


def graph_entities(edges_file):
    ents = set()
    with open(edges_file) as fh:
        for line in fh:
            s, _, d = line.rstrip("\n").split("\t")
            ents.add(s); ents.add(d)
    return ents


def gene_phenotypes(store, ents):
    """{HGNC id: sorted MP IRIs in the graph} from the mouse records ECP uses."""
    g2p = {}
    for gi, term, _ in store.mouse:
        t = iri(term)
        if t in ents:
            g2p.setdefault(store.genes[gi], set()).add(t)
    return {g: sorted(v) for g, v in g2p.items()}


def disease_phenotypes(terms, ents):
    return sorted({iri(t) for t in terms if iri(t) in ents})


def export(store, queries, labels, data_dir, edges_file, mini=False):
    """INDIGENA's data/ files: gene_phenotypes.csv, disease_phenotypes.csv (B + C; INDIGENA's inductive mode keeps the
    test diseases out of the graph), gene_diseases.csv = training associations, fold_0 train/test."""
    ents = graph_entities(edges_file)
    g2p = gene_phenotypes(store, ents)
    d2p = {d: disease_phenotypes(store.hp_raw.get(d, ()), ents) for d in store.diseases}
    if mini:
        queries = queries[:25]
    q2p = {q["id"]: disease_phenotypes(q.get("raw") or q.get("terms") or (), ents) for q in queries}
    train = sorted((g, d) for d in store.diseases for g in store.pairs.get(d, ()) if g in g2p and d2p[d])
    train_genes = {g for g, _ in train}
    test = sorted((g, q) for q in q2p for g in labels["positives"][q] if g in train_genes and q2p[q])
    os.makedirs(os.path.join(data_dir, "gene_disease_folds", "fold_0"), exist_ok=True)

    def write(path, header, rows):
        with open(os.path.join(data_dir, path), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    write("gene_phenotypes.csv", ["Gene", "Phenotype"], [(node(g), p) for g in sorted(g2p) for p in g2p[g]])
    write("disease_phenotypes.csv", ["Disease", "Phenotype"],
          [(node(d), p) for d in sorted(d2p) for p in d2p[d]] + [(node(q), p) for q in sorted(q2p) for p in q2p[q]])
    write("gene_diseases.csv", ["Gene", "Disease"], [(node(g), node(d)) for g, d in train])
    write(os.path.join("gene_disease_folds", "fold_0", "train.csv"), ["Gene", "Disease"], [(node(g), node(d)) for g, d in train])
    write(os.path.join("gene_disease_folds", "fold_0", "test.csv"), ["Gene", "Disease"], [(node(g), node(q)) for g, q in test])
    info = dict(graph_entities=len(ents), genes_with_mp=len(g2p), b_pairs=sum(len(v) for v in store.pairs.values()),
                training_pairs=len(train), training_genes=len(train_genes), training_diseases=len({d for _, d in train}),
                queries=len(q2p), queries_without_terms=sum(1 for v in q2p.values() if not v), test_file_pairs=len(test))
    json.dump(info, open(os.path.join(data_dir, "P12_EXPORT.json"), "w"), indent=1)
    return info


def bma_blocks(compare, gene_vecs, counts, dis_vecs, block=512):
    """INDIGENA's compare_vectorized(criterion='bma') over genes in blocks; each gene's score equals one full call.
    gene_vecs: list of (n_i, d) arrays; counts: phenotype counts; dis_vecs: (m, d)."""
    import torch as th
    out = np.zeros(len(gene_vecs), np.float64)
    dv = th.as_tensor(dis_vecs, dtype=th.float32)
    for s in range(0, len(gene_vecs), block):
        part = gene_vecs[s:s + block]
        mx = max(len(v) for v in part)
        pad = th.zeros(len(part), mx, dv.shape[1])
        for i, v in enumerate(part):
            pad[i, :len(v)] = th.as_tensor(v, dtype=th.float32)
        out[s:s + len(part)] = compare(pad, dv, th.as_tensor(counts[s:s + len(part)], dtype=th.float32), criterion="bma").double().numpy()
    return out


def score(store, B, queries, emb, ent2id, compare, data_dir):
    """(Q, ng) scores: BMA for genes with MP terms in the graph; others below; popularity tie-break added later."""
    g2p = {}
    with open(os.path.join(data_dir, "gene_phenotypes.csv")) as fh:
        for r in csv.DictReader(fh):
            g2p.setdefault(r["Gene"][len(BORG):].replace("_", ":", 1), []).append(r["Phenotype"])
    genes = B.meta["genes"]
    scored = [j for j, g in enumerate(genes) if g in g2p and all(p in ent2id for p in g2p[g])]
    vecs = [emb[[ent2id[p] for p in g2p[genes[j]]]] for j in scored]
    counts = np.array([len(g2p[genes[j]]) for j in scored], np.float32)
    qraw = {q["id"]: q.get("raw") or q.get("terms") or () for q in queries}
    S = np.full((len(B.val_queries), B.ng), -1.0)
    empty = 0
    for i, q in enumerate(B.val_queries):
        did = B.meta["diseases"][int(q)]
        terms = [p for p in (iri(t) for t in qraw[did]) if p in ent2id]
        if not terms:
            S[i, scored] = 0.0; empty += 1; continue
        S[i, scored] = bma_blocks(compare, vecs, counts, emb[[ent2id[p] for p in sorted(set(terms))]])
    return S, dict(scored_genes=len(scored), queries_without_terms=empty)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("stage", "repo", "fw", "work", "out", "benchC"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--mini", action="store_true")
    a = ap.parse_args(argv)
    from . import q1_specs
    from .p10_final import benchC_spec, load_sealed
    from .p5_run import build, with_aug, write_meta
    from .q1_data import RawStore
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    queries, labels, _ = load_sealed(a.benchC)
    store = RawStore(a.fw)
    data_dir = os.path.join(a.repo, "data")
    edges = os.path.join(data_dir, "upheno_owl2vecstar_edges.tsv")
    if a.stage == "export":
        info = export(store, queries, labels, data_dir, edges, a.mini)
        shutil.copy(os.path.join(data_dir, "P12_EXPORT.json"), os.path.join(a.out, "P12_EXPORT.json"))
        print(json.dumps(info, indent=1))
        return
    import sys
    sys.path.insert(0, a.repo)
    from evaluation import compare_vectorized          # INDIGENA's own scoring function (repo checkout)
    from .p7_run import save_both
    from .p8_baselines import popularity_tie
    for f in ("pmid_years.json", "hp.obo"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    hpo = q1_specs.load_hpo(a.work)
    spec = with_aug(benchC_spec(store, queries, labels, a.mini), store, hpo, a.mini)      # the P10 final variant
    B = build(store, a.work, "p10_benchC" + ("_mini" if a.mini else ""), spec, a.mini)
    o = os.path.join(a.out, "benchC")
    write_meta(store, B, o, {e["id"]: e["id"] for e in spec["extra"]})
    emb = np.load(os.path.join(data_dir, "results", "INDIGENA_EMB.npy"))
    ent2id = json.load(open(os.path.join(data_dir, "results", "INDIGENA_ENTITY_TO_ID.json")))
    S, info = score(store, B, queries, emb, ent2id, compare_vectorized, data_dir)
    S = S + popularity_tie(B)[None, :]
    Q = B.val_queries
    save_both(o, "INDIGENA_s0", S, Q, {int(q): B.val_pos[int(q)] for q in Q}, config=dict(model="TransD", graph="graph4",
              mode="inductive", embedding_dim=400, batch_size=8192, learning_rate=0.001, seed=0), indigena=info)
    json.dump(info, open(os.path.join(a.out, "P12_SCORE.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
