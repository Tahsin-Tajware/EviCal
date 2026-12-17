"""Protocol P14 (configs/protocol_P14_case_studies.json), selection A: benchmark-C case studies drawn by the fixed rule.

python -m evical.p14_select --labels <sealed LABELS_C.json> --meta <P10 final benchC/META_queries.json>
       --top <P10 final benchC/X4_s2022_top100.npz> --genes <candidate_gene_universe.json> --out <CASES_P14_A.json>
Pool: benchmark-C diseases with exactly one positive gene. Stratum by the gene's rank in the archived ECP seed-2022
top-100 list: success (<= 15), near miss (16-100), failure (not in the top 100). Draw: numpy default_rng(20261019);
for each stratum in that order a permutation of its sorted ids, first 3 ids; then, with the same generator, 1 success and
1 failure among the C_novel_gene diseases of the pool not drawn before. Only reads archived files.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

SEED = 20261019
STRATA = ("success", "near_miss", "failure")


def ranks(pool, positives, row_of, top, gene_index):
    """Rank (1-100) of each single positive gene in its query's top-100 list, None when outside the top 100."""
    out = {}
    for d in pool:
        hit = np.nonzero(top[row_of[d]] == gene_index[positives[d][0]])[0]
        out[d] = int(hit[0]) + 1 if len(hit) else None
    return out


def stratum(r):
    return "failure" if r is None else ("success" if r <= 15 else "near_miss")


def draw(pool, rank, novel, per_stratum=3):
    """The protocol's draw; returns [(id, stratum, role)] in drawing order."""
    rng = np.random.default_rng(SEED)
    by = {s: [d for d in pool if stratum(rank[d]) == s] for s in STRATA}
    cases = []
    for s in STRATA:
        perm = rng.permutation(len(by[s]))
        cases += [(by[s][i], s, "stratum") for i in perm[:per_stratum]]
    taken = {c[0] for c in cases}
    for s in ("success", "failure"):
        cand = [d for d in by[s] if d in novel and d not in taken]
        perm = rng.permutation(len(cand))
        if len(cand):
            cases.append((cand[perm[0]], s, "novel_gene"))
            taken.add(cand[perm[0]])
    return cases, {s: len(v) for s, v in by.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("labels", "meta", "top", "genes", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    lab = json.load(open(a.labels))
    positives, novel = lab["positives"], set(lab["C_novel_gene"])
    meta = json.load(open(a.meta))
    z = np.load(a.top, allow_pickle=False)
    genes = json.load(open(a.genes))
    gene_index = {g: i for i, g in enumerate(genes)}
    row_of = {meta[str(int(q))]["query_id"]: r for r, q in enumerate(z["queries"])}
    pool = sorted(d for d, gs in positives.items() if len(gs) == 1)
    rank = ranks(pool, positives, row_of, z["top"], gene_index)
    cases, sizes = draw(pool, rank, novel)
    res = dict(protocol="configs/protocol_P14_case_studies.json", seed=SEED, pool=len(pool),
               strata={s: dict(n=n, share=n / len(pool)) for s, n in sizes.items()},
               cases=[dict(id=d, stratum=s, role=role, ecp_rank=rank[d], gene=positives[d][0],
                           novel_gene=d in novel, query_set=meta[str(int(z["queries"][row_of[d]]))].get("query_set"))
                      for d, s, role in cases])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
