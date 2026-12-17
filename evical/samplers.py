"""Vectorised samplers with the same distributions as the author code.

mi_negatives : load_data.generate_batch.sample_neg — for every edge (v,u) and slot j, a node
               drawn uniformly from all N nodes, rejected only if it is a neighbour of v.
bpr_batches  : load_data.generate_train_batch — floor(n_train/bs)+1 batches; users drawn
               without replacement among training diseases; one positive uniformly from the
               user's training genes; one negative uniformly over all genes, rejecting the
               user's training genes.
"""
from __future__ import annotations

import numpy as np


def mi_negatives(rows, cols, n_nodes: int, neg_num: int, rng: np.random.Generator) -> np.ndarray:
    keys = np.sort(rows.astype(np.int64) * n_nodes + cols.astype(np.int64))
    E = rows.size
    out = np.empty((neg_num, E), dtype=np.int64)
    for j in range(neg_num):
        cand = rng.integers(0, n_nodes, E)
        bad = np.arange(E)
        while bad.size:
            k = rows[bad].astype(np.int64) * n_nodes + cand[bad]
            pos = np.searchsorted(keys, k)
            hit = (pos < keys.size) & (keys[np.minimum(pos, keys.size - 1)] == k)
            bad = bad[hit]
            cand[bad] = rng.integers(0, n_nodes, bad.size)
        out[j] = cand
    return out


def bpr_batches(fold, batch_size: int, rng: np.random.Generator, n_items: int = 12211):
    users_all = fold.train_users
    pos_lists = {u: np.array(sorted(fold.train_pos[u])) for u in users_all}
    n_batch = len(fold.inner_fit) // batch_size + 1
    batches = []
    for _ in range(n_batch):
        replace = batch_size > users_all.size
        users = rng.choice(users_all, batch_size, replace=replace)
        pos = [int(rng.choice(pos_lists[u])) for u in users]
        neg = []
        for u in users:
            tp = fold.train_pos[int(u)]
            while True:
                x = int(rng.integers(n_items))
                if x not in tp:
                    neg.append(x)
                    break
        batches.append(([int(u) for u in users], pos, neg))
    return batches
