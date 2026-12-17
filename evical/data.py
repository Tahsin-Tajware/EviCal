"""Data access for the author OMIM release under protocol P1.

Design rule: nothing in this module can read an outer `test.txt`. Training labels come
from inner-v1 split files (derived from outer train only); graphs are external files.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

N_DISEASES = 3209
N_GENES = 12211          # fixed candidate universe (DG + kg/all); sim-only IDs >= 12211 dropped
GG_VARIANTS = ("test", "sim", "sim+pathway", "all")
SOURCES = ("collab", "sim", "pathway", "other")


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _forbid_test(path: str) -> None:
    if os.path.basename(path).lower() == "test.txt":
        raise PermissionError("Protocol P1: outer test files must not be read before M6")


def read_adjlist_edges(path: str, n_max: int) -> set[tuple[int, int]]:
    """Undirected edge set from an author adjacency-list file, restricted to ids < n_max."""
    _forbid_test(path)
    edges = set()
    with open(path) as fh:
        for line in fh:
            t = [int(x) for x in line.split()]
            for v in t[1:]:
                if v != t[0] and t[0] < n_max and v < n_max:
                    edges.add((t[0], v) if t[0] < v else (v, t[0]))
    return edges


def read_pairs(path: str) -> np.ndarray:
    _forbid_test(path)
    arr = np.loadtxt(path, dtype=np.int64, ndmin=2)
    return arr.reshape(-1, 2)


@dataclass
class Graph:
    """Symmetric external graph over all N = ND + NG nodes (genes offset by ND)."""
    rows: np.ndarray            # directed edge list (both directions), CSR (row-major) order
    cols: np.ndarray
    n: int
    sources: np.ndarray | None = None   # [E, 4] bool membership for GG edges (zeros for DD)
    name: str = ""

    @property
    def num_edges(self) -> int:
        return int(self.rows.size)

    def csr(self, weights=None) -> sp.csr_matrix:
        w = np.ones(self.rows.size) if weights is None else weights
        return sp.csr_matrix((w, (self.rows, self.cols)), shape=(self.n, self.n))

    def degree(self) -> np.ndarray:
        return np.bincount(self.rows, minlength=self.n)


def build_graph(author_root: str, gg: str = "test", dd: str = "test") -> Graph:
    """gg in {'test','union', any kg variant}; 'union' = test | sim | sim+pathway | all."""
    kg = lambda v, f: os.path.join(author_root, "kg", v, f)
    G = {v: read_adjlist_edges(kg(v, "item_graph.txt"), N_GENES) for v in GG_VARIANTS}
    gg_edges = set().union(*G.values()) if gg == "union" else G[gg]
    dd_edges = read_adjlist_edges(kg(dd, "user_graph.txt"), N_DISEASES)
    und = [(a, b, None) for a, b in dd_edges] + [(a + N_DISEASES, b + N_DISEASES, (a, b)) for a, b in gg_edges]
    src_rows = []
    rows, cols = [], []
    for a, b, ge in und:
        if ge is None:
            s = (False, False, False, False)
        else:
            s = (ge in G["test"], ge in G["sim"], ge in G["sim+pathway"] and ge not in G["sim"], False)
            if not any(s):
                s = (False, False, False, True)
        rows += [a, b]; cols += [b, a]; src_rows += [s, s]
    rows, cols = np.array(rows, np.int64), np.array(cols, np.int64)
    order = np.lexsort((cols, rows))            # CSR order = author sparse_to_tensor(coo of csr)
    return Graph(rows[order], cols[order], N_DISEASES + N_GENES,
                 np.array(src_rows, bool)[order], name=f"gg={gg},dd={dd}")


@dataclass
class FoldData:
    fold: int
    inner_fit: np.ndarray        # [n, 2] (disease, gene) training positives
    validation: np.ndarray       # [m, 2] held-out validation positives
    train_pos: dict = field(default_factory=dict)
    val_pos: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)

    def __post_init__(self):
        for d, g in self.inner_fit:
            self.train_pos.setdefault(int(d), set()).add(int(g))
        for d, g in self.validation:
            self.val_pos.setdefault(int(d), set()).add(int(g))
        assert not (set(map(tuple, self.inner_fit.tolist())) & set(map(tuple, self.validation.tolist())))

    @property
    def train_users(self) -> np.ndarray:
        return np.array(sorted(self.train_pos), dtype=np.int64)

    @property
    def queries(self) -> np.ndarray:
        return np.array(sorted(self.val_pos), dtype=np.int64)


def load_fold(split_dir: str, fold: int, expected: dict | None = None) -> FoldData:
    fit_p = os.path.join(split_dir, f"cross{fold}_inner_fit.tsv")
    val_p = os.path.join(split_dir, f"cross{fold}_validation.tsv")
    h = {"inner_fit": sha256(fit_p), "validation": sha256(val_p)}
    if expected is not None:
        for k, v in h.items():
            if expected[str(fold)][f"{k}_sha256"] != v:
                raise ValueError(f"fold {fold} {k} hash mismatch")
    return FoldData(fold, read_pairs(fit_p), read_pairs(val_p), hashes=h)


def load_split_summary(split_dir: str) -> dict:
    with open(os.path.join(split_dir, "INNER_SPLIT_SUMMARY.json")) as fh:
        return json.load(fh)["folds"]
