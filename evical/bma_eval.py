"""Resnik-BMA reference on validation. python -m migcn_thesis.bma_eval data_gencc <outdir>"""
import json
import os
import sys

import numpy as np

from .gencc_data import GenCC
from .metrics import evaluate
from .phenosim import PhenoSim

root, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
B = GenCC(root)
S = PhenoSim(B, root).bma(B.val_queries) + 1e-9 * np.asarray(B.Y_train().sum(0)).ravel()
r = evaluate(S, B.val_queries, {}, B.val_pos)
json.dump(dict(model="Resnik-BMA", val_mean=r["mean"], val_per_query=r["per_query"]),
          open(os.path.join(outdir, "Resnik-BMA.json"), "w"))
print("Resnik-BMA", {k: round(v, 4) for k, v in r["mean"].items() if k in ("R@15", "R@50", "MRR", "AUROC")})
