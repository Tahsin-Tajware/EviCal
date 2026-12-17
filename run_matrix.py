"""Run a list of P1 cells with a small process pool; skips cells whose result JSON exists.

python run_matrix.py --author <MiGCN-main> --split <inner_split_v1> --out runs/m2 \
    --cells "test:none" "union:none" --folds 0 1 2 --seeds 2022 2023 2024 --workers 2 --threads 3
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--author", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--cells", nargs="+", required=True)
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--seeds", nargs="+", type=int, default=[2022, 2023, 2024])
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--extra", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
jobs = []
for cell, f, s in itertools.product(a.cells, a.folds, a.seeds):
    parts = cell.split(":")
    gg, prior = parts[0], parts[1]
    cs = parts[2] if len(parts) > 2 else "none"
    name = f"migcn_{gg}_{prior}" + ("" if cs == "none" else f"_cs{cs}")
    if os.path.exists(os.path.join(a.out, f"{name}_f{f}_s{s}.json")):
        continue
    jobs.append([sys.executable, "-W", "ignore", "-m", "evical.train", "--author", a.author, "--split", a.split,
                 "--fold", str(f), "--seed", str(s), "--gg", gg, "--edge_prior", prior, "--name", name,
                 "--cold_start", cs, "--out", a.out, "--threads", str(a.threads)]
                + (a.extra.split() if a.extra else []))


def run(cmd):
    tag = f"{cmd[cmd.index('--name') + 1]}_f{cmd[cmd.index('--fold') + 1]}_s{cmd[cmd.index('--seed') + 1]}"
    with open(os.path.join(a.out, tag + ".log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(tag, "rc", rc, flush=True)


print(len(jobs), "jobs", flush=True)
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, jobs))
