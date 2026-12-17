"""Run benchmark-B arms x seeds with a small process pool (skips finished cells).
python run_gencc.py --out runs_gencc/dev --arms migcn_id pg_noev pg_full pg_full_k1 --seeds 2022 2023 2024
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_gencc"); ap.add_argument("--out", required=True)
ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, default=[2022, 2023, 2024])
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
jobs = [(arm, s) for arm, s in itertools.product(a.arms, a.seeds)
        if not os.path.exists(os.path.join(a.out, f"{arm}_s{s}.json"))]


def run(job):
    arm, s = job
    with open(os.path.join(a.out, f"{arm}_s{s}.log"), "w") as log:
        rc = subprocess.call([sys.executable, "-W", "ignore", "-m", "evical.gencc_train", "--data", a.data,
                              "--arm", arm, "--seed", str(s), "--out", a.out, "--threads", str(a.threads)],
                             stdout=log, stderr=subprocess.STDOUT)
    print(f"{arm}_s{s} rc {rc}", flush=True)


print(len(jobs), "jobs", flush=True)
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, jobs))
