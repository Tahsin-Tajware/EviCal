"""Build the Kaggle input ZIP for the P10b final evaluation (benchmark C) and the P11 registry deposit.

python kaggle/build_p10final_package.py <author MiGCN dir> <final_workspace> <out .zip>
Contents = the P10 development package (build_q1_package.py, same code, data and gene priors) plus:
  code/benchC/      QUERIES_C.json, LABELS_C.json, SEAL.json (copied as bytes; this script never parses LABELS_C)
  code/frozen/      FROZEN_ECPX.json, SELECTION_X.json (P10b development output)
  code/registry/    QUERIES_R.json, REGISTRY_BUILD.json, P11_AMENDMENT_1.json
  code/emb/         gene_esm.npz.bin, hpo_sapbert.npz.bin, EMBED_META.json (embeddings run 2; .bin because Kaggle
                    unpacks archives inside datasets, incidents 15 and 17; the notebook restores the names)
  code/tests/       test_p10_final.py, test_p11.py in addition to the P10 tests
The out name must contain "p10" (gene priors, VERSION tag); a VERSION_p10final marker is added.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

author, fw, out = sys.argv[1:4]
assert "p10" in os.path.basename(out)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
Q1 = os.path.join(ROOT, "09_Q1_Enhancement")
base = out + ".base.zip"
subprocess.run([sys.executable, os.path.join(HERE, "kaggle", "build_q1_package.py"), author, fw, base], check=True)

extra = {
    "code/tests/test_p10_final.py": os.path.join(HERE, "tests", "test_p10_final.py"),
    "code/tests/test_p11.py": os.path.join(HERE, "tests", "test_p11.py"),
    "code/frozen/FROZEN_ECPX.json": os.path.join(Q1, "03_Benchmark_C", "ecpx_frozen", "FROZEN_ECPX.json"),
    "code/frozen/SELECTION_X.json": os.path.join(Q1, "03_Benchmark_C", "ecpx_frozen", "SELECTION_X.json"),
    "code/registry/QUERIES_R.json": os.path.join(Q1, "05_Prospective", "registry", "QUERIES_R.json"),
    "code/registry/REGISTRY_BUILD.json": os.path.join(Q1, "05_Prospective", "registry", "REGISTRY_BUILD.json"),
    "code/registry/P11_AMENDMENT_1.json": os.path.join(Q1, "05_Prospective", "P11_AMENDMENT_1.json"),
}
for f in ("QUERIES_C.json", "LABELS_C.json", "SEAL.json"):
    extra["code/benchC/" + f] = os.path.join(Q1, "03_Benchmark_C", "sealed", f)
emb_zip = os.path.join(ROOT, "05_Raw_Run_Outputs", "P10_Kaggle", "embeddings_run2", "results_p10e_20261017_190731.zip")

with zipfile.ZipFile(emb_zip) as z:
    emb = {"code/emb/gene_esm.npz.bin": z.read("p10e/gene_esm.npz"),
           "code/emb/hpo_sapbert.npz.bin": z.read("p10e/hpo_sapbert.npz"),
           "code/emb/EMBED_META.json": z.read("p10e/EMBED_META.json")}

with zipfile.ZipFile(base) as zb:
    manifest = json.loads(zb.read("migcn_q1_kaggle/MANIFEST.json"))
    entries = {n: zb.read(n) for n in zb.namelist() if n != "migcn_q1_kaggle/MANIFEST.json"}
for arc, p in extra.items():
    entries["migcn_q1_kaggle/" + arc] = open(p, "rb").read()
for arc, data in emb.items():
    entries["migcn_q1_kaggle/" + arc] = data
for arc in list(extra) + list(emb):
    manifest[arc] = hashlib.sha256(entries["migcn_q1_kaggle/" + arc]).hexdigest()
seal = json.loads(open(extra["code/benchC/SEAL.json"], "rb").read())
assert manifest["code/benchC/QUERIES_C.json"] == seal["queries_sha256"], "QUERIES_C differs from SEAL.json"
assert manifest["code/benchC/LABELS_C.json"] == seal["labels_sha256"], "LABELS_C differs from SEAL.json"
entries["migcn_q1_kaggle/VERSION_p10final"] = b"protocol P10b final (benchmark C) + P11 deposit"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n in sorted(entries):
        z.writestr(n, entries[n])
    z.writestr("migcn_q1_kaggle/MANIFEST.json", json.dumps(dict(sorted(manifest.items())), indent=1))
os.remove(base)
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
