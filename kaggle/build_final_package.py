"""Build the single Kaggle input ZIP for the final run (benchmarks A and B).

python kaggle/build_final_package.py <extracted MiGCN-main> <final_workspace> <out_zip>
Contents: code, configs, tests, benchmark-B dev data (no test labels), the Phase-4 cohort/assignment files
(the ONLY source of B's sealed test labels, read solely by gencc_test.py), author OMIM graphs + folds,
inner-v1 split, author model.py/utilty.py (parity oracle).
"""
import hashlib
import json
import os
import sys
import zipfile

author, fw, out = sys.argv[1:4]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(os.path.dirname(HERE), "02_Audit_MiGCN")
files = {}
for root, _, fs in os.walk(os.path.join(HERE, "evical")):
    for f in fs:
        if f.endswith(".py"):
            p = os.path.join(root, f); files["code/" + os.path.relpath(p, HERE).replace("\\", "/")] = p
for f in ("analyze.py", "analyze_gencc.py", "run_gencc.py", "tests/test_parity.py", "tests/author_oracle.py"):
    files["code/" + f] = os.path.join(HERE, f)
for f in os.listdir(os.path.join(HERE, "configs")):
    files["code/configs/" + f] = os.path.join(HERE, "configs", f)
for f in ("dev.npz", "dev.json", "terms.json", "BUILD_SUMMARY.json"):
    files["code/data_gencc/" + f] = os.path.join(os.path.dirname(HERE), "04_Data_GenCC", "data_gencc", f)
for f in ("cohort.json", "disease_assignments.json"):
    files["fw/Phase4_Protocol/derived/" + f] = os.path.join(fw, "Phase4_Protocol", "derived", f)
for v in ("test", "sim", "sim+pathway", "all"):
    for g in ("item_graph.txt", "user_graph.txt"):
        files[f"author/kg/{v}/{g}"] = os.path.join(author, "kg", v, g)
for k in range(3):
    for t in ("train.txt", "test.txt"):
        files[f"author/OMIM/bigraph/cross{k}/{t}"] = os.path.join(author, "OMIM", "bigraph", f"cross{k}", t)
for f in ("model.py", "utilty.py"):
    files[f"author/{f}"] = os.path.join(author, f)
split = os.path.join(AUDIT, "evidence", "inner_split_v1")
for f in os.listdir(split):
    files[f"split/{f}"] = os.path.join(split, f)
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(data).hexdigest()
        z.writestr("migcn_final_kaggle/" + arc, data)
    z.writestr("migcn_final_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    for v in ("v2", "v3"):
        if v in os.path.basename(out):
            z.writestr(f"migcn_final_kaggle/VERSION_{v}", "resume-capable gencc_test; v3: checkpoint graph reuse")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
