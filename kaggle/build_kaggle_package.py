"""Build the Kaggle input ZIP (code + external graphs + inner split; NO outer test files).

python kaggle/build_kaggle_package.py <extracted MiGCN-main> <out_zip>
"""
import hashlib
import json
import os
import sys
import zipfile

author, out = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(os.path.dirname(HERE), "02_Audit_MiGCN")
files = {}
for root, _, fs in os.walk(os.path.join(HERE, "evical")):
    for f in fs:
        if f.endswith(".py"):
            p = os.path.join(root, f); files["code/" + os.path.relpath(p, HERE).replace("\\", "/")] = p
for f in ("run_matrix.py", "analyze.py", "complementarity.py", "configs/protocol_P1.json",
          "tests/test_parity.py", "tests/author_oracle.py"):
    files["code/" + f] = os.path.join(HERE, f)
for v in ("test", "sim", "sim+pathway", "all"):
    for g in ("item_graph.txt", "user_graph.txt"):
        files[f"author/kg/{v}/{g}"] = os.path.join(author, "kg", v, g)
for f in ("model.py", "utilty.py"):           # parity oracle only
    files[f"author/{f}"] = os.path.join(author, f)
split = os.path.join(AUDIT, "evidence", "inner_split_v1")
for f in os.listdir(split):
    files[f"split/{f}"] = os.path.join(split, f)
for k in files:
    assert "test.txt" not in k and "/OMIM/" not in k, k
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(data).hexdigest()
        z.writestr("evical_kaggle/" + arc, data)
    z.writestr("evical_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
print(len(manifest), "files ->", out)
