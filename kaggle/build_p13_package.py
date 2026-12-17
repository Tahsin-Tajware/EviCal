"""Build the Kaggle input ZIP for protocol P13 (the final ECP on the sealed test, temporal set and P9 patients).

python kaggle/build_p13_package.py <out .zip>
Used together with migcn_p10final_kaggle.zip (code, data, embeddings, FROZEN_ECPX.json, P4 inputs, gene priors).
Contents (migcn_p13_kaggle/): the P13 code and test, the protocol and its freeze record, and the two P9 patient inputs
(phenopacket-store main and RareBench), copied byte for byte from the P9 package and checked against its manifest.
"""
import hashlib
import json
import os
import sys
import zipfile

out = sys.argv[1]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
P9PKG = os.path.join(HERE, "kaggle", "runs", "Run9_P9_patients", "migcn_p9_kaggle.zip")
files = {
    "code/evical/p13_run.py": os.path.join(HERE, "evical", "p13_run.py"),
    "code/evical/p13_local.py": os.path.join(HERE, "evical", "p13_local.py"),
    "code/tests/test_p13.py": os.path.join(HERE, "tests", "test_p13.py"),
    "code/configs/protocol_P13_ecp_exploratory.json": os.path.join(HERE, "configs", "protocol_P13_ecp_exploratory.json"),
    "code/configs/PROTOCOL_P13_FREEZE.json": os.path.join(ROOT, "09_Q1_Enhancement", "08_P13_ECP_exploratory",
                                                          "PROTOCOL_P13_FREEZE.json"),
}
freeze = json.load(open(files["code/configs/PROTOCOL_P13_FREEZE.json"]))
assert hashlib.sha256(open(files["code/configs/protocol_P13_ecp_exploratory.json"], "rb").read()).hexdigest() == freeze["sha256"], \
    "protocol_P13_ecp_exploratory.json differs from its freeze record"
data = {k: open(p, "rb").read() for k, p in files.items()}
with zipfile.ZipFile(P9PKG) as z:
    man9 = json.loads(z.read("migcn_q1_kaggle/MANIFEST.json"))
    for f in ("pp_main.zip.bin", "rarebench.zip.bin"):
        arc = f"code/p9_inputs/{f}"
        b = z.read("migcn_q1_kaggle/" + arc)
        assert hashlib.sha256(b).hexdigest() == man9[arc], f"{arc} differs from the P9 manifest"
        data[arc] = b
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, b in sorted(data.items()):
        manifest[arc] = hashlib.sha256(b).hexdigest()
        z.writestr("migcn_p13_kaggle/" + arc, b)
    z.writestr("migcn_p13_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    z.writestr("migcn_p13_kaggle/VERSION_p13", "protocol P13: final ECP on the sealed test, temporal set and P9 patients")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
