"""Build the Kaggle input ZIP for protocol P12 (INDIGENA, exploratory). Used together with migcn_p10final_kaggle.zip.

python kaggle/build_p12_package.py <out .zip>
Contents (migcn_p12_kaggle/): the P12 code, its test, the protocol and its freeze record, and INDIGENA's repository
archive (commit 4fac38e, no licence: private evaluation only) as a .bin (Kaggle unpacks archives inside datasets).
"""
import hashlib
import json
import os
import sys
import zipfile

out = sys.argv[1]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
IND = os.path.join(ROOT, "09_Q1_Enhancement", "06_INDIGENA")
COMMIT = "4fac38e8182231ffe07f80c66a2502ff70afb17b"
files = {
    "code/evical/p12_indigena.py": os.path.join(HERE, "evical", "p12_indigena.py"),
    "code/evical/indigena_runner.py": os.path.join(HERE, "evical", "indigena_runner.py"),
    "code/evical/p12_local.py": os.path.join(HERE, "evical", "p12_local.py"),
    "code/tests/test_p12.py": os.path.join(HERE, "tests", "test_p12.py"),
    "code/configs/protocol_P12_indigena.json": os.path.join(HERE, "configs", "protocol_P12_indigena.json"),
    "code/configs/PROTOCOL_P12_FREEZE.json": os.path.join(IND, "PROTOCOL_P12_FREEZE.json"),
    f"code/third_party/indigena-{COMMIT}.zip.bin": os.path.join(IND, "third_party", f"indigena-{COMMIT}.zip"),
}
freeze = json.load(open(files["code/configs/PROTOCOL_P12_FREEZE.json"]))
assert hashlib.sha256(open(files["code/configs/protocol_P12_indigena.json"], "rb").read()).hexdigest() == freeze["sha256"], \
    "protocol_P12_indigena.json differs from its freeze record"
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(data).hexdigest()
        z.writestr("migcn_p12_kaggle/" + arc, data)
    z.writestr("migcn_p12_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    z.writestr("migcn_p12_kaggle/VERSION_p12", "protocol P12: INDIGENA on benchmark C (exploratory)")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
