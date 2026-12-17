"""Build the Kaggle input ZIP for protocol P15 (historical validation). Used with migcn_p10final_kaggle.zip.

python kaggle/build_p15_package.py <out .zip>
Contents (migcn_p15_kaggle/): the P15 code and test, the protocol and its freeze record, and the two current ontologies
the protocol keeps (uPheno and MONDO, the Benchmark B copies). The 2019 sources are not shipped: the notebook downloads
them on Kaggle and checks their SHA-256 against the inspection runs (user approval of 2026-10-20).
"""
import hashlib
import json
import os
import sys
import zipfile

out = sys.argv[1]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
SNAP = os.path.join(os.path.dirname(ROOT), "snapshot", "final_workspace")
H = os.path.join(ROOT, "09_Q1_Enhancement", "12_P15_Historical")
files = {
    "code/evical/p15_build.py": os.path.join(HERE, "evical", "p15_build.py"),
    "code/evical/p15_run.py": os.path.join(HERE, "evical", "p15_run.py"),
    "code/evical/p15_local.py": os.path.join(HERE, "evical", "p15_local.py"),
    "code/tests/test_p15.py": os.path.join(HERE, "tests", "test_p15.py"),
    "code/configs/protocol_P15_historical.json": os.path.join(HERE, "configs", "protocol_P15_historical.json"),
    "code/configs/PROTOCOL_P15_FREEZE.json": os.path.join(H, "PROTOCOL_P15_FREEZE.json"),
    "code/p15_inputs/upheno.obo": os.path.join(SNAP, "Phase4_Protocol", "raw", "upheno.obo"),
    "code/p15_inputs/mondo.obo": os.path.join(SNAP, "Phase4_Research_Audit", "evidence_downloads", "mondo.obo"),
}
freeze = json.load(open(files["code/configs/PROTOCOL_P15_FREEZE.json"]))
assert hashlib.sha256(open(files["code/configs/protocol_P15_historical.json"], "rb").read()).hexdigest() == freeze["sha256"], \
    "protocol_P15_historical.json differs from its freeze record"
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        b = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(b).hexdigest()
        z.writestr("migcn_p15_kaggle/" + arc, b)
    z.writestr("migcn_p15_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    z.writestr("migcn_p15_kaggle/VERSION_p15", "protocol P15: historical validation (knowledge of October 2019)")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
