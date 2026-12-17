"""Build the Kaggle input ZIP for protocol P14 (case studies of the final ECP). Used with migcn_p10final_kaggle.zip.

python kaggle/build_p14_package.py <out .zip>
Contents (migcn_p14_kaggle/): the P14 code and test (plus p13_run.py, whose input helper it reuses), the protocol and its
freeze record, the drawn cases (CASES_P14_A.json), and the archived ECP seed-2022 results needed for the integrity
control (P10 final benchmark C; P13 temporal). The .npz files are stored as .npz.bin (Kaggle unpacks zip archives).
"""
import hashlib
import json
import os
import sys
import zipfile

out = sys.argv[1]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
R05 = os.path.join(ROOT, "05_Raw_Run_Outputs")
CS = os.path.join(ROOT, "09_Q1_Enhancement", "10_P14_Case_studies")
files = {
    "code/evical/p14_run.py": os.path.join(HERE, "evical", "p14_run.py"),
    "code/evical/p14_select.py": os.path.join(HERE, "evical", "p14_select.py"),
    "code/evical/p14_local.py": os.path.join(HERE, "evical", "p14_local.py"),
    "code/evical/p13_run.py": os.path.join(HERE, "evical", "p13_run.py"),
    "code/tests/test_p14.py": os.path.join(HERE, "tests", "test_p14.py"),
    "code/configs/protocol_P14_case_studies.json": os.path.join(HERE, "configs", "protocol_P14_case_studies.json"),
    "code/configs/PROTOCOL_P14_FREEZE.json": os.path.join(CS, "PROTOCOL_P14_FREEZE.json"),
    "code/p14_inputs/CASES_P14_A.json": os.path.join(CS, "CASES_P14_A.json"),
    "code/p14_inputs/archived/benchC/X4_s2022.json": os.path.join(R05, "P10_Final_Kaggle", "final", "p10c", "benchC", "X4_s2022.json"),
    "code/p14_inputs/archived/benchC/X4_s2022_top100.npz.bin": os.path.join(R05, "P10_Final_Kaggle", "final", "p10c", "benchC", "X4_s2022_top100.npz"),
    "code/p14_inputs/archived/temporal/X4_s2022.json": os.path.join(R05, "P13_ECP_Kaggle", "p13", "temporal", "X4_s2022.json"),
    "code/p14_inputs/archived/temporal/X4_s2022_top100.npz.bin": os.path.join(R05, "P13_ECP_Kaggle", "p13", "temporal", "X4_s2022_top100.npz"),
}
freeze = json.load(open(files["code/configs/PROTOCOL_P14_FREEZE.json"]))
assert hashlib.sha256(open(files["code/configs/protocol_P14_case_studies.json"], "rb").read()).hexdigest() == freeze["sha256"], \
    "protocol_P14_case_studies.json differs from its freeze record"
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        b = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(b).hexdigest()
        z.writestr("migcn_p14_kaggle/" + arc, b)
    z.writestr("migcn_p14_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    z.writestr("migcn_p14_kaggle/VERSION_p14", "protocol P14: case studies of the final ECP")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
