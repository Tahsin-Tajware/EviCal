"""Build the Kaggle input ZIP for the Q1-completion run (protocol P4).

python kaggle/build_q1_package.py <extracted MiGCN-main> <final_workspace> kaggle/migcn_q1_kaggle.zip
Contents: all code (frozen modules unchanged + q1_* modules), configs, tests, audit hashes, benchmark-B dev
package, the Phase-4 derived/raw files the variant builder needs, author MiGCN files (parity oracle).
"""
import hashlib
import json
import os
import sys
import zipfile

author, fw, out = sys.argv[1:4]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = {}
for root, _, fs in os.walk(os.path.join(HERE, "evical")):
    for f in fs:
        if f.endswith(".py"):
            p = os.path.join(root, f); files["code/" + os.path.relpath(p, HERE).replace("\\", "/")] = p
for f in ("analyze.py", "analyze_gencc.py", "tests/test_parity.py", "tests/author_oracle.py", "tests/test_pipeline.py",
          "tests/test_metrics_v2.py", "tests/test_resume.py", "tests/test_p8.py", "tests/test_p9_local.py",
          "tests/test_p10.py", "tests/test_embed_x.py",
          "audit/frozen_hashes.json",
          "INCIDENTS.md"):
    files["code/" + f] = os.path.join(HERE, f)
for f in os.listdir(os.path.join(HERE, "configs")):
    files["code/configs/" + f] = os.path.join(HERE, "configs", f)
for f in ("dev.npz", "dev.json", "terms.json", "BUILD_SUMMARY.json"):
    files["code/data_gencc/" + f] = os.path.join(os.path.dirname(HERE), "04_Data_GenCC", "data_gencc", f)
for f in ("cohort.json", "disease_assignments.json", "phenotype_projection.json", "mouse_records.jsonl", "ppi_records.jsonl"):
    files["fw/Phase4_Protocol/derived/" + f] = os.path.join(fw, "Phase4_Protocol", "derived", f)
for f in ("candidate_gene_universe.json", "disease_phenotype_evidence.jsonl"):
    files["fw/Phase4_Data_Gate/derived/" + f] = os.path.join(fw, "Phase4_Data_Gate", "derived", f)
for f in ("hgnc.tsv", "gencc.csv", "mondo.sssom.tsv"):
    files["fw/Phase4_Data_Gate/raw/" + f] = os.path.join(fw, "Phase4_Data_Gate", "raw", f)
for f in ("model.py", "utilty.py"):
    files[f"author/{f}"] = os.path.join(author, f)
P5 = any(t in os.path.basename(out) for t in ("p5", "p6", "p7", "p8", "p9", "p10"))
if P5:   # exact P4 run-1 inputs, so P5 / Phen2Gene queries are identical to the P4 queries
    run1 = os.path.join(os.path.dirname(HERE), "05_Raw_Run_Outputs", "P4_Validation", "q1_work")
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        # Kaggle auto-extracts any .zip inside an uploaded dataset -> ship the inner zip as .bin
        files["code/p4_inputs/" + f + (".bin" if f.endswith(".zip") else "")] = os.path.join(run1, f)
if "p9" in os.path.basename(out) or "p10" in os.path.basename(out):   # the P5 gene priors (+ P9 patient sources)
    ROOT = os.path.dirname(HERE)
    tp = os.path.join(ROOT, "09_Q1_Enhancement", "02_Patients", "third_party")
    if "p9" in os.path.basename(out):
        files["code/p9_inputs/pp_main.zip.bin"] = os.path.join(
            tp, "phenopacket_store_main", "phenopacket-store-85ffd78f3c17442a7dbb143df916ed6f8680066e.zip")
        files["code/p9_inputs/rarebench.zip.bin"] = os.path.join(tp, "rarebench", "data.zip")
    gpd = os.path.join(ROOT, "05_Raw_Run_Outputs", "P5_ECPv2", "p5_work", "gene_priors")
    for f in os.listdir(gpd):   # Kaggle also unpacks .gz (P9 run 1, incident 15) -> .bin; p9_run restores the name
        files["code/p9_inputs/gene_priors/" + f + (".bin" if f.endswith((".gz", ".zip")) else "")] = os.path.join(gpd, f)
manifest = {}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(data).hexdigest()
        z.writestr("migcn_q1_kaggle/" + arc, data)
    z.writestr("migcn_q1_kaggle/MANIFEST.json", json.dumps(manifest, indent=1))
    tag = "VERSION_p10" if "p10" in os.path.basename(out) else "VERSION_p9" if "p9" in os.path.basename(out) else "VERSION_p8" if "p8" in os.path.basename(out) else "VERSION_p7" if "p7" in os.path.basename(out) else "VERSION_p6" if "p6" in os.path.basename(out) else "VERSION_p5" if P5 else "VERSION_q1v2" if "v2" in os.path.basename(out) else "VERSION_q1"
    z.writestr(f"migcn_q1_kaggle/{tag}", "protocol P4 (Q1 completion); v2: Phen2Gene output-dir fix, pinned phenopackets, --force")
print(len(manifest), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
