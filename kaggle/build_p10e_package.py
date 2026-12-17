"""Build the Kaggle input ZIP for the ECP-X embeddings (protocol P10b, step 1).

python kaggle/build_p10e_package.py <final_workspace> kaggle/runs/Run10_P10_embeddings/migcn_p10e_kaggle.zip
Contents: evical/ (code), tests/test_embed_x.py, the gene universe, the UniProt reviewed human proteome and the
hp.obo used since P4. Compressed inputs are shipped as .bin because Kaggle unpacks .gz and .zip files (incident 15).
"""
import hashlib
import json
import os
import sys
import zipfile

fw, out = sys.argv[1:3]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
files = {}
for f in os.listdir(os.path.join(HERE, "evical")):
    if f.endswith(".py"):
        files["code/evical/" + f] = os.path.join(HERE, "evical", f)
files["code/tests/test_embed_x.py"] = os.path.join(HERE, "tests", "test_embed_x.py")
files["code/configs/protocol_P10b_ecpx.json"] = os.path.join(HERE, "configs", "protocol_P10b_ecpx.json")
files["inputs/candidate_gene_universe.json"] = os.path.join(fw, "Phase4_Data_Gate", "derived", "candidate_gene_universe.json")
files["inputs/uniprot_human_reviewed.tsv.gz.bin"] = os.path.join(ROOT, "09_Q1_Enhancement", "03_Benchmark_C", "third_party",
                                                                 "uniprot", "uniprot_human_reviewed.tsv.gz")
files["inputs/hp.obo"] = os.path.join(ROOT, "05_Raw_Run_Outputs", "P4_Validation", "q1_work", "hp.obo")
manifest = {}
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        manifest[arc] = hashlib.sha256(data).hexdigest()
        z.writestr("migcn_p10e/" + arc, data)
    z.writestr("migcn_p10e/MANIFEST.json", json.dumps(manifest, indent=1))
    z.writestr("migcn_p10e/VERSION_p10e", "protocol P10b step 1: ESM-2 and SapBERT embeddings")
print(len(files), "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")
