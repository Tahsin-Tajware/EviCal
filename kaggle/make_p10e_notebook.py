"""Generate MiGCN_P10_Embeddings.ipynb (protocol P10b step 1: ESM-2 gene and SapBERT HPO-term embeddings).

python kaggle/make_p10e_notebook.py <output .ipynb> <uploaded package .zip>
The notebook stops unless the attached dataset has exactly the uploaded MANIFEST.json (incident 14).
"""
import hashlib
import json
import sys
import zipfile

cells = []
with zipfile.ZipFile(sys.argv[2]) as z:
    EXPECT = hashlib.sha256(z.read("migcn_p10e/MANIFEST.json")).hexdigest()


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P10b step 1: ESM-2 and SapBERT embeddings
Input: dataset `migcn-p10e-kaggle-api`. GPU (T4), Internet ON (two models from HuggingFace, revisions pinned).
No label, disease name or gene name enters a model: ESM-2 sees only protein sequences, SapBERT only the names of HPO phenotype terms.""")

code(f"EXPECT_MANIFEST = {EXPECT!r}\n" + """import os, sys, glob, json, shutil, hashlib, subprocess, time, zipfile
T0 = time.time()
pk = [d for d in glob.glob('/kaggle/input/**/migcn_p10e', recursive=True) if os.path.exists(d + '/VERSION_p10e')]
if not pk:
    zs = sorted(glob.glob('/kaggle/input/**/migcn_p10e*.zip', recursive=True))
    if zs:
        zipfile.ZipFile(zs[-1]).extractall('/kaggle/working/pkg')
        pk = [d for d in glob.glob('/kaggle/working/pkg/**/migcn_p10e', recursive=True)]
assert pk, 'dataset migcn_p10e not found'
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(pk[0], W)
man = json.load(open(f'{W}/MANIFEST.json'))
bad = [k for k, h in man.items() if hashlib.sha256(open(f'{W}/{k}', 'rb').read()).hexdigest() != h]
got = hashlib.sha256(open(f'{W}/MANIFEST.json', 'rb').read()).hexdigest()
print(len(man), 'files; mismatches:', bad, '; MANIFEST', got)
assert not bad and got == EXPECT_MANIFEST, 'wrong or stale dataset version (incident 14)'
shutil.copy(f'{W}/inputs/uniprot_human_reviewed.tsv.gz.bin', f'{W}/inputs/uniprot_human_reviewed.tsv.gz')
import torch, transformers
print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')""")

code("""r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_embed_x.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=f'{W}/code', capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-400:]); assert r.returncode == 0, 'TESTS FAILED'""")

code("""# smoke: 30 genes, then the full run
I = f'{W}/inputs'
for tag, extra in (('smoke', ['--max_genes', '30']), ('full', [])):
    out = f'/kaggle/working/p10e_{tag}'
    r = subprocess.run([sys.executable, '-m', 'evical.embed_x', '--genes', f'{I}/candidate_gene_universe.json',
                        '--uniprot', f'{I}/uniprot_human_reviewed.tsv.gz', '--hp_obo', f'{I}/hp.obo', '--out', out] + extra,
                       cwd=f'{W}/code', capture_output=True, text=True,
                       env={**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    print(tag, r.returncode, r.stdout[-2500:], r.stderr[-1500:])
    assert r.returncode == 0, tag + ' failed'""")

code("""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p10e_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for p in glob.glob('/kaggle/working/p10e_full/*'):
        z.write(p, 'p10e/' + os.path.basename(p))
    z.write('/kaggle/working/p10e_smoke/EMBED_META.json', 'p10e_smoke/EMBED_META.json')
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB; total', round((time.time() - T0) / 60, 1), 'min')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
