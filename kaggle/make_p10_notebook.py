"""Generate MiGCN_P10_Dev.ipynb: ECP-X development and selection (protocol P10b), Benchmark B development data only.

python kaggle/make_p10_notebook.py <output .ipynb> <uploaded package .zip>
Inputs: dataset migcn-p10-kaggle-api (code, data, gene priors; no benchmark-C file) + the output of the embeddings
notebook (gene_esm.npz, hpo_sapbert.npz) + optionally an earlier output of this notebook (resume).
CPU session is enough (LightGBM, sparse features, two dense LU factorisations of the 19,298-gene network).
The notebook stops unless the attached dataset has exactly the uploaded MANIFEST.json (incident 14).
"""
import hashlib
import json
import sys
import zipfile

cells = []
with zipfile.ZipFile(sys.argv[2]) as z:
    EXPECT = hashlib.sha256(z.read(next(n for n in z.namelist() if n.endswith("migcn_q1_kaggle/MANIFEST.json")))).hexdigest()


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P10b: ECP-X (EviCal) development and selection
Benchmark B development data only (5 CV folds + temporal-dev). The sealed test and benchmark C are not used here.
All candidates (X0–X5) and the ablations in one feature pass; selected by the pre-specified rule and written to `FROZEN_ECPX.json`.""")

code(f"EXPECT_MANIFEST = {EXPECT!r}\n" + """import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
T0 = time.time()
print(platform.python_version())

def sh(args, cwd=None, log=None, check=True):
    t = time.time()
    lf = open(log, 'a') if log else None
    p = subprocess.Popen(args, cwd=cwd or C, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
        if lf: lf.write(line)
    p.wait()
    if lf: lf.close()
    print(f'--> rc {p.returncode} ({(time.time() - t) / 60:.1f} min)')
    if check:
        assert p.returncode == 0, 'STEP FAILED'
    return p.returncode

pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p10')]
if not pk:
    zs = sorted(glob.glob('/kaggle/input/**/migcn_p10_kaggle*.zip', recursive=True))
    if zs:
        zipfile.ZipFile(zs[-1]).extractall('/kaggle/working/pkg')
        pk = [d for d in glob.glob('/kaggle/working/pkg/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p10')]
assert pk, 'dataset migcn_p10_kaggle not found'
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(pk[0], W)
C = f'{W}/code'
man = json.load(open(f'{W}/MANIFEST.json'))
bad = [k for k, h in man.items() if hashlib.sha256(open(f'{W}/{k}', 'rb').read()).hexdigest() != h]
got = hashlib.sha256(open(f'{W}/MANIFEST.json', 'rb').read()).hexdigest()
print(len(man), 'files; hash mismatches:', bad, '; MANIFEST', got)
assert not bad and got == EXPECT_MANIFEST, 'wrong or stale dataset version (incident 14)'
assert not any('LABELS_C' in k or 'QUERIES_C' in k for k in man), 'benchmark C must not be in the development package'
emb = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/gene_esm.npz', recursive=True) if 'smoke' not in p})
assert len(emb) == 1 and os.path.exists(emb[0] + '/hpo_sapbert.npz'), f'embeddings not found / ambiguous: {emb}'
EMB = emb[0]
for f in ('gene_esm.npz', 'hpo_sapbert.npz', 'EMBED_META.json'):
    print(f, hashlib.sha256(open(f'{EMB}/{f}', 'rb').read()).hexdigest())
print(open(f'{EMB}/EMBED_META.json').read())
PY = sys.executable
P10, P10W = '/kaggle/working/p10', '/kaggle/working/p10_work'
old = [p for p in glob.glob('/kaggle/input/**/p10/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(P10):
    shutil.copytree(os.path.dirname(old[0]), P10); print('resuming P10 from', os.path.dirname(old[0]))""")

code("""# parity with the author MiGCN code + unit tests (pipeline, resume safety, P8 ports, P9 analysis, ECP-X)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', 'tests/test_pipeline.py', 'tests/test_metrics_v2.py',
                    'tests/test_resume.py', 'tests/test_p8.py', 'tests/test_p9_local.py', 'tests/test_p10.py',
                    '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""# P10 SMOKE (one CV fold + temporal-dev on a training subset)
sh([PY, '-W', 'ignore', '-m', 'evical.p10_run', '--fw', f'{W}/fw', '--emb', EMB, '--out', '/kaggle/working/p10_smoke',
    '--work', '/kaggle/working/p10_smoke_work', '--mini', '--device', 'cpu'], log='/kaggle/working/p10_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p10_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:10s} {v['status']:8s} {v.get('error', '')[:300]}")
assert all(v['status'] == 'done' for v in smoke.values()), 'P10 smoke failed'""")

code("""# P10 FULL: development + selection
sh([PY, '-W', 'ignore', '-m', 'evical.p10_run', '--fw', f'{W}/fw', '--emb', EMB, '--out', P10, '--work', P10W,
    '--device', 'cpu', '--deadline', str(T0 + 11.3 * 3600)], log='/kaggle/working/p10_full.log', check=False)
for k, v in json.load(open(P10 + '/STATUS.json')).items():
    print(f"{k:10s} {v['status']:10s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")
for f in ('SELECTION_X.json', 'FROZEN_ECPX.json'):
    if os.path.exists(f'{P10}/{f}'):
        print(f, open(f'{P10}/{f}').read()[:4000])""")

code("""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p10_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in (P10, '/kaggle/working/p10_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.npz', '.log', '.txt')) or os.path.basename(p) == 'DONE':
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log'):
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
