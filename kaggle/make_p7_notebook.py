"""Generate MiGCN_P7_Review.ipynb: development-only controls requested by the external review (protocol P7, part C).

python kaggle/make_p7_notebook.py <output .ipynb>
"""
import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P7: reviewer-requested controls (development data only)
**Add two inputs:**
1. the new dataset **`migcn_p7_kaggle.zip`**
2. the Output of the **MiGCN_P6_Extras** notebook (from Your Work). It contains `q1/`, `p5/`, `p5_work/` and `p6/`.

**Settings:** GPU T4 · **Internet ON**. Then **Save Version → Save & Run All**. At the end, download `results_p7_*.zip`.

Order: setup → parity + unit tests → P7 smoke (~15 minutes) → GNN up to epoch 2000 → GNN + gene biology → development controls (~3 hours) → report → zip.
The sealed test is touched again only if a GNN's validation-best epoch changes (a rule in the baselines' favour).""")

code("""import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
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
        assert p.returncode == 0, 'STEP FAILED - send me this output'
    return p.returncode""")

code("""pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p7')]
assert pk, 'dataset migcn_p7_kaggle not found (VERSION_p7)'
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(pk[0], W)
C = f'{W}/code'
man = json.load(open(f'{W}/MANIFEST.json'))
bad = [k for k, h in man.items() if hashlib.sha256(open(f'{W}/{k}', 'rb').read()).hexdigest() != h]
print(len(man), 'files; hash mismatches:', bad)
assert not bad
PY = sys.executable
st6 = [p for p in glob.glob('/kaggle/input/**/p6/STATUS.json', recursive=True) if 'smoke' not in p]
assert st6, 'MiGCN_P6_Extras output (p6/STATUS.json) not attached'
base = os.path.dirname(os.path.dirname(st6[0]))
Q1, P5, P6, P7, P7W = '/kaggle/working/q1', '/kaggle/working/p5', '/kaggle/working/p6', '/kaggle/working/p7', '/kaggle/working/p7_work'
for src, dst in ((base + '/q1', Q1), (base + '/p5', P5), (base + '/p6', P6),
                 (base + '/p5_work/gene_priors', '/kaggle/working/p5_work/gene_priors')):
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copytree(src, dst)
print('restored from', base, ':', [os.path.exists(x) for x in (Q1, P5, P6, '/kaggle/working/p5_work/gene_priors')])
print('frozen ECP-v2:', json.load(open(P5 + '/FROZEN_ECPv2.json'))['candidate'])
print('P6 GNN epochs:', {k: v['epochs'] for k, v in json.load(open(P6 + '/gnn/GNN_EPOCHS.json')).items()})
old = [p for p in glob.glob('/kaggle/input/**/p7/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(P7):
    shutil.copytree(os.path.dirname(old[0]), P7); print('resuming P7 from', os.path.dirname(old[0]))
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())""")

code("""# parity with the author MiGCN code + pipeline unit tests + corrected-metric tests (synthetic data, ~2 min)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', 'tests/test_pipeline.py', 'tests/test_metrics_v2.py',
                    '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""# P7 SMOKE TEST (tiny subsets, ~15 min)
sh([PY, '-W', 'ignore', '-m', 'evical.p7_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1, '--p5', P5,
    '--p6', P6, '--out', '/kaggle/working/p7_smoke', '--work', '/kaggle/working/p7_smoke_work', '--mini'],
   log='/kaggle/working/p7_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p7_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:15s} {v['status']:8s} {v.get('error', '')[:300]}")
assert all(v['status'] == 'done' for v in smoke.values()), 'P7 smoke failed - send me this output'""")

code("""# P7 FULL
sh([PY, '-W', 'ignore', '-m', 'evical.p7_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1, '--p5', P5,
    '--p6', P6, '--out', P7, '--work', P7W, '--deadline', str(T0 + 11.4 * 3600)], log='/kaggle/working/p7_full.log', check=False)
for k, v in json.load(open(P7 + '/STATUS.json')).items():
    print(f"{k:15s} {v['status']:10s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")
print(open(P7 + '/README_P7.md').read()[:6000] if os.path.exists(P7 + '/README_P7.md') else 'no report')""")

code("""# results zip: json / md / csv / png / top-100 npz / logs only
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p7_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in (P7, '/kaggle/working/p7_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.png', '.npz', '.log', '.txt')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log'):
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1] if len(sys.argv) > 1 else "MiGCN_P7_Review.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
