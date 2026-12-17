"""Generate kaggle/MiGCN_P6_Extras.ipynb: modern GNN baselines + prospective GenCC check + sensitivity (protocol P6)."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P6: GNN baselines + prospective check + sensitivity
**Add two inputs:**
1. the new dataset **`migcn_p6_kaggle.zip`**
2. the Output of the **MiGCN_P5_Complete** notebook (from Your Work). It contains `q1/`, `p5/` and `p5_work/`.

**Settings:** GPU T4 · **Internet ON**. Then **Save Version → Save & Run All**. At the end, download `results_p6_*.zip`.

Order: setup → parity + unit tests → P6 smoke (~20 minutes) → GNN baselines → prospective → sensitivity → report → zip.""")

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

code("""pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p6')]
assert pk, 'dataset migcn_p6_kaggle not found (VERSION_p6)'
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
fz = [p for p in glob.glob('/kaggle/input/**/p5/FROZEN_ECPv2.json', recursive=True) if 'smoke' not in p]
assert fz, 'MiGCN_P5_Complete output (p5/FROZEN_ECPv2.json) not attached'
base = os.path.dirname(os.path.dirname(fz[0]))
Q1, P5, P6, P6W = '/kaggle/working/q1', '/kaggle/working/p5', '/kaggle/working/p6', '/kaggle/working/p6_work'
for src, dst in ((base + '/q1', Q1), (base + '/p5', P5), (base + '/p5_work/gene_priors', '/kaggle/working/p5_work/gene_priors')):
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copytree(src, dst)
print('restored from', base, ':', [os.path.exists(x) for x in (Q1, P5, '/kaggle/working/p5_work/gene_priors')])
print('frozen ECP-v2:', json.load(open(P5 + '/FROZEN_ECPv2.json'))['candidate'])
old = [p for p in glob.glob('/kaggle/input/**/p6/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(P6):
    shutil.copytree(os.path.dirname(old[0]), P6); print('resuming P6 from', os.path.dirname(old[0]))
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
r = subprocess.run(['curl', '-sI', 'https://thegencc.org'], capture_output=True, text=True)
print('internet:', 'OK' if r.returncode == 0 else 'NOT AVAILABLE - turn Internet ON in Settings')""")

code("""# parity with the author MiGCN code + unit tests of the P4-P6 pipeline (synthetic data, ~1 min)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', 'tests/test_pipeline.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""# P6 SMOKE TEST (tiny subsets, ~20 min)
sh([PY, '-W', 'ignore', '-m', 'evical.p6_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1, '--p5', P5,
    '--out', '/kaggle/working/p6_smoke', '--work', '/kaggle/working/p6_smoke_work', '--mini'], log='/kaggle/working/p6_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p6_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:12s} {v['status']:8s} {v.get('error', '')[:300]}")
assert all(v['status'] == 'done' for v in smoke.values()), 'P6 smoke failed - send me this output'""")

code("""# P6 FULL
sh([PY, '-W', 'ignore', '-m', 'evical.p6_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1, '--p5', P5,
    '--out', P6, '--work', P6W, '--deadline', str(T0 + 11.4 * 3600)], log='/kaggle/working/p6_full.log', check=False)
for k, v in json.load(open(P6 + '/STATUS.json')).items():
    print(f"{k:12s} {v['status']:10s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")""")

code("""# results zip: json / md / csv / png / top-100 npz / logs only
subprocess.run(['pkill', '-f', 'exomiser-rest-prioritiser'], capture_output=True)
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p6_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in (P6, '/kaggle/working/p6_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.png', '.npz', '.log', '.txt')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log') + glob.glob(P6W + '/gencc_now.csv'):
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle/MiGCN_P6_Extras.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
