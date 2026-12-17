"""Generate kaggle/MiGCN_P5_Complete.ipynb: Phen2Gene completion of P4 + ECP-v2 (protocol P5)."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P5: Phen2Gene + ECP-v2
**Add two inputs:**
1. the new dataset **`migcn_p5_kaggle.zip`**
2. the Output of the first Q1 run's notebook (Your Work → the notebook that produced `results_q1...`). It contains the `q1/` folder.

**Settings:** GPU T4 · **Internet ON**. Then **Save Version → Save & Run All**. At the end, download `results_p5_*.zip`.

Order: setup → parity → Phen2Gene check → P5 smoke (~25 minutes) → Phen2Gene (the rest of P4) → ECP-v2: development → selection by the rule and freeze → single evaluation → report → zip.""")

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

code("""pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p5')]
if not pk:
    z = glob.glob('/kaggle/input/**/migcn_p5_kaggle*.zip', recursive=True)
    assert z, 'dataset migcn_p5_kaggle not found'
    zipfile.ZipFile(z[0]).extractall('/kaggle/working/pkg')
    pk = ['/kaggle/working/pkg/migcn_q1_kaggle']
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
Q1, Q1W, P5, P5W = '/kaggle/working/q1', '/kaggle/working/q1_work', '/kaggle/working/p5', '/kaggle/working/p5_work'
old = [p for p in glob.glob('/kaggle/input/**/q1/STATUS.json', recursive=True) if 'smoke' not in p]
assert old, 'previous Q1 output (q1/STATUS.json) not attached'
if not os.path.exists(Q1):
    shutil.copytree(os.path.dirname(old[0]), Q1)
os.makedirs(Q1W, exist_ok=True)
for f in ('pmid_years.json', 'hp.obo', 'all_phenopackets.zip'):      # identical P4 inputs -> identical queries
    src = f'{C}/p4_inputs/{f}' + ('.bin' if f.endswith('.zip') else '')
    shutil.copy(src, f'{Q1W}/{f}')
print('Q1 restored from', os.path.dirname(old[0]), '->', sorted(os.listdir(Q1)))
oldp5 = [p for p in glob.glob('/kaggle/input/**/p5/STATUS.json', recursive=True) if 'smoke' not in p]
if oldp5 and not os.path.exists(P5):
    shutil.copytree(os.path.dirname(oldp5[0]), P5); print('resuming P5 from', os.path.dirname(oldp5[0]))
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
r = subprocess.run(['curl', '-sI', 'https://eutils.ncbi.nlm.nih.gov'], capture_output=True, text=True)
print('internet:', 'OK' if r.returncode == 0 else 'NOT AVAILABLE - turn Internet ON in Settings')
r = subprocess.run([PY, '-c', 'import lightgbm; print(lightgbm.__version__)'], capture_output=True, text=True)
print('lightgbm:', r.stdout.strip() or r.stderr[-200:])""")

code("""# parity with the author MiGCN code + fixed Phen2Gene wrapper (1 query)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-300:]); assert r.returncode == 0, 'PARITY FAILED - stop'
r = subprocess.run([PY, '-c', 'from evical.q1_external import Phen2Gene; print("Phen2Gene genes:", len(Phen2Gene().rank(["HP:0001250"], "t")))'],
                   cwd=C, capture_output=True, text=True)
print(r.stdout[-300:], r.stderr[-1500:])""")

code("""# P5 SMOKE TEST (tiny subsets, ~25 min): exercises priors, augmentation, all 4 candidates, selection, evaluation, report
sh([PY, '-W', 'ignore', '-m', 'evical.p5_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1,
    '--out', '/kaggle/working/p5_smoke', '--work', '/kaggle/working/p5_smoke_work', '--mini'],
   log='/kaggle/working/p5_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p5_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:8s} {v['status']:8s} {v.get('error', '')[:300]}")
assert all(v['status'] == 'done' for v in smoke.values()), 'P5 smoke failed - send me this output'""")

code("""# Phen2Gene on the P4 sets (sealed, temporal, patients); everything else in those stages is already done and skipped
sh([PY, '-W', 'ignore', '-m', 'evical.q1_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--out', Q1, '--work', Q1W,
    '--stages', 'tools_sealed,temporal,patients,report', '--force', 'tools_sealed,temporal,patients,report',
    '--deadline', str(T0 + 4.5 * 3600)], log='/kaggle/working/q1_phen2gene.log', check=False)
for d in ('sealed', 'temporal', 'patients'):
    p = f'{Q1}/{d}/META_tools.json'
    print(d, json.load(open(p)).get('Phen2Gene') if os.path.exists(p) else 'no META_tools')""")

code("""# P5 FULL: development -> selection (frozen before evaluation) -> evaluation -> report
sh([PY, '-W', 'ignore', '-m', 'evical.p5_run', '--fw', f'{W}/fw', '--data', 'data_gencc', '--q1', Q1,
    '--out', P5, '--work', P5W, '--deadline', str(T0 + 11.4 * 3600)], log='/kaggle/working/p5_full.log', check=False)
for k, v in json.load(open(P5 + '/STATUS.json')).items():
    print(f"{k:8s} {v['status']:10s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")
if os.path.exists(P5 + '/SELECTION.json'):
    s = json.load(open(P5 + '/SELECTION.json')); print('SELECTED:', s['candidate'], {k: round(v['score'], 4) for k, v in s['table'].items()})""")

code("""# results zip: json / md / csv / png / top-100 npz / logs only (no data copies)
subprocess.run(['pkill', '-f', 'exomiser-rest-prioritiser'], capture_output=True)
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p5_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for base in (Q1, P5, '/kaggle/working/p5_smoke'):
        for p in glob.glob(base + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.png', '.npz', '.log', '.txt')):
                z.write(p, os.path.join(os.path.basename(base), os.path.relpath(p, base)))
    for p in glob.glob('/kaggle/working/*.log') + glob.glob(P5W + '/gene_priors/PRIORS_META.json'):
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle/MiGCN_P5_Complete.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
