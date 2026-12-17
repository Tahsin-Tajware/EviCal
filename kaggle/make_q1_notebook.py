"""Generate kaggle/MiGCN_Q1_Complete.ipynb (run from the code folder)."""
import json
import sys

FOLLOW = len(sys.argv) > 1 and sys.argv[1] == "followup"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


if FOLLOW:
    md("""# MiGCN thesis — Q1 follow-up (protocol P4, resume)
**Add three inputs:**
1. the new dataset **`migcn_q1_kaggle_v2.zip`** (remove the old `migcn_q1_kaggle` input).
2. the Output of the first Q1 run's notebook (**MiGCN thesis** / MiGCN_Q1_Complete).
3. the Output of **MiGCN_Final_Resume**.

**Settings:** GPU T4 · **Internet ON**. Then **Save Version → Save & Run All**. At the end, download `results_q1_*.zip`.

Only the remaining work runs: Phen2Gene (sealed, temporal, patients) + whatever the earlier run did not finish.""")
else:
  md("""# MiGCN thesis — Q1 completion run (protocol P4)
**Add two inputs:**
1. the new dataset **`migcn_q1_kaggle.zip`** (private).
2. the Output of the earlier notebook **MiGCN_Final_Resume** (Add Input → Your Work → MiGCN_Final_Resume). It contains the sealed-test score files.
   (If an earlier Q1 run stopped half-way, add its Output too; finished steps will not run again.)

**Settings:** Accelerator **GPU T4** · **Internet ON** (required for the Phen2Gene, Exomiser, phenopacket and NCBI downloads) · Persistence: off.
Then **Save Version → Save & Run All**. At the end, download `results_q1_*.zip`.

Order: setup and parity → short smoke test (~20 minutes) → full run (everything if time allows; otherwise by priority) → report → zip.""")

code(f"FOLLOW = {FOLLOW}")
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

code("""MARK = '/VERSION_q1v2' if FOLLOW else '/VERSION_q1'
pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + MARK)]
if not pk:
    z = glob.glob('/kaggle/input/**/migcn_q1_kaggle*.zip', recursive=True)
    z = [x for x in z if ('v2' in x) == FOLLOW] or z
    assert z, 'dataset migcn_q1_kaggle not found'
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
prev = glob.glob('/kaggle/input/**/B_TEST/ECP-GBDT_s2022_testscores.npz', recursive=True)
prev.sort(key=lambda p: len(glob.glob(os.path.dirname(p) + '/*_testscores.npz')))
PREV = os.path.dirname(prev[-1]) if prev else ''
print('stored sealed-test scores:', PREV or 'NOT FOUND (attach MiGCN_Final_Resume output!)',
      len(glob.glob(PREV + '/*_testscores.npz')) if PREV else 0, 'arms')
OUT, WORK = '/kaggle/working/q1', '/kaggle/working/q1_work'
old = glob.glob('/kaggle/input/**/q1/STATUS.json', recursive=True)
if old and not os.path.exists(OUT):
    shutil.copytree(os.path.dirname(old[0]), OUT)
    print('resuming previous Q1 run from', os.path.dirname(old[0]))
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
r = subprocess.run(['curl', '-sI', 'https://eutils.ncbi.nlm.nih.gov'], capture_output=True, text=True)
print('internet:', 'OK' if r.returncode == 0 else 'NOT AVAILABLE - turn Internet ON in Settings')""")

code("""# parity with the author MiGCN code (sanity)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-600:])
assert r.returncode == 0, 'PARITY FAILED - stop'""")

if FOLLOW:
    code("""# quick check of the fixed Phen2Gene wrapper (1 query)
r = subprocess.run([PY, '-c', 'from evical.q1_external import Phen2Gene; print(len(Phen2Gene().rank(["HP:0001250"], "t")))'],
                   cwd=C, capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-1500:])""")
if not FOLLOW:
  code("""# SMOKE TEST: every stage on a tiny subset (~20-30 min). Catches errors before the long run.
sh([PY, '-W', 'ignore', '-m', 'evical.q1_run', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', '/kaggle/working/q1_smoke', '--work', '/kaggle/working/q1_smoke_work', '--stages', 'all', '--mini']
   + (['--prev', PREV] if PREV else []), log='/kaggle/working/q1_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/q1_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:14s} {v['status']:8s} {v.get('error', '')[:200]}")
assert smoke.get('selftest', {}).get('status') == 'done', 'builder self-test failed - send me this output'""")

code("""# FULL RUN (priority order, time budget; each stage independent; resumable)
deadline = T0 + 11.4 * 3600
sh([PY, '-W', 'ignore', '-m', 'evical.q1_run', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', OUT, '--work', WORK, '--stages', 'all', '--deadline', str(deadline)]
   + (['--force', 'tools_sealed,temporal,patients,report'] if FOLLOW else [])
   + (['--prev', PREV] if PREV else []), log='/kaggle/working/q1_full.log', check=False)
for k, v in json.load(open(OUT + '/STATUS.json')).items():
    print(f"{k:14s} {v['status']:13s} {v.get('minutes', '')} min  {v.get('error', '')[:200]}")""")

code("""# results zip (everything except large working files)
subprocess.run(['pkill', '-f', 'exomiser-rest-prioritiser'], capture_output=True)
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_q1_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for base in (OUT, '/kaggle/working/q1_smoke'):
        for p in glob.glob(base + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.png', '.npz', '.log', '.txt')):
                z.write(p, os.path.join(os.path.basename(base), os.path.relpath(p, base)))
    for p in ('/kaggle/working/q1_full.log', '/kaggle/working/q1_smoke.log'):
        if os.path.exists(p):
            z.write(p, os.path.basename(p))
    for p in glob.glob(WORK + '/variants/*/SPEC_INFO.json') + glob.glob(WORK + '/pmid_years.json'):
        z.write(p, 'q1_work/' + os.path.relpath(p, WORK))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle/MiGCN_Q1_Followup.ipynb" if FOLLOW else "kaggle/MiGCN_Q1_Complete.ipynb", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("notebook ok")
