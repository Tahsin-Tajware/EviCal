"""Generate MiGCN_P8_Baselines.ipynb: Cardigan and IDLP baselines (protocol P8, Q1 enhancement task 1).

python kaggle/make_p8_notebook.py <output .ipynb> [<uploaded package .zip>]

With the package zip, the notebook stops unless the attached dataset has exactly that MANIFEST.json (incident 14:
a kernel pushed while a new dataset version is still being processed silently gets the previous version).
"""
import hashlib
import json
import sys
import zipfile

cells = []
EXPECT = None
if len(sys.argv) > 2:
    with zipfile.ZipFile(sys.argv[2]) as z:
        EXPECT = hashlib.sha256(z.read(next(n for n in z.namelist() if n.endswith("migcn_q1_kaggle/MANIFEST.json")))).hexdigest()


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — P8: Cardigan and IDLP baselines
**Add only one input:** the new dataset **`migcn_p8_kaggle.zip`**. No earlier notebook Output is needed.

**Settings:** Accelerator **GPU** (T4; L4 is faster if available; Kaggle no longer offers the P100) · **Internet ON** (to install Octave and
fetch IDLP's original code from GitHub). The full run takes about 4–5 hours on a T4 (IDLP runs in double precision).
Then **Save Version → Save & Run All**. At the end, download `results_p8_*.zip`.

Order: setup → parity + unit tests → Octave + IDLP original code → P8 smoke (~15 minutes) → full P8 → zip.
If the Output of an earlier P8 run is in the Input, the run resumes from it (finished steps do not run again; incidents 12, 13).
Settings are selected on validation only (`P8_SELECTED.json`), then run once on the sealed test, the temporal set and the patient sets.
Nothing in ECP changes.""")

code("""import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
T0 = time.time()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # less fragmentation for the large IDLP solves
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

code(f"EXPECT_MANIFEST = {EXPECT!r}   # sha256 of the uploaded package's MANIFEST.json\n" +
     """pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p8')]
if not pk:   # Kaggle sometimes keeps an uploaded zip unextracted: extract it here
    zs = sorted(glob.glob('/kaggle/input/**/migcn_p8_kaggle*.zip', recursive=True))
    print('zip found:', zs)
    if zs:
        with zipfile.ZipFile(zs[-1]) as z:
            z.extractall('/kaggle/working/pkg')
        pk = [d for d in glob.glob('/kaggle/working/pkg/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p8')]
if not pk:   # show what is attached, to see what went wrong
    for root, dirs, files in os.walk('/kaggle/input'):
        if root.count(os.sep) - 2 <= 3:
            print(root, sorted(dirs)[:8], sorted(files)[:8])
assert pk, 'dataset migcn_p8_kaggle not found: attach it under Input (right panel, "Add Input"), then run again'
print('package:', pk[0])
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(pk[0], W)
C = f'{W}/code'
man = json.load(open(f'{W}/MANIFEST.json'))
bad = [k for k, h in man.items() if hashlib.sha256(open(f'{W}/{k}', 'rb').read()).hexdigest() != h]
print(len(man), 'files; hash mismatches:', bad)
assert not bad
got = hashlib.sha256(open(f'{W}/MANIFEST.json', 'rb').read()).hexdigest()
print('MANIFEST sha256:', got)
assert EXPECT_MANIFEST is None or got == EXPECT_MANIFEST, 'an older dataset version is attached (incident 14): wait until the new version is ready, then run again'
PY = sys.executable
P8, P8W = '/kaggle/working/p8', '/kaggle/working/p8_work'
old = [p for p in glob.glob('/kaggle/input/**/p8/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(P8):
    shutil.copytree(os.path.dirname(old[0]), P8); print('resuming P8 from', os.path.dirname(old[0]))
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')""")

code("""# parity with the author MiGCN code + unit tests (pipeline, corrected metrics, resume safety, Cardigan/IDLP ports)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', 'tests/test_pipeline.py', 'tests/test_metrics_v2.py',
                    'tests/test_resume.py', 'tests/test_p8.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""# Octave (to run the authors' unchanged IDLP Train.m on toy data) + the IDLP repository from GitHub
sh(['bash', '-c', 'apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y octave > /tmp/octave_install.log 2>&1; tail -3 /tmp/octave_install.log'],
   cwd='/kaggle/working', check=False)
print('octave:', shutil.which('octave'))
IDLP = '/kaggle/working/IDLP'
if not os.path.exists(IDLP):
    sh(['git', 'clone', '--quiet', 'https://github.com/nkiip/IDLP.git', IDLP], cwd='/kaggle/working', check=False)
if os.path.exists(IDLP):
    print('IDLP commit:', subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=IDLP, capture_output=True, text=True).stdout.strip())""")

code("""# P8 SMOKE TEST (tiny grid and query subsets, full gene universe, ~15 min)
sh([PY, '-W', 'ignore', '-m', 'evical.p8_run', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', '/kaggle/working/p8_smoke', '--work', '/kaggle/working/p8_smoke_work', '--idlp_repo', IDLP, '--mini'],
   log='/kaggle/working/p8_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p8_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:15s} {v['status']:8s} {v.get('error', '')[:300]}")
assert all(v['status'] == 'done' for v in smoke.values()), 'P8 smoke failed - send me this output'""")

code("""# P8 FULL
sh([PY, '-W', 'ignore', '-m', 'evical.p8_run', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', P8, '--work', P8W, '--idlp_repo', IDLP, '--deadline', str(T0 + 11.4 * 3600)],
   log='/kaggle/working/p8_full.log', check=False)
for k, v in json.load(open(P8 + '/STATUS.json')).items():
    print(f"{k:15s} {v['status']:10s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")
print(open(P8 + '/README_P8.md').read()[:6000] if os.path.exists(P8 + '/README_P8.md') else 'no report')""")

code("""# results zip: json / md / csv / top-100 npz / logs only
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p8_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in (P8, '/kaggle/working/p8_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.npz', '.log', '.txt', '.m')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log'):
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1] if len(sys.argv) > 1 else "MiGCN_P8_Baselines.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
