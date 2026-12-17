"""Generate MiGCN_P13_ECP_Exploratory.ipynb (protocol P13): the frozen final ECP on the Benchmark B sealed test, the
temporal set and the P9 patients, with ECP-GB recomputed as an integrity control in each setting.

python kaggle/make_p13_notebook.py <output .ipynb> <migcn_p10final_kaggle.zip> <migcn_p13_kaggle.zip>
Inputs: the two datasets (P10 final package; P13 package); to resume a stopped run, also the output of that run.
Accelerator: GPU T4 (the AVX-512 machine type of P5, P9 and the P10 final run; incident 20). Internet: not needed.
"""
import hashlib
import json
import sys
import zipfile

path, pkg10, pkg13 = sys.argv[1:4]
with zipfile.ZipFile(pkg10) as z:
    E10 = hashlib.sha256(z.read("migcn_q1_kaggle/MANIFEST.json")).hexdigest()
with zipfile.ZipFile(pkg13) as z:
    E13 = hashlib.sha256(z.read("migcn_p13_kaggle/MANIFEST.json")).hexdigest()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis: P13, exploratory evaluation of the final ECP (EviCal), pre-specified in P10b
The frozen ECP (X4) in three places: the Benchmark B sealed test, the temporal set and the P9 patients. In each, ECP-v2 (EviCal stage 2)
is first recomputed (to match the archive). Needs two datasets: `migcn-p10final` and `migcn-p13`. Accelerator: **GPU T4**.""")

code(f"EXPECT_P10 = {E10!r}\nEXPECT_P13 = {E13!r}\n" + """import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
T0 = time.time()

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

def find(tag, inner, zipname):
    d = [x for x in glob.glob(f'/kaggle/input/**/{inner}', recursive=True) if os.path.exists(x + '/' + tag)]
    if not d:                                          # Kaggle kept the uploaded zip unpacked -> extract it here
        for zp in sorted(glob.glob(f'/kaggle/input/**/{zipname}*.zip', recursive=True)):
            zipfile.ZipFile(zp).extractall(f'/kaggle/working/pkg_{inner}')
        d = [x for x in glob.glob(f'/kaggle/working/pkg_{inner}/**/{inner}', recursive=True) if os.path.exists(x + '/' + tag)]
    if not d:
        for root, dirs, fs in os.walk('/kaggle/input'):
            if root.count(os.sep) <= 6:
                print(root, sorted(dirs)[:8], sorted(fs)[:8])
    assert d, f'dataset with {inner}/{tag} not found: attach both datasets (the P10 final package and the P13 package)'
    return d[0]

def check(d, expect):
    man = json.load(open(f'{d}/MANIFEST.json'))
    bad = [k for k, h in man.items() if hashlib.sha256(open(f'{d}/{k}', 'rb').read()).hexdigest() != h]
    got = hashlib.sha256(open(f'{d}/MANIFEST.json', 'rb').read()).hexdigest()
    print(d, len(man), 'files; hash mismatches:', bad, '; MANIFEST', got)
    assert not bad and got == expect, 'wrong or stale dataset version (incident 14)'
    return man

p10 = find('VERSION_p10final', 'migcn_q1_kaggle', 'migcn_p10final_kaggle'); p13 = find('VERSION_p13', 'migcn_p13_kaggle', 'migcn_p13_kaggle')
check(p10, EXPECT_P10); man13 = check(p13, EXPECT_P13)
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(p10, W)
for k in man13:                                   # overlay the P13 files
    os.makedirs(os.path.dirname(f'{W}/{k}'), exist_ok=True); shutil.copy(f'{p13}/{k}', f'{W}/{k}')
C = f'{W}/code'
fz = json.load(open(f'{C}/configs/PROTOCOL_P13_FREEZE.json'))
assert hashlib.sha256(open(f'{C}/configs/protocol_P13_ecp_exploratory.json', 'rb').read()).hexdigest() == fz['sha256'], 'protocol changed after freeze'
EMB = '/kaggle/working/emb'
os.makedirs(EMB, exist_ok=True)
for f in ('gene_esm.npz', 'hpo_sapbert.npz'):
    shutil.copy(f'{C}/emb/{f}.bin', f'{EMB}/{f}')
print(open(f'{C}/frozen/FROZEN_ECPX.json').read()[:300])

# machine record (incident 20): the AVX-512 machine type of P5, P9 and the P10 final run
import numpy, scipy, sklearn, lightgbm, torch
from threadpoolctl import threadpool_info
flags = [l for l in open('/proc/cpuinfo') if l.startswith('flags')]
ENV = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
           lightgbm=lightgbm.__version__, torch=torch.__version__, cuda=torch.cuda.is_available(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
           cpu_model=[l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][:1],
           cpu_count=os.cpu_count(), avx512f=bool(flags) and 'avx512f' in flags[0],
           blas=[{k: d.get(k) for k in ('internal_api', 'version', 'architecture', 'num_threads')} for d in threadpool_info()],
           image=os.environ.get('KAGGLE_DOCKER_IMAGE', ''), build_date=os.environ.get('BUILD_DATE', ''))
print(json.dumps(ENV, indent=1))
json.dump(ENV, open('/kaggle/working/ENV.json', 'w'), indent=1)
assert ENV['cuda'] and ENV['avx512f'], 'Settings -> Accelerator = GPU T4 (incident 20: AVX-512 machine type)'
PY = sys.executable""")

code("""# unit tests: P13, ECP-X, the P10 final step
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_p13.py', 'tests/test_p10.py', 'tests/test_p10_final.py',
                    '-q', '-p', 'no:cacheprovider', '-W', 'ignore'], cwd=C, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""OUT, OUTW = '/kaggle/working/p13', '/kaggle/working/p13_work'
old = [p for p in glob.glob('/kaggle/input/**/p13/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(OUT):
    shutil.copytree(os.path.dirname(old[0]), OUT); print('resuming P13 from', os.path.dirname(old[0]))
ARGS = ['--fw', f'{W}/fw', '--emb', EMB, '--frozen', f'{C}/frozen/FROZEN_ECPX.json',
        '--pp_main', 'p9_inputs/pp_main.zip.bin', '--rarebench', 'p9_inputs/rarebench.zip.bin', '--device', 'cpu']

# SMOKE: small versions of the three settings, one seed (skipped when resuming); never used for results
if not old:
    sh([PY, '-W', 'ignore', '-m', 'evical.p13_run', *ARGS, '--out', '/kaggle/working/p13_smoke',
        '--work', '/kaggle/working/p13_smoke_work', '--mini'], log='/kaggle/working/p13_smoke.log', check=False)
    smoke = json.load(open('/kaggle/working/p13_smoke/STATUS.json'))
    for k, v in smoke.items():
        print(f"{k:22s} {v['status']:8s} {v.get('error', '')[:300]}")
    assert all(v['status'] == 'done' for v in smoke.values()), 'P13 smoke failed'""")

code("""# FULL: three settings x (ECP-GB integrity control, ECP-X), three seeds (stops ~40 min before the 12-hour limit;
# resume = attach this run's output as an extra input and run again)
sh([PY, '-W', 'ignore', '-m', 'evical.p13_run', *ARGS, '--out', OUT, '--work', OUTW,
    '--deadline', str(T0 + 11.3 * 3600)], log='/kaggle/working/p13_full.log', check=False)
for k, v in json.load(open(OUT + '/STATUS.json')).items():
    print(f"{k:22s} {v['status']:12s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")""")

code("""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p13_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in ('/kaggle/working/p13', '/kaggle/working/p13_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.npz', '.txt')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log') + ['/kaggle/working/ENV.json']:
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
