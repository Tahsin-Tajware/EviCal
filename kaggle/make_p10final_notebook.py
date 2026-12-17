"""Generate the notebooks of Run 14: P10b final evaluation on benchmark C, and the P11 registry deposit.

python kaggle/make_p10final_notebook.py final    <output .ipynb> <uploaded package .zip>
python kaggle/make_p10final_notebook.py registry <output .ipynb> <uploaded package .zip>
Input: one dataset = migcn_p10final_kaggle.zip (build_p10final_package.py); for a resumed final run also the output
of the stopped run. Accelerator: GPU T4. Incident 20: every model of this step runs on one machine type (AVX-512, as
P5 and P9); the notebook records the CPU model, BLAS kernels and library versions in ENV.json and stops on another
machine type. It also stops unless the attached dataset has exactly the uploaded MANIFEST.json (incident 14).
"""
import hashlib
import json
import sys
import zipfile

kind, path, pkg = sys.argv[1:4]
assert kind in ("final", "registry", "idlp_cpu")
# idlp_cpu (incident 21): resume of the final run in which the remaining stage (IDLP) runs on the CPU of the same T4
# machine, because its dense float64 system (19,298 genes x 13,893 disease rows) does not fit in the T4's 14.6 GB.
with zipfile.ZipFile(pkg) as z:
    EXPECT = hashlib.sha256(z.read("migcn_q1_kaggle/MANIFEST.json")).hexdigest()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


if kind == "final":
    md("""# MiGCN thesis: P10b final, the single evaluation on Benchmark C
Every model is built from all Benchmark B associations (frozen recipe), then measured on the 2,034 diseases of the sealed
Benchmark C. ECP-X (EviCal) = the candidate in `FROZEN_ECPX.json`. Accelerator: **GPU T4**.""")
elif kind == "idlp_cpu":
    md("""# MiGCN thesis: P10 final resume, IDLP on the CPU (incident 21)
Needs the output of the previous P10 final run as input. Only the remaining step (IDLP) runs, on the CPU of the same T4 machine.
Accelerator: **GPU T4** (to keep the same machine type).""")
else:
    md("""# MiGCN thesis: P11 prospective registry, depositing the predictions
For 3,805 diseases without a known gene: the top-100 genes and scores of every frozen model, with SHA-256 seals. Accelerator: **GPU T4**.""")

code(f"EXPECT_MANIFEST = {EXPECT!r}\n" + """import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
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

pk = [d for d in glob.glob('/kaggle/input/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p10final')]
if not pk:
    zs = sorted(glob.glob('/kaggle/input/**/migcn_p10final_kaggle*.zip', recursive=True))
    if zs:
        zipfile.ZipFile(zs[-1]).extractall('/kaggle/working/pkg')
        pk = [d for d in glob.glob('/kaggle/working/pkg/**/migcn_q1_kaggle', recursive=True) if os.path.exists(d + '/VERSION_p10final')]
assert pk, 'dataset migcn_p10final_kaggle not found'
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
EMB = '/kaggle/working/emb'
os.makedirs(EMB, exist_ok=True)
for f in ('gene_esm.npz', 'hpo_sapbert.npz'):
    shutil.copy(f'{C}/emb/{f}.bin', f'{EMB}/{f}')
shutil.copy(f'{C}/emb/EMBED_META.json', f'{EMB}/EMBED_META.json')
print(open(f'{C}/frozen/FROZEN_ECPX.json').read()[:300])

# machine record (incident 20): one machine type for every model of this step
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
assert ENV['cuda'] and ENV['avx512f'], 'Settings -> Accelerator = GPU T4 (incident 20: AVX-512 machine type as P5/P9)'
PY = sys.executable""")

code("""# unit tests: parity with the author MiGCN code, pipeline, metrics, resume, P8 ports, ECP-X, final step, registry
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', 'tests/test_pipeline.py', 'tests/test_metrics_v2.py',
                    'tests/test_resume.py', 'tests/test_p8.py', 'tests/test_p10.py', 'tests/test_p10_final.py',
                    'tests/test_p11.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

if kind == "final":
    code("""OUT, OUTW = '/kaggle/working/p10c', '/kaggle/working/p10c_work'
old = [p for p in glob.glob('/kaggle/input/**/p10c/STATUS.json', recursive=True) if 'smoke' not in p]
if old and not os.path.exists(OUT):
    shutil.copytree(os.path.dirname(old[0]), OUT); print('resuming P10 final from', os.path.dirname(old[0]))
ARGS = ['--fw', f'{W}/fw', '--emb', EMB, '--frozen', f'{C}/frozen/FROZEN_ECPX.json', '--benchC', f'{C}/benchC', '--device', 'cpu']

# SMOKE: 25 benchmark-C diseases, one seed, short MiGCN / IDLP (skipped when resuming)
if not old:
    sh([PY, '-W', 'ignore', '-m', 'evical.p10_final', *ARGS, '--out', '/kaggle/working/p10c_smoke',
        '--work', '/kaggle/working/p10c_smoke_work', '--mini'], log='/kaggle/working/p10c_smoke.log', check=False)
    smoke = json.load(open('/kaggle/working/p10c_smoke/STATUS.json'))
    for k, v in smoke.items():
        print(f"{k:14s} {v['status']:8s} {v.get('error', '')[:300]}")
    assert all(v['status'] == 'done' for v in smoke.values()), 'P10 final smoke failed'""")
    code("""# FULL: every arm on all 2,034 benchmark-C diseases (stops cleanly ~40 min before the 12-hour limit; resume = attach this output)
sh([PY, '-W', 'ignore', '-m', 'evical.p10_final', *ARGS, '--out', OUT, '--work', OUTW,
    '--deadline', str(T0 + 11.3 * 3600)], log='/kaggle/working/p10c_full.log', check=False)
for k, v in json.load(open(OUT + '/STATUS.json')).items():
    print(f"{k:14s} {v['status']:12s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")""")
    bases = "(OUT, '/kaggle/working/p10c_smoke')"
    tag = "p10c"
elif kind == "idlp_cpu":
    code("""# RESUME of the P10 final run; only the unfinished stage (IDLP) runs, on this machine's CPU (incident 21)
OUT, OUTW = '/kaggle/working/p10c', '/kaggle/working/p10c_work'
old = [p for p in glob.glob('/kaggle/input/**/p10c/STATUS.json', recursive=True) if 'smoke' not in p]
assert old, 'attach the output of the earlier P10 final run (its p10c folder) as an input'
if not os.path.exists(OUT):
    shutil.copytree(os.path.dirname(old[0]), OUT); print('resuming P10 final from', os.path.dirname(old[0]))
ARGS = ['--fw', f'{W}/fw', '--emb', EMB, '--frozen', f'{C}/frozen/FROZEN_ECPX.json', '--benchC', f'{C}/benchC', '--device', 'cpu']
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # only the child process below; the machine stays the T4 / AVX-512 type
sh([PY, '-W', 'ignore', '-m', 'evical.p10_final', *ARGS, '--out', OUT, '--work', OUTW,
    '--deadline', str(T0 + 11.3 * 3600)], log='/kaggle/working/p10c_idlp_cpu.log', check=False)
for k, v in json.load(open(OUT + '/STATUS.json')).items():
    print(f"{k:14s} {v['status']:12s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")""")
    bases = "(OUT,)"
    tag = "p10c"
else:
    code("""OUT, OUTW = '/kaggle/working/p11', '/kaggle/working/p11_work'
ARGS = ['--fw', f'{W}/fw', '--emb', EMB, '--frozen', f'{C}/frozen/FROZEN_ECPX.json', '--registry', f'{C}/registry', '--device', 'cpu']
# SMOKE: 20 registry diseases
sh([PY, '-W', 'ignore', '-m', 'evical.p11_registry', *ARGS, '--out', '/kaggle/working/p11_smoke',
    '--work', '/kaggle/working/p11_smoke_work', '--mini'], log='/kaggle/working/p11_smoke.log')
# FULL deposit: all 3,805 registry diseases
sh([PY, '-W', 'ignore', '-m', 'evical.p11_registry', *ARGS, '--out', OUT, '--work', OUTW], log='/kaggle/working/p11_full.log')
print(open(OUT + '/REGISTRY_SEAL.json').read())""")
    bases = "(OUT, '/kaggle/working/p11_smoke')"
    tag = "p11"

code(f"""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_{tag}_{{stamp}}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in {bases}:
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.md', '.csv', '.npz', '.log', '.txt')) or os.path.basename(p) == 'DONE':
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log') + ['/kaggle/working/ENV.json']:
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok:", kind)
