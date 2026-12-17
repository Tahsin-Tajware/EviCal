"""Generate MiGCN_P12_INDIGENA.ipynb (protocol P12, exploratory): INDIGENA trained and scored on benchmark C.

python kaggle/make_p12_notebook.py <output .ipynb> <migcn_p10final_kaggle.zip> <migcn_p12_kaggle.zip>
Inputs: the two datasets (P10 final package; P12 package). Accelerator: GPU T4 (INDIGENA's TransD runs on CUDA; the
machine type is the one of the P10 final run). Internet on: INDIGENA's dependencies (mowl-borg, pykeen) and, if the
image has none, a Java runtime are installed; their versions are recorded in ENV_P12.json.
"""
import hashlib
import json
import sys
import zipfile

path, pkg10, pkg12 = sys.argv[1:4]
with zipfile.ZipFile(pkg10) as z:
    E10 = hashlib.sha256(z.read("migcn_q1_kaggle/MANIFEST.json")).hexdigest()
with zipfile.ZipFile(pkg12) as z:
    E12 = hashlib.sha256(z.read("migcn_p12_kaggle/MANIFEST.json")).hexdigest()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis: P12, INDIGENA on Benchmark C (exploratory)
INDIGENA's own code (unchanged) is trained on our data and then scores 19,298 genes for the 2,034 diseases of Benchmark C.
Needs two datasets: `migcn-p10final` and `migcn-p12-indigena`. Accelerator: **GPU T4**, Internet: **On**.""")

code(f"EXPECT_P10 = {E10!r}\nEXPECT_P12 = {E12!r}\n" + """import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform, gzip
T0 = time.time()

def sh(args, cwd=None, log=None, check=True, env=None):
    t = time.time()
    lf = open(log, 'a') if log else None
    p = subprocess.Popen(args, cwd=cwd or C, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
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
    assert d, f'dataset with {inner}/{tag} not found: attach both datasets (the P10 final package and the P12 package)'
    return d[0]

def check(d, expect):
    man = json.load(open(f'{d}/MANIFEST.json'))
    bad = [k for k, h in man.items() if hashlib.sha256(open(f'{d}/{k}', 'rb').read()).hexdigest() != h]
    got = hashlib.sha256(open(f'{d}/MANIFEST.json', 'rb').read()).hexdigest()
    print(d, len(man), 'files; hash mismatches:', bad, '; MANIFEST', got)
    assert not bad and got == expect, 'wrong or stale dataset version (incident 14)'
    return man

p10 = find('VERSION_p10final', 'migcn_q1_kaggle', 'migcn_p10final_kaggle'); p12 = find('VERSION_p12', 'migcn_p12_kaggle', 'migcn_p12_kaggle')
check(p10, EXPECT_P10); man12 = check(p12, EXPECT_P12)
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(p10, W)
for k in man12:                                   # overlay the P12 files
    os.makedirs(os.path.dirname(f'{W}/{k}'), exist_ok=True); shutil.copy(f'{p12}/{k}', f'{W}/{k}')
C = f'{W}/code'
fz = json.load(open(f'{C}/configs/PROTOCOL_P12_FREEZE.json'))
assert hashlib.sha256(open(f'{C}/configs/protocol_P12_indigena.json', 'rb').read()).hexdigest() == fz['sha256'], 'protocol changed after freeze'
IND = '/kaggle/working/indigena'
if not os.path.exists(IND):
    zf = glob.glob(f'{C}/third_party/indigena-*.zip.bin')[0]
    zipfile.ZipFile(zf).extractall('/kaggle/working/indigena_src')
    shutil.move(glob.glob('/kaggle/working/indigena_src/indigena-*')[0], IND)
with gzip.open(f'{IND}/data/upheno.owl.gz') as fi, open(f'{IND}/data/upheno.owl', 'wb') as fo:
    shutil.copyfileobj(fi, fo)
EMB = '/kaggle/working/emb'
import numpy, torch
from threadpoolctl import threadpool_info
flags = [l for l in open('/proc/cpuinfo') if l.startswith('flags')]
ENV = dict(python=platform.python_version(), numpy=numpy.__version__, torch=torch.__version__, cuda=torch.cuda.is_available(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
           cpu_model=[l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][:1],
           avx512f=bool(flags) and 'avx512f' in flags[0],
           blas=[{k: d.get(k) for k in ('internal_api', 'version', 'architecture')} for d in threadpool_info()])
print(json.dumps(ENV, indent=1))
assert ENV['cuda'] and ENV['avx512f'], 'Settings -> Accelerator = GPU T4'
PY = sys.executable""")

code("""# INDIGENA's dependencies (incident 22). A Java runtime for mOWL first. mowl-borg 2.0.0 (the release current at INDIGENA's
# commit) pins JPype1 1.7.1 and pykeen 1.11.1 and needs scipy<1.16, so scipy follows mowl-borg; torch / numpy / scikit-learn /
# pandas stay the image's. JPype1, scipy and gensim come as wheels only (no compiling).
import importlib.metadata as md_
if shutil.which('java') is None:
    sh(['bash', '-c', 'apt-get update -qq && (apt-get install -y -qq openjdk-21-jre-headless || apt-get install -y -qq openjdk-17-jre-headless)'],
       cwd='/kaggle/working')
os.environ['JAVA_HOME'] = os.path.dirname(os.path.dirname(os.path.realpath(shutil.which('java'))))
pins = [f'{p}=={md_.version(p)}' for p in ('torch', 'numpy', 'scikit-learn', 'pandas')]
open('/kaggle/working/constraints.txt', 'w').write('\\n'.join(pins) + '\\n')
sh([PY, '-m', 'pip', 'install', '-q', '--only-binary', 'jpype1,scipy,gensim,numpy,torch,scikit-learn,pandas',
    'mowl-borg==2.0.0', 'wandb', 'click', 'wget', '-c', '/kaggle/working/constraints.txt'], cwd='/kaggle/working')
r = subprocess.run([PY, '-c', "import mowl; mowl.init_jvm('2g'); import jpype, scipy, gensim, pykeen; "
                    "from mowl.projection import OWL2VecStarProjector, Edge; from mowl.datasets import PathDataset; "
                    "from mowl.utils.random import seed_everything; from pykeen.models import TransD; "
                    "print('mOWL ok; JVM', jpype.getJVMVersion(), '; scipy', scipy.__version__, '; gensim', gensim.__version__)"],
                   capture_output=True, text=True, cwd='/kaggle/working')
print(r.stdout, r.stderr[-2000:])
assert r.returncode == 0, 'INSTALL CHECK FAILED: send me the lines above'
jv = subprocess.run(['java', '-version'], capture_output=True, text=True)
ENV12 = dict(ENV, java=(jv.stderr or jv.stdout).strip().splitlines()[0], java_home=os.environ['JAVA_HOME'],
             packages={p: md_.version(p) for p in ('mowl-borg', 'pykeen', 'JPype1', 'scipy', 'gensim', 'class-resolver',
                                                   'numpy', 'torch', 'scikit-learn', 'pandas', 'wandb')})
print(json.dumps(ENV12, indent=1))
json.dump(ENV12, open('/kaggle/working/ENV_P12.json', 'w'), indent=1)""")

code("""# unit tests (adapter, P10 final helpers)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_p12.py', 'tests/test_p10_final.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""# 1) INDIGENA's OWL2Vec* projection of UPheno, 2) our data written as INDIGENA's input files
RUN = f'{C}/evical/indigena_runner.py'
sh([PY, RUN, 'project'], cwd=IND, log='/kaggle/working/p12_project.log')
OUT, WORK = '/kaggle/working/p12', '/kaggle/working/p12_work'
ARGS = ['--repo', IND, '--fw', f'{W}/fw', '--work', WORK, '--benchC', f'{C}/benchC']
sh([PY, '-m', 'evical.p12_indigena', '--stage', 'export', *ARGS, '--out', OUT], log='/kaggle/working/p12_export.log')""")

code("""# SMOKE: 10 epochs + scoring of 25 queries (tests the installation; never used for results)
sh([PY, RUN, 'train', '--smoke'], cwd=IND, log='/kaggle/working/p12_smoke.log')
sh([PY, '-m', 'evical.p12_indigena', '--stage', 'score', *ARGS, '--out', '/kaggle/working/p12_smoke',
    '--work', '/kaggle/working/p12_smoke_work', '--mini'], log='/kaggle/working/p12_smoke.log')
for f in glob.glob(f'{IND}/data/results/INDIGENA_*') + glob.glob(f'{IND}/data/models/*.pt'):
    os.remove(f)""")

code("""# FULL: INDIGENA's published inductive Graph-4 TransD setting (early stopping on its own validation split), then scoring
sh([PY, RUN, 'train'], cwd=IND, log='/kaggle/working/p12_train.log', env={**os.environ, 'P12_BUDGET_H': '8'})
sh([PY, '-m', 'evical.p12_indigena', '--stage', 'score', *ARGS, '--out', OUT], log='/kaggle/working/p12_score.log')
print(open(OUT + '/P12_SCORE.json').read())""")

code("""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p12_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in ('/kaggle/working/p12', '/kaggle/working/p12_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.npz', '.txt')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob('/kaggle/working/*.log') + ['/kaggle/working/ENV_P12.json']:
        z.write(p, os.path.relpath(p, '/kaggle/working'))
    z.write(f'{IND}/data/P12_EXPORT.json', 'p12/P12_EXPORT_repo.json')
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
