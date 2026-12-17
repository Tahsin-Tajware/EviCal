"""Generate MiGCN_P15b_Historical.ipynb (protocol P15b): the frozen recipes rebuilt from the knowledge of October 2019
and evaluated once on Benchmark B diseases unknown to the 2019 database (current profiles, genes first published from 2020 on).

python kaggle/make_p15b_notebook.py <output .ipynb> <migcn_p10final_kaggle.zip> <migcn_p15b_kaggle.zip>
Inputs: the two datasets (P10 final package; P15 package). Accelerator: GPU T4 (the AVX-512 machine type of the P10
final run; incident 20). Internet: ON (the four approved 2019 files and the SapBERT model are downloaded on Kaggle).
"""
import hashlib
import json
import sys
import zipfile

path, pkg10, pkg15 = sys.argv[1:4]
with zipfile.ZipFile(pkg10) as z:
    E10 = hashlib.sha256(z.read("migcn_q1_kaggle/MANIFEST.json")).hexdigest()
with zipfile.ZipFile(pkg15) as z:
    E15 = hashlib.sha256(z.read("migcn_p15b_kaggle/MANIFEST.json")).hexdigest()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis: P15b, historical test with 2019 knowledge (current phenotypes)
Every model is rebuilt from October 2019 data (Exomiser 1909, BioGRID 3.5.176, HPO 2019-09-06). Then we check whether the
models find genes discovered in 2020 or later for 256 diseases unknown to the 2019 database (using current phenotypes).
Needs two datasets: `migcn-p10final` and `migcn-p15b`.
Accelerator: **GPU T4**. Internet: **ON**.""")

code(f"EXPECT_P10 = {E10!r}\nEXPECT_P15 = {E15!r}\n" + """import os, sys, glob, json, shutil, zipfile, hashlib, subprocess, time, platform, urllib.request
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
    assert d, f'dataset with {inner}/{tag} not found: attach both datasets (the P10 final package and the P15b package)'
    return d[0]

def check(d, expect):
    man = json.load(open(f'{d}/MANIFEST.json'))
    bad = [k for k, h in man.items() if hashlib.sha256(open(f'{d}/{k}', 'rb').read()).hexdigest() != h]
    got = hashlib.sha256(open(f'{d}/MANIFEST.json', 'rb').read()).hexdigest()
    print(d, len(man), 'files; hash mismatches:', bad, '; MANIFEST', got)
    assert not bad and got == expect, 'wrong or stale dataset version (incident 14)'
    return man

p10 = find('VERSION_p10final', 'migcn_q1_kaggle', 'migcn_p10final_kaggle'); p15 = find('VERSION_p15b', 'migcn_p15b_kaggle', 'migcn_p15b_kaggle')
check(p10, EXPECT_P10); man15 = check(p15, EXPECT_P15)
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(p10, W)
for k in man15:                                   # overlay the P15b files
    os.makedirs(os.path.dirname(f'{W}/{k}'), exist_ok=True); shutil.copy(f'{p15}/{k}', f'{W}/{k}')
C = f'{W}/code'
fz = json.load(open(f'{C}/configs/PROTOCOL_P15b_FREEZE.json'))
assert hashlib.sha256(open(f'{C}/configs/protocol_P15b_historical_current_profiles.json', 'rb').read()).hexdigest() == fz['sha256'], 'protocol changed after freeze'
print('protocol P15b frozen', fz['frozen_at'], fz['sha256'][:12])
print(open(f'{C}/frozen/FROZEN_ECPX.json').read()[:300])

# internet (the 2019 files and the SapBERT model are downloaded here)
for u in ('https://data.monarchinitiative.org/exomiser/data/1909_phenotype.sha256', 'https://huggingface.co', 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi'):
    with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as r:
        print('internet ok:', u, r.status)

# machine record (incident 20): the AVX-512 machine type of the P10 final run
import numpy, scipy, sklearn, lightgbm, torch
from threadpoolctl import threadpool_info
flags = [l for l in open('/proc/cpuinfo') if l.startswith('flags')]
ENV = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
           lightgbm=lightgbm.__version__, torch=torch.__version__, cuda=torch.cuda.is_available(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
           cpu_model=[l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][:1],
           cpu_count=os.cpu_count(), avx512f=bool(flags) and 'avx512f' in flags[0],
           blas=[{k: d.get(k) for k in ('internal_api', 'version', 'architecture', 'num_threads')} for d in threadpool_info()],
           image=os.environ.get('KAGGLE_DOCKER_IMAGE', ''), build_date=os.environ.get('BUILD_DATE', ''),
           disk_free_gb=round(shutil.disk_usage('/kaggle/working').free / 1e9, 1))
print(json.dumps(ENV, indent=1))
json.dump(ENV, open('/kaggle/working/ENV.json', 'w'), indent=1)
assert ENV['cuda'] and ENV['avx512f'], 'Settings -> Accelerator = GPU T4 (incident 20: AVX-512 machine type)'
PY = sys.executable""")

code("""# unit tests: P15 build rules, ECP (stage 3), the P10 final step
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_p15.py', 'tests/test_p10.py', 'tests/test_p10_final.py',
                    '-q', '-p', 'no:cacheprovider', '-W', 'ignore'], cwd=C, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, 'TESTS FAILED - stop'""")

code("""OUT, WORK = '/kaggle/working/p15b', '/kaggle/working/p15b_work'
ARGS = ['--pkg', C, '--fw', f'{W}/fw', '--work', WORK, '--device', 'cpu']

# SMOKE: downloads and builds the 2019 workspace (shared with the full run), then small variants (never used for results)
sh([PY, '-W', 'ignore', '-m', 'evical.p15b_run', *ARGS, '--out', '/kaggle/working/p15b_smoke', '--mini'],
   log='/kaggle/working/p15b_smoke.log', check=False)
smoke = json.load(open('/kaggle/working/p15b_smoke/STATUS.json'))
for k, v in smoke.items():
    print(f"{k:10s} {v['status']:8s} {v.get('minutes', '')} min {v.get('error', '')[:300]}")
print(json.dumps(json.load(open(f'{WORK}/build/sealed/SEAL.json'))['counts'], indent=1))
assert all(v['status'] == 'done' for v in smoke.values()), 'P15b smoke failed'""")

code("""# FULL: every model rebuilt from the 2019 training diseases (three seeds), scored once on the P15b diseases
sh([PY, '-W', 'ignore', '-m', 'evical.p15b_run', *ARGS, '--out', OUT], log='/kaggle/working/p15b_full.log', check=False)
for k, v in json.load(open(OUT + '/STATUS.json')).items():
    print(f"{k:10s} {v['status']:12s} {v.get('minutes', '')} min  {v.get('error', '')[:300]}")""")

code("""stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_p15b_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for b in ('/kaggle/working/p15b', '/kaggle/working/p15b_smoke'):
        for p in glob.glob(b + '/**/*', recursive=True):
            if os.path.isfile(p) and p.endswith(('.json', '.txt', '.npz')):
                z.write(p, os.path.join(os.path.basename(b), os.path.relpath(p, b)))
    for p in glob.glob(f'{WORK}/build/sealed/*.json') + glob.glob(f'{WORK}/build/sealed_P15/SEAL.json') + glob.glob(f'{WORK}/emb2019/*.json'):
        z.write(p, os.path.join('sealed' if '/sealed/' in p else 'sealed_P15' if '/sealed_P15/' in p else 'emb2019', os.path.basename(p)))
    for p in glob.glob('/kaggle/working/*.log') + ['/kaggle/working/ENV.json']:
        z.write(p, os.path.relpath(p, '/kaggle/working'))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
