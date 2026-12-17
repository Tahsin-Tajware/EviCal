"""Generate kaggle/MiGCN_Final_Resume.ipynb (run from the code folder)."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — RESUME of the final run
**Add three inputs:**
1. the new dataset `migcn_final_kaggle_v3.zip` (remove the old v1/v2 dataset inputs).
2. the output of the previous run (either one: the `results.zip` dataset or the output of MiGCN_Final_Resume; the most complete one is chosen automatically).
3. the Output of the earlier notebook **MiGCN_Dev_Matrix_P1**.

Accelerator: **GPU T4** (even without it, it should finish on the CPU in ~1–2 hours). Then **Save Version → Save & Run All**.
Only the unfinished parts run: the remaining arms of the B sealed test → A (OMIM) test → summary.""")

code("""import torch, sys, os, glob, json, shutil, zipfile, hashlib, subprocess, time, platform
print(platform.python_version(), torch.__version__, 'cuda:', torch.cuda.is_available())
T0 = time.time()

def sh(args, cwd=None):
    t = time.time()
    p = subprocess.Popen(args, cwd=cwd or C, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    p.wait()
    print(f'--> rc {p.returncode} ({(time.time() - t) / 60:.1f} min)')
    assert p.returncode == 0, 'STEP FAILED - send me this output'""")

code("""pk = [d for d in glob.glob('/kaggle/input/**/migcn_final_kaggle', recursive=True) if os.path.exists(d + '/VERSION_v3')]
if not pk:
    z = glob.glob('/kaggle/input/**/migcn_final_kaggle_v3*.zip', recursive=True)
    assert z, 'v3 dataset not found - attach migcn_final_kaggle_v3'
    zipfile.ZipFile(z[0]).extractall('/kaggle/working/pkg')
    pk = ['/kaggle/working/pkg/migcn_final_kaggle']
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
prev = glob.glob('/kaggle/input/**/runs/B_TEST/OPENED.json', recursive=True)
prev = [p for p in prev if glob.glob(os.path.dirname(os.path.dirname(p)) + '/B_dev/*_best.pt')]
assert prev, 'previous run output (with runs/B_TEST and runs/B_dev checkpoints) not attached'
prev.sort(key=lambda p: len(glob.glob(os.path.dirname(p) + '/*.json')))
PREV = os.path.dirname(os.path.dirname(prev[-1]))
R = '/kaggle/working/runs'
if os.path.exists(R):
    shutil.rmtree(R)
shutil.copytree(PREV, R)
print('restored previous runs from', PREV, '->', sorted(os.listdir(R)))
print('B_TEST files already done:', len(glob.glob(R + '/B_TEST/*.json')))""")

code("""# parity with the author MiGCN code (sanity, 5 s)
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-400:], r.stderr[-400:])
assert r.returncode == 0, 'PARITY FAILED - stop'""")

code("""# Benchmark B SEALED TEST - resume (only missing arms; same frozen models; resume is logged in OPENED.json)
sh([PY, '-W', 'ignore', '-m', 'evical.gencc_test', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', f'{R}/B_TEST', '--dev_runs', f'{R}/B_dev', '--resume'])
sh([PY, 'analyze_gencc.py', '--runs', f'{R}/B_TEST', '--field', 'test_per_query', '--out', f'{R}/B_TEST_summary.json',
    '--contrast', 'ECP-GBDT:MiGCN-ID', 'ECP-GBDT:Learned-fusion', 'ECP-GBDT:ECP-linear', 'ECP-GBDT:RWR',
    'ECP-GBDT:Resnik-BMA', 'ECP-GBDT:ECP-GBDT_no-neighbour', 'ECP-GBDT:ECP-GBDT_no-phenotype',
    'ECP-GBDT:ECP-GBDT_no-bma', 'ECP-GBDT:ECP-GBDT_no-ppi', 'ECP-GBDT:ECP-GBDT_no-prior', 'PG-MiGCN:MiGCN-ID'])""")

code("""# Benchmark A (OMIM): outer test of the frozen P1 checkpoints from MiGCN_Dev_Matrix_P1
ck = glob.glob('/kaggle/input/**/dev/migcn_test_none_f0_s2022_best.pt', recursive=True)
assert ck, 'MiGCN_Dev_Matrix_P1 output not attached'
if os.path.exists(f'{R}/A_TEST'):
    shutil.rmtree(f'{R}/A_TEST')
sh([PY, '-W', 'ignore', '-m', 'evical.omim_test', '--author', f'{W}/author', '--split', f'{W}/split',
    '--ckpt', os.path.dirname(ck[0]), '--out', f'{R}/A_TEST'])
sh([PY, 'analyze.py', '--runs', f'{R}/A_TEST', '--field', 'test_per_query', '--out', f'{R}/A_TEST_summary.json',
    '--contrast', 'migcn_test_none:RWR_test', 'migcn_union_none:migcn_test_none',
    'migcn_union_learned:migcn_union_none', 'migcn_union_learned:migcn_union_count',
    'migcn_test_none_csdiseases:migcn_test_none', 'migcn_test_none:DD-vote+GG_test'])""")

code("""# small result zip (json + logs only, all phases)
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_final_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(R + '/**/*', recursive=True):
        if p.endswith(('.json', '.log')):
            z.write(p, os.path.relpath(p, R))
shutil.rmtree(R + '/B_dev', ignore_errors=True)    # drop large checkpoint copies from the output
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle/MiGCN_Final_Resume.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
