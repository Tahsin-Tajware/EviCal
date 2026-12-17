"""Generate kaggle/MiGCN_Final_Run.ipynb (run from the code folder)."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# MiGCN thesis — FINAL run (benchmark A + B)
**Add two inputs:**
1. the `migcn_final_kaggle.zip` dataset (private).
2. the Output of the earlier notebook **MiGCN_Dev_Matrix_P1** (Add Input → Notebook Output Files). It contains the OMIM checkpoint.

Accelerator: **GPU T4**. Then **Save Version → Save & Run All**. At the end, download `results_final_*.zip`.

Order: parity → B development → B sealed test (once) → A outer test → summary. The model was frozen beforehand (`configs/protocol_P3_final.json`).""")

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

code("""hits = glob.glob('/kaggle/input/**/migcn_final_kaggle', recursive=True)
if not hits:
    z = glob.glob('/kaggle/input/**/migcn_final_kaggle*.zip', recursive=True)
    assert z, 'dataset not found'
    zipfile.ZipFile(z[0]).extractall('/kaggle/working/pkg')
    hits = ['/kaggle/working/pkg/migcn_final_kaggle']
W = '/kaggle/working/w'
if os.path.exists(W):
    shutil.rmtree(W)
shutil.copytree(hits[0], W)
C = f'{W}/code'
man = json.load(open(f'{W}/MANIFEST.json'))
bad = [k for k, h in man.items() if hashlib.sha256(open(f'{W}/{k}', 'rb').read()).hexdigest() != h]
print(len(man), 'files; hash mismatches:', bad)
assert not bad
PY = sys.executable
R = '/kaggle/working/runs'
os.makedirs(R, exist_ok=True)""")

code("""# 1) parity with the author MiGCN code
r = subprocess.run([PY, '-m', 'pytest', 'tests/test_parity.py', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                   cwd=C, env={**os.environ, 'AUTHOR_DIR': f'{W}/author'}, capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:])
assert r.returncode == 0, 'PARITY FAILED - stop'""")

code("""# 2) Benchmark B development: non-neural references, learned fusion, Resnik-BMA (validation)
sh([PY, '-W', 'ignore', '-m', 'evical.gencc_baselines', 'data_gencc', f'{R}/B_baselines'])
sh([PY, '-W', 'ignore', '-m', 'evical.gencc_fusion', 'data_gencc', f'{R}/B_baselines'])
sh([PY, '-W', 'ignore', '-m', 'evical.bma_eval', 'data_gencc', f'{R}/B_baselines'])""")

code("""# 3) Benchmark B development: ECP (3 seeds; GBDT, linear, 5 ablations)
sh([PY, '-W', 'ignore', '-m', 'evical.ecp_matrix', '--data', 'data_gencc', '--out', f'{R}/B_ecp'])""")

code("""# 4) Benchmark B development: MiGCN (principal baseline) and PG-MiGCN neural extension (3 seeds, GPU)
sh([PY, 'run_gencc.py', '--data', 'data_gencc', '--out', f'{R}/B_dev', '--arms', 'migcn_id', 'pg_noev', 'pg_full',
    '--workers', '1', '--threads', '4'])""")

code("""# 5) Benchmark B development summary (validation)
sh([PY, 'analyze_gencc.py', '--runs', f'{R}/B_ecp', f'{R}/B_dev', '--baselines', f'{R}/B_baselines',
    '--out', f'{R}/B_dev_summary.json', '--contrast',
    'ecp_gbdt:migcn_id', 'ecp_gbdt:Learned-fusion', 'ecp_gbdt:ecp_linear', 'ecp_gbdt:ecp_gbdt_no-neighbour',
    'ecp_gbdt:ecp_gbdt_no-phenotype', 'ecp_gbdt:ecp_gbdt_no-bma', 'ecp_gbdt:ecp_gbdt_no-ppi',
    'ecp_gbdt:ecp_gbdt_no-prior', 'pg_full:migcn_id', 'pg_noev:migcn_id'])""")

code("""# 6) Benchmark B SEALED TEST - opened exactly once (frozen protocol P3)
sh([PY, '-W', 'ignore', '-m', 'evical.gencc_test', '--fw', f'{W}/fw', '--data', 'data_gencc',
    '--out', f'{R}/B_TEST', '--dev_runs', f'{R}/B_dev'])
sh([PY, 'analyze_gencc.py', '--runs', f'{R}/B_TEST', '--field', 'test_per_query', '--out', f'{R}/B_TEST_summary.json',
    '--contrast', 'ECP-GBDT:MiGCN-ID', 'ECP-GBDT:Learned-fusion', 'ECP-GBDT:ECP-linear', 'ECP-GBDT:RWR',
    'ECP-GBDT:Resnik-BMA', 'ECP-GBDT:ECP-GBDT_no-neighbour', 'ECP-GBDT:ECP-GBDT_no-phenotype',
    'ECP-GBDT:ECP-GBDT_no-bma', 'ECP-GBDT:ECP-GBDT_no-ppi', 'PG-MiGCN:MiGCN-ID'])""")

code("""# 7) Benchmark A (OMIM): outer test of the frozen P1 checkpoints from MiGCN_Dev_Matrix_P1
ck = glob.glob('/kaggle/input/**/dev/migcn_test_none_f0_s2022_best.pt', recursive=True)
if not ck:
    print('!! Previous notebook output not attached - benchmark A test skipped. Attach it and rerun only this cell.')
else:
    sh([PY, '-W', 'ignore', '-m', 'evical.omim_test', '--author', f'{W}/author', '--split', f'{W}/split',
        '--ckpt', os.path.dirname(ck[0]), '--out', f'{R}/A_TEST'])
    sh([PY, 'analyze.py', '--runs', f'{R}/A_TEST', '--field', 'test_per_query', '--out', f'{R}/A_TEST_summary.json',
        '--contrast', 'migcn_test_none:RWR_test', 'migcn_union_none:migcn_test_none',
        'migcn_union_learned:migcn_union_none', 'migcn_union_learned:migcn_union_count',
        'migcn_test_none_csdiseases:migcn_test_none', 'migcn_test_none:DD-vote+GG_test'])""")

code("""# 8) small result zip (json + logs only)
stamp = time.strftime('%Y%m%d_%H%M%S')
out = f'/kaggle/working/results_final_{stamp}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(R + '/**/*', recursive=True):
        if p.endswith(('.json', '.log')):
            z.write(p, os.path.relpath(p, R))
print('DOWNLOAD THIS:', out, round(os.path.getsize(out) / 1e6, 1), 'MB;  total', round((time.time() - T0) / 3600, 2), 'h')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle/MiGCN_Final_Run.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook ok")
