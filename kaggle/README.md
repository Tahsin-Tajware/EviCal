# Kaggle runs: what ran, with which package

Every heavy computation ran on Kaggle (GPU T4). Each run folder below holds the exact notebook and the exact input
package that produced the results; the results themselves are in `../../05_Raw_Run_Outputs/`.

| # | Folder in `runs/` | Notebook | Package | Protocol | Results in `05_Raw_Run_Outputs/` | Status |
|---|---|---|---|---|---|---|
| 1 | `Run1_P1_OMIM_dev/` | `MiGCN_Dev_Matrix_P1.ipynb` | `evical_kaggle.zip` | P1 | `P1_OMIM_dev/` | done |
| 2 | `Run2_P3_sealed_test_timeout/` | `MiGCN_Final_Run.ipynb` | `migcn_final_kaggle_v2.zip` | P3 (sealed test opened) | `P3_Sealed_Test/` | stopped at 12 h (incident 4) |
| 3 | `Run3_P3_sealed_test_resume/` | `MiGCN_Final_Resume.ipynb` | `migcn_final_kaggle_v3.zip` | P3 resume | `P3_Sealed_Test/` | done (incident 5 fixed) |
| 4 | `Run4_P4_validation/` | `MiGCN_Q1_Complete.ipynb` (+ `Q1_RUN.md` guide) | `migcn_q1_kaggle.zip` | P4 | `P4_Validation/` | done; Phen2Gene not run (incident 6) |
| 5 | `Run5_P5_ECPv2/` | `MiGCN_P5_Complete.ipynb` | `migcn_p5_kaggle.zip` | P4 (Phen2Gene) + P5 (ECP-v2) | `P5_ECPv2/` | done (first attempt: incident 9) |
| 6 | `Run6_P6_GNN_extras/` | `MiGCN_P6_Extras.ipynb` | `migcn_p6_kaggle.zip` | P6 (GNN baselines, prospective, sensitivity) | `P6_GNN_Extras/` | done |
| 7 | `Run7_P7_review/` | `MiGCN_P7_Review.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p7_kaggle.zip` | P7 part C (development-only controls after the external review) | `P7_Review_Kaggle/` | done (2026-10-13, 4.9 h) |
| 8 | `Run8_P8_baselines/` | `MiGCN_P8_Baselines.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p8_kaggle.zip` | P8 (Cardigan and IDLP baselines, Q1 task 1) | `P8_Baselines_Kaggle/` | attempt 1 smoke failed (incident 12); attempt 2 IDLP out of memory on patients (incident 13); attempt 3 ran the stale package (incident 14); each kept in `attempt*/`. Attempt 4 = Kaggle API kernel `migcn-p8-resume-api` v2: done (2026-10-17, 1.1 h; results = top level of `P8_Baselines_Kaggle/`) |
| 9 | `Run9_P9_patients/` | `MiGCN_P9_Patients.ipynb` | `migcn_p9_kaggle.zip` | P9 (extended real-patient set, Q1 task 2) | `P9_Patients_Kaggle/` | v1 stopped at the package check: Kaggle unpacked a .gz (incident 15, kept in `attempt1_gz_unpacked/`); v2 (rebuilt package): done (2026-10-17, 1.6 h; results in `P9_Patients_Kaggle/`). After the upload, `p9_run.py` was refactored locally (gene-priors copy moved into `copy_gene_priors`, same behaviour, unit-tested); the package in `runs/` holds the code that ran |
| 10 | `Run10_P10_embeddings/` | `MiGCN_P10_Embeddings.ipynb` | `migcn_p10e_kaggle.zip` | P10b step 1 (ESM-2 gene and SapBERT HPO-term embeddings, label-free) | `P10_Kaggle/attempt1_embeddings_oom/`, `P10_Kaggle/embeddings_run2/` | run 1 out of GPU memory in the full ESM-2 pass (incident 17; notebook kept in `attempt1_oom/`); run 2 done (2026-10-18) |
| 11 | `Run11_P10_dev/` | `MiGCN_P10_Dev.ipynb` | `migcn_p10_kaggle.zip` | P10b development + selection of ECP-X (Benchmark B development data only; no benchmark-C file in the package) | `P10_Kaggle/dev_part1_cv/` | stopped by its deadline guard before the temporal development split (incident 19) |
| 12 | `Run12_P10_dev_resume/` | `MiGCN_P10_Dev.ipynb` (+ `kernel-metadata.json`) | `migcn_p10_kaggle.zip` (same) | P10b development, resumed from run 11's output; selection of X4 | `P10_Kaggle/dev_final/` | done (2026-10-18; FROZEN_ECPX 07:15 UTC) |
| 13 | `Run13_env_check/` (`cpu/`, `gpu/`) | machine-type check notebooks | none | incident 20 (CPU vs T4 machine type, BLAS kernels) | `P10_Kaggle/env_check/` | done |
| 14 | `Run14_P10_final_P11/` | `MiGCN_P10_Final.ipynb`, `MiGCN_P10_Final_IDLP_CPU.ipynb`, `MiGCN_P11_Registry.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p10final_kaggle.zip` (Kaggle dataset `dggdwf`, second account) | P10b final evaluation on benchmark C; P11 registry deposit | `P10_Final_Kaggle/run1_idlp_oom/`, `P10_Final_Kaggle/final/`, `P11_Registry_Kaggle/` | run 1: IDLP out of GPU memory (incident 21); IDLP then on the CPU of the same machine: done (2026-10-18); registry deposited 11:08:56 UTC |
| 15 | `Run15_P12_INDIGENA/` | `MiGCN_P12_INDIGENA.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p12_kaggle.zip` (dataset `hfgdhuje`) + `dggdwf` | P12 (INDIGENA on benchmark C, exploratory) | `P12_INDIGENA_Kaggle/` | attempts 1-3 failed before any output (wrong datasets; JPype1 build; incident 22; notebooks in `attempt*/`); attempt 4 done (2026-10-19) |
| 16 | `Run16_P13_ECP_exploratory/` | `MiGCN_P13_ECP_Exploratory.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p13_kaggle.zip` (dataset `dbfengrn`) + `dggdwf` | P13 (EviCal on the sealed test, temporal set and P9 patients; pre-specified in P10b, incident 23) | `P13_ECP_Kaggle/` | done (2026-10-19, 117 min; EviCal stage 2 integrity control identical) |
| 17 | `Run17_P14_Case_studies/` | `MiGCN_P14_Case_Studies.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p14_kaggle.zip` + `dggdwf` | P14 (case studies of EviCal, cases drawn by a fixed rule) | `P14_Cases_Kaggle/` | done (2026-10-19, 35 min; every case reproduced the archived result) |
| 18 | `Run18_P15_inspect/` | `p15_inspect.py`, `p15_inspect2.py` (script kernels, my account, CPU) | none (downloads on Kaggle) | P15 source inspection before the freeze: hashes, tables, columns, row counts, TYPE codes | `09_Q1_Enhancement/12_P15_Historical/inspect/` | done (2026-10-20, 2 + 2 min) |
| 19 | `Run19_P15_Historical/` | `MiGCN_P15_Historical.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p15_kaggle.zip` + `dggdwf`; Internet ON | P15 (historical validation: every model rebuilt from the knowledge of October 2019) | `P15_Historical_Kaggle/` | done (2026-10-20, 38 min, user's second account; 5 evaluation diseases, descriptive) |
| 20 | `Run20_P15b_counts/` | `p15b_counts_kernel.py` (script kernel, my account, CPU; dataset `migcn-p15b-count-api`) | none (downloads on Kaggle) | P15b feasibility: eligible-disease counts for five rule variants, no model | `09_Q1_Enhancement/12_P15_Historical/p15b_counts/` | done (2026-10-20, two versions) |
| 21 | `Run21_P15b_Historical/` | `MiGCN_P15b_Historical.ipynb` (+ `RUN_GUIDE.md`) | `migcn_p15b_kaggle.zip` + `dggdwf`; Internet ON | P15b (2019 knowledge, current profiles of 256 diseases unknown to the 2019 database) | `P15b_Historical_Kaggle/` | done (2026-10-20, 49 min, user's second account; 256 diseases) |

Run 2, 3 and 5 also hold the Kaggle console log downloaded from the notebook page (`migcn-*.log`); the
other runs' logs are inside their result folders (`*_full.log`, `*_smoke.log`).

`unused/` (moved on 2026-10-20 to `../../../_ARCHIVE_old_material_2026-10-20/kaggle_unused/`) held files that were prepared but not needed: the first P3 package (superseded by v2), a
P4 follow-up notebook and package (replaced by Run 5), and a fallback upload of the P4 output.

Packages are built by `build_*_package.py`, notebooks by `make_*_notebook.py`; each package carries a `MANIFEST.json`
with the SHA-256 of every file, and every notebook verifies it before running. From run 8 (incident 14) the notebooks also carry the SHA-256 of the uploaded `MANIFEST.json` and stop if Kaggle attached another dataset version. Package file names are kept exactly as
uploaded, because the notebooks look for them by name.
