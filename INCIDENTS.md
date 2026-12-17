# Execution incidents (recorded for transparency)

1. **OMIM outer test, local attempt 1 (2026-10-09):** crashed at the first checkpoint load (CUDA-saved tensors on a
   CPU machine) after fold-0 non-neural references were written. No neural test score was computed. Fixed with
   `map_location="cpu"`; the evaluation was then moved to Kaggle (user request: no local runs). Attempt-1 files are in
   `05_Raw_Run_Outputs/Early_PC_Runs/P1_OMIM_dev_local/TEST_OMIM_attempt1_crashed/`.
2. **Benchmark B ECP pilot (2026-10-09):** first ECP version used hard negatives selected by the evidence score itself,
   which taught the model the inverse relation (validation R@15 .022). Replaced, before any test access, by uniform
   negatives (protocol P3 freezes the corrected version).
3. **PG-MiGCN P2.0 (2026-10-09):** best epoch 0 because the embedding score swamped the evidence channel and patience
   stopped training during an improving trend. Amended to P2.1 (residual-on-evidence initialisation, minimum 200
   epochs, applied to all neural arms) before multi-seed runs; P2.0 runs kept in `05_Raw_Run_Outputs/Early_PC_Runs/P2_GenCC_dev_local/superseded_P2_0/`.
4. **Kaggle MiGCN_Final_Run v2 (2026-10-10):** ran without GPU (Accelerator: None) and hit the 12 h limit after the
   sealed test of benchmark B had been opened and the non-neural references plus all ECP seed-2022 arms were scored.
   Completed by `MiGCN_Final_Resume` with `gencc_test --resume`: identical frozen code, only arms without a result
   file were computed; the resume is logged inside `B_TEST/OPENED.json`. No model, feature, setting or seed was
   changed after the test was opened.
5. **Kaggle MiGCN_Final_Resume v1 (2026-10-10):** completed all ECP test arms (seeds 2023, 2024), then failed when
   loading the MiGCN/PG-MiGCN checkpoints: the phenotype-kNN DD graph rebuilt on a different container differed in
   10 of 372,514 directed edges (near-tied similarities), so tensor shapes mismatched. Fix (v3 package): neural test
   scoring now uses the exact training graph stored inside each checkpoint (`rows`, `cols` buffers). PG-MiGCN's
   evidence channel is recomputed at test time and may differ on those near-tied neighbours; this is reported.
6. **P4 run 1, Phen2Gene (2026-10-10):** the wrapper did not create Phen2Gene's output directory, so Phen2Gene
   wrote nothing and was recorded as "not run" (reason stored in `META_tools.json`). All other P4 analyses
   completed. Fixed (output directory created before the call) and Phen2Gene is run on the same P4 queries in the
   P5 notebook, using the exact P4 inputs (PMID years, hp.obo, phenopacket release 0.1.27) shipped in the package.
7. **P4 run 1, smoke test only (2026-10-10):** the miniature patient set dropped some patients but kept their
   query-set labels (`KeyError`). The full run was unaffected (all 2,336 patient queries scored). Fixed in the
   variant builder.
8. **P4 run 1, statistics note:** the protocol's primary paired statistic is the profile-group bootstrap CI; the
   added Wilcoxon test on per-query R@15 (mostly 0/1 values) is weak (sealed ECP - MiGCN: CI [+0.008, +0.060],
   Wilcoxon p = 0.059, Holm 0.21). P5 pre-registers the Wilcoxon test on per-query log expected rank
   (continuous) and reports both.
9. **P5 first attempt (2026-10-11):** failed after 2 min at the package hash check, before any computation:
   Kaggle auto-extracts every `.zip` inside an uploaded dataset, so `p4_inputs/all_phenopackets.zip` became a
   folder. The inner file is now shipped as `all_phenopackets.zip.bin` (identical bytes, renamed back at run time).
   The successful P5 run (2026-10-12) is archived in `05_Raw_Run_Outputs/P5_ECPv2/`.
10. **External review (2026-10-13), protocol P7.** An independent audit of the THESIS_FINAL archive confirmed the
   stored results (manifest hashes, 552 result files, one score matrix recomputed exactly) and found:
   (a) the archived "MRR" averages each positive's reciprocal rank instead of using the first relevant gene, and the
   archived "MAP" evaluates AP at mid-tie ranks instead of taking its expectation over tied orders;
   (b) `q1_common.save_arm` replaced non-finite scores silently; (c) `q1_common.done` trusted a file name alone;
   (d) Phen2Gene was cloned without a pinned commit; (e) several claims were stronger than the evidence ("leak-free",
   "no leakage path", temporal set as a historical boundary). Changes: `metrics_v2.py` (exact expected AP, first-
   relevant MRR; brute-force tests in `tests/test_metrics_v2.py`), `p7_local.py` (corrected values for every archived
   record, pre-specified primary analysis with a cluster permutation test; output `05_Raw_Run_Outputs/P7_Review_Local/`),
   `save_arm` now raises on non-finite scores unless explicitly allowed and records the count, `done` checks
   completeness (and optional fingerprints), Phen2Gene is pinned to commit 47ab30a (no commit since 2021-07-26, so the
   P5 run used the same code) with the knowledge-base checksum logged, and the manuscript claims were narrowed.
   Impact: Recall@15 and every selection decision are unchanged (no protocol selected on AP or MRR); the largest change
   of a reported mean is 0.010 (AP) and 0.009 (MRR); the corrected-MRR contrasts ECP − MiGCN and ECP − RWR now have CIs
   touching zero. The frozen model files are untouched; packages that already ran keep their original code.
11. **Second external review (2026-10-14), scope (a): retrospective study.** A second review of the P7 version found
   (R1) the contribution was framed around ECP-v2, whose additions the P7 controls did not support; (R2) the word
   "pre-registered" overstated internal protocols, only one of the two P3 primary contrasts was shown, and the P7
   permutation tests (defined after the test was opened) were called primary; (R3) "no method differed" on test-disease
   patients was worded as a finding, and the 45 test and 57 validation diseases were pooled as "102"; (R4) Cardigan
   (Caceres & Paccanaro 2019) was missing and SHEPHERD was dismissed without a task comparison; (R5) the information
   given to each arm was not tabulated and the GraphSAGE baseline (gene-ID embeddings) was called inductive;
   (R6) `done()` still accepted an empty `mean`, NaN per-query values and an unreadable npz, and P7 wrote two files per
   result without a joint completion marker; (R7) the Phen2Gene knowledge-base checksum was logged as "cached" when a
   cache was reused, and "postdates" overstated the temporal proxy; (R8) Figure 1 still showed the under-trained P6 GNN
   values and the corrected tables did not say that reconstructed values are interval midpoints.
   Changes (no result changed): manuscript draft v4 and claim table v2 (contribution order, both P3 primary contrasts,
   "internally pre-specified" / "post-review supplementary", Cardigan, SHEPHERD compatibility table, information
   matrix, "GraphSAGE adaptation with gene-ID embeddings, evaluated transductively", "publication-year proxy");
   `q1_common.done` now requires every metric as a finite number in `mean` and in every per-query record, optional
   expected query ids, a loadable top-100 npz with the same queries, and a SHA-256 completion receipt
   (`_receipts/<name>.json`, written last; `save_arm` writes json and npz atomically); `p7_run` writes one receipt over
   its json, npz and corrected-metric json and resumes only on a verified receipt; `tests/test_resume.py` (16 tests,
   including the reviewer's case); all 616 archived results pass the new check. `q1_external.kb_manifest` stores the
   Phen2Gene zip and extracted-tree digests in `KB_MANIFEST.json` and refuses a cache that does not match.
   `p7_local` labels the two P3 primary contrasts and the post-review family and adds midpoint footnotes;
   `paper_figures --p7` draws Figure 1 with the P7 GNN re-runs and keeps the P6 version as Fig. S1. Archived Kaggle runs
   used the earlier checks; their packages and outputs were not changed. Pre-review copies of the manuscript, claim
   table, guide, reports, P7 local tables and `06_Results_for_Paper` are kept in
   `07_Paper_and_Reports/Old_Drafts/2026-10-14_before_second_review/`.
12. **P8 smoke run 1 (Kaggle, 2026-10-16): IDLP stopped; precision deviation from the protocol.** In the smoke test
   (12 validation queries, tiny grid) Cardigan ran, but IDLP at alpha = 0.1, gamma = 1000 stopped with
   `torch.linalg.solve: input matrix is singular` in float32, so no setting was selected and no sealed-test, temporal or
   patient result was produced. The Octave check of the authors' unchanged `Train.m` on toy data matched our port at
   two of three settings (max difference 3e-7 and 7e-9) but not at alpha = 0.5, gamma = 1 (difference 5.0 on a scale
   of 9.6). Diagnosis on the PC (toy data only): our `prince_init` stored Y_hat in float32; that 3e-8 rounding alone
   changes IDLP's result at alpha = 0.5, gamma = 1 from 9.575 (double, = Octave) to 14.59. With Y_hat in double our port
   reproduces Octave's values at all three settings (1.3e-6 on a scale of 9.6). IDLP's systems are badly conditioned
   at some settings (condition numbers up to ~1e5 on the toy). Changes, made before any full P8 result: IDLP computed
   in float64 throughout (as MATLAB), which deviates from the protocol's "dense float32 solves"; singular systems are
   reported and that setting or seed is recorded as failed (MATLAB would return Inf/NaN with a warning) instead of
   stopping the run; selection skips failed settings. Two tests added (singular system reported; Y_hat in double).
   The smoke outputs are kept in `05_Raw_Run_Outputs/P8_Baselines_Kaggle/attempt1_smoke_failed/`. The sensitivity
   itself is reported as a property of IDLP, not hidden.
13. **P8 run 2 (Kaggle, 2026-10-17): IDLP out of GPU memory in the patient setting; P100 not available.** The run
   completed selection, the sealed test, the temporal set and Cardigan on the patient sets, and the Octave check of the
   authors' Train.m passed at all three toy settings. IDLP on the patient sets (19,298 genes x 6,289 phenotype columns,
   double precision) ran out of memory on the 15 GB T4. Kaggle no longer offers the P100 that the run guide recommended,
   so the job ran on a T4 (4.6 h). Change: the IDLP gene step now factorises the system and frees it before the solve,
   computes the last-iteration residual without rebuilding the matrix, and keeps no second copy of the random start;
   the arithmetic is unchanged (all parity tests pass). The run resumes from the stored outputs: finished stages are
   not recomputed and the report is always rebuilt. Outputs of run 2 are kept in
   `05_Raw_Run_Outputs/P8_Baselines_Kaggle/attempt2_patients_oom/`.
14. **P8 run 3 (Kaggle, 2026-10-17): the resume job ran the previous package.** The dataset version with the
   memory-lean IDLP step of incident 13 was uploaded and the resume kernel was pushed in the same command, before
   Kaggle had finished processing the new version; the kernel therefore attached the previous version (its log shows
   the 78-file package of run 2 and the old solver line). The patient stage stopped with the same out-of-memory error
   and produced no result; the finished stages were only copied from run 2, and the smoke test and the Octave check ran
   again on the old code. Change, made before any patient result exists: both P8 and P9 notebooks now carry the SHA-256
   of the uploaded package's MANIFEST.json and stop at once if the attached dataset differs, and a kernel is pushed only
   after the dataset file listing shows the new version. Outputs of run 3 are kept in
   `05_Raw_Run_Outputs/P8_Baselines_Kaggle/attempt3_stale_package/`.
15. **P9 run 1 (Kaggle, 2026-10-17): stopped at the package check; Kaggle unpacked a .gz file.** Kaggle's dataset
   processing decompressed `p9_inputs/gene_priors/gtex_v8_median_tpm.gct.gz` into a folder, so the notebook's
   SHA-256 check of the package could not find the file and stopped before any computation (no patient was matched,
   no model scored). Change: compressed gene-prior files are shipped with a `.bin` suffix (as the zip inputs already
   were) and `p9_run` copies them back under their original names with unchanged bytes. The run-1 notebook and package
   are kept in `03_Code/kaggle/runs/Run9_P9_patients/attempt1_gz_unpacked/`, its log in
   `05_Raw_Run_Outputs/P9_Patients_Kaggle/attempt1_gz_unpacked/`.
16. **Benchmark C (protocol P10a, 2026-10-17): one category name differs from the protocol text.** After the
   download, before the benchmark was built and before any disease or gene was looked at, a structure check of
   `en_product6.xml` (field names and category counts only) showed that the Orphanet category the protocol calls
   'Subtype of a disorder' is spelled 'Subtype of disorder'. The rule means this category; nothing else changed. The
   check also confirmed the other fields (DisorderGroup, association type and status, HGNC references). Orphanet
   release date in the file: 2026-06-23.
17. **P10 embeddings run 1 (Kaggle, 2026-10-18): out of GPU memory in the full ESM-2 pass.** The smoke step (30 genes)
   and the SapBERT step worked; the full ESM-2 pass stopped with CUDA out of memory. Cause: the batch size was set from
   the first (shortest) window of a length-sorted batch, so a batch could hold hundreds of windows padded to a much
   longer one. Change, made before any embedding was used: the batch is sized by its longest window (batch size x
   (longest + 2) <= 8,000 tokens, at most 64 windows) and the notebook sets expandable CUDA segments. Batching does not
   change the embeddings (test: batch-invariance). No embedding of run 1 is used; its log is kept in
   `05_Raw_Run_Outputs/P10_Kaggle/attempt1_embeddings_oom/`.
18. **Prospective registry (protocol P11, 2026-10-18): amendment 1 before any prediction.** Building the registry
   disease list (counts only, no model run) showed that 397 MONDO terms are shared by 795 registry entries, mostly the
   same disease under an OMIM and an Orphanet id with different annotation sets. Both entries are kept and both get
   predictions, but for the evaluation entries that share a MONDO term form one disease cluster: a cluster counts once
   (the mean over its entries) and the bootstrap and permutation tests resample clusters. Recorded in
   `09_Q1_Enhancement/05_Prospective/P11_AMENDMENT_1.json` with its own hash and time; the frozen protocol file is
   unchanged.
19. **P10 development run 1 (Kaggle, 2026-10-18): stopped by the deadline guard before the temporal-development
   split.** The run finished the five cross-validation folds (595 min) and then, as designed, stopped with "under 75 min
   left (resume from this output)" before `temporal_dev2019`, so the selection was not run. The remaining split and the
   selection run in a separate resume notebook (`migcn-p10-dev-resume-api`; the same notebook file, byte-identical, and
   the same dataset version) that copies run 1's `p10/` output and skips every split that has a DONE marker. Code,
   package, embeddings and the selection rule are unchanged. The per-fold development scores printed in the run-1 log
   were seen while diagnosing the stop; they are development data only, and the frozen rule is applied mechanically by
   `p10_run.select`. Separately, the local monitoring script ended with exit code 4 at about 03:00 (local monitoring
   only; the Kaggle run was unaffected). Run-1 outputs: `05_Raw_Run_Outputs/P10_Kaggle/dev_part1_cv/`.
20. **P10 development (Kaggle, 2026-10-18): X0 did not reproduce P5's C3 bit for bit; the cause is the machine type.**
   X0 is configured exactly as the frozen ECP-v2 (C3). On the five CV folds it had the same queries and the same
   number of training rows as P5, but its scores differed: mean development R@15 was 0.1596 vs 0.1551 (clean) and
   0.1068 vs 0.1045 (noisy), and per-query ranks differed (`05_Raw_Run_Outputs/P10_Kaggle/env_check/
   X0_vs_P5_C3_cv_folds.txt`). Checks, all made before the selection was run or read:
   (i) the P10 package has the same model code and data files as the P9 package, which reproduced ECP-v2 exactly;
   (ii) Kaggle's CPU and GPU images have the same library versions (Python 3.13.15, numpy 2.1.3, scipy 1.16.3,
   scikit-learn 1.6.1, LightGBM 4.6.0; image build 2026-10-01), and on a fixed synthetic ranking problem LightGBM gave
   bit-identical predictions on both, with every thread and row/column setting tried;
   (iii) the machines differ. The CPU-only session runs on an Intel Xeon 2.20 GHz without AVX-512, where OpenBLAS uses
   its Haswell kernels. The T4 GPU sessions used for P5 and P9 run on a Xeon 2.00 GHz with AVX-512 (SkylakeX
   kernels). Dense matrix products differ bit-wise between the two; sparse products and reductions do not.
   ECP-v2's tissue-match feature is a dense float32 product (`ecp2.py`, line 83), so feature values differ in the last
   bits and the boosted trees diverge.
   Consequences: (a) X0 and all candidates share one feature pass per split, so the selection compares like with like;
   (b) results are bit-reproducible only on the same machine type; the P10 final evaluation will compute every model on
   one machine type, the T4 type of P5 and P9, and will record the CPU model and BLAS kernels; (c) the cross-machine
   difference (at most 0.005 R@15 here, about one seed standard deviation) is reported in the paper's reproducibility
   section. Evidence (both machine types: ENV_CHECK.json, ENV_CHECK2.json, kernel logs) is in
   `05_Raw_Run_Outputs/P10_Kaggle/env_check/`; the check notebooks are in `03_Code/kaggle/runs/Run13_env_check/`.
21. **P10 final run 1 (Kaggle, 2026-10-18): IDLP stopped with CUDA out of memory.** The P10 final step and the P11
   deposit ran on the user's second Kaggle account, because the first account's weekly GPU quota was nearly used up.
   Both used the same package (MANIFEST SHA-256 b6c167e3…) and the T4 / AVX-512 machine type required by incident 20
   (`ENV.json`). Every other arm finished: the baselines, ECP v1, ECP-v2, ECP-X (X4), Cardigan and MiGCN, with 3 seeds
   where specified. IDLP (the one P8 setting, γ = 0, deterministic) failed while allocating 2.8 GB, because 9.7 GB of GPU
   memory were still held by earlier stages of the same process. No IDLP score was produced. The code and settings are
   unchanged. Only the `cardigan_idlp` stage is re-run, in a resume run: a fresh process copies run 1's `p10c` output and
   skips every finished stage, and Cardigan is not recomputed because its arm is complete. The benchmark-C results of the
   other arms had been seen by then. IDLP's setting was fixed by protocols P8 and P10b and the method is deterministic,
   so the re-run cannot be steered by those results. Run-1 outputs: `05_Raw_Run_Outputs/P10_Final_Kaggle/run1_idlp_oom/`.
   *Update (same day, before any IDLP score existed).* The resume run, a fresh process in which only IDLP ran, failed
   in the same way. So the diagnosis above was wrong: the memory was not held by earlier stages but needed by IDLP
   itself. The deployment variant has 13,893 disease rows: 3,953 Benchmark B diseases, 2,034 benchmark-C diseases and
   7,906 noise-augmented copies that ECP-v2 and ECP-X need for training. IDLP's dense float64 system (S1, Ŷ, W2, S2 and
   the matrix being factorised) needs about 14 GB at the LU step, more than the T4's 14.6 GB.
   Change: IDLP of this step runs on the CPU of the same T4 machine (about 29 GB RAM). The inputs and the float64
   arithmetic are unchanged; only the device differs, and the GPU is hidden from that one process. Notebook:
   `MiGCN_P10_Final_IDLP_CPU.ipynb`, same package.
   Disclosure found while diagnosing: in this deployment variant the noise-augmented copies and the benchmark-C rows are
   unlabelled disease rows. The graph arms that use every disease row (MiGCN, RWR, IDLP; DD-vote through its k-nearest
   diseases) see them as extra disease nodes. ECP v1, ECP-v2, ECP-X and Cardigan draw their evidence from labelled
   training diseases only. This is reported with the P10 results; the primary contrasts do not involve the affected arms.
22. **P12 (INDIGENA, Kaggle, 2026-10-19): installation of INDIGENA's dependencies failed; fixed before any INDIGENA
   output existed.** Attempt 1 and 2 stopped in the setup cell (the P10 final dataset was not attached; then a results
   dataset was attached in its place). Attempt 3 passed setup (both MANIFEST hashes, T4, AVX-512) and failed in
   `pip install`: "Failed building wheel for JPype1" on the image's Python 3.13.15. Cause: every mowl-borg 2.x release
   declares `scipy<1.16.0` (with `JPype1==1.7.1`, `pykeen==1.11.1`), while the notebook pinned the image's scipy 1.16.3,
   so pip fell back to an older mowl-borg whose JPype1 pin has no Python 3.13 wheel and has to be compiled.
   Change (installation only; INDIGENA's code, data and settings are unchanged): mowl-borg is pinned to 2.0.0, the
   release current at INDIGENA's commit (2026-06-14; INDIGENA's `requirements.txt` gives no version). scipy is left to
   mowl-borg's own bound and goes to 1.15.x in that session; torch, numpy, scikit-learn and pandas stay the image's.
   JPype1, scipy and gensim are installed from wheels only, and a Java runtime is installed before pip. A check in a
   separate process starts mOWL's JVM and imports the classes INDIGENA uses before any step runs. INDIGENA's own
   environment file asks for Python 3.10; the session keeps Python 3.13, recorded in `ENV_P12.json` with every package
   version. No INDIGENA embedding or score was produced by attempts 1-3. Notebooks of the failed attempts:
   `03_Code/kaggle/runs/Run15_P12_INDIGENA/attempt1_dataset_not_found/`, `attempt3_jpype_build_failed/`.
   *Update (2026-10-19, written after reading the logs and before any INDIGENA benchmark-C metric was looked at).*
   Attempt 4 ran to the end on the T4 machine type of the P10 final run (Xeon 2.00 GHz, AVX-512, OpenBLAS SkylakeX):
   Java 21.0.12, mowl-borg 2.0.0, pykeen 1.11.1, JPype1 1.7.1, scipy 1.15.3, gensim 4.4.0, torch 2.11.0+cu128, numpy
   2.1.3. The projection gave 771,314 edges; the export gave 3,413 training pairs and 2,034 queries. The smoke step
   (10 epochs, 25 queries) passed and its files were removed before the full run. INDIGENA's own early stopper ended the
   full run at epoch 390, with the best validation checkpoint at epoch 340. The 8-hour budget was not reached, and the
   logs contain no error or warning. The score covers 9,150 genes with MP terms by BMA; the other genes are placed
   below them, as the protocol states. No query lacked phenotype terms. There was no further deviation.
   Outputs: `05_Raw_Run_Outputs/P12_INDIGENA_Kaggle/`.
   The local analysis (`p12_local.py`) first stopped with a KeyError before printing anything. The score file is named
   `INDIGENA_s0`, and `arm_seed` splits only four-digit seeds, so the arm was stored as `INDIGENA_s0`, not `INDIGENA`.
   The loader now maps that name back. No score or metric changed. Output: `05_Raw_Run_Outputs/P12_Local/`.
23. **P10b's exploratory evaluations had not been run (found 2026-10-19).** Protocol P10b listed, under its final
   evaluation, "ECP-X on the Benchmark B sealed test, the temporal set and the P9 patients (second look)" as
   exploratory analyses, and promised to report every evaluation. The P10 final run computed only benchmark C, and
   drafts v6–v7.1 said that the final ECP "was not run" on Benchmark B and "was not evaluated on patients" without
   mentioning this plan. In chat on 2026-10-19 the assistant also advised against running ECP on Benchmark B; that
   advice overlooked the P10b plan and was corrected the same day. Fix: protocol P13
   (`configs/protocol_P13_ecp_exploratory.json`, SHA-256 f51564fe…, frozen 2026-10-19 09:56 +06:00) fixes how the three
   evaluations are run (archived ECP-GB settings, an ECP-GB integrity control per setting) and analysed (ECP − ECP-core
   and ECP − Cardigan, Holm over two per setting), before any of these ECP scores exists. The timing was also checked:
   P10b was recorded at 2026-10-17 21:55 +06:00 and the P9 results arrived at 2026-10-18 00:32 +06:00. So ECP was
   designed before the P9 results, but after the P4 patient results (482 of the 539 patients).
   *Note (2026-10-19, during the P13 run).* The user shared the live Kaggle log of the full run. The log prints every
   arm's mean metrics, so ECP-X's sealed-test means were seen before the local per-query integrity step. In the same
   log, ECP-GB's recomputed sealed-test means equal the archived P5 values for all three seeds and all five printed
   metrics. The per-query integrity check is still run first, locally, as P13 fixes; nothing is changed because of
   what the log showed.
   *P13 run record (2026-10-19, written after the integrity step and before the contrasts were computed).* The run
   took 117 minutes on the second account's T4 machine type (Xeon 2.00 GHz, AVX-512, OpenBLAS SkylakeX). The image
   was built 2026-10-01, with LightGBM 4.6.0 and scikit-learn 1.6.1. Both MANIFESTs matched, 11 tests passed, and all
   6 smoke and 6 full stages finished. The logs contain no error or warning. Integrity control: the recomputed ECP-GB
   equals its archived per-query Recall@15 for every query and seed: sealed 583 × 3, temporal 195 × 3, patients
   1,287 × 3. The share identical is 1.000 and the largest difference is 0, with no query-to-disease mismatch. There
   was no deviation. Outputs: `05_Raw_Run_Outputs/P13_ECP_Kaggle/`; integrity table:
   `05_Raw_Run_Outputs/P13_Local_integrity/`.
