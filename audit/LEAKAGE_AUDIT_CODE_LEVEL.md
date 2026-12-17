# Leakage audit — code-level evidence (benchmark B, ECP)

Written 2026-10-10, after the sealed test was opened (P3) and before any P4 result. The automated audit
(`migcn_thesis/q1_audit.py`, run on Kaggle) adds the numerical evidence for each item; its output is
`report/LEAKAGE_AUDIT.md`. Line numbers refer to the frozen files (SHA-256 in `audit/frozen_hashes.json`).

| # | Question (supervisor item 1) | Evidence in code | Numerical check (automated) | Verdict |
|---|---|---|---|---|
| 1 | Can test-disease gene associations enter training? | `gencc_build.py:57-58` skips and only counts test pairs; `dev.json` holds train/validation pairs only. `gencc_test.py:28` (`test_labels`) is the only reader of test labels and runs after the freeze; `gencc_test.py:118` refuses a second opening. | A1: test pairs in dev package = 0; withheld count = cohort test pairs | No leakage |
| 2 | Can test phenotypes enter training? | Test diseases are graph nodes with phenotype features (needed at inference) but no labels. ECP training rows come only from training diseases (`ecp.py:125`). IC weights are computed over all disease/gene annotations (`gencc_data.py:32`): transductive and label-free. | A8 | Disclosed (standard, label-free) |
| 3 | Same or nearly same phenotype profile in train and test? | Split by identical HPO profile group: no group spans two splits. ECP masks the query itself and every same-group disease (`ecp.py:87`); DD-kNN excludes self (`gencc_data.py:57`). | A2: groups spanning splits = 0. A7: identical profiles, cosine/Jaccard quantiles, same-name disease families, shared genes | Exact duplicates impossible; near neighbours and disease families (allelic/locus series) disclosed and stratified |
| 4 | Do PPI, gene prior or knowledge graph use test labels? | PPI and mouse phenotypes are external, label-free resources. Gene prior = training-disease degree only (`ecp.py:60-62`), leave-self-out for training queries (`ecp.py:108`). Disease neighbours are training diseases only (`gencc_data.py:55`, `ecp.py:60`). RWR uses training DG edges only (`gencc_baselines.py:43`). | A5: kNN targets outside training = 0; label rows outside training = 0 | No leakage |
| 4b | Indirect leakage: PPI/mouse records produced by the paper that discovered a test association | Not a label, but could encode the discovery. | A6 counts affected test pairs; analysis `sens_pmid` removes every such record and re-runs ECP and references | Disclosed + sensitivity analysis |
| 5 | Were GBDT features / hyper-parameters tuned on the test set? | GBDT settings are module constants (`ecp.py:47`), K = 20, 200 uniform negatives; no search code exists. Protocol P3 frozen 2026-10-09 23:36 (+06), ECP code last modified 23:30 (+06), test opened 2026-10-10 06:05 UTC. Model files are byte-identical in the v1, v2 (opening) and v3 (resume) packages. | A3 (hashes), A4 (one opening + one logged resume) | No test-based tuning |
| 6 | Was validation reused? | Yes: feature design and the negative-sampling fix (INCIDENTS.md #2) were decided on validation. | A9 | Disclosed; the temporal and patient-level sets are independent of it |
| 7 | MiGCN checkpoint selection | Benchmark B MiGCN: validation-MRR selection (development). In P4 settings MiGCN uses a fixed 45 epochs (`q1_arms.py`), never selected on an evaluation set. | – | No leakage |
| 8 | External tools | Phen2Gene's KB (Jan 2021) and Exomiser's human data contain pre-existing disease-gene knowledge, so on the sealed test they can see the answers. | Reported with a dagger; fair comparisons use Exomiser mouse+PPI, and Phen2Gene on the temporal set (associations first published in 2021 or later) | Disclosed |

**Test-set nature (supervisor item 4).** Benchmark B queries are disease-level curated HPO profiles
(HPO/Orphanet/OMIM annotations of each disease), not individual patients. P4 adds (i) real published
patients (GA4GH phenopacket-store) whose diagnosis is an unseen disease, and (ii) simulated noisy and
imprecise patients. The thesis reports these settings separately.
