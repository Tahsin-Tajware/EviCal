# EviCal: evidence-calibrated gene prioritisation for rare diseases without a known gene

EviCal ranks the 19,298 human protein-coding genes for a rare disease from its clinical features (Human Phenotype
Ontology terms) alone. It is built for diseases whose causal gene is not yet known.

- Fixed, parameter-free operators pass messages along eight typed paths of a disease–gene knowledge graph. They produce
  33 interpretable evidence features for every pair of a disease and a gene.
- A gradient-boosted ranker learns how far to trust each kind of evidence.
- EviCal has no parameters tied to a particular disease or gene, so it scores a new disease in the same way as a
  training disease.
- It runs on a standard processor, and every ranking can be split into the contributions of its evidence families.

This repository holds the code of the following paper. Its publication details will be added when available.

> A.S.M. Tahsin Tajware, Sonod Sadman, Mohsin Ul Hassan and S.M.A. Al-Mamun. *EviCal: evidence-calibrated gene
> prioritisation for rare diseases without a known gene.* Department of Computer Science and Engineering, Ahsanullah
> University of Science and Technology, Dhaka, Bangladesh.

## Main result

The external test was a sealed benchmark of 2,034 Orphanet diseases, built by a rule fixed before download and read
once. EviCal reached a Recall@15 of 0.242 (95% confidence interval 0.225–0.259) among 19,298 genes. The comparison
methods reached:

| Method | Recall@15 |
|---|---|
| Cardigan | 0.190 |
| EviCal's own first stage | 0.189 |
| MiGCN | 0.084 |

All three internally pre-specified contrasts held after Holm correction. The gain is confined to the top ranks and to
genes already linked to related diseases. For genes new to the development data, phenotype similarity alone did as
well.

## Names in the code

The code keeps the names it was developed under. `paper_names.py` converts run names to the names used in the paper.

| In the paper | In the code | Module |
|---|---|---|
| EviCal stage 1 | ECP, ECP v1, ECP-GBDT | `ecp.py` |
| EviCal stage 2 | ECP-v2 (candidate C3) | `ecp2.py` |
| EviCal (final model) | ECP-X (candidate X4) | `ecpx.py` |
| MiGCN's own OMIM benchmark | Benchmark A | `omim_test.py` |
| GenCC benchmark (development, sealed test) | Benchmark B | `gencc_*.py` |
| Orphanet benchmark (external) | Benchmark C | `benchC_build.py` |
| MiGCN | MiGCN-R (re-implementation), MiGCN-ID | `model.py`, `gencc_train.py` |

The package is called `evical`. During the project it was called `migcn_thesis`, because the project began as a
re-evaluation of MiGCN. Files whose bytes must stay equal to a recorded hash keep that old name: the usage lines of
the 19 frozen model files, the protocols and freeze records in `configs/`, and the audit notes.

## Repository layout

| Path | Contents |
|---|---|
| `evical/` | The Python package: benchmarks, EviCal, baselines, evaluation and every analysis (table below). |
| `tests/` | Unit and parity tests on small synthetic data. |
| `configs/` | The protocols P1–P16 and P15b, P11's amendment, and the freeze records (`configs/freeze_records/`). |
| `PROTOCOL_REGISTER.md` | The protocols in the order they were written, with dates, purposes and SHA-256 hashes. |
| `INCIDENTS.md` | All 23 problems and mistakes met while running the protocols, and how each was handled. |
| `audit/` | The code-level leakage audit and the SHA-256 hashes of the code that opened the sealed GenCC test. |
| `kaggle/` | Builders of the Kaggle input packages (`build_*`) and notebooks (`make_*`). `kaggle/README.md` is the run history. |
| `DATA_SOURCES.md` | Every data source, the version used and where to get it. |
| `organize_results.py`, `paper_figures.py` | Build the organised result folder and the figures from the run outputs. |
| `analyze.py`, `analyze_gencc.py`, `run_*.py`, `run_ecp.sh`, `complementarity.py` | Helper scripts of the early development (P1–P3). |

The scripts in `kaggle/` and the top-level scripts refer to folders of the project archive (run outputs, the data
workspace) that are not part of this repository.

### Code by protocol

| Protocol | What it covers | Modules in `evical/` |
|---|---|---|
| P1 | MiGCN re-evaluated on its own OMIM benchmark | `model.py`, `samplers.py`, `data.py`, `train.py`, `metrics.py`, `baselines.py`, `omim_test.py` |
| P2 | GenCC benchmark and development rules; MiGCN, PG-MiGCN, RWR, DD-vote, learned linear fusion, Resnik phenotype match | `gencc_build.py`, `gencc_data.py`, `gencc_train.py`, `gencc_baselines.py`, `gencc_fusion.py`, `gencc_evidence.py`, `phenosim.py` |
| P3 | EviCal stage 1 frozen; the sealed GenCC test, opened once | `ecp.py`, `gencc_test.py` |
| P4 | Leakage audit, Exomiser and Phen2Gene, statistics, temporal and patient analyses | `q1_*.py` |
| P5 | EviCal stage 2, selected on development data only | `ecp2.py`, `gene_priors.py`, `p5_run.py`, `p5_report.py` |
| P6 | LightGCN and GraphSAGE adaptations, sensitivity analyses | `gnn_baselines.py`, `p6_run.py`, `p6_report.py` |
| P7 | Exact AP and MRR under ties, permutation tests, development controls | `metrics_v2.py`, `p7_local.py`, `p7_run.py`, `p7_report.py` |
| P8 | Cardigan and IDLP (the ports themselves are not included; see below) | `p8_run.py`, `p8_local.py` |
| P9 | Extended patient-level evaluation | `p9_screen.py`, `p9_run.py`, `p9_local.py` |
| P10a | Construction and seal of the Orphanet benchmark | `benchC_build.py` |
| P10b | EviCal (final, stage 3): embeddings, selection on development data, the single evaluation on the Orphanet benchmark | `embed_x.py`, `ecpx.py`, `consistency_diffusion.py`, `p10_run.py`, `p10_final.py`, `p10_local.py`, `all_metrics.py` |
| P11 | Prospective registry of diseases without a known gene | `registry_build.py`, `p11_registry.py` |
| P12 | INDIGENA on the Orphanet benchmark (exploratory) | `p12_indigena.py`, `indigena_runner.py`, `p12_local.py`, `p12_mp_coverage.py` |
| P13 | Exploratory second looks of the final model | `p13_run.py`, `p13_local.py` |
| P14 | Case studies drawn by a fixed rule | `p14_select.py`, `p14_run.py`, `p14_local.py` |
| P15, P15b | Historical tests with the knowledge of 2019 | `p15_build.py`, `p15_run.py`, `p15_local.py`, `p15b_count.py`, `p15b_build.py`, `p15b_run.py` |
| P16 | Failure analysis and computational cost | `p16_failure.py` |
| any | Leakage audit for any benchmark; export of the GenCC benchmark | `leakage_audit.py`, `export_benchmark.py` |

## Installation and tests

The analyses ran with Python 3.13 in the Kaggle image of October 2026; `requirements.txt` lists the package versions.

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

The tests use small synthetic data and take about one minute on a CPU. Some tests are skipped:
- tests that need an optional package that is not installed (the embedding test needs `transformers`);
- the tests of the Cardigan and IDLP ports, and two registry tests whose deposit includes Cardigan (the ports are
  not included);
- the MiGCN parity tests, unless the authors' code is supplied.

To run the parity tests, download the authors' MiGCN code (https://github.com/biomed-AI/MiGCN, commit 645b2bd) and
point the tests at it:

```bash
AUTHOR_DIR=/path/to/MiGCN-main python -m pytest tests/test_parity.py -q
```

## Reproducing the analyses

Each protocol ran as a Kaggle notebook on the NVIDIA T4 machine type, with internet access. For each run:
1. `kaggle/build_*_package.py` built the input package: the code, the derived data and a SHA-256 manifest.
2. `kaggle/make_*_notebook.py` wrote the notebook.
3. The notebook verified the manifest, ran the unit tests and a smoke test on small subsets, then ran the full protocol.

`kaggle/README.md` lists which notebook and package produced each result. The data are not redistributed: download
them from the sources in `DATA_SOURCES.md`.

## Protocols and integrity

- Every analysis followed an internal protocol, written before the results it governs (`configs/`).
- `PROTOCOL_REGISTER.md` lists the protocols in order with their SHA-256 hashes. The hashes of P1–P3 were recorded
  with the code that opened the sealed GenCC test (`audit/frozen_hashes.json`), P4–P9 were not hashed, and from P10a
  on each hash was recorded separately when the protocol was frozen (`configs/freeze_records/`). Every protocol file
  with a recorded hash matches it.
- The frozen model code matches the hashes recorded with the run that completed the sealed GenCC test
  (`audit/frozen_hashes.json`).
- `audit/LEAKAGE_AUDIT_CODE_LEVEL.md` is the code-level leakage audit. The automated audit of the GenCC benchmark
  (`q1_audit.py`) passed all five direct checks and discloses the indirect overlaps.
- `INCIDENTS.md` records every incident, with what had and had not been seen before each fix.

## What is not included, and why

- **Cardigan and IDLP ports.** Cardigan's code is licensed CC BY-NC 4.0 and IDLP's code carries no licence, so our
  adaptations are not redistributed. In this repository `evical/p8_baselines.py` keeps only what EviCal needs:
  - the label-diffusion helpers, re-implemented from the published methods in `consistency_diffusion.py` with
    bit-for-bit identical results;
  - the popularity tie-break.

  Supplementary Section S5 of the paper describes every change, so the ports can be rebuilt from the authors' code
  (https://paccanarolab.org/cardigan, https://github.com/nkiip/IDLP). Without the ports, `p8_run.py` and the Cardigan
  and IDLP steps of `p9_run.py`, `p10_final.py`, `p11_registry.py` and `p15_run.py` stop with an error that names the
  missing function.
- **MiGCN authors' code.** It has no licence. `tests/author_oracle.py` loads it from a local copy for the parity tests.
- **INDIGENA.** It was run with its authors' unchanged code (https://github.com/bio-ontology-research-group/indigena,
  commit 4fac38e) through `indigena_runner.py`.
- **External tools.** Exomiser 14.0.0 (data release 2406) and Phen2Gene 1.1.0 are downloaded by the notebooks.
- **Data and run outputs.** No third-party data or run outputs are included.
- **Registry predictions.** The sealed predictions for 3,805 diseases without a known gene are deposited on Zenodo
  (https://doi.org/10.5281/zenodo.25008061) and are under embargo until 18 April 2027. The code that built them is here
  (`registry_build.py`, `p11_registry.py`).

## Citation

If you use this code, please cite the paper. The citation details will be added here on publication;
`CITATION.cff` gives the current reference.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`). Third-party code, data and tools keep their
own licences and terms.
