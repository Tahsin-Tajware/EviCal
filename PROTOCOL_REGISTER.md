# Protocol register

Every analysis followed an internal protocol, written before the results it governs. The protocols are listed in the
order in which they were written, with the dates of Supplementary Table S4 of the paper (October 2026, Dhaka time).
From P10a on, each protocol file was frozen with a SHA-256 hash, stored separately in `configs/freeze_records/`
(the records name the files by their path in the project folder, `03_Code/configs/`). The hashes of P1–P3 were
recorded with the code that opened the sealed GenCC test (`audit/frozen_hashes.json`); P4–P9 were not hashed. The
hashes below were computed from the files in this repository when it was built, and each was checked against its
record where one exists.

| Protocol | Date | Purpose | File | SHA-256 (first 16 digits) | Check |
|---|---|---|---|---|---|
| P1 | 9 Oct | re-evaluation of MiGCN on its own OMIM benchmark | `configs/protocol_P1.json` | `750cf84523834599` | equal to the hash recorded when the sealed GenCC test was opened (`audit/frozen_hashes.json`) |
| P2 | 9 Oct | GenCC benchmark and the development rules | `configs/protocol_P2_gencc.json` | `a389000d926969d7` | equal to the hash recorded when the sealed GenCC test was opened (`audit/frozen_hashes.json`) |
| P3 | 10 Oct | freeze of EviCal stage 1 and the sealed-test plan with two primary contrasts | `configs/protocol_P3_final.json` | `02d0cfe810ee404c` | equal to the hash recorded when the sealed GenCC test was opened (`audit/frozen_hashes.json`) |
| P4 | 10 Oct | leakage audit, external tools, statistics, temporal and patient analyses | `configs/protocol_P4_q1.json` | `f7a588d892c526b1` | not hashed when written, so there is no record to check against |
| P5 | 11 Oct | EviCal stage 2, selected on development data only | `configs/protocol_P5_v2.json` | `368d2cd7c41541ad` | not hashed when written, so there is no record to check against |
| P6 | 12 Oct | graph neural network baselines and sensitivity analyses | `configs/protocol_P6_extras.json` | `a68108675cdc9c09` | not hashed when written, so there is no record to check against |
| P7 | 13 Oct | response to the first external review: metric correction, permutation tests, development controls | `configs/protocol_P7_review.json` | `43af18797e774638` | not hashed when written, so there is no record to check against |
| P8 | 16 Oct | Cardigan and IDLP baselines | `configs/protocol_P8_baselines.json` | `535deb0e8b685162` | not hashed when written, so there is no record to check against |
| P9 | 17 Oct | extended patient-level evaluation | `configs/protocol_P9_patients_ext.json` | `9a62ff8f56f7b8bf` | not hashed when written, so there is no record to check against |
| P10a | 17 Oct, 21:50 | construction rule of the Orphanet benchmark | `configs/protocol_P10a_benchmarkC.json` | `31241b497ca0eab9` | equal to `freeze_records/FREEZE_P10a.json` |
| P10b | 17 Oct, 21:55 | EviCal stage 3 and the single evaluation on the Orphanet benchmark | `configs/protocol_P10b_ecpx.json` | `1d0c00892fae9250` | equal to `freeze_records/FREEZE_P10b.json` |
| P11 | 18 Oct, 01:22 | prospective registry | `configs/protocol_P11_prospective.json` | `3439121a4ac8f068` | equal to `freeze_records/FREEZE_P11.json` |
| P11, amendment 1 | 18 Oct, 01:24 | registry entries that share a MONDO term evaluated as one cluster | `configs/P11_AMENDMENT_1.json` | `807cc6b3676fbeb6` | equal to `freeze_records/FREEZE_P11_amendment1.json` |
| P12 | 18 Oct | INDIGENA on the Orphanet benchmark (exploratory) | `configs/protocol_P12_indigena.json` | `a6e457a8594d03eb` | equal to `freeze_records/FREEZE_P12.json` |
| P13 | 19 Oct, 09:56 | exploratory second looks of the final model listed in P10b | `configs/protocol_P13_ecp_exploratory.json` | `f51564fe3db6ec37` | equal to `freeze_records/FREEZE_P13.json` |
| P14 | 19 Oct, 13:28 | case studies drawn by a fixed rule (descriptive) | `configs/protocol_P14_case_studies.json` | `936efd6c1a48f5a9` | equal to `freeze_records/FREEZE_P14.json` |
| P16 | 19 Oct, 13:50 | failure analysis and computational cost (descriptive) | `configs/protocol_P16_failure_analysis.json` | `ef3bf8125a0adfd4` | equal to `freeze_records/FREEZE_P16.json` |
| P15 | 20 Oct | historical test with the knowledge and profiles of 2019 | `configs/protocol_P15_historical.json` | `c2b9e146bdc580d1` | equal to `freeze_records/FREEZE_P15.json` |
| P15b | 20 Oct | historical test with current profiles | `configs/protocol_P15b_historical_current_profiles.json` | `ba96ac5a8b6598c0` | equal to `freeze_records/FREEZE_P15b.json` |

## Frozen code

The 19 files of `evical/` listed in `audit/frozen_hashes.json` (section `v3_resume`) are byte-identical to
the package that completed the sealed GenCC test. That package differed from the one that opened the test only in
`gencc_test.py`, which reuses the graph stored in each checkpoint (incident 5 in
`INCIDENTS.md`). The opening time recorded with the hashes is 2026-10-10 06:05:33 UTC. During the project
the package was called `migcn_thesis`; because these files are unchanged, their usage lines still show that name.

## Incidents

`INCIDENTS.md` lists all 23 problems and mistakes met while running the protocols, with what had and had not been seen
before each fix.
