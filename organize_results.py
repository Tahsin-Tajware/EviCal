"""Build the organised, provenance-tracked results folder 06_Results_for_Paper/ from the verified run directories.

python organize_results.py --q1 ../05_Raw_Run_Outputs/P5_ECPv2/q1 --p5 ../05_Raw_Run_Outputs/P5_ECPv2/p5 --p6 ../05_Raw_Run_Outputs/P6_GNN_Extras/p6
Every file is COPIED from a run directory (never edited); every README number is read from a result file at build
time; MANIFEST.json lists source path, SHA-256 and size of every file.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rel(p, start):
    try:
        return os.path.relpath(p, start).replace("\\", "/")
    except ValueError:                      # different drive (Windows): keep the absolute path
        return os.path.abspath(p).replace("\\", "/")


def read(p, default=""):
    return open(p, encoding="utf-8").read() if os.path.exists(p) else default


SECTIONS = [
    # folder, title, question answered, protocol, producing code
    ("01_benchmarkA_OMIM", "Benchmark A: MiGCN re-evaluation on its own OMIM benchmark",
     "Does MiGCN's reported gain hold under validation-based selection, and what limits it?",
     "configs/protocol_P1.json", "evical/train.py, omim_test.py, analyze.py, 07_Paper_and_Reports/make_figures_tables.py"),
    ("02_sealed_test", "Benchmark B: sealed test (583 unseen GenCC diseases)",
     "Does EviCal stage 1 beat MiGCN and the other references on diseases never seen in training?",
     "configs/protocol_P3_final.json (opening) + protocol_P4_q1.json (extended metrics, statistics)",
     "evical/gencc_test.py (scores), q1_sealed.py + q1_report.py (metrics, CI, Wilcoxon, Holm)"),
    ("03_leakage_audit", "Leakage audit", "Can any test information reach training, directly or indirectly?",
     "configs/protocol_P4_q1.json (item 1)", "evical/q1_audit.py (automated) + audit/LEAKAGE_AUDIT_CODE_LEVEL.md"),
    ("04_external_tools", "Established tools: Exomiser and Phen2Gene",
     "How does EviCal stage 1 compare with established phenotype-driven tools on the same queries and gene universe?",
     "configs/protocol_P4_q1.json (item 2)", "evical/q1_external.py"),
    ("05_temporal_validation", "Temporal validation (train < 2021, test diseases first published >= 2021)",
     "Does EviCal stage 1 generalise forward in time, with evidence restricted to the past?",
     "configs/protocol_P4_q1.json (item 5)", "evical/q1_specs.py (temporal_spec), q1_run.py"),
    ("06_patient_level_validation", "Patient-level validation (published phenopackets + simulated patients)",
     "Does EviCal stage 1 work on individual patients' sparse, noisy phenotype profiles?",
     "configs/protocol_P4_q1.json (item 6)", "evical/q1_specs.py (patient_spec), q1_run.py"),
    ("07_publication_sensitivity", "Sensitivity: evidence produced by the discovery papers removed",
     "How much of EviCal stage 1's score depends on PPI/mouse records published with the test associations?",
     "configs/protocol_P4_q1.json (item 7)", "evical/q1_specs.py (sens_pmid_spec)"),
    ("08_cross_validation_and_seeds", "5-fold grouped cross-validation and seed stability",
     "Is the ranking of methods stable across data splits and random seeds?",
     "configs/protocol_P4_q1.json (item 3)", "evical/q1_run.py (cv, seeds)"),
    ("09_explainability", "What EviCal stage 1 relies on: ablation, permutation importance, evidence cards",
     "Which evidence helps, and why does EviCal stage 1 rank a gene highly?",
     "configs/protocol_P3_final.json (ablations) + protocol_P4_q1.json (item 4)", "evical/q1_sealed.py"),
    ("10_ECPv2", "EviCal stage 2 (run name ECP-v2, protocol P5): development-only improvement, frozen, evaluated once",
     "Can label-free gene biology, noise-augmented training or a ranking objective fix the weaknesses of stage 1?",
     "configs/protocol_P5_v2.json", "evical/ecp2.py, gene_priors.py, p5_run.py, p5_report.py"),
    ("11_modern_GNN_baselines", "Modern GNN baselines: LightGCN and a feature-based GraphSAGE adaptation (gene-ID embeddings)",
     "Do recent GNN architectures on the same graph beat EviCal stage 1?", "configs/protocol_P6_extras.json",
     "evical/gnn_baselines.py, p6_run.py, p6_report.py"),
    ("12_prospective_check", "Prospective check: GenCC associations added after the snapshot",
     "How do the frozen models rank genes for associations that did not exist when they were built?",
     "configs/protocol_P6_extras.json", "evical/p6_run.py (prospective_spec)"),
    ("13_sensitivity", "Hyper-parameter sensitivity of EviCal stage 1 and stage 2 (development CV only)",
     "Do the conclusions depend on the frozen hyper-parameters?", "configs/protocol_P6_extras.json",
     "evical/p6_run.py (sens_v1, sens_v2)"),
    ("14_review_P7", "Response to the external reviews (protocol P7): corrected AP / MRR, post-review supplementary "
     "analysis, controls",
     "Do corrected metrics, cluster-aware post-review tests and development-only controls change any conclusion?",
     "configs/protocol_P7_review.json", "evical/metrics_v2.py, p7_local.py, p7_run.py, p7_report.py"),
    ("15_baselines_P8", "Closest methods for diseases without known genes: Cardigan and IDLP (protocol P8)",
     "Do the two closest published methods, adapted to our inputs and tuned on validation, beat EviCal stage 1 on the same sets?",
     "configs/protocol_P8_baselines.json", "evical/p8_baselines.py, p8_run.py, p8_local.py"),
    ("16_patients_P9", "Extended real-patient evaluation: phenopacket-store main and RareBench (protocol P9)",
     "With more real patients and an independent clinical source, does any method rank the causal genes better?",
     "configs/protocol_P9_patients_ext.json", "evical/p9_run.py, p9_local.py"),
    ("17_benchC_P10", "EviCal (run name ECP-X): development and the single sealed evaluation on benchmark C (protocols P10a, P10b)",
     "Does a model frozen on development data alone beat Cardigan, EviCal stage 1 and MiGCN on an untouched external benchmark?",
     "configs/protocol_P10b_ecpx.json", "evical/benchC_build.py, embed_x.py, ecpx.py, p10_run.py, p10_final.py, p10_local.py"),
    ("18_registry_P11", "Prospective prediction registry: deposit (protocol P11)",
     "Which genes did each frozen model predict, before discovery, for diseases with no known gene?",
     "configs/protocol_P11_prospective.json", "evical/registry_build.py, p11_registry.py"),
    ("19_indigena_P12", "INDIGENA on benchmark C (protocol P12, exploratory)",
     "How does INDIGENA, the closest recent inductive method, compare with EviCal and EviCal stage 1 on the same benchmark C?",
     "configs/protocol_P12_indigena.json", "evical/p12_indigena.py, indigena_runner.py, p12_local.py"),
    ("20_ecp_exploratory_P13", "EviCal on the sealed test, temporal set and patients (protocol P13, exploratory as pre-specified in P10b)",
     "How does the frozen EviCal do on the sets P10b listed as exploratory, against EviCal stage 1 and Cardigan?",
     "configs/protocol_P13_ecp_exploratory.json", "evical/p13_run.py, p13_local.py"),
    ("21_failure_P16", "Failure analysis of EviCal on benchmark C and compute cost (protocol P16, descriptive)",
     "For which diseases does EviCal fail, where does it gain, and what does each method cost to run?",
     "configs/protocol_P16_failure_analysis.json", "evical/p16_failure.py"),
    ("22_case_studies_P14", "Case studies of EviCal, chosen by a fixed rule (protocol P14, descriptive)",
     "Why does EviCal rank a gene high or low in concrete diseases: successes, near misses, failures and recent discoveries?",
     "configs/protocol_P14_case_studies.json", "evical/p14_select.py, p14_run.py, p14_local.py"),
    ("23_historical_P15", "Historical validation: every model rebuilt from the knowledge of October 2019 (protocol P15; descriptive, 5 diseases)",
     "Do the frozen recipes, rebuilt from 2019 files, rank genes first published from 2020 on for diseases whose gene was unknown in 2019?",
     "configs/protocol_P15_historical.json", "evical/p15_build.py, p15_run.py, p15_local.py"),
    ("24_all_metrics_benchC", "Every metric of every arm on benchmark C (descriptive, from the archived P10 final records)",
     "How do the methods compare on R@1/5/10/15/50, NDCG@15, AP, MRR, AUROC and median rank, beside the primary Recall@15?",
     "configs/protocol_P10b_ecpx.json", "evical/all_metrics.py"),
    ("25_historical_P15b", "Historical validation with current profiles: 2019 knowledge, 256 diseases unknown to the 2019 database (protocol P15b)",
     "With everything the models learn from fixed at October 2019, do they rank genes first published from 2020 on, given the diseases' current profiles?",
     "configs/protocol_P15b_historical_current_profiles.json", "evical/p15b_count.py, p15b_build.py, p15b_run.py, p15_local.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1", required=True); ap.add_argument("--p5", default=None); ap.add_argument("--p6", default=None)
    ap.add_argument("--p7local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P7_Review_Local"))
    ap.add_argument("--p7", default=None, help="Kaggle P7 output folder (p7/), once the run exists")
    ap.add_argument("--p8local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P8_Local"))
    ap.add_argument("--p8", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P8_Baselines_Kaggle", "p8"))
    ap.add_argument("--p9local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P9_Local"))
    ap.add_argument("--p9", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P9_Patients_Kaggle", "p9"))
    ap.add_argument("--p10local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P10_Local"))
    ap.add_argument("--p10", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P10_Kaggle"))
    ap.add_argument("--p10final", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P10_Final_Kaggle"))
    ap.add_argument("--p11", default=os.path.join(ROOT, "09_Q1_Enhancement", "05_Prospective"))
    ap.add_argument("--p12local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P12_Local"))
    ap.add_argument("--p12", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P12_INDIGENA_Kaggle"))
    ap.add_argument("--p13local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P13_Local"))
    ap.add_argument("--p13", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P13_ECP_Kaggle"))
    ap.add_argument("--p16local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P16_Local"))
    ap.add_argument("--p14local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P14_Local"))
    ap.add_argument("--p14", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P14_Cases_Kaggle"))
    ap.add_argument("--p15local", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P15_Local"))
    ap.add_argument("--p15", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P15_Historical_Kaggle"))
    ap.add_argument("--allmetrics", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "AllMetrics_Local"))
    ap.add_argument("--p15blocal", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P15b_Local"))
    ap.add_argument("--p15b", default=os.path.join(ROOT, "05_Raw_Run_Outputs", "P15b_Historical_Kaggle"))
    ap.add_argument("--out", default=os.path.join(ROOT, "06_Results_for_Paper"))
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):                        # rebuild from scratch (contents only; the folder may be open)
        p = os.path.join(out, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    manifest = []
    final = os.path.join(ROOT, "05_Raw_Run_Outputs", "P3_Sealed_Test")
    q1, p5 = a.q1, a.p5
    rep = os.path.join(q1, "report")

    def put(src, folder, name=None):
        if not src or not os.path.exists(src):
            return None
        d = os.path.join(out, folder); os.makedirs(d, exist_ok=True)
        if name is None and os.path.basename(src) == "SHA256SUMS.txt":
            name = "SHA256SUMS_run_archive.txt"   # lists the whole run archive in 05, of which only part is copied here
        dst = os.path.join(d, name or os.path.basename(src))
        shutil.copy(src, dst)
        manifest.append(dict(file=os.path.relpath(dst, out).replace("\\", "/"), source=rel(src, ROOT),
                             sha256=sha(dst), bytes=os.path.getsize(dst)))
        return dst

    def R(*p):
        return os.path.join(rep, *p)
    # ---------------- protocols
    for f in sorted(os.listdir(os.path.join(HERE, "configs"))):
        put(os.path.join(HERE, "configs", f), "00_protocols")
    put(os.path.join(HERE, "INCIDENTS.md"), "00_protocols")
    put(os.path.join(HERE, "audit", "frozen_hashes.json"), "00_protocols")
    for src, name in (("03_Benchmark_C/PROTOCOL_FREEZE.json", "FREEZE_P10a.json"),
                      ("03_Benchmark_C/PROTOCOL_P10b_FREEZE.json", "FREEZE_P10b.json"),
                      ("05_Prospective/PROTOCOL_FREEZE.json", "FREEZE_P11.json"),
                      ("05_Prospective/P11_AMENDMENT_1_FREEZE.json", "FREEZE_P11_amendment1.json"),
                      ("06_INDIGENA/PROTOCOL_P12_FREEZE.json", "FREEZE_P12.json"),
                      ("08_P13_ECP_exploratory/PROTOCOL_P13_FREEZE.json", "FREEZE_P13.json"),
                      ("10_P14_Case_studies/PROTOCOL_P14_FREEZE.json", "FREEZE_P14.json"),
                      ("11_P16_Failure_analysis/PROTOCOL_P16_FREEZE.json", "FREEZE_P16.json"),
                      ("12_P15_Historical/PROTOCOL_P15_FREEZE.json", "FREEZE_P15.json"),
                      ("12_P15_Historical/PROTOCOL_P15b_FREEZE.json", "FREEZE_P15b.json")):
        put(os.path.join(ROOT, "09_Q1_Enhancement", *src.split("/")), "00_protocols", name)
    # ---------------- A
    for f in ("table_A_omim.md", "fig3_A_omim.png"):
        put(os.path.join(ROOT, "07_Paper_and_Reports", "P3_Tables_Figures", f), "01_benchmarkA_OMIM")
    put(os.path.join(final, "local_A_TEST_summary.json"), "01_benchmarkA_OMIM", "A_TEST_summary.json")
    # ---------------- sealed
    for f in ("table_sealed_main", "contrasts_sealed_main", "table_sealed_strata"):
        for ext in (".md", ".csv"):
            put(R(f + ext), "02_sealed_test")
    put(R("predictions_sealed.csv"), "02_sealed_test")
    put(R("META_extended.json"), "02_sealed_test", "consistency_with_opening_run.json")
    put(os.path.join(final, "B_TEST", "OPENED.json"), "02_sealed_test", "SEALED_TEST_OPENED.json")
    # ---------------- audit
    for f in ("LEAKAGE_AUDIT.md", "LEAKAGE_AUDIT.json"):
        put(R(f), "03_leakage_audit")
    put(os.path.join(HERE, "audit", "LEAKAGE_AUDIT_CODE_LEVEL.md"), "03_leakage_audit")
    put(os.path.join(q1, "audit", "test_strata.json"), "03_leakage_audit")
    # ---------------- tools
    for s in ("sealed", "temporal", "patients"):
        put(os.path.join(q1, s, "META_tools.json"), "04_external_tools", f"tool_runs_{s}.json")
    # ---------------- temporal / patients / sensitivity
    for f in ("table_temporal_all", "contrasts_temporal_all"):
        for ext in (".md", ".csv"):
            put(R(f + ext), "05_temporal_validation")
    put(os.path.join(q1, "temporal", "META_temporal.json"), "05_temporal_validation", "temporal_split.json")
    put(os.path.join(q1, "years", "PMID_YEARS_INFO.json"), "05_temporal_validation")
    put(R("predictions_temporal.csv"), "05_temporal_validation")
    for part in ("patient_test", "patient_validation", "simulated"):
        for f in (f"table_patients_{part}", f"contrasts_patients_{part}"):
            for ext in (".md", ".csv"):
                put(R(f + ext), "06_patient_level_validation")
    put(os.path.join(q1, "patients", "META_patients.json"), "06_patient_level_validation", "patient_set.json")
    put(R("predictions_patients.csv"), "06_patient_level_validation")
    for f in ("table_sens_pmid_all", "contrasts_sens_pmid_all", "table_sens_vs_sealed"):
        for ext in (".md", ".csv"):
            put(R(f + ext), "07_publication_sensitivity")
    put(os.path.join(q1, "sens_pmid", "META_sens_pmid.json"), "07_publication_sensitivity", "removed_records.json")
    # ---------------- CV / seeds / explainability
    for ext in (".md", ".csv"):
        put(R("table_cv" + ext), "08_cross_validation_and_seeds")
        put(R("table_sealed_ablation" + ext), "09_explainability")
        put(R("table_importance" + ext), "09_explainability")
    put(R("SUMMARY.json"), "08_cross_validation_and_seeds", "SUMMARY_P4.json")
    put(R("evidence_cards.json"), "09_explainability")
    # ---------------- P5
    if p5 and os.path.isdir(p5):
        for f in ("SELECTION.json", "FROZEN_ECPv2.json", "PRIORS_META.json", "TEMPORAL_DEV_INFO.json", "STATUS.json"):
            put(os.path.join(p5, f), "10_ECPv2")
        if os.path.isdir(os.path.join(p5, "report")):
            for f in sorted(os.listdir(os.path.join(p5, "report"))):
                if f.endswith((".md", ".csv", ".json")):
                    put(os.path.join(p5, "report", f), "10_ECPv2")
    # ---------------- P6
    p6 = a.p6
    if p6 and os.path.isdir(os.path.join(p6, "report")):
        for f in sorted(os.listdir(os.path.join(p6, "report"))):
            if not f.endswith((".md", ".csv", ".json")):
                continue
            folder = ("12_prospective_check" if "prospective" in f else "13_sensitivity" if "sens" in f
                      else "11_modern_GNN_baselines")
            put(os.path.join(p6, "report", f), folder)
        put(os.path.join(p6, "gnn", "GNN_EPOCHS.json"), "11_modern_GNN_baselines")
        put(os.path.join(p6, "prospective", "META_prospective.json"), "12_prospective_check")
        put(os.path.join(p6, "STATUS.json"), "13_sensitivity", "P6_STATUS.json")
    # ---------------- P7 (external review): local corrected metrics + post-review analysis; Kaggle controls if present
    pl = a.p7local
    if pl and os.path.isdir(pl):
        for f in sorted(os.listdir(pl)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(pl, f), "14_review_P7")
    p7 = a.p7
    if p7 and os.path.isdir(p7):
        for f in sorted(os.listdir(p7)):
            if f.endswith((".md", ".csv", ".json", ".png")):
                put(os.path.join(p7, f), "14_review_P7", "P7_STATUS.json" if f == "STATUS.json" else None)
        for sub, f in (("gnn_saturation", "GNN_EPOCHS_P7.json"), ("gnn_info", "GNN_INFO.json"), ("gnn_retest", "RETEST.json")):
            put(os.path.join(p7, sub, f), "14_review_P7")
    # ---------------- P8 (Q1 task 1): Cardigan and IDLP; local contrasts + Kaggle selection, parity, status
    if a.p8local and os.path.isdir(a.p8local):
        for f in sorted(os.listdir(a.p8local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p8local, f), "15_baselines_P8")
    if a.p8 and os.path.isdir(a.p8):
        for f in ("GRID_cardigan.json", "GRID_idlp.json", "P8_SELECTED.json"):
            put(os.path.join(a.p8, "select", f), "15_baselines_P8")
        put(os.path.join(a.p8, "octave", "OCTAVE_PARITY.json"), "15_baselines_P8")
        put(os.path.join(a.p8, "STATUS.json"), "15_baselines_P8", "P8_STATUS.json")
        put(os.path.join(a.p8, "README_P8.md"), "15_baselines_P8", "README_P8_kaggle.md")
    # ---------------- P9 (Q1 task 2): extended real-patient evaluation
    if a.p9local and os.path.isdir(a.p9local):
        for f in sorted(os.listdir(a.p9local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p9local, f), "16_patients_P9")
    if a.p9 and os.path.isdir(a.p9):
        put(os.path.join(a.p9, "patients_ext", "META_patients_ext.json"), "16_patients_P9", "patient_matching_counts.json")
        put(os.path.join(a.p9, "STATUS.json"), "16_patients_P9", "P9_STATUS.json")
        put(os.path.join(a.p9, "README_P9.md"), "16_patients_P9", "README_P9_kaggle.md")
    # ---------------- P10 (Q1 task 3): ECP-X development + benchmark C
    if a.p10local and os.path.isdir(a.p10local):
        for f in sorted(os.listdir(a.p10local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p10local, f), "17_benchC_P10")
    if a.p10 and os.path.isdir(a.p10):
        dev = os.path.join(a.p10, "dev_final", "p10")
        for f in ("SELECTION_X.json", "FROZEN_ECPX.json", "TEMPORAL_DEV_INFO.json"):
            put(os.path.join(dev, f), "17_benchC_P10")
        put(os.path.join(dev, "STATUS.json"), "17_benchC_P10", "DEV_STATUS.json")
        put(os.path.join(a.p10, "embeddings_run2", "p10e_full", "EMBED_META.json"), "17_benchC_P10")
        ec = os.path.join(a.p10, "env_check")
        put(os.path.join(ec, "X0_vs_P5_C3_cv_folds.txt"), "17_benchC_P10")
        for m in ("cpu", "gpu"):
            for f in ("ENV_CHECK.json", "ENV_CHECK2.json"):
                put(os.path.join(ec, m, f), "17_benchC_P10", f"{m}_{f}")
    if a.p10final and os.path.isdir(a.p10final):
        fin = os.path.join(a.p10final, "final")
        put(os.path.join(fin, "p10c", "STATUS.json"), "17_benchC_P10", "FINAL_STATUS.json")
        put(os.path.join(fin, "ENV.json"), "17_benchC_P10", "FINAL_ENV.json")
        put(os.path.join(a.p10final, "run1_idlp_oom", "p10c", "OPENED_C.json"), "17_benchC_P10", "OPENED_C_run1.json")
        put(os.path.join(a.p10final, "run1_idlp_oom", "p10c_smoke", "OPENED_C.json"), "17_benchC_P10", "OPENED_C_run1_smoke.json")
    put(os.path.join(ROOT, "09_Q1_Enhancement", "03_Benchmark_C", "sealed", "SEAL.json"), "17_benchC_P10", "BENCHMARK_C_SEAL.json")
    # ---------------- P11 (Q1 task 5): prospective registry deposit
    if a.p11 and os.path.isdir(a.p11):
        for f in ("REGISTRY_SEAL.json", "SHA256SUMS.txt"):
            put(os.path.join(a.p11, "deposit", f), "18_registry_P11")
        put(os.path.join(a.p11, "registry", "REGISTRY_BUILD.json"), "18_registry_P11")
        put(os.path.join(a.p11, "P11_AMENDMENT_1.json"), "18_registry_P11")
        put(os.path.join(ROOT, "05_Raw_Run_Outputs", "P11_Registry_Kaggle", "ENV.json"), "18_registry_P11", "DEPOSIT_ENV.json")
    # ---------------- P12 (exploratory): INDIGENA on benchmark C
    if a.p12local and os.path.isdir(a.p12local):
        for f in sorted(os.listdir(a.p12local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p12local, f), "19_indigena_P12")
    if a.p12 and os.path.isdir(a.p12):
        for f in ("ENV_P12.json", "SHA256SUMS.txt"):
            put(os.path.join(a.p12, f), "19_indigena_P12")
        for f in ("P12_EXPORT.json", "P12_SCORE.json"):
            put(os.path.join(a.p12, "p12", f), "19_indigena_P12")
        put(os.path.join(a.p12, "README.md"), "19_indigena_P12", "README_P12_kaggle.md")
    # ---------------- P13 (exploratory, pre-specified in P10b): the final ECP on the sealed test, temporal set, patients
    if a.p13local and os.path.isdir(a.p13local):
        for f in sorted(os.listdir(a.p13local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p13local, f), "20_ecp_exploratory_P13")
    if a.p13 and os.path.isdir(a.p13):
        put(os.path.join(a.p13, "ENV.json"), "20_ecp_exploratory_P13", "ENV_P13.json")
        put(os.path.join(a.p13, "p13", "STATUS.json"), "20_ecp_exploratory_P13", "P13_STATUS.json")
        put(os.path.join(a.p13, "p13", "temporal", "SETTING_INFO.json"), "20_ecp_exploratory_P13", "temporal_split.json")
        put(os.path.join(a.p13, "README.md"), "20_ecp_exploratory_P13", "README_P13_kaggle.md")
        put(os.path.join(a.p13, "SHA256SUMS.txt"), "20_ecp_exploratory_P13")
    # ---------------- P14 (descriptive): case studies
    if a.p14local and os.path.isdir(a.p14local):
        for f in sorted(os.listdir(a.p14local)):
            if f.endswith((".md", ".json")):
                put(os.path.join(a.p14local, f), "22_case_studies_P14")
    put(os.path.join(ROOT, "09_Q1_Enhancement", "10_P14_Case_studies", "CASES_P14_A.json"), "22_case_studies_P14", "CASES_P14_A_selection.json")
    if a.p14 and os.path.isdir(a.p14):
        for f in ("CASES_benchC.json", "CASES_temporal.json", "STATUS.json"):
            put(os.path.join(a.p14, "p14", f), "22_case_studies_P14", "P14_STATUS.json" if f == "STATUS.json" else None)
        put(os.path.join(a.p14, "README.md"), "22_case_studies_P14", "README_P14_kaggle.md")
    # ---------------- P15 (descriptive, 5 diseases): historical validation
    if a.p15local and os.path.isdir(a.p15local):
        for f in sorted(os.listdir(a.p15local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p15local, f), "23_historical_P15")
    if a.p15 and os.path.isdir(a.p15):
        put(os.path.join(a.p15, "README.md"), "23_historical_P15", "README_P15_kaggle.md")
        put(os.path.join(a.p15, "sealed", "SEAL.json"), "23_historical_P15", "SEAL_P15.json")
        put(os.path.join(a.p15, "p15", "STATUS.json"), "23_historical_P15", "P15_STATUS.json")
        put(os.path.join(a.p15, "p15", "PREPARE.json"), "23_historical_P15", "P15_PREPARE.json")
        put(os.path.join(a.p15, "ENV.json"), "23_historical_P15", "ENV_P15.json")
        put(os.path.join(a.p15, "SHA256SUMS.txt"), "23_historical_P15")
    # ---------------- P15b: historical validation with current profiles
    if a.p15blocal and os.path.isdir(a.p15blocal):
        for f in sorted(os.listdir(a.p15blocal)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p15blocal, f), "25_historical_P15b")
    if a.p15b and os.path.isdir(a.p15b):
        put(os.path.join(a.p15b, "README.md"), "25_historical_P15b", "README_P15b_kaggle.md")
        put(os.path.join(a.p15b, "sealed", "SEAL.json"), "25_historical_P15b", "SEAL_P15b.json")
        put(os.path.join(a.p15b, "p15b", "STATUS.json"), "25_historical_P15b", "P15b_STATUS.json")
        put(os.path.join(a.p15b, "ENV.json"), "25_historical_P15b", "ENV_P15b.json")
        put(os.path.join(a.p15b, "SHA256SUMS.txt"), "25_historical_P15b")
    for f in ("P15B_PLAN_BN.md", "P15B_PLAN_EN.md", "P15B_PLAN_RECORD.json"):
        put(os.path.join(ROOT, "09_Q1_Enhancement", "12_P15_Historical", f), "25_historical_P15b")
    for f in ("P15B_COUNTS.json", "P15B_COUNTS_v2.json"):
        put(os.path.join(ROOT, "09_Q1_Enhancement", "12_P15_Historical", "p15b_counts", f), "25_historical_P15b")
    # ---------------- every metric on benchmark C (descriptive)
    if a.allmetrics and os.path.isdir(a.allmetrics):
        for f in sorted(os.listdir(a.allmetrics)):
            if f.endswith((".md", ".json")):
                put(os.path.join(a.allmetrics, f), "24_all_metrics_benchC")
    # ---------------- P16 (descriptive): failure analysis and compute cost
    if a.p16local and os.path.isdir(a.p16local):
        for f in sorted(os.listdir(a.p16local)):
            if f.endswith((".md", ".csv", ".json")):
                put(os.path.join(a.p16local, f), "21_failure_P16")
    # ---------------- figures (rendered from the same run directories)
    figdir = os.path.join(out, "figures")
    cmd = [sys.executable, os.path.join(HERE, "paper_figures.py"), "--q1", q1, "--out", figdir,
           "--omim", os.path.join(ROOT, "07_Paper_and_Reports", "P3_Tables_Figures", "fig3_A_omim.png")] + (["--p5", p5] if p5 else []) + (["--p6", p6] if p6 else []) \
        + (["--p7", p7] if p7 and os.path.isdir(p7) else []) \
        + (["--p10local", a.p10local] if a.p10local and os.path.isdir(a.p10local) else []) \
        + (["--p10dev", os.path.join(a.p10, "dev_final", "p10")] if a.p10 and os.path.isdir(os.path.join(a.p10, "dev_final", "p10")) else [])         + (["--p13", a.p13] if a.p13 and os.path.isdir(a.p13) else [])         + (["--p16local", a.p16local] if a.p16local and os.path.isdir(a.p16local) else [])
    subprocess.run(cmd, check=True, capture_output=True)
    for f in sorted(os.listdir(figdir)):
        p = os.path.join(figdir, f)
        manifest.append(dict(file=f"figures/{f}", source="rendered by 03_Code/paper_figures.py",
                             sha256=sha(p), bytes=os.path.getsize(p)))
    # ---------------- derived summaries (rows selected programmatically from the copied csv tables)
    import csv
    tool_rows = []
    for setting, csvname in (("sealed", "table_sealed_main.csv"), ("temporal", "table_temporal_all.csv"),
                             ("patients: test diseases", "table_patients_patient_test.csv"),
                             ("patients: validation diseases", "table_patients_patient_validation.csv"),
                             ("patients: simulated", "table_patients_simulated.csv")):
        p = R(csvname)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["Method"].rstrip(" †") in ("ECP-GBDT", "MiGCN-ID", "Exomiser-mouse+ppi", "Exomiser-human+mouse+fish+ppi", "Phen2Gene"):
                tool_rows.append([setting, r["Method"], r["R@1"], r["R@15"], r["R@50"], r["MAP"], r["AUROC"], r["R@15 95% CI"]])
    if tool_rows:
        os.makedirs(os.path.join(out, "04_external_tools"), exist_ok=True)
        md = ["| Setting | Method | R@1 | R@15 | R@50 | MAP | AUROC | R@15 95% CI |", "|---|---|---|---|---|---|---|---|"] + \
             ["| " + " | ".join(r) + " |" for r in tool_rows]
        open(os.path.join(out, "04_external_tools", "table_tools_summary.md"), "w", encoding="utf-8").write(
            "\n".join(md) + "\n\n† knowledge-leaked reference: its knowledge base contains the evaluated associations.\n")
    summ = json.load(open(R("SUMMARY.json"))) if os.path.exists(R("SUMMARY.json")) else {}
    if "seed_stability" in summ:
        s = summ["seed_stability"]
        rows = ["| Seed | EviCal stage 1 (ECP-GBDT) R@15 (sealed test) |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in s["per_seed"].items()] + \
               [f"| mean ± SD | {s['mean']:.4f} ± {s['sd']:.4f} |"]
        open(os.path.join(out, "08_cross_validation_and_seeds", "table_seed_stability.md"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
    # ---------------- READMEs
    for folder, title, q, proto, code in SECTIONS:
        d = os.path.join(out, folder)
        if not os.path.isdir(d):
            os.makedirs(d); status = "NOT AVAILABLE in this build (analysis not run or not finished)."
        else:
            status = "available"
        files = sorted(f for f in os.listdir(d) if f != "README.md")
        body = [f"# {title}", "", f"**Question.** {q}", "", f"**Protocol.** `{proto}`  ", f"**Code.** `{code}`  ",
                f"**Status.** {status}", "", "## Files", ""] + [f"- `{f}`" for f in files]
        tables = [f for f in files if f.endswith(".md") and f.startswith(("table_", "contrasts_"))]
        if tables:
            body += ["", "## Results (copied verbatim from the run's report)", ""]
            for t in tables:
                body += [f"### {t[:-3]}", "", read(os.path.join(d, t)), ""]
        open(os.path.join(d, "README.md"), "w", encoding="utf-8").write("\n".join(body) + "\n")
    # ---------------- master README
    status_q1 = json.load(open(os.path.join(q1, "STATUS.json"))) if os.path.exists(os.path.join(q1, "STATUS.json")) else {}
    status_p5 = json.load(open(os.path.join(p5, "STATUS.json"))) if p5 and os.path.exists(os.path.join(p5, "STATUS.json")) else {}
    idx = ["# Thesis results: re-evaluation of MiGCN and the EviCal gene ranker", "",
           f"Built {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} by `03_Code/organize_results.py` from "
           f"`{rel(q1, ROOT)}`" +
           (f" and `{rel(p5, ROOT)}`" if p5 else "") + (f" and `{rel(a.p6, ROOT)}`" if a.p6 else "") + ". "
           "Files are copied, never edited; `MANIFEST.json` gives the source and SHA-256 of each file. A `SHA256SUMS_run_archive.txt` lists the hashes of the whole run archive in `05_Raw_Run_Outputs/` (check it there; only part of the archive is copied here).", "",
           "**Model names.** The paper, the thesis and the figures call the model EviCal. The tables in these folders are copied unchanged from the runs and keep the run names: ECP (v1) / ECP-GBDT = EviCal stage 1, ECP-v2 / C3 = EviCal stage 2, ECP-X / X4 = EviCal (the final model). Tables written by the P12-P16 analyses use the draft-v7 names: ECP-core = EviCal stage 1, ECP-GB = EviCal stage 2, ECP or ECP (final) = EviCal.", "",
           "| Folder | What it answers | Protocol |", "|---|---|---|"]
    idx += [f"| [{f}]({f}/README.md) | {q} | `{p.split(' ')[0]}` |" for f, _, q, p, _ in SECTIONS]
    idx += ["| [figures](figures) | Publication figures rendered from the same run directories | - |",
            "| [00_protocols](00_protocols) | Frozen protocols P1-P16 and P15b, their freeze records, incident log, code hashes | - |", "",
            "## Run status", "", "| Analysis | P4 status | ", "|---|---|"]
    idx += [f"| {k} | {v['status']} |" for k, v in status_q1.items()]
    if status_p5:
        idx += ["", "| P5 stage | status |", "|---|---|"] + [f"| {k} | {v['status']} |" for k, v in status_p5.items()]
    idx += ["", "## Reading order", "", "1. `00_protocols` (what was fixed before each result)", "2. `03_leakage_audit`",
            "3. `02_sealed_test` (main result; P3 primary contrasts)", "4. `04`-`08` (external tools, temporal, patients, sensitivity, CV)",
            "5. `09_explainability`", "6. `10_ECPv2` (EviCal stage 2: improvement attempt; second look at already-used sets)",
            "7. `01_benchmarkA_OMIM` (MiGCN on its own benchmark)", "8. `11`-`13` (GNN baselines, prospective check, sensitivity)",
            "9. `14_review_P7` (external reviews: corrected AP / MRR, post-review supplementary analysis, "
            "development-only controls)", "10. `15_baselines_P8` (Cardigan and IDLP, Q1 enhancement)", "11. `16_patients_P9` (extended real patients)",
            "12. `17_benchC_P10` (EviCal and the sealed external benchmark C)", "13. `18_registry_P11` (prospective prediction registry)",
            "14. `19_indigena_P12` (INDIGENA on benchmark C; exploratory)",
            "15. `20_ecp_exploratory_P13` (EviCal on the sealed test, temporal set and patients; exploratory)",
            "16. `21_failure_P16` (where EviCal fails; compute cost)", "17. `22_case_studies_P14` (case studies)",
            "18. `23_historical_P15` (historical validation from 2019 files; 5 diseases, descriptive)",
            "19. `24_all_metrics_benchC` (every metric of every arm on benchmark C)",
            "20. `25_historical_P15b` (historical validation with current profiles; 256 diseases)", "",
            "Symbols: † = knowledge-leaked reference (the tool's knowledge base contains the evaluated associations); "
            "such numbers are never used to claim superiority."]
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(idx) + "\n")
    json.dump(manifest, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    print(len(manifest), "files ->", out)


if __name__ == "__main__":
    main()
