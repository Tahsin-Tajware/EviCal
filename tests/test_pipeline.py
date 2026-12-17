"""Unit tests for the P4-P6 pipeline on a small synthetic store (runs in ~1 minute on a laptop CPU).

python -m pytest tests/test_pipeline.py -q
Checks: variant builder, leakage invariants, metric exclusion, ECP-v1 reproduction inside ECP-v2, every candidate,
the P5 selection rule, GNN baselines, sensitivity runners, prospective parsing and the report builders.
"""
import collections
import csv
import json
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evical import ecp, ecp2, gnn_baselines, p5_run, q1_common, q1_specs  # noqa: E402
from evical.q1_arms import run_baselines, run_ecp  # noqa: E402
from evical.q1_common import load_arms, qmetrics  # noqa: E402
from evical.q1_data import GenCCv, build_variant  # noqa: E402


class Store:
    pass


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("store"))
    rng = np.random.default_rng(1)
    st = Store(); st.fw = root
    nd, ng = 90, 800
    st.diseases = [f"MONDO:{i:07d}" for i in range(nd)]; st.didx = {d: i for i, d in enumerate(st.diseases)}
    st.genes = [f"HGNC:{i}" for i in range(ng)]; st.gidx = {g: i for i, g in enumerate(st.genes)}
    up = [f"UPHENO:{i}" for i in range(40)]
    st.proj = {f"HP:{i:07d}": sorted(set(rng.choice(up, 4).tolist())) for i in range(60)}
    st.proj.update({f"MP:{i:07d}": sorted(set(rng.choice(up, 4).tolist())) for i in range(60)})
    splits = ["train"] * 55 + ["validation"] * 20 + ["test"] * 15
    st.assign = {d: dict(split=splits[i], profile_group=f"grp{i}") for i, d in enumerate(st.diseases)}
    st.split_of = lambda d: st.assign[d]["split"]; st.group_of = lambda d: st.assign[d]["profile_group"]
    st.hp_raw = {d: sorted(set(rng.choice([f"HP:{i:07d}" for i in range(60)], 6).tolist())) for d in st.diseases}
    st.mouse = [(int(rng.integers(ng)), f"MP:{int(rng.integers(60)):07d}", (f"PMID:{int(rng.integers(1e7, 4e7))}",)) for _ in range(900)]
    pa, pb, pp = [], [], []
    for _ in range(1500):
        a, b = sorted(rng.choice(ng, 2, replace=False)); pa.append(a); pb.append(b)
        pp.append((f"PMID:{int(rng.integers(1e7, 4e7))}", f"PMID:{int(rng.integers(1e7, 4e7))}"))
    st.ppi_a, st.ppi_b, st.ppi_pmids = np.array(pa), np.array(pb), pp
    st.pairs = collections.defaultdict(set); st.support_pmids = collections.defaultdict(set)
    for d in st.diseases:
        for g in rng.choice(st.genes, int(rng.integers(1, 3)), replace=False):
            st.pairs[d].add(str(g)); st.support_pmids[(d, str(g))].add(f"PMID:{int(rng.integers(2e7, 4e7))}")
    st.title, st.symbol, st.entrez2hgnc = {}, {}, {}
    return st


@pytest.fixture(scope="module")
def gp():
    rng = np.random.default_rng(2); ng = 800

    class GP:
        pass
    g = GP()
    g.loeuf = rng.random(ng).astype(np.float32); g.loeuf[:50] = np.nan
    g.pli = rng.random(ng).astype(np.float32); g.mis_z = rng.normal(size=ng).astype(np.float32)
    M = sp.random(ng, ng, density=0.01, random_state=1, format="csr"); g.P = M.maximum(M.T).tocsr().astype(np.float32)
    g.Sg = rng.normal(size=(ng, 13)).astype(np.float32); g.Sg[:20] = np.nan; g.expr_max = rng.random(ng).astype(np.float32)
    g.disease_weights = lambda tl: np.random.default_rng(3).random((len(tl), 13)).astype(np.float32)
    return g


@pytest.fixture(autouse=True)
def small_k():
    old = ecp.K; ecp.K = 10
    yield
    ecp.K = old


def cv_variant(store, root, aug=True):
    f, spec = next(q1_specs.cv_specs(store))
    eg = p5_run.genes_by_disease(spec["eval_pairs"])
    sims, sp_, qs = p5_run.make_sims(store, None, eg, seed=11)
    spec = dict(spec, extra=sims, eval_pairs=set(spec["eval_pairs"]) | set(sp_), query_set={**{d: "dev_clean" for d in eg}, **qs})
    if aug:
        spec = p5_run.with_aug(spec, store, None)
    return p5_run.build(store, root, "cv0" + ("_aug" if aug else ""), spec, False)


def test_leakage_invariants(store, tmp_path):
    B = cv_variant(store, str(tmp_path))
    split = np.array(B.meta["split"])
    ev = {d for d, _ in B.meta["validation_pairs"]}
    assert all(split[d] == "train" for d, _ in B.meta["train_pairs"])
    assert not ev & {d for d, _ in B.meta["train_pairs"]}
    assert all(split[d] == "aug" for d, _ in B.meta["aug_pairs"])
    assert not set(np.where(split == "aug")[0]) & set(B.train_d)          # aug rows are never neighbours / labels
    K = B.dd_knn(10)
    assert set(np.unique(K.indices)) <= set(B.train_d)                    # neighbours are training diseases only
    test_d = {store.didx[d] for d in store.diseases if store.split_of(d) == "test"}
    assert not test_d & ({d for d, _ in B.meta["train_pairs"]} | ev)      # sealed-test diseases unused in development


def test_metric_exclusion():
    row = np.arange(10, dtype=float)                                       # gene 9 ranked first
    assert qmetrics(row, {7})["mean_rank"] == 3.0
    assert qmetrics(row, {7}, exclude=[9, 8])["mean_rank"] == 1.0         # known genes removed from the candidates


def test_v1_reproduced_and_candidates(store, gp, tmp_path):
    B = cv_variant(store, str(tmp_path))
    ctx = ecp2.Context2(B, gp)
    X0, y0, _ = ecp.training_set(ctx.v1, np.random.default_rng(2022))
    X, y, q, n_real = ecp2.training_sets(ctx, (2022,), True)[2022]
    assert np.array_equal(X0, X[:n_real, :len(ecp.FEATURES)]) and np.array_equal(y0, y[:n_real])
    assert len(y) > n_real and y[n_real:].sum() > 0
    out = str(tmp_path / "dev")
    p5_run.write_meta(store, B, out, {})
    p5_run.run_candidates(B, gp, out, list(ecp2.CANDIDATES), (2022,))
    assert set(load_arms(out)) == set(ecp2.CANDIDATES)


def test_selection_rule(tmp_path):
    def write(table):
        for name, comp in table.items():
            for part, v in comp.items():
                d = tmp_path / "dev" / part; d.mkdir(parents=True, exist_ok=True)
                cv = part.startswith("cv")
                meta = {"0": dict(query_id="a", query_set="dev_clean" if cv else "", group="g")}
                pq = {"0": {"R@15": v}}
                if cv:
                    meta["1"] = dict(query_id="b", query_set="dev_noisy", group="g"); pq["1"] = {"R@15": v}
                json.dump(meta, open(d / "META_queries.json", "w"))
                json.dump(dict(name=name + "_s2022", arm=name, seed=2022, n=len(pq), mean={}, per_query=pq),
                          open(d / f"{name}_s2022.json", "w"))
    write({"C0_v1": {"cv_fold0": 0.10, "temporal_dev2019": 0.03}, "C1_genebio": {"cv_fold0": 0.104, "temporal_dev2019": 0.03},
           "C2_genebio_aug": {"cv_fold0": 0.12, "temporal_dev2019": 0.01}, "C3_genebio_aug_rank": {"cv_fold0": 0.105, "temporal_dev2019": 0.03}})
    p5_run.select(str(tmp_path))
    sel = json.load(open(tmp_path / "SELECTION.json"))
    # C2 has the best score but loses > 0.005 on temporal-dev -> not adoptable; best adoptable rule keeps v1 here
    assert sel["best"] == "C2_genebio_aug" and sel["candidate"] == "C0_v1"


def test_gnn_baselines(store, tmp_path):
    B = cv_variant(store, str(tmp_path), aug=False)
    for arch in ("LightGCN", "FeatSAGE"):
        S, curve = gnn_baselines.train(B, arch, 2022, 4, eval_every=2, eval_fn=lambda S: float(S.mean()), device="cpu")
        assert S.shape == (len(B.val_queries), B.ng) and np.isfinite(S).all() and len(curve) == 2


def test_sensitivity_runners(store, gp, tmp_path):
    from evical import p6_run
    B = cv_variant(store, str(tmp_path), aug=False)
    out = str(tmp_path / "s1"); p5_run.write_meta(store, B, out, {})
    p6_run.sens_v1(B, out)
    assert len(load_arms(out)) == 1 + sum(len(v) for v in p6_run.V1_GRID.values())
    assert ecp.K == 10                                                      # K restored after the K sweep
    B2 = cv_variant(store, str(tmp_path))
    out2 = str(tmp_path / "s2"); p5_run.write_meta(store, B2, out2, {})
    p6_run.sens_v2(B2, gp, out2)
    assert len(load_arms(out2)) == 1 + sum(len(v) for v in p6_run.V2_GRID.values())


def test_prospective_parsing(store, tmp_path, monkeypatch):
    from evical import p6_run
    raw = os.path.join(store.fw, "Phase4_Data_Gate", "raw"); os.makedirs(raw, exist_ok=True)
    cols = ["disease_curie", "gene_curie", "classification_title", "submitted_as_pmids", "submitted_as_date"]
    with open(os.path.join(raw, "gencc.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for d in store.diseases:
            for g in store.pairs[d]:
                w.writerow({"disease_curie": d, "gene_curie": g, "classification_title": "Definitive"})
    with open(os.path.join(raw, "mondo.sssom.tsv"), "w", encoding="utf-8") as fh:
        fh.write("subject_id\tpredicate_id\tobject_id\n")
    now = tmp_path / "gencc_now.csv"
    known = store.diseases[60]
    with open(now, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for d in store.diseases:
            for g in store.pairs[d]:
                w.writerow({"disease_curie": d, "gene_curie": g, "classification_title": "Definitive"})
        new_gene = next(g for g in store.genes if g not in store.pairs[known])
        w.writerow({"disease_curie": known, "gene_curie": new_gene, "classification_title": "Strong", "submitted_as_pmids": "PMID:39000000"})
        w.writerow({"disease_curie": known, "gene_curie": new_gene, "classification_title": "Limited"})
    monkeypatch.setattr(p6_run, "download", lambda url, dest, mb=0: str(now))
    monkeypatch.setattr(p6_run, "_years", lambda pm: {p: 2025 for p in pm})
    spec, info, excl = p6_run.prospective_spec(store, str(tmp_path), None)
    assert info["new_pairs"] == 1 and info["queries"] == 1
    assert spec["eval_pairs"] == {(f"PROSP:{known}", new_gene)}
    assert set(excl[f"PROSP:{known}"]) == store.pairs[known]               # known genes excluded from candidates
    assert spec["query_set"][f"PROSP:{known}"] == "known_disease_recent"


def test_baseline_and_report_builders(store, tmp_path):
    B = cv_variant(store, str(tmp_path), aug=False)
    out = str(tmp_path / "arms")
    run_baselines(B, out); run_ecp(B, out, seeds=(2022,), linear=True)
    assert {"RWR", "ECP-GBDT", "ECP-linear", "Learned-fusion"} <= set(load_arms(out))


def test_p7_controls_and_gene_features(store, gp, tmp_path):
    """P7 (external review): new development controls, corrected metrics from scores, GNN with gene biology."""
    from evical import p7_report, p7_run
    B = cv_variant(store, str(tmp_path))
    out = str(tmp_path / "p7out" / "dev_controls" / "cv_fold0")
    p5_run.write_meta(store, B, out, {})
    p7_run.run_cands(B, gp, out)
    assert set(load_arms(out)) == {f"{c}" for c in p7_run.CANDS}
    for c in p7_run.CANDS:
        v2 = json.load(open(os.path.join(out, "v2metrics", f"{c}_s2022.json")))
        old = json.load(open(os.path.join(out, f"{c}_s2022.json")))["per_query"]
        for q, m in v2["per_query"].items():                 # Recall@15 identical; corrected AP within [0, 1]
            assert abs(m["R@15"] - old[q]["R@15"]) < 1e-9 and 0.0 <= m["AP"] <= 1.0 and 0.0 <= m["RR"] <= 1.0
    # C0 here is the frozen v1 model trained on identical rows -> identical to the P5 C0 arm
    ref = str(tmp_path / "p5ref")
    p5_run.write_meta(store, B, ref, {})
    p5_run.run_candidates(B, gp, ref, ["C0_v1"], (2022,))
    a = load_arms(ref)["C0_v1"][2022]; b = load_arms(out)["C0_v1"][2022]
    assert all(abs(a[q]["R@15"] - b[q]["R@15"]) < 1e-12 for q in a)
    G = p7_run.gene_feature_matrix(gp)
    assert G.shape[0] == B.ng and np.isfinite(G).all()
    S, curve = gnn_baselines.train(B, "FeatSAGE", 2022, 2, eval_every=1, eval_fn=lambda S: float(S.mean()),
                                   device="cpu", gene_features=G)
    assert S.shape == (len(B.val_queries), B.ng) and np.isfinite(S).all()
    # report builder on the development folder
    p5dir = tmp_path / "p5"; p5dir.mkdir()
    json.dump({"table": {"C0_v1": {"score": 0.1}}}, open(p5dir / "SELECTION.json", "w"))
    p7_report.main(str(tmp_path / "p7out"), str(p5dir), str(tmp_path), q1=str(tmp_path / "noq1"))
    summ = json.load(open(tmp_path / "p7out" / "SUMMARY_P7.json"))
    assert len(summ["dev_controls"]) == len(p7_run.CANDS) and summ["dev_contrasts"]


def test_p8_cardigan_idlp(store, tmp_path):
    """P8: Cardigan and IDLP selected on validation, scored with receipts (mini grid, CPU)."""
    from evical import p8_baselines as P8
    if getattr(P8, "IDLP_DEFAULT", None) is None:
        pytest.skip("the Cardigan and IDLP ports are not part of the code release")
    from evical import p8_run
    B = cv_variant(store, str(tmp_path), aug=False)
    out = str(tmp_path / "p8sel"); os.makedirs(out)
    sel = p8_run.select_on(B, out, mini=True)
    assert {"Cardigan", "IDLP"} <= set(sel) and os.path.exists(os.path.join(out, "P8_SELECTED.json"))
    grid = json.load(open(os.path.join(out, "GRID_cardigan.json")))
    assert len(grid) == 4 and all(0.0 <= g["val_R15"] <= 1.0 for g in grid)
    o = str(tmp_path / "p8set")
    Q = B.val_queries
    pos = {int(q): B.val_pos[int(q)] for q in Q}
    p5_run.write_meta(store, B, o, {})
    p8_run.score_setting(B, Q, pos, o, sel, mini=True)
    assert {"Cardigan", "IDLP"} <= set(load_arms(o))
    assert p8_run.complete(o, "Cardigan_s2022", Q) and p8_run.complete(o, "IDLP_s2022", Q)


def test_p9_patients_ext(store, tmp_path, monkeypatch):
    """P9: old phenopackets keep their order and ids, new ones are added once, RareBench cases are matched by disease."""
    import zipfile
    from evical import p9_run
    d_test = [d for d in store.diseases if store.split_of(d) == "test" and store.pairs.get(d)][:3]
    d_val = [d for d in store.diseases if store.split_of(d) == "validation" and store.pairs.get(d)][:2]
    hp = sorted(store.proj)[:6]
    g = lambda d: sorted(store.pairs[d])[0]
    old = [dict(id="pp1", file="a.json", hp=hp[:3], genes={g(d_test[0])}, diseases={d_test[0]}),
           dict(id="pp2", file="b.json", hp=hp[2:5], genes={g(d_val[0])}, diseases={d_val[0]})]
    monkeypatch.setattr(q1_specs, "load_hpo", lambda work: None)
    monkeypatch.setattr(q1_specs, "load_phenopackets", lambda work: (old, "url"))
    monkeypatch.setattr(q1_specs, "omim_to_mondo", lambda st: {"OMIM:1": {d_test[1]}, "ORPHA:2": {d_test[2]}})
    pp = tmp_path / "main.zip"
    with zipfile.ZipFile(pp, "w") as z:
        for pid, d in (("pp1", d_test[0]), ("pp3", d_test[1])):    # pp1 already in 0.1.27, pp3 new
            z.writestr(f"repo/notebooks/X/phenopackets/{pid}.json", json.dumps({
                "id": pid, "phenotypicFeatures": [{"type": {"id": t}} for t in hp[:2]],
                "interpretations": [{"diagnosis": {"disease": {"id": d}, "genomicInterpretations": [
                    {"variantInterpretation": {"variationDescriptor": {"geneContext": {"valueId": g(d)}}}}]}}]}))
    rb = tmp_path / "rb.zip"
    with zipfile.ZipFile(rb, "w") as z:
        z.writestr("data/MME.jsonl", chr(10).join(json.dumps(r) for r in (
            {"Phenotype": hp[1:4], "RareDisease": ["ORPHA:2"]},              # matched by disease
            {"Phenotype": hp[:3], "RareDisease": ["OMIM:999"]})))            # unmatched
    spec, info = p9_run.patients_ext_spec(store, str(tmp_path), str(pp), str(rb))
    qs = spec["query_set"]
    assert [e["id"] for e in spec["extra"]] == ["PATIENT:0", "PATIENT:1", "PATIENT:2", "PATIENT:3"]
    assert [qs[f"PATIENT:{i}"] for i in range(4)] == ["pp_test_old", "pp_val_old", "pp_test_new", "rb_MME_test"]
    assert info["rb_MME_unmatched"] == 1
    assert {gg for p, gg in spec["eval_pairs"] if p == "PATIENT:3"} == set(store.pairs[d_test[2]])
