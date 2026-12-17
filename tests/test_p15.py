"""Protocol P15 build rules on a toy 2019 world (no network, no Java): training labels, the five evaluation rules,
the pre-specified subsets, the phenotype-branch filter, mouse and PPI filters, and the seal."""
import csv
import hashlib
import io
import json
import os
import types
import zipfile

from evical import p15_build
from evical.p15_run import p15_spec

UPHENO = """format-version: 1.2

[Term]
id: UPHENO:0000001
name: phenotype

[Term]
id: UPHENO:0000002
name: abnormal heart
is_a: UPHENO:0000001

[Term]
id: UPHENO:0000003
name: abnormal brain
is_a: UPHENO:0000001

[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0001627
name: Abnormal heart morphology
is_a: HP:0000118
is_a: UPHENO:0000002

[Term]
id: HP:0012443
name: Abnormal brain morphology
is_a: HP:0000118
is_a: UPHENO:0000003

[Term]
id: HP:0001250
name: Seizure
is_a: HP:0012443

[Term]
id: MP:0000001
name: mammalian phenotype

[Term]
id: MP:0002873
name: normal phenotype
is_a: MP:0000001

[Term]
id: MP:0002169
name: no abnormal phenotype detected
is_a: MP:0002873

[Term]
id: MP:0000266
name: abnormal heart morphology
is_a: UPHENO:0000002

[Term]
id: MP:0002152
name: abnormal brain morphology
is_a: UPHENO:0000003
"""

HP2019 = """format-version: 1.2
data-version: hp/releases/2019-09-06

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0000118
name: Phenotypic abnormality
is_a: HP:0000001

[Term]
id: HP:0001627
name: Abnormal heart morphology
alt_id: HP:9999999
is_a: HP:0000118

[Term]
id: HP:0012443
name: Abnormal brain morphology
is_a: HP:0000118

[Term]
id: HP:0001250
name: Seizure
is_a: HP:0012443

[Term]
id: HP:0000005
name: Mode of inheritance
is_a: HP:0000001

[Term]
id: HP:0000006
name: Autosomal dominant inheritance
is_a: HP:0000005
"""


def mondo_obo():
    s = "format-version: 1.2\n"
    for i in range(1, 10):
        s += f"\n[Term]\nid: MONDO:{i}\nname: disease {i}\n" + ("is_a: MONDO:1\n" if i == 3 else "")
    return s


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


BIOGRID_COLS = ["#BioGRID Interaction ID", "Entrez Gene Interactor A", "Entrez Gene Interactor B", "BioGRID ID Interactor A",
                "BioGRID ID Interactor B", "Systematic Name Interactor A", "Systematic Name Interactor B",
                "Official Symbol Interactor A", "Official Symbol Interactor B", "Synonyms Interactor A", "Synonyms Interactor B",
                "Experimental System", "Experimental System Type", "Author", "Pubmed ID", "Organism Interactor A",
                "Organism Interactor B", "Throughput", "Score", "Modification", "Phenotypes", "Qualifications", "Tags",
                "Source Database"]


def biogrid_row(i, a, b, typ, pmid, org=("9606", "9606")):
    r = dict.fromkeys(BIOGRID_COLS, "-")
    r.update({"#BioGRID Interaction ID": str(i), "Entrez Gene Interactor A": a, "Entrez Gene Interactor B": b,
              "Experimental System": "Two-hybrid", "Experimental System Type": typ, "Pubmed ID": pmid,
              "Organism Interactor A": org[0], "Organism Interactor B": org[1]})
    return "\t".join(r[c] for c in BIOGRID_COLS)


def toy(tmp):
    T = os.path.join(tmp, "tables"); os.makedirs(T)
    write_csv(os.path.join(T, "DISEASE.csv"), ["DISEASE_ID", "OMIM_GENE_ID", "DISEASENAME", "GENE_ID", "TYPE", "INHERITANCE"],
              [["OMIM:101", "", "d1", "1", "D", "D"], ["OMIM:102", "", "d2", "2", "D", "R"],
               ["OMIM:102", "", "d2", "3", "S", "U"], ["OMIM:105", "", "d5", "5", "?", "R"]])
    write_csv(os.path.join(T, "DISEASE_HP.csv"), ["DISEASE_ID", "HP_ID"],
              [["OMIM:101", "HP:0001627,HP:0000006"], ["OMIM:102", "HP:0012443"], ["OMIM:103", "HP:0001627,HP:0012443"],
               ["OMIM:104", "HP:0001250"], ["OMIM:105", "HP:0001250,HP:0001627"], ["OMIM:106", "HP:0012443,HP:9999999"],
               ["OMIM:107", "HP:0001250,HP:0012443"], ["OMIM:108", "HP:0001250,HP:0001627,HP:0012443"],
               ["OMIM:109", "HP:9999999,HP:0000006"]])
    write_csv(os.path.join(T, "MGI_MP.csv"), ["MGI_GENE_ID", "MGI_GENE_SYMBOL", "MOUSE_MODEL_ID", "MP_ID"],
              [["MGI:1", "G1", "1", "MP:0000266,MP:0002169"], ["MGI:4", "G4", "2", "MP:0002152"], ["MGI:9", "G9", "3", "MP:0000266"]])
    write_csv(os.path.join(T, "HUMAN2MOUSE_ORTHOLOGS.csv"), ["MGI_GENE_ID", "MGI_GENE_SYMBOL", "HUMAN_GENE_SYMBOL", "ENTREZ_ID"],
              [["MGI:1", "G1", "G1", "1"], ["MGI:4", "G4", "G4", "4"]])
    fw = os.path.join(tmp, "fw")
    for sub in ("Phase4_Data_Gate/derived", "Phase4_Data_Gate/raw", "Phase4_Protocol/derived"):
        os.makedirs(os.path.join(fw, sub))
    genes = [f"HGNC:{i}" for i in range(1, 9)]
    json.dump(genes, open(os.path.join(fw, "Phase4_Data_Gate/derived/candidate_gene_universe.json"), "w"))
    with open(os.path.join(fw, "Phase4_Data_Gate/raw/hgnc.tsv"), "w", encoding="utf-8") as fh:
        fh.write("hgnc_id\tsymbol\tstatus\tentrez_id\tlocus_group\n")
        for i in range(1, 9):
            fh.write(f"HGNC:{i}\tG{i}\tApproved\t{i}\tprotein-coding gene\n")
    with open(os.path.join(fw, "Phase4_Data_Gate/raw/mondo.sssom.tsv"), "w", encoding="utf-8") as fh:
        fh.write("# curie_map\nsubject_id\tpredicate_id\tobject_id\n")
        for i in range(1, 10):
            fh.write(f"MONDO:{i}\tskos:exactMatch\tOMIM:10{i}\n")
    cohort = [dict(disease=f"MONDO:{d}", gene=f"HGNC:{g}", supports=[dict(pmids=[p])])
              for d, g, p in ((3, 1, "PMID:30"), (4, 4, "PMID:40"), (5, 5, "PMID:50"), (6, 6, "PMID:60"), (7, 7, "PMID:70"),
                              (9, 8, "PMID:90"))]
    json.dump(cohort, open(os.path.join(fw, "Phase4_Protocol/derived/cohort.json"), "w"))
    open(os.path.join(fw, "Phase4_Data_Gate/derived/disease_phenotype_evidence.jsonl"), "w").close()
    json.dump({f"MONDO:{d}": dict(split="train", profile_group="x") for d in (3, 4, 5, 6, 7, 9)},
              open(os.path.join(fw, "Phase4_Protocol/derived/disease_assignments.json"), "w"))
    years = os.path.join(tmp, "pmid_years.json")
    json.dump({"PMID:30": 2021, "PMID:40": 2022, "PMID:50": 2021, "PMID:60": 2015, "PMID:90": 2021}, open(years, "w"))
    bg = os.path.join(tmp, "BIOGRID-ALL-3.5.176.tab2.zip")
    lines = ["\t".join(BIOGRID_COLS), biogrid_row(1, "1", "4", "physical", "123"), biogrid_row(2, "2", "2", "physical", "124"),
             biogrid_row(3, "1", "3", "genetic", "125"), biogrid_row(4, "3", "4", "physical", "126", ("9606", "10090")),
             biogrid_row(5, "2", "3", "physical", "-")]
    with zipfile.ZipFile(bg, "w") as z:
        z.writestr("BIOGRID-ALL-3.5.176.tab2.txt", "\n".join(lines) + "\n")
    paths = {}
    for name, text in (("upheno.obo", UPHENO), ("hp2019.obo", HP2019), ("mondo.obo", mondo_obo())):
        paths[name] = os.path.join(tmp, name)
        open(paths[name], "w", encoding="utf-8").write(text)
    return types.SimpleNamespace(tables=T, biogrid=bg, hp_obo=paths["hp2019.obo"], upheno=paths["upheno.obo"],
                                 mondo_obo=paths["mondo.obo"], fw=fw, pmid_years=years, out=os.path.join(tmp, "out"))


def test_training_labels_and_profiles(tmp_path):
    a = toy(str(tmp_path)); p15_build.build(a)
    fw = os.path.join(a.out, "fw2019")
    cohort = json.load(open(os.path.join(fw, "Phase4_Protocol/derived/cohort.json")))
    assert {(r["disease"], r["gene"]) for r in cohort} == {("MONDO:1", "HGNC:1"), ("MONDO:2", "HGNC:2")}   # TYPE S not a label
    ev = [json.loads(l) for l in open(os.path.join(fw, "Phase4_Data_Gate/derived/disease_phenotype_evidence.jsonl"))]
    assert {(r["disease"], r["term"]) for r in ev} == {("MONDO:1", "HP:0001627"), ("MONDO:2", "HP:0012443")}  # inheritance dropped
    assign = json.load(open(os.path.join(fw, "Phase4_Protocol/derived/disease_assignments.json")))
    assert set(assign) == {"MONDO:1", "MONDO:2"} and all(v["split"] == "train" for v in assign.values())


def test_evaluation_rules_and_subsets(tmp_path):
    a = toy(str(tmp_path)); seal = p15_build.build(a)
    q = json.load(open(os.path.join(a.out, "sealed", "QUERIES_P15.json")))
    lab = json.load(open(os.path.join(a.out, "sealed", "LABELS_P15.json")))
    assert [x["id"] for x in q] == ["MONDO:3", "MONDO:4"]
    assert lab["positives"] == {"MONDO:3": ["HGNC:1"], "MONDO:4": ["HGNC:4"]}
    assert lab["P15_novel_gene"] == ["MONDO:4"]
    strict = {x["id"]: x["strict"] for x in q}
    assert strict == {"MONDO:3": False, "MONDO:4": True}                       # MONDO:3 is_a MONDO:1 (training)
    assert all("genes" not in x and "positives" not in x for x in q)
    c = seal["counts"]
    assert c["excl_2_gene_known_2019_any_type"] == 1                           # MONDO:5 (TYPE '?')
    assert c["excl_4_association_before_2020"] == 1 and c["excl_4_undated_association"] == 1
    assert c["excl_3_not_benchmark_B"] == 1 and c["excl_5_profile_identical_to_training"] == 1   # MONDO:8, MONDO:9 (alt id)
    assert c["P15_all"] == 2 and c["P15_strict"] == 1 and c["P15_novel_gene"] == 1


def test_mouse_ppi_and_seal(tmp_path):
    a = toy(str(tmp_path)); seal = p15_build.build(a)
    fw = os.path.join(a.out, "fw2019", "Phase4_Protocol", "derived")
    mouse = [json.loads(l) for l in open(os.path.join(fw, "mouse_records.jsonl"))]
    assert {(r["gene"], r["term"]) for r in mouse} == {("HGNC:1", "MP:0000266"), ("HGNC:4", "MP:0002152")}
    ppi = [json.loads(l) for l in open(os.path.join(fw, "ppi_records.jsonl"))]
    assert [(r["gene_a"], r["gene_b"], r["pmids"]) for r in ppi] == [("HGNC:1", "HGNC:4", ["PMID:123"])]
    sd = os.path.join(a.out, "sealed")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert seal["queries_sha256"] == sha(os.path.join(sd, "QUERIES_P15.json"))
    assert seal["labels_sha256"] == sha(os.path.join(sd, "LABELS_P15.json"))


def test_spec_keeps_evaluation_out_of_training(tmp_path):
    a = toy(str(tmp_path)); p15_build.build(a)
    q = json.load(open(os.path.join(a.out, "sealed", "QUERIES_P15.json")))
    lab = json.load(open(os.path.join(a.out, "sealed", "LABELS_P15.json")))
    store = types.SimpleNamespace(diseases=["MONDO:1", "MONDO:2"], didx={"MONDO:1": 0, "MONDO:2": 1},
                                  pairs={"MONDO:1": {"HGNC:1"}, "MONDO:2": {"HGNC:2"}})
    s = p15_spec(store, q, lab)
    assert s["train_pairs"] == {("MONDO:1", "HGNC:1"), ("MONDO:2", "HGNC:2")}
    assert s["eval_pairs"] == {("MONDO:3", "HGNC:1"), ("MONDO:4", "HGNC:4")}
    assert {e["id"] for e in s["extra"]} == {"MONDO:3", "MONDO:4"} and all(e["group"].startswith("P15:") for e in s["extra"])
    assert s["query_set"] == {"MONDO:3": "P15_not_strict", "MONDO:4": "P15_strict"}


def test_p15b_counts_add_orphanet(tmp_path):
    """P15b feasibility counts: V0 reproduces P15's eligible set; an Orphanet gene first cited in 2021 adds a disease."""
    import pytest
    pytest.importorskip("defusedxml")
    from evical import p15b_count
    a = toy(str(tmp_path))
    with open(os.path.join(a.fw, "Phase4_Data_Gate/raw/mondo.sssom.tsv"), "a", encoding="utf-8") as fh:
        fh.write("MONDO:8\tskos:exactMatch\tOrphanet:808\n")
    years = json.load(open(a.pmid_years)); years["PMID:80"] = 2021; json.dump(years, open(a.pmid_years, "w"))
    orph = os.path.join(str(tmp_path), "en_product6.xml")
    open(orph, "w", encoding="utf-8").write(
        '<JDBOR><DisorderList><Disorder id="1"><OrphaCode>808</OrphaCode><Name lang="en">d8</Name>'
        '<DisorderGroup id="1"><Name lang="en">Disorder</Name></DisorderGroup><DisorderGeneAssociationList count="1">'
        '<DisorderGeneAssociation><SourceOfValidation>80[PMID]</SourceOfValidation><Gene id="1"><Symbol>G3</Symbol>'
        '<ExternalReferenceList count="1"><ExternalReference id="1"><Source>HGNC</Source><Reference>3</Reference>'
        '</ExternalReference></ExternalReferenceList></Gene><DisorderGeneAssociationType id="1"><Name lang="en">'
        'Disease-causing germline mutation(s) in</Name></DisorderGeneAssociationType><DisorderGeneAssociationStatus id="1">'
        '<Name lang="en">Assessed</Name></DisorderGeneAssociationStatus></DisorderGeneAssociation></DisorderGeneAssociationList>'
        '</Disorder></DisorderList></JDBOR>')
    out = os.path.join(str(tmp_path), "counts")
    p15b_count.main(["--tables", a.tables, "--hp_obo", a.hp_obo, "--upheno", a.upheno, "--mondo_obo", a.mondo_obo, "--fw", a.fw,
                     "--pmid_years", a.pmid_years, "--orphanet", orph, "--out", out])
    v = json.load(open(os.path.join(out, "P15B_COUNTS.json")))["variants"]
    assert v["V0"]["eligible"] == 3          # MONDO:3, 4 and 9 (P15's rule 5, identical profile, is not applied here)
    assert v["V1"]["eligible"] == 4 and v["V1"]["source_orphanet_only"] == 1


def test_p15b_counts_current_profiles(tmp_path):
    """V3/V4: Benchmark B diseases unknown to the 2019 database are evaluated with their current profile."""
    import pytest
    pytest.importorskip("defusedxml")
    from evical import p15b_count
    a = toy(str(tmp_path))
    with open(os.path.join(a.fw, "Phase4_Data_Gate/derived/disease_phenotype_evidence.jsonl"), "w") as fh:
        for d, t in ((3, "HP:0012443"), (3, "HP:0001250"), (4, "HP:0001250"), (5, "HP:0001627"), (6, "HP:0012443"),
                     (7, "HP:0001250"), (9, "HP:0001627")):
            fh.write(json.dumps(dict(disease=f"MONDO:{d}", term=t)) + "\n")
    orph = os.path.join(str(tmp_path), "en_product6.xml")
    open(orph, "w", encoding="utf-8").write("<JDBOR><DisorderList></DisorderList></JDBOR>")
    out = os.path.join(str(tmp_path), "counts")
    p15b_count.main(["--tables", a.tables, "--hp_obo", a.hp_obo, "--upheno", a.upheno, "--mondo_obo", a.mondo_obo, "--fw", a.fw,
                     "--pmid_years", a.pmid_years, "--orphanet", orph, "--out", out])
    v = json.load(open(os.path.join(out, "P15B_COUNTS.json")))["variants"]
    # MONDO:5 gene row in 2019 -> known; 6 before 2020; 7 undated; 9 profile identical to training (MONDO:1); 3 and 4 eligible
    assert v["V3"]["eligible"] == 2 and v["V3"]["known_2019"] == 1 and v["V3"]["before_2020"] == 1
    assert v["V3"]["undated"] == 1 and v["V3"]["profile_identical_to_training"] == 1


def test_p15b_build_v3_matches_counts(tmp_path):
    """P15b build (V3) gives the same eligible set as the count script and seals it under P15's file names."""
    from evical import p15b_build
    a = toy(str(tmp_path))
    with open(os.path.join(a.fw, "Phase4_Data_Gate/derived/disease_phenotype_evidence.jsonl"), "w") as fh:
        for d, t in ((3, "HP:0012443"), (3, "HP:0001250"), (4, "HP:0001250"), (5, "HP:0001627"), (6, "HP:0012443"),
                     (7, "HP:0001250"), (9, "HP:0001627")):
            fh.write(json.dumps(dict(disease=f"MONDO:{d}", term=t)) + "\n")
    seal = p15b_build.build(types.SimpleNamespace(**vars(a), orphanet=None, variant="V3", ncbi=False))
    q = json.load(open(os.path.join(a.out, "sealed", "QUERIES_P15.json")))
    assert [x["id"] for x in q] == ["MONDO:3", "MONDO:4"] and seal["counts"]["P15_all"] == 2
    assert all(x["profile_id"] == "current" for x in q)
    assert os.path.exists(os.path.join(a.out, "sealed_P15", "SEAL.json"))      # P15's own set kept for reference


def test_p15b_run_wrapper_no_recursion_and_size_guard(tmp_path, monkeypatch):
    """With p15_build.build replaced by the P15b build (as p15b_run does), the build still runs P15's own code once,
    and a set whose size differs from the count run stops the run before any model is scored."""
    import pytest
    from evical import p15_build, p15b_run
    a = toy(str(tmp_path))
    monkeypatch.setattr(p15_build, "build", p15b_run._build)
    with pytest.raises(RuntimeError, match="count run 256"):
        p15_build.build(a)
    assert os.path.exists(os.path.join(a.out, "sealed_P15", "SEAL.json"))
