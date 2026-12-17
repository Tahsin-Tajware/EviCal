"""Evaluation designs of protocol P4 (all built with q1_data.build_variant).

temporal   : train on disease-gene pairs first published before T (earliest GenCC support PMID year), evaluate
             diseases whose every dated association is from T or later; PPI and mouse records restricted to
             publications before T. Primary T = 2021 (after the Phen2Gene KB build, Jan 2021).
sens_pmid  : sealed-test sensitivity; PPI/mouse records citing any GenCC support PMID of a test pair removed.
patients   : published patient phenopackets (GA4GH phenopacket-store) whose diagnosis maps to a sealed-test or
             validation disease (both unseen by training) + simulated noisy patients from sealed-test diseases.
cv         : 5-fold cross-validation over training + validation diseases, folds grouped by HPO profile group.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from .q1_common import log
from .q1_external import download

PHENOPACKETS = "https://github.com/monarch-initiative/phenopacket-store/releases/download/0.1.27/all_phenopackets.zip"
PHENOPACKETS_LATEST = "https://api.github.com/repos/monarch-initiative/phenopacket-store/releases/latest"
HP_OBO = ["https://purl.obolibrary.org/obo/hp.obo",
          "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo"]
# Last-resort PMID -> year fallback (approximate first PMID of each January); used only if NCBI is unreachable.
PMID_JAN = {2000: 10_600_000, 2005: 15_600_000, 2010: 20_050_000, 2011: 21_150_000, 2012: 22_200_000,
            2013: 23_300_000, 2014: 24_400_000, 2015: 25_550_000, 2016: 26_700_000, 2017: 28_000_000,
            2018: 29_300_000, 2019: 30_600_000, 2020: 31_900_000, 2021: 33_400_000, 2022: 35_000_000,
            2023: 36_600_000, 2024: 38_150_000, 2025: 39_750_000, 2026: 41_400_000}


# ------------------------------------------------------------------------------------------------ PMID years
def pmid_years(store, cache, cap_s=1800, fetch=True):
    """Publication year of every PMID cited by the cohort, PPI and mouse records (NCBI E-utilities esummary).
    Missing years are interpolated from fetched PMIDs (PMIDs are assigned near-chronologically)."""
    years = json.load(open(cache)) if os.path.exists(cache) else {}
    ok = lambda p: p.startswith("PMID:") and p[5:].isdigit() and p not in years
    first = set()
    for v in store.support_pmids.values():
        first.update(p for p in v if ok(p))
    rest = set()
    for pm in store.ppi_pmids:
        rest.update(pm)
    for _, _, pm in store.mouse:
        rest.update(pm)
    # cohort PMIDs first (they define the temporal split), then evidence PMIDs (time-capped; rest interpolated)
    want = sorted(first) + sorted(p for p in rest if ok(p) and p not in first)
    if not fetch:
        want = []
    log("PMIDs to fetch:", len(want), "(cohort:", len(first), ") cached:", len(years))
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    fails, t_start = 0, time.time()
    for s in range(0, len(want), 200):
        if s >= len(first) and time.time() - t_start > cap_s:
            log("  PMID fetch time cap reached; remaining evidence PMIDs will be interpolated")
            break
        ids = [p[5:] for p in want[s:s + 200]]
        for attempt in range(4):
            try:
                data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "json"}).encode()
                with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=60) as r:
                    res = json.loads(r.read())["result"]
                for u in res.get("uids", []):
                    d = res[u].get("sortpubdate") or res[u].get("pubdate") or ""
                    if d[:4].isdigit():
                        years["PMID:" + u] = int(d[:4])
                break
            except Exception as e:  # noqa: BLE001
                time.sleep(2 + 3 * attempt)
                if attempt == 3:
                    fails += 1
                    log("  esummary batch failed:", repr(e)[:120])
        time.sleep(0.35)
        if s % 20000 == 0:
            log(f"  fetched {s + len(ids)}/{len(want)}")
            json.dump(years, open(cache, "w"))
    json.dump(years, open(cache, "w"))
    fetched = {int(k[5:]): v for k, v in years.items()}
    if len(fetched) > 1000:
        xs = np.array(sorted(fetched)); ys = np.array([fetched[x] for x in xs], float)
        ys = np.maximum.accumulate(ys)            # monotone envelope for interpolation
        interp = lambda n: int(np.interp(n, xs, ys))
        source = "ncbi+interpolation"
    else:
        ks = sorted(PMID_JAN.items(), key=lambda kv: kv[1])
        interp = lambda n: max([y for y, p in ks if p <= n] or [1990])
        source = "approximate PMID table (NCBI unreachable)"
    n_interp = 0

    def year(p):
        nonlocal n_interp
        if p in years:
            return years[p]
        if p.startswith("PMID:") and p[5:].isdigit():
            n_interp += 1
            return interp(int(p[5:]))
        return None
    info = dict(fetched=len(years), batches_failed=fails, source=source)
    return year, info


# ------------------------------------------------------------------------------------------------ temporal
def temporal_spec(store, year, T=2021):
    pair_year, undated = {}, set()
    for (d, g), pm in store.support_pmids.items():
        ys = [y for y in (year(p) for p in pm) if y]
        if ys:
            pair_year[(d, g)] = min(ys)
        else:
            undated.add((d, g))
    for d, gs in store.pairs.items():
        for g in gs:
            if (d, g) not in pair_year:
                undated.add((d, g))
    train_pairs = {k for k, y in pair_year.items() if y < T}
    train_d = {d for d, _ in train_pairs}
    by_d = collections.defaultdict(list)
    for (d, g), y in pair_year.items():
        by_d[d].append((g, y))
    und_d = {d for d, _ in undated}
    cand = [d for d, v in by_d.items() if all(y >= T for _, y in v) and d not in und_d and d not in train_d]
    tgroups = {store.group_of(d) for d in train_d}
    eval_d = [d for d in cand if store.group_of(d) not in tgroups]
    eval_pairs = {(d, g) for d in eval_d for g, _ in by_d[d]}
    split = {d: "train" for d in train_d}
    split.update({d: "validation" for d in eval_d})
    keep = lambda p: (year(p) or 9999) < T
    info = dict(T=T, dated_pairs=len(pair_year), undated_pairs=len(undated), train_pairs=len(train_pairs),
                train_diseases=len(train_d), eval_candidates=len(cand), eval_diseases=len(eval_d),
                dropped_same_profile_group=len(cand) - len(eval_d), eval_pairs=len(eval_pairs),
                eval_years=dict(collections.Counter(min(y for _, y in by_d[d]) for d in eval_d)))
    return dict(split_of=split, train_pairs=train_pairs, eval_pairs=eval_pairs, ppi_filter=(keep, False),
                mouse_filter=(keep, False)), info


# ------------------------------------------------------------------------------------------------ sealed sensitivity
def sens_pmid_spec(store):
    test_d = [d for d in store.diseases if store.split_of(d) == "test"]
    bad = set()
    for d in test_d:
        for g in store.pairs.get(d, ()):
            bad |= store.support_pmids.get((d, g), set())
    split = {d: "train" for d in store.diseases if store.split_of(d) == "train"}
    split.update({d: "validation" for d in test_d})
    tp = {(d, g) for d in store.diseases if store.split_of(d) == "train" for g in store.pairs.get(d, ())}
    ep = {(d, g) for d in test_d for g in store.pairs.get(d, ())}
    keep = lambda p: p not in bad
    n_ppi = sum(1 for pm in store.ppi_pmids if pm and not any(keep(p) for p in pm))
    n_mouse = sum(1 for _, _, pm in store.mouse if pm and not any(keep(p) for p in pm))
    return dict(split_of=split, train_pairs=tp, eval_pairs=ep, ppi_filter=(keep, True), mouse_filter=(keep, True)), \
        dict(test_support_pmids=len(bad), ppi_records_removed=n_ppi, mouse_records_removed=n_mouse)


def sealed_spec(store):
    """Plain sealed-test layout (no filter): used for fallbacks/permutation features."""
    test_d = [d for d in store.diseases if store.split_of(d) == "test"]
    split = {d: "train" for d in store.diseases if store.split_of(d) == "train"}
    split.update({d: "validation" for d in test_d})
    tp = {(d, g) for d in store.diseases if store.split_of(d) == "train" for g in store.pairs.get(d, ())}
    ep = {(d, g) for d in test_d for g in store.pairs.get(d, ())}
    return dict(split_of=split, train_pairs=tp, eval_pairs=ep)


# ------------------------------------------------------------------------------------------------ CV
def cv_specs(store, k=5, seed=2026):
    dev = [d for d in store.diseases if store.split_of(d) in ("train", "validation") and store.pairs.get(d)]
    groups = sorted({store.group_of(d) for d in dev})
    order = sorted(groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    fold_of = {g: i % k for i, g in enumerate(order)}
    for f in range(k):
        ev = [d for d in dev if fold_of[store.group_of(d)] == f]
        tr = [d for d in dev if fold_of[store.group_of(d)] != f]
        split = {d: "train" for d in tr}
        split.update({d: "validation" for d in ev})
        yield f, dict(split_of=split, train_pairs={(d, g) for d in tr for g in store.pairs[d]},
                      eval_pairs={(d, g) for d in ev for g in store.pairs[d]})


# ------------------------------------------------------------------------------------------------ HPO ontology
class HPO:
    def __init__(self, path):
        self.parents, self.alt, self.replaced, self.obsolete = collections.defaultdict(list), {}, {}, set()
        cur = None
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line == "[Term]":
                cur = {}
            elif line.startswith("[") and line.endswith("]"):
                cur = None
            elif cur is not None and ":" in line:
                k, v = line.split(":", 1); v = v.strip()
                if k == "id":
                    cur["id"] = v
                elif k == "is_a" and "id" in cur:
                    self.parents[cur["id"]].append(v.split("!")[0].strip())
                elif k == "alt_id" and "id" in cur:
                    self.alt[v] = cur["id"]
                elif k == "replaced_by" and "id" in cur:
                    self.replaced[cur["id"]] = v
                elif k == "is_obsolete" and v == "true" and "id" in cur:
                    self.obsolete.add(cur["id"])

    def to_projectable(self, t, proj, max_depth=20):
        """Nearest term(s) at or above t that exist in the projection table."""
        t = self.alt.get(t, t); t = self.replaced.get(t, t)
        frontier, seen = [t], set()
        for _ in range(max_depth):
            hits = [x for x in frontier if x in proj]
            if hits:
                return hits
            nxt = []
            for x in frontier:
                if x not in seen:
                    seen.add(x); nxt += self.parents.get(x, [])
            frontier = nxt
            if not frontier:
                break
        return []


def load_hpo(work):
    try:
        p = download(HP_OBO, os.path.join(work, "hp.obo"), 1_000_000)
        return HPO(p)
    except Exception as e:  # noqa: BLE001
        log("hp.obo unavailable:", repr(e)[:200])
        return None


def project_terms(terms, proj, hpo):
    out, unmapped = [], 0
    for t in terms:
        if t in proj:
            out.append(t)
        elif hpo is not None and (m := hpo.to_projectable(t, proj)):
            out += m
        else:
            unmapped += 1
    return sorted(set(out)), unmapped


# ------------------------------------------------------------------------------------------------ patients
def _find_hgnc(x, acc):
    if isinstance(x, dict):
        v = x.get("valueId")
        if isinstance(v, str) and v.startswith("HGNC:"):
            acc.add(v)
        for y in x.values():
            _find_hgnc(y, acc)
    elif isinstance(x, list):
        for y in x:
            _find_hgnc(y, acc)


def load_phenopackets(work):
    url = PHENOPACKETS          # pinned release 0.1.27 (used by the first P4 run) for reproducibility
    z = zipfile.ZipFile(download([url, PHENOPACKETS], os.path.join(work, "all_phenopackets.zip"), 1_000_000))
    out = []
    for n in z.namelist():
        if not n.endswith(".json"):
            continue
        try:
            j = json.loads(z.read(n))
        except Exception:  # noqa: BLE001
            continue
        hp = [f["type"]["id"] for f in j.get("phenotypicFeatures", [])
              if not f.get("excluded") and str(f.get("type", {}).get("id", "")).startswith("HP:")]
        genes = set(); _find_hgnc(j.get("interpretations", []), genes)
        dis = {i.get("diagnosis", {}).get("disease", {}).get("id") for i in j.get("interpretations", [])}
        dis |= {d.get("term", {}).get("id") for d in j.get("diseases", [])}
        out.append(dict(id=j.get("id", n), file=n, hp=sorted(set(hp)), genes=genes, diseases={d for d in dis if d}))
    log("phenopackets loaded:", len(out), "from", url)
    return out, url


def omim_to_mondo(store):
    m = collections.defaultdict(set)
    p = os.path.join(store.fw, "Phase4_Data_Gate", "raw", "mondo.sssom.tsv")
    header = None
    for line in open(p, encoding="utf-8"):
        if line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if header is None:
            header = {k: i for i, k in enumerate(parts)}
            continue
        s, o = parts[header["subject_id"]], parts[header["object_id"]]
        pred = parts[header.get("predicate_id", 0)]
        if s.startswith("MONDO:") and pred in ("skos:exactMatch", "skos:closeMatch") and o.startswith(("OMIM:", "ORPHA:", "Orphanet:")):
            m[o.replace("Orphanet:", "ORPHA:")].add(s)
    return m


def patient_spec(store, work, n_sim=2, sim_seed=2026, mini=False):
    hpo = load_hpo(work)
    pps, url = load_phenopackets(work)
    o2m = omim_to_mondo(store)
    extra, eval_pairs, qset, stats = [], set(), {}, collections.Counter()
    for p in pps:
        cands = set()
        for d in p["diseases"]:
            cands |= {d} if d.startswith("MONDO:") else o2m.get(d.replace("Orphanet:", "ORPHA:"), set())
        cands = {d for d in cands if d in store.didx}
        hits = sorted((d, g) for d in cands for g in p["genes"] if g in store.pairs.get(d, ()))
        if not hits:
            stats["unmatched"] += 1
            continue
        d, g = hits[0]
        sp = store.split_of(d)
        if sp == "train":
            stats["disease_in_training"] += 1
            continue
        terms, unm = project_terms(p["hp"], store.proj, hpo)
        if not terms:
            stats["no_projectable_terms"] += 1
            continue
        pid = f"PATIENT:{len(extra)}"
        extra.append(dict(id=pid, terms=terms, raw=p["hp"], group=store.group_of(d), disease=d, source=p["file"]))
        eval_pairs.add((pid, g))
        qset[pid] = "patient_test" if sp == "test" else "patient_validation"
        stats[qset[pid]] += 1; stats["unmapped_terms"] += unm
    # simulated patients from sealed-test disease profiles (imprecision + noise), fixed seed
    rng = np.random.default_rng(sim_seed)
    pool = sorted({t for d in store.diseases for t in store.hp_raw.get(d, ()) if t in store.proj})
    freq = collections.Counter(t for d in store.diseases for t in store.hp_raw.get(d, ()) if t in store.proj)
    w = np.array([freq[t] for t in pool], float); w /= w.sum()
    test_d = [d for d in store.diseases if store.split_of(d) == "test" and store.pairs.get(d)]
    if mini:
        test_d = test_d[:10]
    for d in test_d:
        R = sorted(t for t in store.hp_raw.get(d, ()) if t in store.proj)
        if not R:
            continue
        for k in range(n_sim):
            keep = list(rng.choice(R, max(2, int(round(0.5 * len(R)))), replace=False)) if len(R) > 2 else list(R)
            out = []
            for t in keep:
                if hpo is not None and rng.random() < 0.3:
                    par = [p for p in hpo.parents.get(t, []) if p in store.proj]
                    out.append(par[rng.integers(len(par))] if par else t)
                else:
                    out.append(t)
            out += list(rng.choice(pool, 2, replace=False, p=w))
            out = sorted(set(out))
            pid = f"SIM:{d}:{k}"
            extra.append(dict(id=pid, terms=out, raw=out, group=store.group_of(d), disease=d, source="simulated"))
            for g in store.pairs[d]:
                eval_pairs.add((pid, g))
            qset[pid] = "simulated"
            stats["simulated"] += 1
    if mini:
        keep_ids = [e["id"] for e in extra if qset[e["id"]] != "simulated"][:15] + [e["id"] for e in extra if qset[e["id"]] == "simulated"]
        extra = [e for e in extra if e["id"] in set(keep_ids)]
        eval_pairs = {(p, g) for p, g in eval_pairs if p in set(keep_ids)}
    split = {d: "train" for d in store.diseases if store.split_of(d) == "train"}
    tp = {(d, g) for d in split for g in store.pairs.get(d, ())}
    info = dict(stats, phenopacket_url=url, phenopackets=len(pps), hpo_obo=hpo is not None,
                patient_diseases=len({e["disease"] for e in extra if not e["id"].startswith("SIM:")}))
    return dict(split_of=split, train_pairs=tp, eval_pairs=eval_pairs, extra=extra, query_set=qset), info


def shrink(spec, n_train=700, n_eval=12, seed=0):
    """Smoke-test version of a spec (small but structurally identical)."""
    rng = np.random.default_rng(seed)
    tr = sorted({d for d, _ in spec["train_pairs"]})
    ev = sorted({d for d, _ in spec["eval_pairs"]})
    tr = set(rng.choice(tr, min(n_train, len(tr)), replace=False)) if len(tr) > n_train else set(tr)
    ev = set(ev[:n_eval])
    out = dict(spec)
    out["split_of"] = {d: s for d, s in spec["split_of"].items() if (s == "train" and d in tr) or (s == "validation" and d in ev)}
    out["train_pairs"] = {p for p in spec["train_pairs"] if p[0] in tr}
    out["eval_pairs"] = {p for p in spec["eval_pairs"] if p[0] in ev}
    if "extra" in spec:
        out["extra"] = [e for e in spec["extra"] if e["id"] in ev]
    return out
