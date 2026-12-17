"""Established phenotype-driven tools, run on exactly the same queries, candidate universe and metrics.

Phen2Gene (WGLab; HPO2Gene KB v1.1.0, "Jan 2021" build) : python CLI, skewness weighting (default, recommended).
Exomiser hiPHIVE (exomiser-rest-prioritiser 14.0.0, phenotype data 2406) : phenotype-only gene prioritisation.
  - 'mouse,ppi'          : mouse-model phenotypes + PPI proximity, NO human disease-gene annotations (leak-free
                           for unseen-disease evaluation, same evidence family as ECP)
  - 'human,mouse,fish,ppi': full default; its human data contain the test disease-gene answers -> reported as a
                           KNOWLEDGE-LEAKED reference only.
Tool genes (Entrez IDs) are mapped to HGNC; genes the tool does not return get the minimum score (ties are
scored by expectation, as for every arm). Failures are recorded, never silently dropped.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from .q1_common import log

P2G_REPO = "https://github.com/WGLab/Phen2Gene.git"
# Pinned after the external review (2026-10-13). The default branch has had no commit since 2021-07-26, so the P5 run
# (shallow clone on 2026-10-12) used this same commit.
P2G_COMMIT = "47ab30af0751ff4d2060e9bf241c0a758cd0d7a3"
P2G_KB = "https://github.com/WGLab/Phen2Gene/releases/download/1.1.0/H2GKBs.zip"
EXO_JAR = "https://github.com/exomiser/Exomiser/releases/download/14.0.0/exomiser-rest-prioritiser-14.0.0.jar"
EXO_DATA = ["https://data.monarchinitiative.org/exomiser/latest/2406_phenotype.zip",
            "https://data.monarchinitiative.org/exomiser/data/2406_phenotype.zip"]
EXO_VERSION = "2406"
JRE = ["https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jre/hotspot/normal/eclipse",
       "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.12%2B7/OpenJDK17U-jre_x64_linux_hotspot_17.0.12_7.tar.gz"]
PORT = 8085
BASE_URL = f"http://localhost:{PORT}/exomiser/api/prioritise/"


def download(urls, dest, min_bytes=1000):
    if os.path.exists(dest) and os.path.getsize(dest) > min_bytes:
        return dest
    urls = [urls] if isinstance(urls, str) else urls
    err = None
    for u in urls:
        try:
            log("download", u)
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (thesis-benchmark)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 22)
            os.replace(dest + ".part", dest)
            if os.path.getsize(dest) > min_bytes:
                log("  ->", dest, round(os.path.getsize(dest) / 1e6, 1), "MB")
                return dest
        except Exception as e:  # noqa: BLE001
            err = e
            log("  failed:", repr(e)[:200])
    raise RuntimeError(f"download failed for {urls}: {err!r}")


def to_matrix(results, n_queries, store, gidx):
    """results: list of {entrez: score}. Returns [Q, ng] scores (unreturned genes at min - 1)."""
    S = np.zeros((n_queries, len(gidx)), np.float64)
    stats = dict(mapped=0, unmapped=0, empty_queries=0)
    for i, res in enumerate(results):
        if not res:
            stats["empty_queries"] += 1
            S[i] = 0.0
            continue
        lo = min(res.values())
        S[i] = lo - 1.0
        for ez, sc in res.items():
            h = store.entrez2hgnc.get(str(ez))
            if h is not None and h in gidx:
                S[i, gidx[h]] = max(S[i, gidx[h]], float(sc)); stats["mapped"] += 1
            else:
                stats["unmapped"] += 1
    return S, stats


# ------------------------------------------------------------------------------------------------ Phen2Gene
def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def tree_sha256(root):
    """One digest over every file below root (relative path + content digest, sorted), so a cached extraction can
    be compared with the one recorded at download time."""
    h = hashlib.sha256()
    n = 0
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, root).replace(os.sep, "/").encode() + b"\0" + _sha256_file(p).encode() + b"\n")
            n += 1
    return h.hexdigest(), n


def kb_manifest(work, kb):
    """Download + extract the Phen2Gene knowledge base once and keep a durable manifest next to it
    (KB_MANIFEST.json: zip sha256, extracted-tree sha256, file count). A reused cache is accepted only if its
    tree digest still equals the manifest; a cache without a manifest is refused.
    Added after the second external review (2026-10-14). Before, a cached KB was logged as 'cached' with no digest;
    the archived P5 run downloaded the KB fresh, but its digest was not stored (version string only)."""
    mpath = os.path.join(work, "KB_MANIFEST.json")
    if os.path.isdir(kb) and os.listdir(kb):
        if not os.path.exists(mpath):
            raise RuntimeError(f"Phen2Gene KB cache {kb} has no {mpath}; delete the cache to download it again")
        man = json.load(open(mpath))
        tree, n = tree_sha256(kb)
        if (tree, n) != (man["tree_sha256"], man["n_files"]):
            raise RuntimeError(f"Phen2Gene KB cache {kb} differs from its manifest; delete the cache to download it again")
        log("Phen2Gene KB cache verified against", mpath)
        return man
    z = download(P2G_KB, os.path.join(work, "H2GKBs.zip"), 10_000_000)
    zsha = _sha256_file(z)
    zipfile.ZipFile(z).extractall(kb)
    os.remove(z)
    tree, n = tree_sha256(kb)
    man = dict(url=P2G_KB, zip_sha256=zsha, tree_sha256=tree, n_files=n,
               downloaded=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC")
    json.dump(man, open(mpath, "w"), indent=1)
    return man


class Phen2Gene:
    name = "Phen2Gene"

    def __init__(self, work="/tmp/p2g"):
        self.work = work
        self.repo = os.path.join(work, "Phen2Gene")
        self.kb = os.path.join(work, "kb")
        os.makedirs(work, exist_ok=True)
        if not os.path.exists(os.path.join(self.repo, "phen2gene.py")):
            subprocess.run(["git", "clone", P2G_REPO, self.repo], check=True, timeout=600)
            subprocess.run(["git", "checkout", "--quiet", P2G_COMMIT], cwd=self.repo, check=True, timeout=120)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, capture_output=True, text=True).stdout.strip()
        if head != P2G_COMMIT:
            raise RuntimeError(f"Phen2Gene checkout is {head}, expected the pinned commit {P2G_COMMIT}")
        man = kb_manifest(work, self.kb)
        os.makedirs(os.path.join(self.repo, "lib"), exist_ok=True)
        open(os.path.join(self.repo, "lib", "h2gpath.config"), "w").write(self.kb + "\n")
        self.version = (f"HPO2Gene KB 1.1.0 (Jan 2021); code {P2G_COMMIT[:12]}; KB zip sha256 {man['zip_sha256']}; "
                        f"extracted-tree sha256 {man['tree_sha256']} ({man['n_files']} files)")
        r = self.rank(["HP:0001250"], "selftest")
        assert r, "Phen2Gene self-test returned no genes"
        log("Phen2Gene ready; self-test genes:", len(r))

    def rank(self, hp, tag):
        d = os.path.join(self.work, "runs", str(tag))
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        f = os.path.join(d, "hpo.txt")
        open(f, "w").write("\n".join(hp) + "\n")
        os.makedirs(os.path.join(d, "out"), exist_ok=True)      # Phen2Gene writes <out>/<case>.associated_gene_list
        p = subprocess.run([sys.executable, os.path.join(self.repo, "phen2gene.py"), "-f", f, "-d", self.kb,
                            "-out", os.path.join(d, "out") + "/", "-w", "sk"], cwd=self.repo, capture_output=True,
                           text=True, timeout=900)
        hits = glob.glob(os.path.join(d, "out", "**", "*associated_gene_list"), recursive=True) + \
            glob.glob(os.path.join(d, "**", "*associated_gene_list"), recursive=True)
        if not hits:
            raise RuntimeError(f"Phen2Gene produced no output: {p.stdout[-300:]} {p.stderr[-300:]}")
        res = {}
        for line in open(hits[0]):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                parts = line.split()
            if len(parts) < 4 or not parts[0].strip().isdigit():
                continue
            try:
                res[parts[2].strip()] = float(parts[3])
            except ValueError:
                continue
        shutil.rmtree(d, ignore_errors=True)
        return res


# ------------------------------------------------------------------------------------------------ Exomiser
def _java():
    j = shutil.which("java")
    if j:
        try:
            v = subprocess.run([j, "-version"], capture_output=True, text=True).stderr
            if any(f'version "{x}' in v for x in ("17", "18", "19", "20", "21", "22", "23", "24", "25")):
                return j
        except Exception:  # noqa: BLE001
            pass
    root = "/tmp/jre"
    hits = glob.glob(root + "/*/bin/java")
    if not hits:
        os.makedirs(root, exist_ok=True)
        t = download(JRE, "/tmp/jre.tar.gz", 10_000_000)
        tarfile.open(t).extractall(root)
        hits = glob.glob(root + "/*/bin/java")
    assert hits, "no java runtime"
    return hits[0]


class Exomiser:
    def __init__(self, params, work="/tmp/exo"):
        self.params = params
        self.name = "Exomiser-" + params.replace(",", "+").replace(" ", "")
        self.work = work
        if not self.alive():
            self._start()
        r = self.rank(["HP:0001250", "HP:0001263"], "selftest")
        assert r, "Exomiser self-test returned no genes"
        log(self.name, "ready; self-test genes:", len(r))

    @staticmethod
    def alive():
        try:
            urllib.request.urlopen(BASE_URL + "about", timeout=10).read()
            return True
        except Exception:  # noqa: BLE001
            return False

    def _start(self):
        os.makedirs(self.work, exist_ok=True)
        java = _java()
        jar = download(EXO_JAR, os.path.join(self.work, "exomiser-rest-prioritiser-14.0.0.jar"), 10_000_000)
        data = os.path.join(self.work, "data")
        if not glob.glob(os.path.join(data, "**", f"{EXO_VERSION}_phenotype"), recursive=True):
            z = download(EXO_DATA, os.path.join(self.work, f"{EXO_VERSION}_phenotype.zip"), 100_000_000)
            log("unzipping Exomiser phenotype data ...")
            zipfile.ZipFile(z).extractall(data)
            os.remove(z)
        ph = glob.glob(os.path.join(data, "**", f"{EXO_VERSION}_phenotype"), recursive=True)
        assert ph, "phenotype data folder not found after unzip"
        data_dir = os.path.dirname(ph[0])
        logf = open(os.path.join(self.work, "server.log"), "w")
        cmd = [java, "-Xms4g", "-Xmx14g", "-jar", jar, f"--exomiser.data-directory={data_dir}",
               f"--exomiser.phenotype.data-version={EXO_VERSION}", f"--server.port={PORT}",
               "--exomiser.phenotype.random-walk-preload=true"]
        log("starting Exomiser:", " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        t = time.time()
        while time.time() - t < 1800:
            if proc.poll() is not None:
                raise RuntimeError("Exomiser server exited: " + open(os.path.join(self.work, "server.log")).read()[-1500:])
            if self.alive():
                log(f"Exomiser server up after {(time.time() - t) / 60:.1f} min")
                return
            time.sleep(10)
        raise RuntimeError("Exomiser server did not start in 30 min")

    def rank(self, hp, tag):
        q = urllib.parse.urlencode({"phenotypes": ",".join(hp), "prioritiser": "hiphive",
                                    "prioritiser-params": self.params, "limit": 0})
        last = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(BASE_URL + "?" + q, timeout=600) as r:
                    js = json.loads(r.read())
                break
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Exomiser query failed: {last!r}")
        res = {}
        for it in js.get("results", []) if isinstance(js, dict) else js:
            gid = it.get("geneId", it.get("entrezGeneId", it.get("geneIdentifier")))
            if isinstance(gid, dict):
                gid = gid.get("entrezId", gid.get("geneId"))
            sc = it.get("score", it.get("priorityScore"))
            if gid is not None and sc is not None:
                res[str(gid).replace("NCBIGene:", "").replace("ENTREZ:", "")] = max(float(sc), res.get(str(gid), -1e9))
        return res


# ------------------------------------------------------------------------------------------------ batch scoring
def score_queries(tool, queries_hp, store, gidx, workers=4, fallback_terms=None):
    """queries_hp: list of HP-term lists. Returns (scores [Q, ng], info). A failing query is retried with only
    curated (projectable) terms, then recorded as failed (all genes tied)."""
    results, failed = [None] * len(queries_hp), []

    def one(i):
        hp = sorted(set(queries_hp[i]))
        try:
            return i, tool.rank(hp, f"q{i}"), None
        except Exception as e:  # noqa: BLE001
            if fallback_terms is not None:
                hp2 = [t for t in hp if t in fallback_terms]
                if hp2 and hp2 != hp:
                    try:
                        return i, tool.rank(hp2, f"q{i}b"), "retried_with_curated_terms"
                    except Exception:  # noqa: BLE001
                        pass
            return i, {}, repr(e)[:200]

    t = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, (i, r, err) in enumerate(ex.map(one, range(len(queries_hp)))):
            results[i] = r
            if err:
                failed.append((i, err))
            if k % 100 == 0:
                log(f"  {tool.name}: {k + 1}/{len(queries_hp)} ({(time.time() - t) / 60:.1f} min)")
    S, st = to_matrix(results, len(queries_hp), store, gidx)
    st.update(failed=len([f for f in failed if not f[1].startswith("retried")]), failures=failed[:20],
              minutes=(time.time() - t) / 60)
    return S, st
