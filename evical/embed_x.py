"""Label-free embeddings for ECP-X (protocol P10b): ESM-2 protein embeddings per gene, SapBERT embeddings per HPO term.

python -m evical.embed_x --genes <candidate_gene_universe.json> --uniprot <uniprot tsv(.gz)> --hp_obo <hp.obo> \
       --out <dir> [--esm facebook/esm2_t33_650M_UR50D --esm_rev 08e4846e...] [--sap ... --sap_rev ...] [--max_genes N]
Outputs gene_esm.npz (hgnc, emb float16 [n, d]) and hpo_sapbert.npz (ids, emb float16 [n, d]) + EMBED_META.json.
ESM: mean over residues of the last layer (special tokens excluded); proteins longer than 1,022 residues are cut into
consecutive 1,022-residue windows and the window means are averaged; vectors L2-normalised. A gene's protein is the
reviewed UniProt entry cross-referenced to its HGNC id (longest sequence if several). SapBERT: [CLS] vector of each
non-obsolete HPO term name, L2-normalised. No label, disease name or gene name enters either model.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import time

import numpy as np

WINDOW = 1022


def proteins(uniprot_path, universe):
    """{HGNC id: sequence} for genes of the universe (longest reviewed sequence per HGNC id)."""
    raw = open(uniprot_path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    best = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t"):
        seq = r.get("Sequence", "")
        for h in (r.get("HGNC") or "").split(";"):
            h = h.strip()
            if h and h in universe and len(seq) > len(best.get(h, "")):
                best[h] = seq
    return best


def windows(seq, w=None):
    w = w or WINDOW
    return [seq[i:i + w] for i in range(0, len(seq), w)] or [seq]


def batches(lengths, batch_tokens=8000, max_batch=64):
    """Consecutive index ranges of length-sorted items such that (batch size) x (longest item + 2) <= batch_tokens
    (padding is to the longest item of the batch; full-run OOM with the first-item rule, incident 17)."""
    i, out = 0, []
    while i < len(lengths):
        j = i + 1
        while j < len(lengths) and j - i < max_batch and (j - i + 1) * (lengths[j] + 2) <= batch_tokens:
            j += 1
        out.append((i, j)); i = j
    return out


def esm_embed(seqs, model, tok, device, batch_tokens=8000, log=print):
    """seqs: {key: sequence} -> {key: L2-normalised mean embedding (np.float32)}."""
    import torch
    items = [(k, j, s) for k, seq in seqs.items() for j, s in enumerate(windows(seq))]
    items.sort(key=lambda x: len(x[2]))
    acc, t, nb = {}, time.time(), 0
    for i0, i1 in batches([len(x[2]) for x in items], batch_tokens):
        nb += 1
        chunk = items[i0:i1]
        enc = tok([c[2] for c in chunk], return_tensors="pt", padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0                                                    # <cls>
        lens = enc["attention_mask"].sum(1)
        mask[torch.arange(len(chunk)), lens - 1] = 0                      # <eos>
        m = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        for (k, _, _), v in zip(chunk, m.cpu().numpy()):
            acc.setdefault(k, []).append(v)
        if nb % 200 == 0:
            log(f"  ESM {i1}/{len(items)} windows ({(time.time() - t) / 60:.1f} min)", flush=True)
    out = {}
    for k, vs in acc.items():
        v = np.mean(vs, 0)
        out[k] = v / max(np.linalg.norm(v), 1e-12)
    return out


def hpo_names(path):
    names, cur, obs = {}, None, set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: HP:"):
            cur = line[4:]
        elif cur and line.startswith("name: "):
            names[cur] = line[6:]
        elif cur and line == "is_obsolete: true":
            obs.add(cur)
    return {k: v for k, v in names.items() if k not in obs}


def text_embed(texts, model, tok, device, batch=256):
    import torch
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=25)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            c = model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
        out.append(c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", required=True); ap.add_argument("--uniprot", required=True); ap.add_argument("--hp_obo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--esm", default="facebook/esm2_t33_650M_UR50D"); ap.add_argument("--esm_rev", default="08e4846e537177426273712802403f7ba8261b6c")
    ap.add_argument("--sap", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext"); ap.add_argument("--sap_rev", default="090663c3ae57bf35ffe4d0d468a2a88d03051a4d")
    ap.add_argument("--max_genes", type=int, default=0, help="smoke test: only the first N genes")
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoModel, AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    universe = json.load(open(a.genes))
    seqs = proteins(a.uniprot, set(universe))
    keys = sorted(seqs)[: a.max_genes or None]
    meta = dict(protocol="configs/protocol_P10b_ecpx.json", device=dev, torch=torch.__version__, universe=len(universe),
                genes_with_protein=len(seqs), embedded_genes=len(keys), esm=a.esm, esm_rev=a.esm_rev, sap=a.sap, sap_rev=a.sap_rev,
                window=WINDOW, longest=max((len(seqs[k]) for k in keys), default=0))
    t = time.time()
    tok = AutoTokenizer.from_pretrained(a.esm, revision=a.esm_rev)
    model = AutoModel.from_pretrained(a.esm, revision=a.esm_rev, add_pooling_layer=False).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    E = esm_embed({k: seqs[k] for k in keys}, model, tok, dev)
    np.savez_compressed(os.path.join(a.out, "gene_esm.npz"), hgnc=np.array(keys), emb=np.stack([E[k] for k in keys]).astype(np.float16))
    meta["esm_minutes"] = round((time.time() - t) / 60, 1); meta["esm_dim"] = int(len(next(iter(E.values()))))
    del model; torch.cuda.empty_cache() if dev == "cuda" else None
    t = time.time()
    names = hpo_names(a.hp_obo)
    ids = sorted(names)
    tok = AutoTokenizer.from_pretrained(a.sap, revision=a.sap_rev)
    model = AutoModel.from_pretrained(a.sap, revision=a.sap_rev).to(dev).eval()
    T = text_embed([names[i] for i in ids], model, tok, dev)
    np.savez_compressed(os.path.join(a.out, "hpo_sapbert.npz"), ids=np.array(ids), emb=T.astype(np.float16))
    meta.update(sap_minutes=round((time.time() - t) / 60, 1), hpo_terms=len(ids), sap_dim=int(T.shape[1]))
    json.dump(meta, open(os.path.join(a.out, "EMBED_META.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
