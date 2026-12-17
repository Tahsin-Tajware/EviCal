"""embed_x on tiny random models (no download): protein choice, windows, pooling, batch invariance."""
import gzip

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evical import embed_x  # noqa: E402

ESM_VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N",
             "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>"]


def tiny_esm(tmp_path):
    from transformers import EsmConfig, EsmModel, EsmTokenizer
    v = tmp_path / "vocab.txt"; v.write_text("\n".join(ESM_VOCAB))
    tok = EsmTokenizer(str(v))
    torch.manual_seed(0)
    cfg = EsmConfig(vocab_size=len(ESM_VOCAB), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                    intermediate_size=32, max_position_embeddings=64, pad_token_id=1, mask_token_id=32,
                    position_embedding_type="rotary", token_dropout=False)
    return EsmModel(cfg, add_pooling_layer=False).eval(), tok


def test_proteins_longest_and_universe(tmp_path):
    p = tmp_path / "u.tsv.gz"
    rows = "Entry\tGene Names (primary)\tHGNC\tLength\tSequence\n" \
           "P1\tA\tHGNC:1;\t3\tMKV\nP2\tA\tHGNC:1;\t5\tMKVLA\nP3\tB\tHGNC:2;HGNC:3;\t2\tMA\nP4\tC\tHGNC:9;\t2\tMG\n"
    p.write_bytes(gzip.compress(rows.encode()))
    got = embed_x.proteins(str(p), {"HGNC:1", "HGNC:2", "HGNC:3"})
    assert got == {"HGNC:1": "MKVLA", "HGNC:2": "MA", "HGNC:3": "MA"}


def test_batches_respect_the_token_budget():
    lengths = sorted([3, 3, 5, 8, 40, 41, 100, 1022, 1022, 1022])
    b = embed_x.batches(lengths, batch_tokens=300, max_batch=4)
    assert b[0][0] == 0 and b[-1][1] == len(lengths) and all(x[1] == y[0] for x, y in zip(b, b[1:]))
    for i, j in b:
        assert j - i <= 4 and ((j - i) * (lengths[j - 1] + 2) <= 300 or j - i == 1)


def test_windows():
    assert embed_x.windows("A" * 5, 2) == ["AA", "AA", "A"]
    assert embed_x.windows("", 2) == [""]


def test_esm_pooling_and_batch_invariance(tmp_path, monkeypatch):
    model, tok = tiny_esm(tmp_path)
    monkeypatch.setattr(embed_x, "WINDOW", 10)
    seqs = {"g1": "MKVLAGSE", "g2": "MKVLAGSEDRTIPKQNFY" * 2, "g3": "MA"}
    E = embed_x.esm_embed(seqs, model, tok, "cpu", batch_tokens=10_000)
    for v in E.values():
        assert abs(np.linalg.norm(v) - 1) < 1e-5
    # manual: one sequence alone, mean over residues (no <cls>/<eos>), windows averaged
    def manual(seq):
        vs = []
        for w in embed_x.windows(seq, 10):
            enc = tok([w], return_tensors="pt")
            with torch.no_grad():
                h = model(**enc).last_hidden_state[0, 1:-1].numpy()
            vs.append(h.mean(0))
        v = np.mean(vs, 0)
        return v / np.linalg.norm(v)
    for k, s in seqs.items():
        assert np.allclose(E[k], manual(s), atol=1e-4), k        # padding in a batch does not change the result
    E1 = embed_x.esm_embed(seqs, model, tok, "cpu", batch_tokens=12)  # one window per batch
    for k in seqs:
        assert np.allclose(E[k], E1[k], atol=1e-4)


def test_hpo_names_skip_obsolete(tmp_path):
    p = tmp_path / "hp.obo"
    p.write_text("[Term]\nid: HP:1\nname: Seizure\n\n[Term]\nid: HP:2\nname: Old\nis_obsolete: true\n\n[Typedef]\nid: x\nname: y\n")
    assert embed_x.hpo_names(str(p)) == {"HP:1": "Seizure"}
