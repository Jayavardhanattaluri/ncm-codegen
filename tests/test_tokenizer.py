from __future__ import annotations

from ncm_codegen.tokenizer import CodeTokenizer, EOS_TOKEN, PAD_TOKEN, MASK_TOKEN, save_tokenizer_meta


def test_special_token_ids_and_vocab(tiny_tok):
    assert tiny_tok.eos_id == 0
    assert tiny_tok.pad_id == 1
    assert tiny_tok.mask_id == 2
    assert tiny_tok.vocab_size == tiny_tok._tok.get_vocab_size()
    assert 259 <= tiny_tok.vocab_size <= 320
    assert tiny_tok._tok.token_to_id(EOS_TOKEN) == 0
    assert tiny_tok._tok.token_to_id(PAD_TOKEN) == 1
    assert tiny_tok._tok.token_to_id(MASK_TOKEN) == 2


def test_exact_utf8_roundtrip(tiny_tok):
    samples = [
        "def add(a, b):\n    return a + b\n",
        "s = 'héllo wörld ✓'  # unicode\n",
        "\tif a <= b and c != d:\n\t\treturn a ** 2 // 3\n",
        "x = 0\n" * 40,
        "print('quotes \"and\" \\'apostrophes\\'')\n",
    ]
    for text in samples:
        ids = tiny_tok.encode(text)
        assert tiny_tok.decode(ids) == text
        assert tiny_tok.encode(text, add_eos=True)[-1] == tiny_tok.eos_id


def test_encode_fixed_padding_truncation(tiny_tok):
    text = "def f(x):\n    return x\n"
    ids = tiny_tok.encode_fixed(text, length=64, add_eos=True)
    assert len(ids) == 64
    assert ids[-1] == tiny_tok.pad_id
    assert tiny_tok.eos_id in ids
    # Truncation keeps requested length and does not inject EOS at the truncation point.
    ids2 = tiny_tok.encode_fixed(text * 10, length=8, add_eos=False)
    assert len(ids2) == 8
    assert ids2 == tiny_tok.encode(text * 10)[:8]
    # Left padding.
    ids3 = tiny_tok.encode_fixed(text, length=50, pad_right=False)
    assert len(ids3) == 50 and ids3[0] == tiny_tok.pad_id
    # add_eos reserves the last slot.
    ids4 = tiny_tok.encode_fixed(text * 10, length=10, add_eos=True)
    assert len(ids4) == 10 and ids4[-1] == tiny_tok.eos_id


def test_decode_skips_special_tokens(tiny_tok):
    ids = [tiny_tok.pad_id, 10, tiny_tok.mask_id, 11, tiny_tok.eos_id]
    text = tiny_tok.decode(ids, skip_special=True)
    assert "<|" not in text
    raw = tiny_tok.decode(ids, skip_special=False)
    assert isinstance(raw, str)


def test_save_load_and_metadata(tiny_tok, tmp_path):
    path = tmp_path / "tok.json"
    tiny_tok.save(path)
    again = CodeTokenizer.load(path)
    text = "def g(y):\n    return y * 2\n"
    assert again.encode(text) == tiny_tok.encode(text)
    assert again.eos_id == tiny_tok.eos_id and again.mask_id == tiny_tok.mask_id
    meta_path = tmp_path / "meta.json"
    save_tokenizer_meta(tiny_tok, meta_path)
    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["type"] == "byte_level_bpe"
    assert meta["eos_id"] == 0 and meta["pad_id"] == 1 and meta["mask_id"] == 2
