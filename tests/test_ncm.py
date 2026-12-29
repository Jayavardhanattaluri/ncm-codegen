from __future__ import annotations

import copy

import torch

from ncm_codegen.ncm import NCMTransformer, ncm_config_from_cfg
from ncm_codegen.vqvae import VQVAE


def make_codec(vocab_size=64, L=8, levels=(2, 4, 8), codebook=16, embed_dim=8):
    return VQVAE(
        vocab_size=vocab_size,
        context_length=L,
        embed_dim=embed_dim,
        codebook_size=codebook,
        levels=list(levels),
        n_head=2,
        dec_layers=1,
        dropout=0.0,
        nested_dropout=0.0,
        quant_resi=True,
    )


def make_ncm(seed: int = 0, vocab_size: int = 64, codebook: int = 16, **cfg_overrides):
    torch.manual_seed(seed)
    codec = make_codec(vocab_size=vocab_size, codebook=codebook)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    cfg = {"prompt_len": 4, "n_embd": 16, "n_layer": 2, "n_head": 2, "dropout": 0.0, "bias": True}
    cfg.update(cfg_overrides)
    return codec, NCMTransformer(codec, cfg)


def batch_prompts(B=2, P=4, pad_id=1):
    p = torch.randint(3, 60, (B, P))
    p[0, -1] = pad_id
    return p


def test_forward_all_shapes_and_block_isolation():
    codec, model = make_ncm()
    model.eval()
    B = 2
    prompts = batch_prompts(B)
    targets = torch.randint(3, 60, (B, 8))
    codes = codec.encode_indices(targets)
    clean = codec.vq.split_codes(codes)
    inputs = [model.l0_queries.expand(B, -1, -1)] + codec.vq.inputs_from_codes(clean)
    assert [tuple(x.shape) for x in inputs] == [(B, 2, 8), (B, 4, 8), (B, 8, 8)]
    logits = model.forward_all(prompts, None, inputs)
    assert [tuple(x.shape) for x in logits] == [(B, 2, 16), (B, 4, 16), (B, 8, 16)]
    assert all(torch.isfinite(x).all() for x in logits)

    # Changing the input latents of level 1 must not change level 0 or level 2 logits.
    inputs2 = [inputs[0].clone(), inputs[1] + 3.0, inputs[2].clone()]
    logits2 = model.forward_all(prompts, None, inputs2)
    assert torch.allclose(logits[0], logits2[0], atol=1e-6)
    assert torch.allclose(logits[2], logits2[2], atol=1e-6)
    assert not torch.allclose(logits[1], logits2[1], atol=1e-4)


def test_prefix_padding_is_ignored_and_never_nan():
    codec, model = make_ncm()
    model.eval()
    B = 1
    p1 = torch.tensor([[5, 6, 1, 1]])
    inputs = [model.l0_queries.expand(B, -1, -1)] + codec.vq.inputs_from_codes(
        codec.vq.split_codes(codec.encode_indices(torch.randint(3, 60, (B, 8))))
    )
    l1 = model.forward_all(p1, None, inputs)
    # Padded prompt positions (token 1) are masked as keys, so changing the
    # embedding of the pad token must not affect any predicted level.
    with torch.no_grad():
        codec.encoder.wte.weight[1] += 5.0
    try:
        l2 = model.forward_all(p1, None, inputs)
    finally:
        with torch.no_grad():
            codec.encoder.wte.weight[1] -= 5.0
    for a, b in zip(l1, l2):
        assert torch.isfinite(a).all()
        assert torch.allclose(a, b, atol=1e-6)
    # An all-padding prompt is still finite (token 0 is always kept visible).
    p_all_pad = torch.full((1, 4), 1, dtype=torch.long)
    l3 = model.forward_all(p_all_pad, None, inputs)
    assert all(torch.isfinite(x).all() for x in l3)


def test_corruption_schedule():
    codec, model = make_ncm()
    torch.manual_seed(5)
    B = 64
    codes = codec.encode_indices(torch.randint(3, 60, (B, 8)))
    clean = codec.vq.split_codes(codes)
    corrupt = model.corrupt_codes(codes, mean_rate=0.5)
    assert [tuple(c.shape) for c in corrupt] == [tuple(c.shape) for c in clean]
    rates = [float((a != b).float().mean()) for a, b in zip(clean, corrupt)]
    # K=3: p0 = min(0.9, 1.0) = 0.9, p1 = 0.5, p2 = 0 (last level is never corrupted).
    # A replaced code can coincide with the original (prob 1/codebook_size), so
    # observed rates are slightly below p.
    assert 0.8 < rates[0] < 0.92
    assert 0.4 < rates[1] < 0.56
    assert rates[2] == 0.0
    # Zero corruption leaves codes untouched.
    corrupt0 = model.corrupt_codes(codes, mean_rate=0.0)
    assert all(torch.equal(a, b) for a, b in zip(clean, corrupt0))


def test_training_loss_and_gradients():
    codec, model = make_ncm()
    model.train()
    prompts = batch_prompts(3)
    codes = codec.encode_indices(torch.randint(3, 60, (3, 8)))
    out = model.training_loss(prompts, None, codes, corruption_mean=0.3, loss_alpha=0.0)
    assert out["loss"].dim() == 0 and torch.isfinite(out["loss"])
    assert len(out["level_losses"]) == 3 and all(x > 0 for x in out["level_losses"])
    assert len(out["level_acc"]) == 3 and all(0.0 <= a <= 1.0 for a in out["level_acc"])
    out["loss"].backward()
    grads = [p.grad.norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and max(grads) > 0
    # Frozen codec receives no gradients.
    assert all(p.grad is None for p in codec.parameters())
    # loss_alpha interpolates per-code vs per-level weighting and stays finite.
    out1 = model.training_loss(prompts, None, codes, corruption_mean=0.0, loss_alpha=1.0)
    assert torch.isfinite(out1["loss"])
    assert abs(sum(out1["level_losses"]) / 3 - out1["loss"].detach().item()) < 1e-5  # alpha=1 -> mean of level losses


def test_generate_greedy_is_deterministic_and_uses_k_steps():
    codec, model = make_ncm()
    model.eval()
    prompts = batch_prompts(2)
    a = model.generate(prompts, temperature=0.0, return_trajectory=True)
    b = model.generate(prompts, temperature=0.0)
    assert a["nfe"] == 3 and len(a["codes"]) == 3
    assert len(a["trajectory"]) == 3
    assert torch.equal(a["codes_concat"], b["codes_concat"])
    assert a["codes_concat"].shape == (2, 2 + 4 + 8)
    assert a["z_hat"].shape == (2, 8, 8)
    for k, c in enumerate(a["codes"]):
        assert c.shape == (2, codec.levels[k])
        assert int(c.max()) < 16 and int(c.min()) >= 0
    # Sampled generation still produces valid codes.
    s = model.generate(prompts, temperature=1.0, top_k=8, top_p=0.95)
    assert s["codes_concat"].shape == (2, 14)
    assert int(s["codes_concat"].max()) < 16


def test_checkpoint_roundtrip(tmp_path):
    codec, model = make_ncm(seed=7)
    model.eval()
    prompts = batch_prompts(2)
    before = model.generate(prompts)["codes_concat"]
    path = tmp_path / "ncm.pt"
    model.save(path, extra={"note": "unit"})
    loaded = NCMTransformer.from_checkpoint(path, codec)
    loaded.eval()
    after = loaded.generate(prompts)["codes_concat"]
    assert torch.equal(before, after)


def test_ncm_config_from_cfg():
    cfg = {
        "data": {"prompt_len": 32},
        "ncm": {"n_embd": 48, "n_layer": 2, "n_head": 4, "dropout": 0.05, "bias": False, "shared_heads": True},
    }
    out = ncm_config_from_cfg(cfg, pad_id=1)
    assert out["prompt_len"] == 32 and out["n_embd"] == 48 and out["n_layer"] == 2
    assert out["n_head"] == 4 and out["bias"] is False and out["shared_heads"] is True and out["pad_id"] == 1
