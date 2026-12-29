from __future__ import annotations

import torch
import torch.nn.functional as F

from ncm_codegen.vqvae import VQVAE, MultiscaleResidualVQ


def make_codec(vocab_size=64, L=8, levels=(2, 4, 8), **overrides):
    kwargs = dict(
        vocab_size=vocab_size,
        context_length=L,
        embed_dim=8,
        codebook_size=16,
        levels=list(levels),
        n_head=2,
        dec_layers=1,
        dropout=0.0,
        commitment_cost=0.25,
        ema_decay=0.9,
        nested_dropout=0.5,
        min_keep_levels=2,
        quant_resi=True,
        dead_code_threshold=0.0,
    )
    kwargs.update(overrides)
    return VQVAE(**kwargs)


def test_forward_shapes_and_losses():
    torch.manual_seed(0)
    model = make_codec()
    idx = torch.randint(3, 60, (3, 8))
    idx[:, -1] = 0  # EOS
    logits, vq_loss, info = model(idx, return_info=True)
    assert logits.shape == (3, 8, 64)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(vq_loss) and vq_loss.item() >= 0
    assert info is not None
    assert len(info["indices"]) == 3
    assert [tuple(x.shape) for x in info["indices"]] == [(3, 2), (3, 4), (3, 8)]
    assert len(info["utilization"]) == 3
    assert all(0.0 <= float(u) <= 1.0 for u in info["utilization"])


def test_backward_gradients_flow_through_ste_and_phi():
    torch.manual_seed(1)
    model = make_codec()
    model.train()
    idx = torch.randint(3, 60, (2, 8))
    logits, vq_loss, info = model(idx, return_info=True)
    ce = F.cross_entropy(logits.reshape(-1, 64), idx.reshape(-1))
    loss = ce + vq_loss
    loss.backward()
    # Encoder gets gradient through the straight-through estimator and commitment loss.
    assert model.encoder.wte.weight.grad is not None
    assert model.encoder.wte.weight.grad.abs().sum() > 0
    # Decoder gets gradient.
    assert model.decoder.head.weight.grad is not None
    assert model.decoder.head.weight.grad.abs().sum() > 0
    # Residual-quantization convs get gradient.
    assert model.vq.phi is not None
    assert model.vq.phi[0].conv.weight.grad is not None
    assert model.vq.phi[0].conv.weight.grad.abs().sum() > 0
    # Codebooks are EMA-updated (no gradient).
    for emb in model.vq.embeddings:
        assert emb.weight.grad is None


def test_nested_dropout_truncates_to_coarse_prefixes():
    torch.manual_seed(2)
    model = make_codec(nested_dropout=1.0, min_keep_levels=2)
    model.train()
    idx = torch.randint(3, 60, (2, 8))
    seen = set()
    for _ in range(40):
        logits, _, info = model(idx, return_info=True)
        assert info["keep_levels"] in (2, 3)
        seen.add(info["keep_levels"])
    assert seen == {2, 3}
    model.eval()
    _, _, info = model(idx, return_info=True)
    assert info["keep_levels"] == 3
    # Disabling nested dropout always keeps every level.
    model2 = make_codec(nested_dropout=0.0)
    model2.train()
    for _ in range(5):
        _, _, info2 = model2(idx, return_info=True)
        assert info2["keep_levels"] == 3


def test_ema_updates_codebook():
    torch.manual_seed(3)
    model = make_codec(dead_code_threshold=0.0)
    model.train()
    before = [emb.weight.detach().clone() for emb in model.vq.embeddings]
    idx = torch.randint(3, 60, (4, 8))
    model(idx)
    after = [emb.weight.detach() for emb in model.vq.embeddings]
    assert any(not torch.allclose(b, a) for b, a in zip(before, after))


def test_code_helpers_roundtrip_and_resolutions():
    torch.manual_seed(4)
    model = make_codec()
    model.eval()
    idx = torch.randint(3, 60, (2, 8))
    codes = model.encode_indices(idx)
    assert codes.shape == (2, 2 + 4 + 8)
    parts = model.vq.split_codes(codes)
    assert [p.shape[1] for p in parts] == [2, 4, 8]
    z_inputs = model.vq.inputs_from_codes(parts)
    assert len(z_inputs) == 2
    assert z_inputs[0].shape == (2, 4, 8)
    assert z_inputs[1].shape == (2, 8, 8)
    z_hat = model.vq.z_hat_from_codes(parts)
    # Incremental add_level agrees with z_hat_from_codes.
    z_step = torch.zeros(2, 8, 8)
    for k, c in enumerate(parts):
        z_step = model.vq.add_level(z_step, c, k)
    assert torch.allclose(z_hat, z_step)
    logits = model.decode_codes(codes)
    assert logits.shape == (2, 8, 64)
    partials = model.partial_decodes(codes)
    assert len(partials) == 3
    assert all(p.shape == (2, 8) for p in partials)
    assert torch.equal(partials[-1], logits.argmax(dim=-1))
    # Greedy partial tokens always lie in the vocabulary.
    assert int(partials[-1].max()) < 64 and int(partials[-1].min()) >= 0
    # z_to_idx is deterministic and matches encode_indices.
    z = model.encoder(idx)
    codes2 = model.vq.z_to_idx(z)
    assert torch.equal(codes, codes2)


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(5)
    model = make_codec()
    model.eval()
    idx = torch.randint(3, 60, (2, 8))
    before = model(idx)[0]
    path = tmp_path / "codec.pt"
    model.save(path, extra={"note": "unit-test"})
    loaded = VQVAE.from_checkpoint(path)
    loaded.eval()
    after = loaded(idx)[0]
    assert torch.allclose(before, after, atol=1e-6)
    assert loaded.levels == model.levels
    assert loaded.vq.codebook_size == 16


def test_invalid_levels_rejected():
    try:
        make_codec(levels=[8, 4, 2])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for non-increasing levels")
    try:
        MultiscaleResidualVQ(16, 8, [4, 4, 8])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for duplicate levels")
