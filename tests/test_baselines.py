from __future__ import annotations

import copy

import pytest
import torch

from ncm_codegen.baselines import (
    ARTransformer,
    MaskedDiffusionLM,
    build_ar,
    build_diffusion,
    clone_teacher_to_student,
    diffusion_config_from_cfg,
    ar_config_from_cfg,
    load_model_checkpoint,
)
from ncm_codegen.generation import cut_at_eos


def make_ar(vocab=64, P=6, L=6, seed=0, **overrides):
    torch.manual_seed(seed)
    cfg = dict(
        vocab_size=vocab,
        context_length=P + L,
        n_embd=16,
        n_layer=2,
        n_head=2,
        dropout=0.0,
    )
    cfg.update(overrides)
    return ARTransformer(**cfg)


def make_diffusion(vocab=64, P=6, L=6, seed=0, **overrides):
    torch.manual_seed(seed)
    cfg = dict(
        vocab_size=vocab,
        context_length=P + L,
        n_embd=16,
        n_layer=2,
        n_head=2,
        dropout=0.0,
        pad_id=1,
        mask_id=2,
    )
    cfg.update(overrides)
    return MaskedDiffusionLM(**cfg)


def test_ar_is_causal():
    model = make_ar()
    model.eval()
    x = torch.randint(3, 60, (1, 10))
    y = x.clone()
    y[:, 6:] = torch.randint(3, 60, (1, 4))
    a = model(x)
    b = model(y)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:], atol=1e-4)


def test_ar_loss_grad_and_tied_embeddings():
    model = make_ar()
    model.train()
    prompt = torch.randint(3, 60, (3, 6))
    target = torch.randint(3, 60, (3, 6))
    target[:, -1] = 0
    target[0, -2:] = 1  # pad must be ignored
    out = model.loss(prompt, target, pad_id=1)
    assert torch.isfinite(out["loss"]) and 0.0 <= out["token_acc"] <= 1.0
    out["loss"].backward()
    assert model.wte.weight.grad is not None and model.wte.weight.grad.abs().sum() > 0
    assert model.lm_head.weight is model.wte.weight
    assert model.lm_head.weight.grad is not None


def test_ar_cached_forward_matches_full_forward():
    model = make_ar(seed=11)
    model.eval()
    x = torch.randint(3, 60, (2, 10))
    with torch.no_grad():
        full = model(x)
        logits, cache = model.forward_with_cache(x[:, :6])
        assert torch.allclose(full[:, :6], logits, atol=1e-5)
        for t in range(6, 10):
            logits, cache = model.forward_with_cache(x[:, t : t + 1], cache)
            assert torch.allclose(full[:, t], logits[:, 0], atol=1e-5)


def test_ar_generate_shapes_and_nfe():
    model = make_ar(vocab=32, P=4, L=5, seed=3)
    model.eval()
    prompt = torch.randint(3, 30, (2, 4))
    out = model.generate(prompt, max_new_tokens=5, pad_id=1, eos_id=0, temperature=0.0)
    assert out["tokens"].shape == (2, 5)
    assert 1 <= out["nfe"] <= 5
    again = model.generate(prompt, max_new_tokens=5, pad_id=1, eos_id=0, temperature=0.0)
    assert torch.equal(out["tokens"], again["tokens"])
    # Forced EOS immediately stops: no context overflow when max_new fills to context length.
    out_full = model.generate(prompt, max_new_tokens=5, pad_id=1, eos_id=0, temperature=0.0)
    assert out_full["tokens"].shape[1] == 5


def test_diffusion_prompt_padding_is_masked():
    model = make_diffusion()
    model.eval()
    prompt = torch.tensor([[5, 6, 1, 1, 1, 1]])
    target = torch.full((1, 6), 2, dtype=torch.long)
    logits1 = model.forward_with_prompt(prompt, target)
    assert logits1.shape == (1, 6, 64)
    # Pad prompt positions are masked as keys, so their token embeddings do not matter.
    with torch.no_grad():
        model.wte.weight[1] += 5.0
    logits2 = model.forward_with_prompt(prompt, target)
    # Padded keys are masked, so only floating-point kernel noise remains.
    assert (logits1 - logits2).abs().max().item() < 1e-4
    # Target positions can see the whole target block and the valid prompt prefix.
    with torch.no_grad():
        model.wte.weight[1] -= 5.0
        modified = target.clone()
        modified[0, 0] = 17
    logits3 = model.forward_with_prompt(prompt, modified)
    assert not torch.allclose(logits1[:, 2:], logits3[:, 2:], atol=1e-5)


def test_cut_at_eos_keeps_eos_out_of_decoded_output():
    assert cut_at_eos([5, 6, 0, 7, 8], 0) == [5, 6]
    assert cut_at_eos([5, 6, 7], 0) == [5, 6, 7]
    assert cut_at_eos([0, 5, 6], 0) == []


def test_diffusion_target_padding_is_masked():
    model = make_diffusion(vocab=64, P=6, L=8, seed=0, context_length=24)
    model.eval()
    prompt = torch.tensor([[5, 6, 7, 1, 1, 1]])
    target = torch.tensor([[8, 9, 1, 1, 1, 1, 1, 1]])
    with torch.no_grad():
        logits1 = model.forward_with_prompt(prompt, target)
        model.wte.weight[1] += 5.0
        logits2 = model.forward_with_prompt(prompt, target)
    # Valid target positions cannot see padded target keys or padded prompt keys.
    assert (logits1[:, :2] - logits2[:, :2]).abs().max().item() < 1e-4


def test_mdlm_loss_ignores_padding():
    model = make_diffusion(vocab=64, P=4, L=8, seed=0, context_length=32)
    model.train()
    prompt = torch.tensor([[5, 6, 7, 8]])
    valid = [9, 10, 11, 12, 0]  # includes EOS (id 0), which remains a real target
    target_short = torch.tensor([valid + [1, 1, 1]])
    target_long = torch.tensor([valid + [1, 1, 1, 1, 1, 1, 1]])
    torch.manual_seed(123)
    out_short = model.mdlm_loss(prompt, target_short)
    torch.manual_seed(123)
    out_long = model.mdlm_loss(prompt, target_long)
    assert torch.allclose(out_short["loss"], out_long["loss"], atol=1e-5)
    assert abs(out_short["mean_mask"] - out_long["mean_mask"]) < 1e-6
    assert out_short["loss"].requires_grad
    out_short["loss"].backward()


def test_mdlm_loss_and_grad():
    model = make_diffusion()
    model.train()
    prompt = torch.randint(3, 60, (3, 6))
    target = torch.randint(3, 60, (3, 6))
    out = model.mdlm_loss(prompt, target)
    assert torch.isfinite(out["loss"]) and out["loss"] > 0
    assert 0.0 <= out["mask_acc"] <= 1.0
    assert out["mean_mask"] > 0.0
    out["loss"].backward()
    assert model.wte.weight.grad is not None and model.wte.weight.grad.abs().sum() > 0


def test_diffusion_generate_and_intermediate():
    model = make_diffusion(vocab=32, seed=4)
    model.eval()
    prompt = torch.randint(3, 30, (2, 6))
    out = model.generate(prompt, steps=4, target_len=6, temperature=0.0)
    assert out["tokens"].shape == (2, 6)
    assert out["nfe"] == 4
    assert not (out["tokens"] == model.mask_id).any()
    assert int(out["tokens"].max()) < 32 and int(out["tokens"].min()) >= 0
    # Deterministic greedy sampling.
    out2 = model.generate(prompt, steps=4, target_len=6, temperature=0.0)
    assert torch.equal(out["tokens"], out2["tokens"])
    # One-step generation unmasks everything from the all-mask state.
    one = model.generate(prompt, steps=1, target_len=6)
    assert not (one["tokens"] == model.mask_id).any()
    # Intermediate state after steps-1 denoising steps leaves some masks but not all.
    inter = model.sample_intermediate(prompt, steps=4, target_len=6)
    rem = (inter == model.mask_id).sum(dim=1)
    assert (rem > 0).all() and (rem < 6).all()


def test_distill_loss_has_no_teacher_grad_and_trains_student():
    teacher = make_diffusion(vocab=32, seed=5)
    student = clone_teacher_to_student(teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()
    prompt = torch.randint(3, 30, (2, 6))
    target = torch.randint(3, 30, (2, 6))
    out = student.distill_loss(teacher, prompt, target, steps=2)
    assert torch.isfinite(out["loss"]) and out["loss"].item() > -1e-6
    assert 0.0 <= out["agree_with_teacher"] <= 1.0
    assert 0.0 < out["remaining_mask_frac"] <= 1.0
    out["loss"].backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert student.wte.weight.grad is not None and student.wte.weight.grad.abs().sum() > 0
    # steps=1 is the special case of matching the teacher on fully masked target.
    out1 = student.distill_loss(teacher, prompt, target, steps=1)
    assert torch.isfinite(out1["loss"])


def test_diffusion_length_head_and_padding_aware_generation():
    model = make_diffusion(
        vocab=32, P=6, L=8, seed=7, context_length=24, target_len=8, length_head=True
    )
    prompt = torch.tensor([[5, 6, 7, 1, 1, 1], [8, 9, 1, 1, 1, 1]])
    target = torch.tensor(
        [[10, 11, 12, 0, 1, 1, 1, 1], [13, 14, 0, 1, 1, 1, 1, 1]]
    )
    out = model.length_loss(prompt, target)
    assert torch.isfinite(out["loss"]) and 0.0 <= out["length_acc"] <= 1.0
    out["loss"].backward()
    assert model.length_head[0].weight.grad is not None

    model.eval()
    with torch.no_grad():
        for p in model.length_head.parameters():
            p.zero_()
        model.length_head[-1].bias[4] = 10.0  # force predicted length 4 for both rows
    # Length-trimmed sampling starts with MASK only on active positions and PAD after.
    init = model.sample_intermediate(
        prompt, steps=1, target_len=8, lengths=torch.tensor([4, 3])
    )
    assert (init[0, :4] == model.mask_id).all() and (init[0, 4:] == model.pad_id).all()
    assert (init[1, :3] == model.mask_id).all() and (init[1, 3:] == model.pad_id).all()
    gen = model.generate(prompt, steps=2, target_len=8)
    assert gen["lengths"].tolist() == [4, 4]
    assert not (gen["tokens"] == model.mask_id).any()
    assert (gen["tokens"][:, 4:] == model.pad_id).all()


def test_diffusion_length_head_requires_target_len():
    with pytest.raises(ValueError, match="target_len"):
        make_diffusion(vocab=32, length_head=True)


def test_distill_loss_is_padding_invariant_and_includes_all_mask_state():
    torch.manual_seed(9)
    teacher = make_diffusion(vocab=32, P=6, L=16, seed=9, context_length=22)
    student = clone_teacher_to_student(teacher)
    teacher.eval()
    student.train()
    prompt = torch.tensor([[5, 6, 7, 1, 1, 1]])
    valid = [10, 11, 12, 0]
    target_short = torch.tensor([valid + [1] * 4])
    target_long = torch.tensor([valid + [1] * 12])
    out_short = student.distill_loss(teacher, prompt, target_short, steps=2)
    out_long = student.distill_loss(teacher, prompt, target_long, steps=2)
    assert torch.allclose(out_short["loss"], out_long["loss"], atol=1e-6)
    assert abs(out_short["remaining_mask_frac"] - out_long["remaining_mask_frac"]) < 1e-6
    # Teacher rollouts keep positions after EOS as PAD, never as MASK keys.
    x_inter = teacher.sample_intermediate(
        prompt, steps=1, target_len=16, lengths=torch.tensor([4])
    )
    assert (x_inter[0, :4] == teacher.mask_id).all() and (x_inter[0, 4:] == teacher.pad_id).all()
    # steps=1 distills on the fully masked active prefix used at inference step 1.
    out_one = student.distill_loss(teacher, prompt, target_long, steps=1)
    assert abs(out_one["remaining_mask_frac"] - 1.0) < 1e-6


def test_length_head_checkpoint_roundtrip(tmp_path):
    model = make_diffusion(
        vocab=32, P=6, L=8, seed=12, context_length=24, target_len=8, length_head=True
    )
    model.eval()
    prompt = torch.randint(3, 30, (2, 6))
    with torch.no_grad():
        before_logits = model.predict_length_logits(prompt)
        before_gen = model.generate(prompt, steps=2, target_len=8)
    path = tmp_path / "diff.pt"
    model.save(path)
    loaded, cfg, _ = load_model_checkpoint(path)
    loaded.eval()
    assert cfg["length_head"] is True and cfg["target_len"] == 8
    with torch.no_grad():
        assert torch.allclose(before_logits, loaded.predict_length_logits(prompt), atol=1e-6)
        after_gen = loaded.generate(prompt, steps=2, target_len=8)
    assert torch.equal(before_gen["tokens"], after_gen["tokens"])


def test_clone_teacher_is_independent_copy():
    teacher = make_diffusion(vocab=32, seed=6)
    student = clone_teacher_to_student(teacher)
    for a, b in zip(teacher.state_dict().values(), student.state_dict().values()):
        assert torch.equal(a, b)
    with torch.no_grad():
        student.wte.weight.add_(1.0)
    assert not torch.equal(teacher.wte.weight, student.wte.weight)
    assert teacher.wte.weight is not student.wte.weight


def test_checkpoint_roundtrip_and_config_helpers(tmp_path):
    cfg = {
        "data": {"prompt_len": 6, "target_len": 6},
        "ar": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0},
        "diffusion": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0},
    }
    ar = build_ar(cfg, vocab_size=32)
    assert ar.context_length == 12 and ar_config_from_cfg(cfg, 32)["vocab_size"] == 32
    diff = build_diffusion(cfg, 32, pad_id=1, mask_id=2)
    assert diff.pad_id == 1 and diff.mask_id == 2 and diffusion_config_from_cfg(cfg, 32, 1, 2)["context_length"] == 12

    x = torch.randint(0, 32, (2, 8))
    ar.eval()
    diff.eval()
    before_ar = ar(x)
    before_diff = diff.forward_with_prompt(x[:, :6], x[:, 6:])
    ar_path = tmp_path / "ar.pt"
    diff_path = tmp_path / "diff.pt"
    ar.save(ar_path)
    diff.save(diff_path, extra={"foo": 1})
    ar2, cfg2, extra2 = load_model_checkpoint(ar_path)
    diff2, cfg3, extra3 = load_model_checkpoint(diff_path)
    ar2.eval()
    diff2.eval()
    assert torch.allclose(before_ar, ar2(x), atol=1e-6)
    assert torch.allclose(before_diff, diff2.forward_with_prompt(x[:, :6], x[:, 6:]), atol=1e-6)
    assert extra3 == {"foo": 1}
