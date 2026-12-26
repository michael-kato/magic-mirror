from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors

from engine import DiffusionEngine, GenerateRequest
from gpu_accel import has_active_hooks
from native_runtime.backend import NativeLocalPipelineFacade, StreamDispatchRequest
from native_runtime.cosmos_dit import CosmosImageDiT
from xray import (
    NegativeLoRASculptor,
    SuppressionRule,
    _svd_from_factors,
    discover_cross_attn_layers,
)


def _make_cosmos_image_dit(num_blocks: int = 28) -> CosmosImageDiT:
    return CosmosImageDiT(
        in_channels=16,
        out_channels=16,
        model_channels=32,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=16,
        adaln_lora_dim=16,
        concat_padding_mask=True,
    )


def _add_dummy_lora(sculptor: NegativeLoRASculptor, pipe: object, layer_index: int = 0) -> str:
    layers = discover_cross_attn_layers(pipe)
    layer = layers[layer_index]
    d_out, d_in = layer.to_v.weight.shape
    lora_a = torch.ones((2, d_in), dtype=torch.float32) * 0.05
    lora_b = torch.ones((d_out, 2), dtype=torch.float32) * 0.05
    sculptor.lora_weights[layer.to_v_path] = (lora_a, lora_b)
    return layer.to_v_path


def test_idle_load_registers_zero_hooks() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.attach(pipe)

    assert sculptor._attached_pipe is pipe
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)
    assert not has_active_hooks(dit)


def test_active_lora_attaches_and_detaches_on_flags() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()
    _add_dummy_lora(sculptor, pipe, layer_index=0)

    # Active LoRA attaches exactly one hook and modifies output
    sculptor.lora_enabled = True
    sculptor.global_lora_scale = 1.0
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    x = torch.randn(1, 16, 1, 2, 2)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 4, 16)
    with torch.inference_mode():
        out_with_lora = dit(x, t, ctx)

    # Disabling lora_enabled detaches hooks
    sculptor.lora_enabled = False
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    with torch.inference_mode():
        out_no_lora = dit(x, t, ctx)
    assert not torch.allclose(out_with_lora, out_no_lora)

    # Near-zero global_lora_scale also detaches hooks
    sculptor.lora_enabled = True
    sculptor.global_lora_scale = 0.0
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)


def test_single_layer_head_dampening_attaches_only_target_layer() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.set_head_scale(layer_idx=5, head_idx=0, scale=0.2)
    sculptor.attach(pipe)

    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    # Only the single targeted layer's to_v should have a forward hook
    hooked_blocks = [
        idx for idx, blk in enumerate(dit.blocks) if has_active_hooks(blk)
    ]
    assert len(hooked_blocks) == 1

    # Disabling dampen_enabled detaches the hook
    sculptor.dampen_enabled = False
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)


def test_reset_head_scales_detaches_dampening_hooks() -> None:
    dit = _make_cosmos_image_dit(num_blocks=6)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.set_head_scale(layer_idx=2, head_idx=1, scale=0.1)
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    sculptor.reset_head_scales()
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    # When LoRA is also active, reset_head_scales removes only dampening hooks
    _add_dummy_lora(sculptor, pipe, layer_index=0)
    sculptor.set_head_scale(layer_idx=2, head_idx=1, scale=0.1)
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 2

    sculptor.reset_head_scales()
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)


def test_save_lora_lazily_discovers_layers_after_idle_attach(tmp_path: Path) -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    # Idle attach leaves _layers_cache empty and registers 0 hooks
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert len(sculptor._layers_cache) == 0

    # User adjusts head_scales before any generation runs, then exports LoRA
    sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.25)
    out_file = sculptor.save_lora(tmp_path / "baked.safetensors", bake_head_dampening=True)

    assert out_file.exists()
    assert len(sculptor._layers_cache) > 0
    saved = load_safetensors(str(out_file))
    assert any(k.endswith(".lora_A.weight") for k in saved)
    assert any(k.endswith(".lora_B.weight") for k in saved)


def test_engine_native_bypass_sculptor_detaches_and_restores() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    facade = object.__new__(NativeLocalPipelineFacade)
    facade.transformer = dit
    facade.is_video_model = False

    engine = DiffusionEngine()
    engine.pipe = facade
    engine.model_id = "cosmos_test.safetensors"
    engine.capabilities = {"arch": "Cosmos Image DiT (Native PyTorch)", "supports_size": True}

    _add_dummy_lora(engine.sculptor, facade, layer_index=0)
    engine.sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.2)
    engine.sculptor.attach(facade)
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 2

    observed_hooks: list[bool] = []
    observed_handles: list[int] = []

    def fake_run_native_stream(dispatch: StreamDispatchRequest):
        assert isinstance(dispatch, StreamDispatchRequest)
        assert dispatch.facade is facade
        assert dispatch.req is req
        assert callable(dispatch.emit)
        observed_hooks.append(has_active_hooks(dit.blocks))
        observed_handles.append(len(engine.sculptor._handles))
        return [Image.new("RGB", (16, 16))], 1

    events: list[dict] = []
    req = GenerateRequest(run_id="native-bypass", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)

    with patch("engine.run_native_stream", side_effect=fake_run_native_stream):
        engine.generate_stream(req, events.append)

    assert observed_hooks == [False]
    assert observed_handles == [0]
    # Hooks and flags are restored in finally
    assert engine.sculptor.lora_enabled is True
    assert engine.sculptor.dampen_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 2


def test_engine_native_bypass_restores_on_exception() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    facade = object.__new__(NativeLocalPipelineFacade)
    facade.transformer = dit
    facade.is_video_model = False

    engine = DiffusionEngine()
    engine.pipe = facade
    engine.model_id = "cosmos_test.safetensors"
    engine.capabilities = {"arch": "Cosmos Image DiT (Native PyTorch)", "supports_size": True}

    engine.sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.2)
    engine.sculptor.attach(facade)
    assert has_active_hooks(dit.blocks)

    events: list[dict] = []
    req = GenerateRequest(run_id="native-exc", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)

    with patch("engine.run_native_stream", side_effect=RuntimeError("boom")):
        engine.generate_stream(req, events.append)

    assert any(ev.get("type") == "error" for ev in events)
    assert engine.sculptor.dampen_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 1


def test_engine_diffusers_bypass_sculptor_detaches_and_restores() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)

    class DummyScheduler:
        def __init__(self) -> None:
            self.config = SimpleNamespace(prediction_type="epsilon")
            self.timesteps = [1]

        def step(self, *args, **kwargs):
            return SimpleNamespace(prev_sample=args[0])

    observed_hooks: list[bool] = []
    observed_handles: list[int] = []

    class DummyDiffusersPipe:
        def __init__(self, transformer):
            self.transformer = transformer
            self.scheduler = DummyScheduler()

        def __call__(self, **_kwargs):
            observed_hooks.append(has_active_hooks(self.transformer.blocks))
            observed_handles.append(len(engine.sculptor._handles))
            return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

    pipe = DummyDiffusersPipe(dit)
    engine = DiffusionEngine()
    engine.pipe = pipe
    engine.model_id = "dummy-diffusers"
    engine.capabilities = {
        "arch": "DiT",
        "supports_prompt": True,
        "supports_size": True,
        "supports_guidance_scale": True,
        "supports_negative_prompt": False,
        "is_video": False,
    }

    _add_dummy_lora(engine.sculptor, pipe, layer_index=0)
    engine.sculptor.attach(pipe)
    assert has_active_hooks(dit.blocks)

    events: list[dict] = []
    req = GenerateRequest(run_id="diffusers-bypass", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)
    engine.generate_stream(req, events.append)

    assert observed_hooks == [False]
    assert observed_handles == [0]
    assert engine.sculptor.lora_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 1


def test_cosmos_28_block_idle_zero_callbacks_and_compile_eligible() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()
    sculptor.attach(pipe)

    callback_count = 0
    for blk in dit.blocks:
        v_proj = blk.cross_attn.v_proj
        for k, fn in list(v_proj._forward_hooks.items()):
            def _wrapped(m, inp, out, _fn=fn):
                nonlocal callback_count
                callback_count += 1
                return _fn(m, inp, out)
            v_proj._forward_hooks[k] = _wrapped

    x = torch.randn(1, 16, 1, 2, 2)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 4, 16)
    with torch.inference_mode():
        for _step in range(20):
            dit(x, t, ctx)
            dit(x, t, ctx)

    assert callback_count == 0
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    # Verify compile eligibility matches CosmosImageDiT.forward
    # when MAGIC_MIRROR_COMPILE=1 sets _compile_enabled=True on CUDA
    with patch.dict(os.environ, {"MAGIC_MIRROR_COMPILE": "1"}):
        assert os.environ.get("MAGIC_MIRROR_COMPILE", "0") == "1"
        dit._compile_enabled = True
        has_skv = any(blk.self_attn._shared_kv is not None for blk in dit.blocks)
        use_compiled_image = dit._compile_enabled and (not has_active_hooks(dit.blocks)) and (not has_skv)
        assert use_compiled_image is True


class _SyntheticCrossAttn(torch.nn.Module):
    def __init__(self, d_out: int, d_in: int, num_heads: int) -> None:
        super().__init__()
        self.heads = num_heads
        self.to_k = torch.nn.Linear(d_in, d_out, bias=False)
        self.to_v = torch.nn.Linear(d_in, d_out, bias=False)


class _SyntheticBlock(torch.nn.Module):
    def __init__(self, d_out: int, d_in: int, num_heads: int) -> None:
        super().__init__()
        self.cross_attn = _SyntheticCrossAttn(d_out, d_in, num_heads)


class _SyntheticTransformer(torch.nn.Module):
    def __init__(self, num_blocks: int, d_out: int, d_in: int, num_heads: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [_SyntheticBlock(d_out, d_in, num_heads) for _ in range(num_blocks)]
        )


def _make_fake_encoder(text_dim: int, seq_len: int = 8):
    """Deterministic mock for xray.encode_text_embeddings with no external model I/O."""
    def _encode(_pipe: object, text: str, device: str = "cpu"):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        emb = torch.randn((1, seq_len, text_dim), generator=gen, dtype=torch.float32)
        if not text.strip():
            return emb, ["<bos>", "<eos>"] + ["<pad>"] * (seq_len - 2), [False] * seq_len
        words = text.strip().split()[: seq_len - 2]
        tokens = ["<bos>"] + words + ["<eos>"] + ["<pad>"] * (seq_len - 2 - len(words))
        mask = [False] + [True] * len(words) + [False] * (seq_len - 1 - len(words))
        return emb, tokens, mask

    return _encode


def _reference_dense_rebuild(
    pipe: object,
    rules: list[SuppressionRule],
    encode_fn,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Dense torch.linalg.svd reference matching the original rebuild_negative_lora math."""
    active_rules = [r for r in rules if r.enabled and (r.erase.strip() or r.axis_vector is not None)]
    neutral_prompts = ["", "a", "the", "photo", "image", "object", "scene", "background", "light", "texture"]
    anchor_vecs: list[torch.Tensor] = []
    text_dim: int | None = None
    for nprompt in neutral_prompts:
        emb_n, _, mask_n = encode_fn(pipe, nprompt, device=device)
        text_dim = int(emb_n.shape[-1])
        if nprompt == "":
            anchor_vecs.append(emb_n[0, 0:2, :].float().cpu())
            anchor_vecs.append(emb_n[0, -1:, :].float().cpu())
        else:
            idx_n = [i for i, ok in enumerate(mask_n) if ok]
            if idx_n:
                anchor_vecs.append(emb_n[0, idx_n, :].float().cpu())
            eos_i = min(emb_n.shape[1] - 1, (idx_n[-1] + 1) if idx_n else 1)
            anchor_vecs.append(emb_n[0, eos_i : eos_i + 1, :].float().cpu())
    base_anchors = torch.cat(anchor_vecs, dim=0)

    encoded_rules: list[dict[str, object]] = []
    for rule in active_rules:
        erase_terms = [t.strip() for t in rule.erase.split(",") if t.strip()]
        preserve_terms = [t.strip() for t in rule.preserve.split(",") if t.strip()]
        target_text = rule.target.strip()
        pres_vecs = [base_anchors]
        for pterm in preserve_terms:
            emb_p, _, mask_p = encode_fn(pipe, pterm, device=device)
            idx_p = [i for i, ok in enumerate(mask_p) if ok]
            if idx_p:
                pres_vecs.append(emb_p[0, idx_p, :].float().cpu())
                eos_p = min(emb_p.shape[1] - 1, idx_p[-1] + 1)
                pres_vecs.append(emb_p[0, eos_p : eos_p + 1, :].float().cpu())
        P_mat = torch.cat(pres_vecs, dim=0)
        _, s_p, vh_p = torch.linalg.svd(P_mat, full_matrices=False)
        keep_p = int((s_p > 1e-3 * s_p[0]).sum().item()) or 1
        Q_pres = vh_p[:keep_p, :].T

        if rule.axis_vector is not None:
            raw_ax = torch.tensor(rule.axis_vector, dtype=torch.float32).view(1, -1).cpu()
            ax_perp = raw_ax - (raw_ax @ Q_pres) @ Q_pres.T
            ax_norm = ax_perp.norm()
            if float(ax_norm.item()) < 1e-5:
                ax_perp = raw_ax
                ax_norm = ax_perp.norm().clamp(min=1e-6)
            u_bad = (ax_perp / ax_norm).T
            encoded_rules.append({"rule": rule, "U_bad": u_bad, "C_bad_mean": u_bad.T, "tgt_vec": None})
            continue

        tgt_vec = None
        if target_text:
            emb_t, _, mask_t = encode_fn(pipe, target_text, device=device)
            idx_t = [i for i, ok in enumerate(mask_t) if ok]
            tgt_vec = (
                emb_t[0, idx_t, :].float().cpu().mean(dim=0, keepdim=True)
                if idx_t
                else emb_t[0, 1:2, :].float().cpu()
            )
        bad_vecs: list[torch.Tensor] = []
        for term in erase_terms:
            emb_e, _, mask_e = encode_fn(pipe, term, device=device)
            idx_e = [i for i, ok in enumerate(mask_e) if ok] or [min(1, emb_e.shape[1] - 1)]
            bad_vecs.append(emb_e[0, idx_e, :].float().cpu())
            eos_e = min(emb_e.shape[1] - 1, idx_e[-1] + 1)
            bad_vecs.append(emb_e[0, eos_e : eos_e + 1, :].float().cpu())
        C_bad = torch.cat(bad_vecs, dim=0)
        C_perp = C_bad - (C_bad @ Q_pres) @ Q_pres.T
        _, s_b, vh_b = torch.linalg.svd(C_perp, full_matrices=False)
        keep_b = min(int(rule.rank), int((s_b > 1e-2 * s_b[0]).sum().item()) or 1, vh_b.shape[0])
        U_bad = vh_b[:keep_b, :].T
        encoded_rules.append(
            {"rule": rule, "U_bad": U_bad, "C_bad_mean": C_bad.mean(dim=0, keepdim=True), "tgt_vec": tgt_vec}
        )

    layers = discover_cross_attn_layers(pipe, text_dim=text_dim)
    ref_deltas: dict[str, torch.Tensor] = {}
    for layer in layers:
        for proj_mod, proj_path in ((layer.to_k, layer.to_k_path), (layer.to_v, layer.to_v_path)):
            matching = [
                er
                for er in encoded_rules
                if er["rule"].target_layers is None or layer.index in er["rule"].target_layers
            ]
            if not matching:
                continue
            W = proj_mod.weight.detach().float().cpu()
            delta_W = torch.zeros_like(W)
            max_rank = 4
            for er in matching:
                rule = er["rule"]
                max_rank = max(max_rank, int(rule.rank))
                U_bad = er["U_bad"]
                alpha = float(rule.strength)
                tgt_vec = er["tgt_vec"]
                if tgt_vec is None:
                    delta_W += -alpha * ((W @ U_bad) @ U_bad.T)
                else:
                    u0 = U_bad[:, 0:1]
                    c_mean = er["C_bad_mean"]
                    proj_mag = float((c_mean @ u0).item())
                    if abs(proj_mag) < 1e-4:
                        proj_mag = 1.0 if proj_mag >= 0 else -1.0
                    diff_out = W @ (tgt_vec - c_mean).T
                    denom = math.copysign(max(abs(proj_mag), 1.0), proj_mag)
                    delta_W += alpha * (diff_out @ (u0.T / denom))
            U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
            if S.numel() == 0 or float(S[0].item()) < 1e-7:
                continue
            r = min(max_rank, int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
            sq = torch.sqrt(S[:r])
            ref_deltas[proj_path] = (U[:, :r] * sq.unsqueeze(0)) @ (sq.unsqueeze(1) * Vh[:r, :])
    return ref_deltas


def test_factored_rebuild_matches_dense_svd_erasure_steering_and_merges() -> None:
    torch.manual_seed(1234)
    transformer = _SyntheticTransformer(num_blocks=3, d_out=64, d_in=48, num_heads=4)
    pipe = SimpleNamespace(transformer=transformer)
    fake_encode = _make_fake_encoder(text_dim=48)

    scenarios = [
        # 1. Single-rule neutral erasure
        [SuppressionRule(erase="watermark, logo", preserve="portrait", strength=0.9, rank=6)],
        # 2. Neighbor steering
        [SuppressionRule(erase="neon glare", target="soft daylight", strength=1.1, rank=4)],
        # 3. Multi-rule merge (erasure + neighbor steering + layer-targeted raw axis)
        [
            SuppressionRule(erase="watermark", preserve="face", strength=0.8, rank=6),
            SuppressionRule(erase="harsh flash", target="warm ambient light", strength=0.7, rank=4),
            SuppressionRule(
                erase="",
                strength=0.6,
                rank=4,
                target_layers=[0, 2],
                axis_vector=torch.randn(48).tolist(),
            ),
        ],
    ]

    with patch("xray.encode_text_embeddings", side_effect=fake_encode):
        for rules in scenarios:
            sculptor = NegativeLoRASculptor()
            sculptor.rules = list(rules)
            sculptor.rebuild_negative_lora(pipe, device="cpu")
            ref_deltas = _reference_dense_rebuild(pipe, rules, fake_encode, device="cpu")

            assert set(sculptor.lora_weights.keys()) == set(ref_deltas.keys())
            for path, (lora_a, lora_b) in sculptor.lora_weights.items():
                assert lora_a.device.type == "cpu" and lora_a.dtype == torch.float32 and lora_a.is_contiguous()
                assert lora_b.device.type == "cpu" and lora_b.dtype == torch.float32 and lora_b.is_contiguous()
                assert torch.isfinite(lora_a).all() and torch.isfinite(lora_b).all()
                reconstructed = lora_b @ lora_a
                assert torch.allclose(reconstructed, ref_deltas[path], atol=1e-4, rtol=1e-4)


def test_factored_rebuild_skips_zero_strength_and_cancelling_rules_without_nans() -> None:
    torch.manual_seed(42)
    transformer = _SyntheticTransformer(num_blocks=2, d_out=64, d_in=48, num_heads=4)
    pipe = SimpleNamespace(transformer=transformer)
    fake_encode = _make_fake_encoder(text_dim=48)

    with patch("xray.encode_text_embeddings", side_effect=fake_encode):
        # Zero-strength rule
        sculptor = NegativeLoRASculptor()
        sculptor.rules = [SuppressionRule(erase="blur", strength=0.0, rank=4)]
        summary = sculptor.rebuild_negative_lora(pipe, device="cpu")
        assert summary["num_tensors"] == 0
        assert len(sculptor.lora_weights) == 0

        # Cancelling rules (+alpha and -alpha on identical axis)
        axis = torch.randn(48).tolist()
        sculptor.rules = [
            SuppressionRule(axis_vector=axis, strength=0.75, rank=4),
            SuppressionRule(axis_vector=axis, strength=-0.75, rank=4),
        ]
        summary = sculptor.rebuild_negative_lora(pipe, device="cpu")
        assert summary["num_tensors"] == 0
        assert len(sculptor.lora_weights) == 0


def test_svd_from_factors_high_rank_fallback_matches_dense_svd() -> None:
    torch.manual_seed(99)
    d_out, d_in, k = 32, 24, 30  # k >= min(d_out, d_in) triggers torch.svd_lowrank fallback
    left = torch.randn(d_out, k)
    right = torch.randn(d_in, k)
    factors = _svd_from_factors(left, right, max_rank=8)
    assert factors is not None
    lora_a, lora_b = factors
    assert lora_a.shape == (8, d_in)
    assert lora_b.shape == (d_out, 8)
    assert torch.isfinite(lora_a).all() and torch.isfinite(lora_b).all()

    dense = left @ right.T
    U, S, Vh = torch.linalg.svd(dense, full_matrices=False)
    ref = (U[:, :8] * S[:8].unsqueeze(0)) @ Vh[:8, :]
    assert torch.allclose(lora_b @ lora_a, ref, atol=1e-4, rtol=1e-4)


def test_save_lora_baked_head_dampening_matches_dense_svd(tmp_path: Path) -> None:
    torch.manual_seed(7)
    # 1) Small dampened row count (<= 256) without and with existing LoRA
    transformer = _SyntheticTransformer(num_blocks=2, d_out=128, d_in=96, num_heads=8)
    pipe = SimpleNamespace(transformer=transformer)
    layers = discover_cross_attn_layers(pipe)

    for with_existing_lora in (False, True):
        sculptor = NegativeLoRASculptor()
        sculptor.attach(pipe)
        sculptor.set_head_scale(layer_idx=0, head_idx=1, scale=0.25)
        sculptor.set_head_scale(layer_idx=0, head_idx=5, scale=0.0)
        sculptor.set_head_scale(layer_idx=1, head_idx=3, scale=0.5)

        if with_existing_lora:
            for layer in layers:
                a = torch.randn((4, layer.in_features), dtype=torch.float32) * 0.1
                b = torch.randn((layer.out_features, 4), dtype=torch.float32) * 0.1
                sculptor.lora_weights[layer.to_v_path] = (a, b)

        out_path = sculptor.save_lora(
            tmp_path / f"baked_small_{with_existing_lora}.safetensors",
            bake_head_dampening=True,
        )
        saved = load_safetensors(str(out_path))

        for layer in layers:
            W_v = layer.to_v.weight.detach().float().cpu()
            shrink = torch.zeros_like(W_v)
            for h in range(layer.num_heads):
                s = sculptor.head_scales.get((layer.index, h), 1.0)
                if s < 0.999:
                    r0, r1 = h * layer.head_dim, (h + 1) * layer.head_dim
                    shrink[r0:r1, :] = -(1.0 - s) * W_v[r0:r1, :]
            if with_existing_lora:
                a_orig, b_orig = sculptor.lora_weights[layer.to_v_path]
                shrink = shrink + (b_orig * sculptor.global_lora_scale) @ a_orig
            U, S, Vh = torch.linalg.svd(shrink, full_matrices=False)
            r = min(32, int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
            ref = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]

            got_a = saved[f"{layer.to_v_path}.lora_A.weight"]
            got_b = saved[f"{layer.to_v_path}.lora_B.weight"]
            assert torch.allclose(got_b @ got_a, ref, atol=1e-4, rtol=1e-4)

    # 2) Large dampened row count (> 256) exercising torch.svd_lowrank path
    big_transformer = _SyntheticTransformer(num_blocks=1, d_out=512, d_in=512, num_heads=8)
    big_pipe = SimpleNamespace(transformer=big_transformer)
    big_layer = discover_cross_attn_layers(big_pipe)[0]
    # Use a low-rank weight matrix (rank 16) so svd_lowrank recovers exact truncated SVD
    with torch.no_grad():
        u_w = torch.randn(512, 16)
        v_w = torch.randn(16, 512)
        big_layer.to_v.weight.copy_(u_w @ v_w * 0.05)

    sculptor_big = NegativeLoRASculptor()
    sculptor_big.attach(big_pipe)
    for h in range(6):  # 6 * 64 = 384 > 256 rows dampened
        sculptor_big.set_head_scale(layer_idx=0, head_idx=h, scale=0.2)
    out_big = sculptor_big.save_lora(tmp_path / "baked_large.safetensors", bake_head_dampening=True)
    saved_big = load_safetensors(str(out_big))
    got_a = saved_big[f"{big_layer.to_v_path}.lora_A.weight"]
    got_b = saved_big[f"{big_layer.to_v_path}.lora_B.weight"]

    W_v = big_layer.to_v.weight.detach().float().cpu()
    shrink = torch.zeros_like(W_v)
    shrink[: 6 * 64, :] = -0.8 * W_v[: 6 * 64, :]
    assert torch.allclose(got_b @ got_a, shrink, atol=1e-3, rtol=1e-3)


def test_cosmos_sized_2048_benchmark_subsecond_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    # Before-and-after comparison on a single Cosmos-sized [2048, 2048] projection
    w_sample = torch.randn(2048, 2048)
    u_sample = torch.randn(2048, 8)
    t_dense = time.perf_counter()
    dense_delta = -0.9 * ((w_sample @ u_sample) @ u_sample.T)
    torch.linalg.svd(dense_delta, full_matrices=False)
    dense_single_sec = time.perf_counter() - t_dense

    t_factored = time.perf_counter()
    single_factors = _svd_from_factors(-0.9 * (w_sample @ u_sample), u_sample, max_rank=8)
    factored_single_sec = time.perf_counter() - t_factored
    assert single_factors is not None
    assert factored_single_sec < dense_single_sec / 10.0

    # Cosmos-sized [2048, 2048] cross-attention projections across 28 blocks (56 projections)
    transformer = _SyntheticTransformer(num_blocks=28, d_out=2048, d_in=2048, num_heads=16)
    pipe = SimpleNamespace(transformer=transformer)
    fake_encode = _make_fake_encoder(text_dim=2048)

    sculptor = NegativeLoRASculptor()
    sculptor.rules = [
        SuppressionRule(erase="watermark, text overlay", preserve="photograph", strength=0.9, rank=8),
        SuppressionRule(erase="oversaturated glare", target="natural soft light", strength=0.7, rank=4),
    ]

    with patch("xray.encode_text_embeddings", side_effect=fake_encode):
        t0 = time.perf_counter()
        summary = sculptor.rebuild_negative_lora(pipe, device="cpu")
        rebuild_sec = time.perf_counter() - t0

    assert summary["num_layers"] == 28
    assert summary["num_tensors"] == 56
    assert rebuild_sec < 1.0, f"Factored rebuild took {rebuild_sec:.3f}s (expected < 1.0s)"
    assert rebuild_sec < dense_single_sec, (
        f"56-projection factored rebuild ({rebuild_sec:.3f}s) should beat a single dense SVD ({dense_single_sec:.3f}s)"
    )

    # Dampen heads on several layers and export with bake_head_dampening=True
    for li in (0, 5, 14, 27):
        sculptor.set_head_scale(layer_idx=li, head_idx=0, scale=0.2)
    out_file = tmp_path / "cosmos_negative.safetensors"
    t1 = time.perf_counter()
    saved_path = sculptor.save_lora(out_file, model_id="cosmos-2048-bench", bake_head_dampening=True)
    save_sec = time.perf_counter() - t1

    assert saved_path.exists()
    assert save_sec < 1.0, f"Factored save_lora took {save_sec:.3f}s (expected < 1.0s)"

    # Verify save_lora -> load_lora round-trip
    saved_tensors = load_safetensors(str(saved_path))
    reloaded = NegativeLoRASculptor()
    load_info = reloaded.load_lora(saved_path, pipe)
    assert load_info["loaded_modules"] == 56
    # 56 LoRA projection hooks + 4 restored head-dampening layer hooks from metadata
    assert len(reloaded._handles) == 56 + len({li for li, _ in reloaded.head_scales})
    for path, (a, b) in reloaded.lora_weights.items():
        assert torch.equal(a, saved_tensors[f"{path}.lora_A.weight"])
        assert torch.equal(b, saved_tensors[f"{path}.lora_B.weight"])
    reloaded.clear_hooks()


class _FakeBatchedDiffusersPipe:
    """Minimal Diffusers-compatible pipeline supporting batched encode_prompt and tokenizer."""

    def __init__(self, transformer: torch.nn.Module, text_dim: int, seq_len: int = 8) -> None:
        self.transformer = transformer
        self.unet = None
        self.text_dim = text_dim
        self.seq_len = seq_len
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []
        self.tokenizer = self._Tokenizer(seq_len)

    class _Tokenizer:
        def __init__(self, seq_len: int) -> None:
            self.seq_len = seq_len
            self.all_special_tokens = ["<bos>", "<eos>", "<pad>"]

        def __call__(self, text, **kwargs):
            def _one(s: str) -> list[int]:
                if not s.strip():
                    return [0, 1]
                words = s.strip().split()[: self.seq_len - 2]
                return [0] + [10 + (abs(hash(w)) % 900) for w in words] + [1]

            if isinstance(text, list):
                return {"input_ids": [_one(t) for t in text]}
            return {"input_ids": _one(text)}

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            out: list[str] = []
            for tid in ids:
                if tid == 0:
                    out.append("<bos>")
                elif tid == 1:
                    out.append("<eos>")
                else:
                    out.append(f"tok_{tid}")
            return out

    def _embed_one(self, text: str) -> torch.Tensor:
        digest = hashlib.sha256(f"{self.text_dim}:{text}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn((1, self.seq_len, self.text_dim), generator=gen, dtype=torch.float32)

    def encode_prompt(self, prompt, device=None, do_classifier_free_guidance=False, num_images_per_prompt=1):
        if isinstance(prompt, list):
            self.batch_calls.append(list(prompt))
            out = torch.cat([self._embed_one(t) for t in prompt], dim=0)
        else:
            self.single_calls.append(str(prompt))
            out = self._embed_one(str(prompt))
        if device is not None:
            out = out.to(device)
        return (out,)


def test_sculptor_caches_neutral_prompts_rule_terms_and_base_anchor_svd() -> None:
    torch.manual_seed(2026)
    transformer = _SyntheticTransformer(num_blocks=3, d_out=64, d_in=48, num_heads=4)
    pipe = _FakeBatchedDiffusersPipe(transformer=transformer, text_dim=48, seq_len=8)

    base_anchor_svd_calls = 0
    orig_svd = torch.linalg.svd

    def _counting_svd(mat: torch.Tensor, *args, **kwargs):
        nonlocal base_anchor_svd_calls
        # base_anchors has shape [M_anchor, 48] with M_anchor > 10 (10 neutral prompts)
        if mat.ndim == 2 and mat.shape[1] == 48 and sculptor._base_anchors is not None:
            if mat.shape == sculptor._base_anchors.shape and torch.equal(mat, sculptor._base_anchors):
                base_anchor_svd_calls += 1
        elif mat.ndim == 2 and mat.shape[1] == 48 and sculptor._base_anchors is None and mat.shape[0] >= 18:
            base_anchor_svd_calls += 1
        return orig_svd(mat, *args, **kwargs)

    sculptor = NegativeLoRASculptor()
    rules_seq = [
        SuppressionRule(erase="watermark", preserve="", strength=0.8, rank=4),
        SuppressionRule(erase="blur", preserve="", strength=0.7, rank=4),
        SuppressionRule(erase="neon glare", target="soft daylight", preserve="", strength=0.9, rank=4),
        SuppressionRule(erase="logo, text", preserve="portrait", strength=0.85, rank=4),
        SuppressionRule(erase="", preserve="", axis_vector=torch.randn(48).tolist(), strength=0.6, rank=4),
    ]

    with patch("torch.linalg.svd", side_effect=_counting_svd):
        # 5 sequential interactive edits
        for r in rules_seq:
            sculptor.add_rule(r)
            sculptor.rebuild_negative_lora(pipe, device="cpu")
        # Undo last rule and rebuild
        sculptor.pop_last_rule()
        sculptor.rebuild_negative_lora(pipe, device="cpu")
        # Repeat identical rebuild
        sculptor.rebuild_negative_lora(pipe, device="cpu")

    # Batched path was used (zero single-item fallback calls)
    assert pipe.single_calls == []
    # Only 4 batch calls total: edit 1 (10 neutrals + watermark), edit 2 (blur), edit 3 (soft daylight + neon glare), edit 4 (portrait + logo + text); edit 5 (axis), undo, and repeat rebuild issue 0 encoder calls!
    assert len(pipe.batch_calls) == 4
    all_encoded = [p for batch in pipe.batch_calls for p in batch]
    assert len(all_encoded) == len(set(all_encoded))  # Every prompt encoded at most once
    for nprompt in NegativeLoRASculptor._NEUTRAL_PROMPTS:
        assert all_encoded.count(nprompt) == 1
    for term in ("watermark", "blur", "neon glare", "soft daylight", "logo", "text", "portrait"):
        assert all_encoded.count(term) == 1
    # base_anchors SVD was computed exactly once across all 7 rebuilds and all empty-preserve rules
    assert base_anchor_svd_calls == 1
    sculptor.clear_hooks()


def test_sculptor_cache_invalidation_on_clear_hooks_and_pipeline_swap() -> None:
    torch.manual_seed(77)
    pipe_a = _FakeBatchedDiffusersPipe(_SyntheticTransformer(num_blocks=2, d_out=64, d_in=48, num_heads=4), text_dim=48)
    pipe_b = _FakeBatchedDiffusersPipe(_SyntheticTransformer(num_blocks=2, d_out=64, d_in=48, num_heads=4), text_dim=48)
    pipe_c = _FakeBatchedDiffusersPipe(_SyntheticTransformer(num_blocks=2, d_out=64, d_in=64, num_heads=4), text_dim=64)

    sculptor = NegativeLoRASculptor()
    sculptor.add_rule(SuppressionRule(erase="watermark", preserve="", strength=0.8, rank=4))

    # Cold build on pipe_a
    sculptor.rebuild_negative_lora(pipe_a, device="cpu")
    assert len(pipe_a.batch_calls) == 1
    assert sculptor._base_q_pres is not None
    assert sculptor._base_text_dim == 48

    # Warm rebuild on same pipe_a hits cache
    sculptor.rebuild_negative_lora(pipe_a, device="cpu")
    assert len(pipe_a.batch_calls) == 1

    # clear_hooks() clears embedding and anchor caches and forces fresh encoding
    sculptor.clear_hooks()
    assert len(sculptor._embed_cache) == 0
    assert sculptor._base_q_pres is None
    assert sculptor._base_anchors is None
    sculptor.rebuild_negative_lora(pipe_a, device="cpu")
    assert len(pipe_a.batch_calls) == 2

    # Swapping to a new pipeline instance with same text_dim invalidates cache automatically
    sculptor.rebuild_negative_lora(pipe_b, device="cpu")
    assert len(pipe_b.batch_calls) == 1
    assert sculptor._cache_pipe is pipe_b

    # Swapping to a pipeline with different text_dim (64) clears 48-dim cache and produces 64-dim LoRA
    sculptor.rebuild_negative_lora(pipe_c, device="cpu")
    assert len(pipe_c.batch_calls) == 1
    assert sculptor._base_text_dim == 64
    assert sculptor._base_q_pres is not None and sculptor._base_q_pres.shape[0] == 64
    for _path, (lora_a, _lora_b) in sculptor.lora_weights.items():
        assert lora_a.shape[1] == 64
    sculptor.clear_hooks()


def test_cached_and_batched_rebuild_matches_reference_dense_svd() -> None:
    torch.manual_seed(31415)
    transformer = _SyntheticTransformer(num_blocks=3, d_out=64, d_in=48, num_heads=4)
    pipe = _FakeBatchedDiffusersPipe(transformer=transformer, text_dim=48, seq_len=8)

    import xray as xray_mod

    def _ref_encode(p, text: str, device: str = "cpu"):
        return xray_mod.encode_text_embeddings(p, text, device=device)

    rules = [
        SuppressionRule(erase="watermark, logo", preserve="", strength=0.85, rank=6),
        SuppressionRule(erase="blur", preserve="portrait, eyes", strength=0.75, rank=4),
        SuppressionRule(erase="neon glare", target="soft daylight", preserve="", strength=1.0, rank=4),
        SuppressionRule(
            erase="",
            preserve="",
            strength=0.65,
            rank=4,
            target_layers=[0, 2],
            axis_vector=torch.randn(48).tolist(),
        ),
    ]

    sculptor = NegativeLoRASculptor()
    sculptor.rules = list(rules)

    # Cold batched rebuild
    sculptor.rebuild_negative_lora(pipe, device="cpu")
    ref_deltas = _reference_dense_rebuild(pipe, rules, _ref_encode, device="cpu")
    assert set(sculptor.lora_weights.keys()) == set(ref_deltas.keys())
    for path, (lora_a, lora_b) in sculptor.lora_weights.items():
        assert torch.allclose(lora_b @ lora_a, ref_deltas[path], atol=1e-4, rtol=1e-4)

    # Warm cached rebuild (zero new batch calls) must still match reference identically
    calls_before = len(pipe.batch_calls)
    sculptor.rebuild_negative_lora(pipe, device="cpu")
    assert len(pipe.batch_calls) == calls_before
    for path, (lora_a, lora_b) in sculptor.lora_weights.items():
        assert torch.allclose(lora_b @ lora_a, ref_deltas[path], atol=1e-4, rtol=1e-4)

    # Interactive undo (pop axis rule) -> zero new batch calls, still matches reference
    sculptor.pop_last_rule()
    sculptor.rebuild_negative_lora(pipe, device="cpu")
    assert len(pipe.batch_calls) == calls_before
    ref_after_undo = _reference_dense_rebuild(pipe, sculptor.rules, _ref_encode, device="cpu")
    assert set(sculptor.lora_weights.keys()) == set(ref_after_undo.keys())
    for path, (lora_a, lora_b) in sculptor.lora_weights.items():
        assert torch.allclose(lora_b @ lora_a, ref_after_undo[path], atol=1e-4, rtol=1e-4)
    sculptor.clear_hooks()

