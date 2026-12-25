"""Unit & integration tests for Wan 2.2 Model Viewer, X-Ray, probing, Negative Sculpt, and GGUF forensics."""
from __future__ import annotations

import hashlib
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog
from safetensors.torch import load_file as load_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model_atlas
import model_forensics
import prompt_probe
import reverse_lens
from native_runtime.gguf_loader import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GGUFLinear,
    dequantize_gguf_tensor,
)
from native_runtime.wan22_dit import Wan22TI2VDiT
from native_runtime.wan22_vae import Wan22LatentFormat
from native_runtime.wan_vae import Wan21LatentFormat
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.model_insights import ModelInsightsDrawer
from xray import (
    NegativeLoRASculptor,
    SuppressionRule,
    _get_module_device_and_dtype,
    discover_cross_attn_layers,
    materialize_linear_weight,
    project_text_embeddings_for_cross_attn,
    scan_concept_xray,
)


def _quantize_q8_0(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float32 weight `(out, in)` (in % 32 == 0) into (int8 qweight, fp16 qscale)."""
    out_f, in_f = w.shape
    blocks = w.float().reshape(out_f, in_f // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    scale = (amax / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.clamp(torch.round(blocks / scale.float().unsqueeze(-1)), -127, 127).to(torch.int8)
    return q.reshape(out_f, in_f).contiguous(), scale.contiguous()


def _quantize_q4_0(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float32 weight `(out, in)` (in % 32 == 0) into (uint8 packed qweight, fp16 qscale)."""
    out_f, in_f = w.shape
    n_blk = in_f // 32
    blocks = w.float().reshape(out_f, n_blk, 32)
    amax = blocks.abs().amax(dim=-1)
    scale = (amax / 7.0).clamp(min=1e-6).to(torch.float16)
    q = torch.clamp(torch.round(blocks / scale.float().unsqueeze(-1)), -8, 7).to(torch.int8) + 8
    lo = q[..., :16].to(torch.uint8)
    hi = q[..., 16:].to(torch.uint8)
    packed = (lo | (hi << 4)).reshape(out_f, in_f // 2).contiguous()
    return packed, scale.contiguous()


def _init_wan22_dit(
    *,
    dim: int = 64,
    ffn_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 3,
    text_dim: int = 128,
    quant: str = "q8_0",
    seed: int = 123,
) -> Wan22TI2VDiT:
    g = torch.Generator().manual_seed(seed)
    dit = Wan22TI2VDiT(
        in_channels=48,
        out_channels=48,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        text_dim=text_dim,
        freq_dim=32,
        patch_size=(1, 2, 2),
    ).eval()
    for m in dit.modules():
        if isinstance(m, GGUFLinear):
            w = torch.randn(m.out_features, m.in_features, generator=g, dtype=torch.float32) * 0.08
            if quant == "q8_0" and m.in_features % 32 == 0:
                qw, qs = _quantize_q8_0(w)
                m.set_gguf_weight(qw, qs, GGML_TYPE_Q8_0, torch.float32)
            elif quant == "q4_0" and m.in_features % 32 == 0:
                qw, qs = _quantize_q4_0(w)
                m.set_gguf_weight(qw, qs, GGML_TYPE_Q4_0, torch.float32)
            else:
                m.set_gguf_weight(w, None, GGML_TYPE_F32, torch.float32)
            if m.bias is not None:
                b = torch.randn(m.out_features, generator=g, dtype=torch.float32) * 0.01
                m.set_bias(b, torch.float32)
    return dit


class _FakeUMT5Encoder:
    def __init__(self, text_dim: int = 128) -> None:
        self.text_dim = text_dim

    def encode_prompt(
        self,
        text: str,
        max_len: int = 64,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        words = [w for w in text.strip().split() if w]
        out = torch.zeros((1, max_len, self.text_dim), dtype=torch.float32)
        if not words:
            seed = int(hashlib.sha1(b"<empty>").hexdigest()[:8], 16) % (2**31 - 1)
            g = torch.Generator().manual_seed(seed)
            out[0, 0] = torch.randn(self.text_dim, generator=g) * 0.1
        else:
            for idx, w in enumerate(words[: max_len - 1]):
                seed = int(hashlib.sha1(w.lower().encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                g = torch.Generator().manual_seed(seed)
                out[0, idx] = torch.randn(self.text_dim, generator=g)
        return out.to(device=device, dtype=dtype)


class _FakeWan22Pipe:
    def __init__(self, dit: Wan22TI2VDiT, text_dim: int = 128) -> None:
        self.dit = dit
        self.transformer = dit
        self.unet = None
        self.text_encoder = _FakeUMT5Encoder(text_dim=text_dim)
        self.tokenizer = None
        self.is_native_local = True
        self.is_video_model = True
        self.is_wan22_video = True
        self.latent_fmt = Wan22LatentFormat()
        self.latent_channels = 48
        self.vae_spatial_ratio = 16
        self.tae = None
        self.vae = None
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def encode_prompt(self, prompt: str, device: Any = None, **_kwargs: Any) -> tuple[torch.Tensor]:
        ctx = self.text_encoder.encode_prompt(prompt, max_len=16, device="cpu", dtype=self.dtype)
        return (ctx.to(device) if device is not None else ctx,)

    def encode_prompt_cached(self, prompt: str) -> torch.Tensor:
        return self.text_encoder.encode_prompt(prompt, max_len=16, device="cpu", dtype=self.dtype)

    def _module_on_gpu(self, _mod: Any) -> bool:
        return False

    def _move_only(self, _active: str) -> None:
        return None


def _write_minimal_gguf(
    path: Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> None:
    """Write a header-valid GGUF v3 file with zero-length dummy payload for header-only forensics tests."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    def w_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    for k, v in metadata.items():
        w_str(k)
        if isinstance(v, str):
            buf.extend(struct.pack("<I", 8))
            w_str(v)
        elif isinstance(v, int):
            buf.extend(struct.pack("<II", 4, v))
        else:
            raise TypeError(type(v))

    offset = 0
    for name, pt_shape, qtype in tensors:
        w_str(name)
        gguf_dims = tuple(reversed(pt_shape))
        buf.extend(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, offset))
        offset += 64

    rem = len(buf) % 32
    if rem:
        buf.extend(b"\x00" * (32 - rem))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_gguf_linear_materialize_weight_and_device_dtype() -> None:
    g = torch.Generator().manual_seed(7)
    w = torch.randn(16, 64, generator=g, dtype=torch.float32) * 0.4

    # Q8_0 without bias -> no parameters, only qweight/qscale buffers
    lin_q8 = GGUFLinear(64, 16, bias=False)
    qw8, qs8 = _quantize_q8_0(w)
    lin_q8.set_gguf_weight(qw8, qs8, GGML_TYPE_Q8_0, torch.float32)
    assert lin_q8.weight is None
    assert list(lin_q8.parameters()) == []

    dev, dt = _get_module_device_and_dtype(lin_q8)
    assert dev == torch.device("cpu")
    assert dt.is_floating_point

    mat8 = materialize_linear_weight(lin_q8, device="cpu", dtype=torch.float32)
    ref8 = dequantize_gguf_tensor(qw8, qs8, GGML_TYPE_Q8_0, dtype=torch.float32)
    assert mat8.shape == (16, 64)
    assert torch.allclose(mat8, ref8, atol=1e-6)

    # Q4_0 without bias
    lin_q4 = GGUFLinear(64, 16, bias=False)
    qw4, qs4 = _quantize_q4_0(w)
    lin_q4.set_gguf_weight(qw4, qs4, GGML_TYPE_Q4_0, torch.float32)
    mat4 = lin_q4.materialize_weight(device="cpu", dtype=torch.float32)
    ref4 = dequantize_gguf_tensor(qw4, qs4, GGML_TYPE_Q4_0, dtype=torch.float32)
    assert mat4.shape == (16, 64)
    assert torch.allclose(mat4, ref4, atol=1e-6)


def test_discover_all_30_wan22_cross_attn_blocks_at_3072_dim() -> None:
    # Build lightweight 30-block Wan22TI2VDiT on meta device to verify full 30-block 3072-dim discovery fast
    with torch.device("meta"):
        dit = Wan22TI2VDiT(
            in_channels=48,
            out_channels=48,
            dim=3072,
            ffn_dim=14336,
            num_heads=24,
            num_layers=30,
            text_dim=4096,
            freq_dim=256,
            patch_size=(1, 2, 2),
        )
    pipe = SimpleNamespace(transformer=dit)

    layers = discover_cross_attn_layers(pipe)
    assert len(layers) == 30
    assert all(l.in_features == 3072 for l in layers)
    assert all(l.out_features == 3072 for l in layers)
    assert all(l.num_heads == 24 for l in layers)
    assert all(l.head_dim == 128 for l in layers)
    assert all(l.to_q is not None for l in layers)
    assert layers[0].to_k_path == "blocks.0.cross_attn.k"
    assert layers[0].to_v_path == "blocks.0.cross_attn.v"
    assert layers[29].to_k_path == "blocks.29.cross_attn.k"

    # Filtered discovery with projected 3072-dim width also returns all 30 blocks
    assert len(discover_cross_attn_layers(pipe, text_dim=3072)) == 30
    # Unprojected 4096-dim width does NOT falsely match 3072-dim cross_attn blocks
    assert len(discover_cross_attn_layers(pipe, text_dim=4096)) == 0


@pytest.mark.parametrize("quant", ["q8_0", "q4_0"])
def test_wan22_xray_dictionary_probing_and_sculptor_end_to_end(quant: str, tmp_path: Path) -> None:
    reverse_lens._LENS_CACHE.clear()
    prompt_probe._PROBE_CACHE.clear()

    dit = _init_wan22_dit(dim=64, ffn_dim=128, num_heads=4, num_layers=3, text_dim=128, quant=quant)
    pipe = _FakeWan22Pipe(dit, text_dim=128)

    # 1. Text projection maps 128 -> 64 cleanly
    raw_emb = torch.randn(1, 4, 128)
    proj_emb = project_text_embeddings_for_cross_attn(pipe, raw_emb)
    assert proj_emb.shape == (1, 4, 64)

    # 2. 2D X-Ray scores all 3 WanCrossAttention blocks
    xray_res = scan_concept_xray(pipe, "cinematic lighting", baseline_word="", device="cpu")
    assert len(xray_res.layer_names) == 3
    assert xray_res.layer_heads == [4, 4, 4]
    assert xray_res.scores_norm.shape == (3, 4)
    assert np.isfinite(xray_res.scores_norm).all()

    # 3. Model Dictionary (reverse_lens) decodes all 3 layers & 12 heads
    dict_res = reverse_lens.decode_model_dictionary(
        pipe,
        model_key=f"wan22_test_{quant}",
        mode="concept_atlas",
        top_axes=2,
        top_words=4,
        device="cpu",
    )
    assert dict_res.text_dim == 64
    assert len(dict_res.layer_names) == 3
    assert len(dict_res.entries) == 12

    # 4. Model Insights live probing scores layers and profiles per-block weight energy
    probe_rep = prompt_probe.probe_model_text_activations(
        pipe,
        model_id="Wan2.2-TI2V-5B-Q8_0.gguf",
        family="wan22_video",
        use_cache=False,
    )
    assert probe_rep.num_layers_probed == 3
    assert len(probe_rep.style_scores) > 0
    assert probe_rep.forensics is not None
    assert len(probe_rep.forensics.block_stats) == 3

    # 5. Negative Sculpt builds LoRA on quantized GGUFLinear, attaches, modifies forward output, and saves baked LoRA
    sculptor = NegativeLoRASculptor()
    sculptor.rules = [SuppressionRule(erase="blurry, watermark", strength=0.8, rank=4)]
    build_info = sculptor.rebuild_negative_lora(pipe, device="cpu")
    assert build_info["num_layers"] == 3
    assert build_info["num_tensors"] == 6  # 3 layers x (k, v)
    assert len(sculptor._handles) == 6

    x_lat = torch.randn(1, 48, 1, 4, 4, dtype=torch.float32)
    t = torch.tensor([500.0])
    ctx_4096 = torch.randn(1, 6, 128, dtype=torch.float32)
    with torch.inference_mode():
        out_sculpted = dit(x_lat, t, ctx_4096)
    sculptor.lora_enabled = False
    sculptor.attach(pipe)
    with torch.inference_mode():
        out_base = dit(x_lat, t, ctx_4096)
    assert not torch.allclose(out_sculpted, out_base)

    # Baking head dampening into saved .safetensors also dequantizes cleanly
    sculptor.lora_enabled = True
    sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.25)
    sculptor.attach(pipe)
    saved_path = sculptor.save_lora(tmp_path / f"wan22_{quant}_neg.safetensors", bake_head_dampening=True)
    saved = load_safetensors(str(saved_path))
    assert "blocks.0.cross_attn.k.lora_A.weight" in saved
    assert "blocks.1.cross_attn.v.lora_B.weight" in saved


def test_model_atlas_resolve_native_wan22_glimpse_and_crisp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    dit = _init_wan22_dit(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=128, quant="q8_0")
    pipe = _FakeWan22Pipe(dit, text_dim=128)

    observed_dit_inputs: list[tuple[tuple[int, ...], list[float]]] = []
    orig_forward = dit.forward

    def _spy_forward(x_lat: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        observed_dit_inputs.append((tuple(x_lat.shape), timesteps.detach().cpu().tolist()))
        return orig_forward(x_lat, timesteps, context)

    dit.forward = _spy_forward  # type: ignore[method-assign]

    decoded_shapes: list[tuple[int, ...]] = []

    class _FakeWan22VAE:
        patch_size = 2

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            decoded_shapes.append(tuple(z.shape))
            b, _c, t_lat, lh, lw = z.shape
            return torch.zeros((b, 3, t_lat, lh * 16, lw * 16), dtype=torch.float32)

    pipe.vae = _FakeWan22VAE()
    assert not hasattr(pipe.vae, "decode_2d")

    resolver = model_atlas.SnippetResolver()
    fake_engine = SimpleNamespace(pipe=pipe, model_id="wan22_snippet_test")

    for tier in ("glimpse", "crisp"):
        res = resolver.resolve_items(
            engine=fake_engine,
            items=[{"key": f"sunset_{tier}", "prompt": "golden sunset over ocean"}],
            tier=tier,
        )
        assert len(res) == 1
        key, out_tier, img = res[0]
        assert key == f"sunset_{tier}"
        assert out_tier == tier
        assert isinstance(img, Image.Image)
        assert img.size == (256, 256)
        assert img.mode == "RGB"

    # Verify 48-channel 16x16 latents (256 // 16) and sigma * 1000.0 timesteps
    assert len(observed_dit_inputs) >= 8  # 2 glimpse + 6 crisp (x2 CFG)
    for shape, t_vals in observed_dit_inputs:
        assert shape == (1, 48, 1, 16, 16)
        assert all(0.0 < tv <= 1000.0 for tv in t_vals)
    # First glimpse step has sigma=1.0 -> t=1000.0
    assert observed_dit_inputs[0][1][0] == pytest.approx(1000.0)
    assert decoded_shapes == [(1, 48, 1, 16, 16), (1, 48, 1, 16, 16)]


def test_model_atlas_resolve_native_preserves_16ch_decode_2d_for_cosmos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets_cosmos")

    seen_shapes: list[tuple[int, ...]] = []
    decode_2d_shapes: list[tuple[int, ...]] = []

    class _FakeCosmosDiT:
        def __call__(self, x: torch.Tensor, t: torch.Tensor, _c: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(x.shape))
            assert float(t.max()) <= 1.0 + 1e-5
            return torch.zeros_like(x)

    class _FakeWanVAE:
        def decode_2d(self, z2d: torch.Tensor) -> torch.Tensor:
            decode_2d_shapes.append(tuple(z2d.shape))
            b, _c, lh, lw = z2d.shape
            return torch.zeros((b, 3, lh * 8, lw * 8), dtype=torch.float32)

    facade = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        is_native_local=True,
        is_video_model=False,
        is_wan22_video=False,
        latent_channels=16,
        vae_spatial_ratio=8,
        latent_fmt=Wan21LatentFormat(),
        dit=_FakeCosmosDiT(),
        vae=_FakeWanVAE(),
        tae=None,
        text_encoder=None,
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 16), dtype=torch.float32),
        _module_on_gpu=lambda _m: False,
        _move_only=lambda _a: None,
    )

    resolver = model_atlas.SnippetResolver()
    fake_engine = SimpleNamespace(pipe=facade, model_id="cosmos_16ch_test")
    res = resolver.resolve_items(
        engine=fake_engine,
        items=[{"key": "forest", "prompt": "misty pine forest"}],
        tier="crisp",
    )
    assert len(res) == 1
    assert res[0][2].size == (256, 256)
    assert all(s == (1, 16, 1, 32, 32) for s in seen_shapes)
    assert decode_2d_shapes == [(1, 16, 32, 32)]


@pytest.mark.parametrize("qtype,expected_quant", [(GGML_TYPE_Q8_0, "GGUF Q8_0"), (GGML_TYPE_Q4_0, "GGUF Q4_0")])
def test_inspect_checkpoint_gguf_wan22_zero_vram(tmp_path: Path, qtype: int, expected_quant: str) -> None:
    gguf_path = tmp_path / f"Wan2.2-TI2V-5B-{expected_quant.split()[-1]}.gguf"
    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("patch_embedding.weight", (3072, 48, 1, 2, 2), GGML_TYPE_F16),
        ("text_embedding.0.weight", (3072, 4096), qtype),
        ("text_embedding.2.weight", (3072, 3072), qtype),
    ]
    for bi in range(30):
        tensors.append((f"blocks.{bi}.cross_attn.k.weight", (3072, 3072), qtype))
        tensors.append((f"blocks.{bi}.cross_attn.v.weight", (3072, 3072), qtype))
        tensors.append((f"blocks.{bi}.cross_attn.k.bias", (3072,), GGML_TYPE_F16))

    _write_minimal_gguf(
        gguf_path,
        {"general.architecture": "wan", "general.name": "Wan2.2-TI2V-5B"},
        tensors,
    )

    rep = model_forensics.inspect_checkpoint(gguf_path, profile_weights=False)
    assert rep.family == "wan"
    assert "Wan 2.2" in rep.arch
    assert rep.num_blocks == 30
    assert rep.hidden_dim == 3072
    assert rep.quantization == expected_quant
    assert rep.resolution_multiple == 32
    assert "UMT5-XXL" in rep.clip_skip_advice

    txt = rep.format_report()
    assert "Hidden dim: 3072" in txt
    assert "Blocks: 30" in txt
    assert expected_quant in txt


def test_model_insights_drawer_supports_gguf_and_renders_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)

    gguf_path = tmp_path / "Wan2.2-TI2V-5B-Q8_0.gguf"
    tensors = [("patch_embedding.weight", (3072, 48, 1, 2, 2), GGML_TYPE_F16)] + [
        (f"blocks.{bi}.cross_attn.k.weight", (3072, 3072), GGML_TYPE_Q8_0) for bi in range(30)
    ]
    _write_minimal_gguf(gguf_path, {"general.architecture": "wan", "general.name": "Wan2.2-TI2V-5B"}, tensors)

    drawer = ModelInsightsDrawer()
    drawer.resize(460, 620)
    assert drawer.btn_inspect_file.text() == "Inspect Checkpoint..."

    captured_filters: list[str] = []

    def _fake_open(_parent: Any, _title: str, _dir: str, flt: str) -> tuple[str, str]:
        captured_filters.append(flt)
        return str(gguf_path), flt

    monkeypatch.setattr(QFileDialog, "getOpenFileName", _fake_open)
    drawer._on_inspect_safetensors()

    assert len(captured_filters) == 1
    assert "*.safetensors" in captured_filters[0]
    assert "*.gguf" in captured_filters[0]

    report_text = drawer.txt_report.toPlainText()
    assert "Wan 2.2 TI2V-5B" in report_text
    assert "Blocks: 30" in report_text
    assert "Hidden dim: 3072" in report_text
    assert "GGUF Q8_0" in report_text
    assert drawer.lbl_meta_cfg.text() == "4.0–6.0"
    assert drawer.lbl_meta_clip.text() == "Off"

    drawer.close()
