"""Unit and parity tests for the consolidated layered leaf primitive modules."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine
import ext_backend
import model_forensics
import resource_guard
from native_runtime import asset_scan, backend, cosmos_dit, latent_tables, qwen3, safetensors_io, sampler, taew21, tiny_cpu_decode, umt5, wan22_dit, wan22_vae, wan_vae


def _write_raw_safetensors(path: Path, header_obj: Any, *, declared_len: int | None = None, truncate_to: int | None = None) -> None:
    raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    length = len(raw) if declared_len is None else declared_len
    payload = raw if truncate_to is None else raw[:truncate_to]
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", length))
        fh.write(payload)


def test_pure_stdlib_leaf_modules_import_without_torch_or_numpy() -> None:
    """latent_tables, safetensors_io, and asset_scan must import with torch and numpy blocked."""
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['numpy'] = None\n"
        "from native_runtime import latent_tables, safetensors_io, asset_scan\n"
        "assert len(latent_tables.WAN21_LATENT_RGB_16CH) == 16\n"
        "assert len(latent_tables.WAN22_LATENT_RGB_48CH) == 48\n"
        "assert len(latent_tables.LATENT_RGB_SDXL) == 4\n"
        "assert safetensors_io.DEFAULT_MAX_HEADER_BYTES == 64 * 1024 * 1024\n"
        "assert safetensors_io.FORENSICS_MAX_HEADER_BYTES == 128 * 1024 * 1024\n"
        "assert callable(asset_scan.scan_asset_files)\n"
        "assert callable(asset_scan.find_matching_asset)\n"
        "print('LEAF_STDLIB_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LEAF_STDLIB_OK" in proc.stdout


def test_latent_table_reexports_are_canonical() -> None:
    """All consumer modules must re-export the exact tuples from native_runtime.latent_tables."""
    assert tiny_cpu_decode.WAN21_LATENT_RGB_16CH is latent_tables.WAN21_LATENT_RGB_16CH
    assert tiny_cpu_decode.WAN21_LATENT_RGB_BIAS is latent_tables.WAN21_LATENT_RGB_BIAS
    assert tiny_cpu_decode.WAN21_LATENTS_MEAN is latent_tables.WAN21_LATENTS_MEAN
    assert tiny_cpu_decode.WAN21_LATENTS_STD is latent_tables.WAN21_LATENTS_STD
    assert tiny_cpu_decode.WAN22_LATENT_RGB_48CH is latent_tables.WAN22_LATENT_RGB_48CH
    assert tiny_cpu_decode.WAN22_LATENT_RGB_BIAS is latent_tables.WAN22_LATENT_RGB_BIAS
    assert tiny_cpu_decode.WAN22_LATENTS_MEAN is latent_tables.WAN22_LATENTS_MEAN
    assert tiny_cpu_decode.WAN22_LATENTS_STD is latent_tables.WAN22_LATENTS_STD

    assert wan_vae.WAN21_LATENT_RGB_16CH is latent_tables.WAN21_LATENT_RGB_16CH
    assert wan_vae.WAN21_LATENT_RGB_BIAS is latent_tables.WAN21_LATENT_RGB_BIAS
    assert wan_vae.WAN21_LATENTS_MEAN is latent_tables.WAN21_LATENTS_MEAN
    assert wan_vae.WAN21_LATENTS_STD is latent_tables.WAN21_LATENTS_STD

    assert wan22_vae.WAN22_LATENT_RGB_48CH is latent_tables.WAN22_LATENT_RGB_48CH
    assert wan22_vae.WAN22_LATENT_RGB_BIAS is latent_tables.WAN22_LATENT_RGB_BIAS
    assert wan22_vae.WAN22_LATENTS_MEAN is latent_tables.WAN22_LATENTS_MEAN
    assert wan22_vae.WAN22_LATENTS_STD is latent_tables.WAN22_LATENTS_STD

    assert engine.LATENT_RGB_SDXL is latent_tables.LATENT_RGB_SDXL
    assert ext_backend.LATENT_RGB_4CH is latent_tables.LATENT_RGB_SDXL


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_bit_for_bit_parity_and_contracts(dtype: torch.dtype) -> None:
    """All four RMSNorm wrappers must preserve exact state_dict keys, dtypes, grads, attrs, and math."""
    torch.manual_seed(42)
    dim = 32
    x = torch.randn(2, 5, dim, dtype=dtype)
    w_init = torch.randn(dim, dtype=torch.float32)

    # 1. SimpleRMSNorm (cosmos_dit)
    simple = cosmos_dit.SimpleRMSNorm(dim, eps=1e-5)
    assert list(simple.state_dict().keys()) == ["weight"]
    assert simple.weight.dtype == torch.float32
    assert simple.weight.requires_grad is True
    assert simple.eps == 1e-5
    with torch.no_grad():
        simple.weight.copy_(w_init)
    w_ref = simple.weight if simple.weight.dtype == x.dtype else simple.weight.to(dtype=x.dtype)
    ref_simple = F.rms_norm(x, (x.shape[-1],), w_ref, 1e-5)
    assert torch.equal(simple(x), ref_simple)

    # 2. RMSNorm (qwen3)
    qwen_norm = qwen3.RMSNorm(dim, eps=1e-5)
    assert list(qwen_norm.state_dict().keys()) == ["weight"]
    assert qwen_norm.weight.dtype == torch.float32
    assert qwen_norm.weight.requires_grad is True
    assert qwen_norm.eps == 1e-5
    with torch.no_grad():
        qwen_norm.weight.copy_(w_init)
    ref_qwen = F.rms_norm(x.float(), (x.shape[-1],), qwen_norm.weight.float(), 1e-5).to(x.dtype)
    assert torch.equal(qwen_norm(x), ref_qwen)

    # 3. T5LayerNorm (umt5)
    t5_norm = umt5.T5LayerNorm(dim, eps=1e-5)
    assert list(t5_norm.state_dict().keys()) == ["weight"]
    assert t5_norm.weight.dtype == torch.float32
    assert t5_norm.weight.requires_grad is True
    assert t5_norm.variance_epsilon == 1e-5
    assert not hasattr(t5_norm, "eps")
    with torch.no_grad():
        t5_norm.weight.copy_(w_init)
    var = x.float().pow(2).mean(-1, keepdim=True)
    xn = x.float() * torch.rsqrt(var + 1e-5)
    ref_t5 = (t5_norm.weight.to(device=x.device, dtype=torch.float32) * xn).to(x.dtype)
    assert torch.equal(t5_norm(x), ref_t5)

    # 4. WanRMSNorm (wan22_dit)
    wan_norm = wan22_dit.WanRMSNorm(dim, eps=1e-5)
    assert list(wan_norm.state_dict().keys()) == ["weight"]
    assert wan_norm.weight.dtype == torch.bfloat16
    assert wan_norm.weight.requires_grad is False
    assert wan_norm.eps == 1e-5
    with torch.no_grad():
        wan_norm.weight.copy_(w_init.to(torch.bfloat16))
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ref_wan = (xf * inv).to(x.dtype) * wan_norm.weight.to(device=x.device, dtype=x.dtype)
    assert torch.equal(wan_norm(x), ref_wan)


@pytest.mark.parametrize("ndim", [4, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wan_latent_format_bit_for_bit_parity(ndim: int, dtype: torch.dtype) -> None:
    """Wan21LatentFormat and Wan22LatentFormat must match reference mean/std math bit-for-bit."""
    torch.manual_seed(7)
    for fmt_cls, mean_t, std_t, ch in (
        (wan_vae.Wan21LatentFormat, latent_tables.WAN21_LATENTS_MEAN, latent_tables.WAN21_LATENTS_STD, 16),
        (wan22_vae.Wan22LatentFormat, latent_tables.WAN22_LATENTS_MEAN, latent_tables.WAN22_LATENTS_STD, 48),
    ):
        fmt = fmt_cls()
        shape = (2, ch, 4, 4) if ndim == 4 else (2, ch, 3, 4, 4)
        z = torch.randn(shape, dtype=dtype)
        mean = torch.tensor(mean_t, dtype=torch.float32).view(1, ch, 1, 1, 1).to(dtype=dtype)
        std = torch.tensor(std_t, dtype=torch.float32).view(1, ch, 1, 1, 1).to(dtype=dtype)
        if ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        assert torch.equal(fmt.process_in(z), (z - mean) / std)
        assert torch.equal(fmt.process_out(z), z * std + mean)


def test_tensor_to_pil_wrappers_bit_for_bit_parity() -> None:
    """All three tensor-to-PIL wrapper families must match their exact rounding and layout contracts."""
    torch.manual_seed(123)

    # 1. engine._tensor_to_pils: NCHW [0, 1] rounded
    t_nchw = torch.linspace(-0.2, 1.2, 2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    ref_engine = (
        t_nchw.detach().float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    )
    pils_engine = engine._tensor_to_pils(t_nchw)
    assert len(pils_engine) == 2
    for i, pil in enumerate(pils_engine):
        assert np.array_equal(np.asarray(pil), ref_engine[i])

    # 2. ext_backend._ext_image_to_uint8_gpu & _ext_image_to_pils: NHWC [0, 1] rounded (3D, 4D RGBA, 5D)
    for t_nhwc in (
        torch.rand(4, 5, 4, dtype=torch.float32),
        torch.rand(2, 4, 5, 4, dtype=torch.float32),
        torch.rand(2, 3, 4, 5, 3, dtype=torch.float32),
    ):
        t = t_nhwc.detach().float().clamp(0.0, 1.0)
        if t.ndim == 5:
            t = t[:, 0]
        if t.ndim == 3:
            t = t.unsqueeze(0)
        ref_ext = t[..., :3].mul(255.0).round().to(torch.uint8).contiguous()
        u8 = ext_backend._ext_image_to_uint8_gpu(t_nhwc)
        assert torch.equal(u8, ref_ext)
        pils = ext_backend._ext_image_to_pils(t_nhwc)
        assert len(pils) == ref_ext.shape[0]
        for i, pil in enumerate(pils):
            assert np.array_equal(np.asarray(pil), ref_ext[i].cpu().numpy())

    # 3. backend._vae_video_to_pils: NCTHW [-1, 1] truncated (round_values=False)
    # Include half-integer values (e.g. 0.5 / 127.5 - 1.0) to explicitly verify truncation vs rounding.
    dec_vid = torch.tensor(
        [[[[[0.9 / 127.5 - 1.0, 1.9 / 127.5 - 1.0], [-1.5, 1.5]]] * 2] * 3],
        dtype=torch.float32,
    )
    ref_vid = ((dec_vid.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(0, 2, 3, 4, 1).cpu().numpy()
    vids = backend._vae_video_to_pils(dec_vid)
    assert len(vids) == 1 and len(vids[0]) == 2
    for fi in range(2):
        assert np.array_equal(np.asarray(vids[0][fi]), ref_vid[0, fi])

    # 4. backend._vae_tensor_to_uint8_gpu & _vae_tensor_to_pils: NCHW/NCTHW [-1, 1] rounded
    for dec_img in (dec_vid, dec_vid[:, :, 0]):
        img = dec_img[:, :, 0] if dec_img.ndim == 5 else dec_img
        ref_img = img.float().clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        assert torch.equal(backend._vae_tensor_to_uint8_gpu(dec_img), ref_img)
        pils_img = backend._vae_tensor_to_pils(dec_img)
        assert np.array_equal(np.asarray(pils_img[0]), ref_img[0].cpu().numpy())


def test_safetensors_header_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Truncated, zero-length, non-dict, oversized, and pre-filtered headers must behave consistently."""
    # Truncated <8-byte length prefix
    short_prefix = tmp_path / "short_prefix.safetensors"
    short_prefix.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError):
        model_forensics.read_safetensors_header(short_prefix)
    assert backend._read_safetensors_keys(short_prefix) == set()
    assert backend._inspect_safetensors_arch(short_prefix) is None
    assert wan22_dit.detect_wan22_ti2v_arch(short_prefix) is False

    # Zero-length header
    zero_hdr = tmp_path / "zero.safetensors"
    zero_hdr.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError):
        model_forensics.read_safetensors_header(zero_hdr)
    assert backend._read_safetensors_keys(zero_hdr) == set()
    assert backend._inspect_safetensors_arch(zero_hdr) is None
    assert wan22_dit.detect_wan22_ti2v_arch(zero_hdr) is False

    # EOF mid-header truncation
    eof_hdr = tmp_path / "eof.safetensors"
    _write_raw_safetensors(
        eof_hdr,
        {"patch_embedding.weight": {"dtype": "F16", "shape": [16, 48, 1, 2, 2], "data_offsets": [0, 2]}},
        truncate_to=12,
    )
    with pytest.raises(ValueError):
        model_forensics.read_safetensors_header(eof_hdr)
    assert backend._read_safetensors_keys(eof_hdr) == set()
    assert backend._inspect_safetensors_arch(eof_hdr) is None
    assert wan22_dit.detect_wan22_ti2v_arch(eof_hdr) is False

    # Oversized >64 MiB and >128 MiB declared header lengths
    over_64 = tmp_path / "over64.safetensors"
    over_64.write_bytes(struct.pack("<Q", 64 * 1024 * 1024 + 1))
    assert backend._read_safetensors_keys(over_64) == set()
    assert backend._inspect_safetensors_arch(over_64) is None
    assert wan22_dit.detect_wan22_ti2v_arch(over_64) is False

    over_128 = tmp_path / "over128.safetensors"
    over_128.write_bytes(struct.pack("<Q", 128 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="Suspicious safetensors header length"):
        model_forensics.read_safetensors_header(over_128)

    # Valid Wan 2.2 header detected by both backend and wan22_dit
    wan_file = tmp_path / "wan22.safetensors"
    _write_raw_safetensors(
        wan_file,
        {
            "__metadata__": {"modelspec.title": "Wan 2.2"},
            "model.diffusion_model.patch_embedding.weight": {
                "dtype": "BF16",
                "shape": [3072, 48, 1, 2, 2],
                "data_offsets": [0, 4],
            },
        },
    )
    tensors, meta = model_forensics.read_safetensors_header(wan_file)
    assert meta["modelspec.title"] == "Wan 2.2"
    assert safetensors_io.has_wan22_ti2v_patch_embedding(tensors) is True
    assert backend._inspect_safetensors_arch(wan_file) == "wan22_video"
    assert wan22_dit.detect_wan22_ti2v_arch(wan_file) is True

    # Pre-filter skips json.loads when none of required_any_bytes appear
    other_file = tmp_path / "other.safetensors"
    _write_raw_safetensors(other_file, {"foo.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}})
    orig_loads = safetensors_io.json.loads
    calls = 0

    def counting_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_loads(*args, **kwargs)

    monkeypatch.setattr(safetensors_io.json, "loads", counting_loads)
    assert backend._inspect_safetensors_arch(other_file) is None
    assert calls == 0


def test_asset_scan_and_taew21_scanned_files(tmp_path: Path) -> None:
    """asset_scan helpers and find_taew21_path(..., scanned_files=...) must work consistently."""
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    tae = vae_dir / "taew2_1.safetensors"
    light_tae = vae_dir / "lighttaew2.safetensors"
    wan_vae_file = vae_dir / "wan2.2_vae.safetensors"
    tae.write_bytes(b"")
    light_tae.write_bytes(b"")
    wan_vae_file.write_bytes(b"")

    scanned = asset_scan.scan_asset_files([vae_dir], (".safetensors",))
    assert taew21.find_taew21_path([vae_dir]) == str(tae)
    assert taew21.find_taew21_path([], scanned_files=scanned) == str(tae)
    assert taew21.find_taew21_path([], scanned_files=[light_tae, wan_vae_file]) == str(light_tae)
    assert wan22_vae.find_wan22_vae_path([], scanned_files=scanned) == str(wan_vae_file)

    te_dir = tmp_path / "te"
    te_dir.mkdir()
    convrot = te_dir / "umt5_xxl_convrot_fp8.safetensors"
    fp16 = te_dir / "umt5_xxl_fp16.safetensors"
    convrot.write_bytes(b"")
    fp16.write_bytes(b"")
    assert umt5.find_umt5_path([te_dir]) == str(fp16)


def test_shared_unset_and_pil_to_qpixmap_without_circular_imports() -> None:
    """sampler._UNSET must alias resource_guard._UNSET, and brain3d/tabs must import in any order."""
    assert sampler._UnsetType is resource_guard._UnsetType
    assert sampler._UNSET is resource_guard._UNSET

    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    for import_stmt in (
        "import brain3d, tabs.common; assert brain3d._pil_to_qpixmap is tabs.common.pil_to_qpixmap",
        "import tabs, brain3d; assert brain3d._pil_to_qpixmap is tabs.common.pil_to_qpixmap",
        "import tabs.model_viewer_tab, brain3d, tabs.common; assert brain3d._pil_to_qpixmap is tabs.common.pil_to_qpixmap",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", import_stmt + "; print('IMPORT_ORDER_OK')"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "IMPORT_ORDER_OK" in proc.stdout
