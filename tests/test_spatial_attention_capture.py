from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from xray import SpatialAttentionCapture


class _DummyCrossAttn(nn.Module):
    def __init__(self, hidden_dim: int = 32, context_dim: int = 16, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(context_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(context_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        _ = self.to_q(x)
        _ = self.to_k(ctx)
        _ = self.to_v(ctx)
        return x


class _DummyDenoiser(nn.Module):
    def __init__(self, num_layers: int = 10, hidden_dim: int = 32, context_dim: int = 16, heads: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [nn.ModuleDict({"attn2": _DummyCrossAttn(hidden_dim, context_dim, heads)}) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk["attn2"](x, ctx)
        return x


def _baseline_cpu_token_maps(
    denoiser: _DummyDenoiser,
    inputs: list[tuple[torch.Tensor, torch.Tensor]],
    prompt: str,
    batch_size: int = 1,
    map_size: int = 16,
) -> list[dict[str, Any]]:
    """Reference implementation matching the original per-step CPU NumPy accumulation."""
    tokens = prompt.split() or ["<empty>"]
    valid_mask = [True] * len(tokens)
    accum: np.ndarray | None = None
    count = 0

    with torch.no_grad():
        for x, ctx in inputs:
            for blk in denoiser.blocks:
                attn = blk["attn2"]
                q_out = attn.to_q(x)
                k_out = attn.to_k(ctx)
                b = q_out.shape[0]
                q_cond = q_out[b - batch_size :] if b >= batch_size else q_out
                k_cond = k_out[b - batch_size :] if b >= batch_size else k_out

                bs, seq_q, _ = q_cond.shape
                seq_k = k_cond.shape[1]
                n_h = attn.heads
                d_h = attn.to_k.out_features // n_h

                qh = q_cond.float().view(bs, seq_q, n_h, d_h).transpose(1, 2)
                kh = k_cond.float().view(bs, seq_k, n_h, d_h).transpose(1, 2)
                logits = torch.matmul(qh, kh.transpose(-1, -2)) * (1.0 / math.sqrt(d_h))
                probs = torch.softmax(logits, dim=-1).mean(dim=1)
                side = round(math.sqrt(seq_q))
                maps = probs.transpose(1, 2).reshape(bs, seq_k, side, side)
                maps = torch.nn.functional.interpolate(
                    maps,
                    size=(map_size, map_size),
                    mode="bilinear",
                    align_corners=False,
                )
                arr = maps.cpu().numpy()
                if accum is None:
                    accum = arr
                elif accum.shape == arr.shape:
                    accum += arr
                count += 1

    assert accum is not None and count > 0
    avg = accum / float(count)
    out: list[dict[str, Any]] = []
    for ti in range(min(avg.shape[1], len(tokens))):
        if not valid_mask[ti]:
            continue
        m = avg[:, ti, :, :]
        normed = np.zeros_like(m, dtype=np.float32)
        for bi in range(m.shape[0]):
            lo = float(m[bi].min())
            hi = float(m[bi].max())
            normed[bi] = (m[bi] - lo) / max(hi - lo, 1e-6)
        out.append({"token": tokens[ti], "token_idx": ti, "maps": normed})
    return out


def test_build_token_maps_matches_cpu_baseline() -> None:
    torch.manual_seed(1234)
    denoiser = _DummyDenoiser(num_layers=10, hidden_dim=32, context_dim=16, heads=4).eval()
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)
    prompt = "golden dragon flying over snowy peaks"

    # CFG doubled batch (batch_size=2 -> 4 total), 8x8 spatial tokens = 64, 12 text tokens
    steps_inputs = [
        (torch.randn(4, 64, 32), torch.randn(4, 12, 16))
        for _ in range(5)
    ]

    expected = _baseline_cpu_token_maps(denoiser, steps_inputs, prompt, batch_size=2, map_size=16)

    with torch.no_grad(), SpatialAttentionCapture(pipe, prompt, batch_size=2, map_size=16) as cap:
        for x, ctx in steps_inputs:
            denoiser(x, ctx)
        assert isinstance(cap._accum, torch.Tensor)
        actual = cap.build_token_maps()

    assert len(actual) == len(expected) == len(prompt.split())
    for act, exp in zip(actual, expected, strict=True):
        assert act["token"] == exp["token"]
        assert act["token_idx"] == exp["token_idx"]
        assert isinstance(act["maps"], np.ndarray)
        assert act["maps"].dtype == np.float32
        assert act["maps"].shape == exp["maps"].shape
        np.testing.assert_allclose(act["maps"], exp["maps"], atol=1e-5, rtol=0.0)


def test_zero_cpu_calls_during_forward_and_single_cpu_call_in_build(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    denoiser = _DummyDenoiser(num_layers=10, hidden_dim=32, context_dim=16, heads=4).eval()
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)
    prompt = "neon cyberpunk city street"

    x = torch.randn(2, 64, 32)
    ctx = torch.randn(2, 8, 16)

    orig_cpu = torch.Tensor.cpu
    cpu_calls = 0

    def tracked_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal cpu_calls
        cpu_calls += 1
        return orig_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", tracked_cpu)

    with torch.no_grad(), SpatialAttentionCapture(pipe, prompt, batch_size=1, map_size=16) as cap:
        for _ in range(30):
            denoiser(x, ctx)
        assert cpu_calls == 0, f"Expected 0 .cpu() calls during denoising, got {cpu_calls}"
        assert cap._count == 300
        token_maps = cap.build_token_maps()
        assert cpu_calls == 1, f"Expected exactly 1 .cpu() call in build_token_maps(), got {cpu_calls}"
        assert len(token_maps) == 4


def test_hook_does_not_retain_autograd_graph() -> None:
    torch.manual_seed(11)
    denoiser = _DummyDenoiser(num_layers=2, hidden_dim=32, context_dim=16, heads=4)
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)

    x = torch.randn(1, 16, 32, requires_grad=True)
    ctx = torch.randn(1, 6, 16, requires_grad=True)

    with SpatialAttentionCapture(pipe, "red apple on table", batch_size=1, map_size=8) as cap:
        denoiser(x, ctx)
        assert cap._accum is not None
        assert not cap._accum.requires_grad
        assert cap._accum.grad_fn is None


def test_mixed_device_accumulation_aligns_to_accumulator_device(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(21)
    denoiser = _DummyDenoiser(num_layers=2, hidden_dim=32, context_dim=16, heads=4).eval()
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)
    prompt = "forest river"

    x = torch.randn(1, 16, 32)
    ctx = torch.randn(1, 4, 16)

    orig_interpolate = torch.nn.functional.interpolate
    call_idx = 0
    to_calls: list[torch.device] = []

    class _ForeignDeviceTensorProxy:
        """Simulates a tensor living on another device (e.g. offloaded layer) without requiring a GPU."""

        def __init__(self, inner: torch.Tensor, fake_device: torch.device) -> None:
            self._inner = inner
            self.device = fake_device
            self.shape = inner.shape

        def detach(self) -> _ForeignDeviceTensorProxy:
            return _ForeignDeviceTensorProxy(self._inner.detach(), self.device)

        def to(self, device: torch.device, *args: Any, **kwargs: Any) -> torch.Tensor:
            to_calls.append(device)
            return self._inner.to(device, *args, **kwargs)

    def wrapped_interpolate(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        res = orig_interpolate(*args, **kwargs)
        call_idx += 1
        if call_idx == 2:
            return _ForeignDeviceTensorProxy(res, torch.device("meta"))
        return res

    expected = _baseline_cpu_token_maps(denoiser, [(x, ctx)], prompt, batch_size=1, map_size=8)
    monkeypatch.setattr(torch.nn.functional, "interpolate", wrapped_interpolate)

    with torch.no_grad(), SpatialAttentionCapture(pipe, prompt, batch_size=1, map_size=8) as cap:
        denoiser(x, ctx)
        assert cap._count == 2
        assert to_calls == [torch.device("cpu")]
        actual = cap.build_token_maps()

    for act, exp in zip(actual, expected, strict=True):
        np.testing.assert_allclose(act["maps"], exp["maps"], atol=1e-5, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA device")
def test_mixed_device_accumulation_real_cuda_and_cpu() -> None:
    torch.manual_seed(23)
    denoiser = _DummyDenoiser(num_layers=2, hidden_dim=32, context_dim=16, heads=4).eval()
    denoiser.blocks[0].to("cuda")
    denoiser.blocks[1].to("cpu")
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)

    x_cuda = torch.randn(1, 16, 32, device="cuda")
    ctx_cuda = torch.randn(1, 4, 16, device="cuda")
    x_cpu = x_cuda.cpu()
    ctx_cpu = ctx_cuda.cpu()

    with torch.no_grad(), SpatialAttentionCapture(pipe, "ocean wave", batch_size=1, map_size=8) as cap:
        denoiser.blocks[0]["attn2"](x_cuda, ctx_cuda)
        denoiser.blocks[1]["attn2"](x_cpu, ctx_cpu)
        assert cap._accum is not None
        assert cap._accum.device.type == "cuda"
        assert cap._count == 2
        maps = cap.build_token_maps()
        assert len(maps) == 2


def test_shape_mismatch_is_ignored_without_corrupting_accumulator() -> None:
    torch.manual_seed(31)
    denoiser = _DummyDenoiser(num_layers=1, hidden_dim=32, context_dim=16, heads=4).eval()
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)
    prompt = "bright sun"

    x1 = torch.randn(1, 16, 32)
    ctx1 = torch.randn(1, 5, 16)
    # Different seq_k (9 instead of 5) -> produces [1, 9, 8, 8] vs [1, 5, 8, 8]
    ctx_mismatch = torch.randn(1, 9, 16)

    with torch.no_grad(), SpatialAttentionCapture(pipe, prompt, batch_size=1, map_size=8) as cap:
        denoiser(x1, ctx1)
        assert cap._accum is not None
        first_snapshot = cap._accum.clone()
        assert cap._count == 1

        denoiser(x1, ctx_mismatch)
        assert cap._count == 1
        assert cap._accum.shape == first_snapshot.shape
        torch.testing.assert_close(cap._accum, first_snapshot)

        maps = cap.build_token_maps()
        assert len(maps) == 2


def test_exception_exit_clears_accumulator_while_normal_exit_preserves_it() -> None:
    torch.manual_seed(41)
    denoiser = _DummyDenoiser(num_layers=2, hidden_dim=32, context_dim=16, heads=4).eval()
    pipe = SimpleNamespace(unet=denoiser, tokenizer=None)
    x = torch.randn(1, 16, 32)
    ctx = torch.randn(1, 4, 16)

    # Normal exit preserves _accum so build_token_maps() works after exiting the context manager
    with torch.no_grad():
        with SpatialAttentionCapture(pipe, "silver moon", batch_size=1, map_size=8) as cap_ok:
            denoiser(x, ctx)
            assert cap_ok._accum is not None
            assert cap_ok._count == 2
        assert cap_ok._accum is not None
        assert cap_ok._count == 2
        assert len(cap_ok.build_token_maps()) == 2
        assert len(cap_ok._handles) == 0

    # Exception inside the context block clears _accum and _count to avoid VRAM retention
    cap_err: SpatialAttentionCapture | None = None
    with (
        pytest.raises(RuntimeError, match="cancelled"),
        SpatialAttentionCapture(pipe, "silver moon", batch_size=1, map_size=8) as cap,
    ):
        cap_err = cap
        denoiser(x, ctx)
        assert cap._accum is not None
        raise RuntimeError("cancelled")

    assert cap_err is not None
    assert cap_err._accum is None
    assert cap_err._count == 0
    assert len(cap_err._handles) == 0
    assert cap_err.build_token_maps() == []
