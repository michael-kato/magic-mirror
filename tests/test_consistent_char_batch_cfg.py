"""
Unit and regression tests for batched CFG with positive-half KV injection
in native_runtime/cosmos_dit.py and native_runtime/consistent_char.py.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from native_runtime.consistent_char import (
    _consistency_to_params,
    _shared_kv_context,
    run_consistent_cosmos_panels,
)
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.sampler import _make_seeded_noise, build_flow_sigmas


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_dit(num_blocks: int = 6, seed: int = 1234) -> CosmosImageDiT:
    torch.manual_seed(seed)
    dit = CosmosImageDiT(
        in_channels=16,
        out_channels=16,
        model_channels=48,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=32,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=True,
        adaln_lora_dim=16,
        adapter_layers=1,
    )
    dit.eval()
    return dit


class _DummyLatentFormat:
    def process_in(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def process_out(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyVAE:
    """Fast deterministic VAE stub that records final decoded latents."""

    def __init__(self) -> None:
        self.decoded_latents: list[torch.Tensor] = []

    def encode(self, img_t: torch.Tensor) -> torch.Tensor:
        b, _, t, h, w = img_t.shape
        lh, lw = h // 8, w // 8
        # Deterministic 16-channel latent derived from image mean
        val = img_t.mean(dim=(1, 2, 3, 4), keepdim=True).expand(b, 16, t, lh, lw)
        return val.contiguous()

    def decode_2d(self, z_2d: torch.Tensor) -> torch.Tensor:
        self.decoded_latents.append(z_2d.detach().cpu().clone())
        b, _, lh, lw = z_2d.shape
        # Map first 3 channels to RGB in [-1, 1]
        rgb = z_2d[:, :3, :, :].clamp(-1.0, 1.0)
        return torch.nn.functional.interpolate(rgb, size=(lh * 8, lw * 8), mode="nearest")


class _CountingDiTWrapper(CosmosImageDiT):
    """Subclass is not needed; instead we wrap dit.forward via a helper."""


class _StubFacade:
    def __init__(
        self,
        dit: CosmosImageDiT,
        *,
        cond_dim: int = 32,
        cond_seq: int = 8,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dit = dit
        self.device = torch.device("cpu")
        self.dtype = dtype
        self.vae = _DummyVAE()
        self.latent_fmt = _DummyLatentFormat()
        self.text_encoder = SimpleNamespace()
        self.tae = None
        self._cond_dim = cond_dim
        self._cond_seq = cond_seq
        self._prompt_cache: dict[str, torch.Tensor] = {}

    def _module_on_gpu(self, _mod: Any) -> bool:
        return False

    def _move_only(self, _which: str) -> None:
        pass

    def encode_prompt_cached(self, text: str) -> torch.Tensor:
        if text not in self._prompt_cache:
            seed = abs(hash(text)) % (2**31 - 1)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            self._prompt_cache[text] = torch.randn(
                (1, self._cond_seq, self._cond_dim), generator=gen, dtype=self.dtype
            )
        return self._prompt_cache[text]


def _run_split_cfg_reference(
    facade: _StubFacade,
    *,
    panel_prompts: list[str],
    character_prompt: str,
    negative_prompt: str,
    seeds: list[int],
    width: int = 256,
    height: int = 256,
    steps: int = 6,
    cfg: float = 4.5,
    consistency: float = 0.65,
    layout_steps: int = 2,
    style: str = "concat_rope",
    position_free: bool | None = None,
    reference_pil: Image.Image | None = None,
    chunk_size: int = 2,
) -> list[torch.Tensor]:
    """Reference implementation of the original split-CFG panel loop."""
    n_panels = len(panel_prompts)
    lh, lw = height // 8, width // 8
    device = facade.device
    dtype = facade.dtype
    sigmas = build_flow_sigmas(steps, shift=3.0, schedule="simple")

    pos_gpu = [facade.encode_prompt_cached(p).to(device=device, dtype=dtype) for p in panel_prompts]
    neg_gpu = facade.encode_prompt_cached(negative_prompt.strip()).to(device=device, dtype=dtype)

    ref_lat_gpu = None
    ref_pos_gpu = None
    ref_noise = None
    if reference_pil is not None:
        arr = (
            np.asarray(
                reference_pil.convert("RGB").resize((width, height), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )
            / 127.5
            - 1.0
        )
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)
        with torch.inference_mode():
            enc = facade.vae.encode(img_t).float()
            ref_lat_gpu = facade.latent_fmt.process_in(enc).to(device=device, dtype=torch.float32)
        ref_pos_gpu = facade.encode_prompt_cached(character_prompt.strip() or panel_prompts[0]).to(
            device=device, dtype=dtype
        )
        ref_noise = _make_seeded_noise((1, 16, 1, lh, lw), [int(seeds[0]) + 9991], offset=0).to(
            device=device, dtype=torch.float32
        )

    xs = [
        _make_seeded_noise((1, 16, 1, lh, lw), [int(seeds[i])], offset=0).to(device=device, dtype=torch.float32)
        for i in range(n_panels)
    ]

    num_blocks = len(facade.dit.blocks)
    if position_free is None:
        position_free = style == "blend"
    start_blk, end_blk, ref_bias, blend_alpha = _consistency_to_params(consistency, num_blocks, style=style)
    polish_cutoff = steps - 2 if (style == "blend" and steps >= 10) else steps

    with torch.inference_mode():
        for g_step in range(steps):
            sigma = float(sigmas[g_step])
            sigma_next = float(sigmas[g_step + 1])
            t_one = torch.full((1,), sigma, device=device, dtype=torch.float32)
            use_share = (consistency > 0.01) and (g_step >= layout_steps) and (g_step < polish_cutoff)
            kv_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            denoised_step: list[torch.Tensor] = [xs[i] for i in range(n_panels)]

            start_panel_idx = 0
            if use_share and ref_lat_gpu is not None and ref_noise is not None and ref_pos_gpu is not None:
                x_ref = sigma * ref_noise + (1.0 - sigma) * ref_lat_gpu
                with _shared_kv_context(
                    facade.dit, "record", kv_bank, start_blk, end_blk,
                    style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                ):
                    _ = facade.dit(x_ref.to(dtype=dtype), t_one, ref_pos_gpu)
                start_panel_idx = 0
            elif use_share:
                with _shared_kv_context(
                    facade.dit, "record", kv_bank, start_blk, end_blk,
                    style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                ):
                    v_pos0 = facade.dit(xs[0].to(dtype=dtype), t_one, pos_gpu[0]).float()
                x0_pos0 = xs[0] - sigma * v_pos0
                if cfg > 1.01:
                    v_neg0 = facade.dit(xs[0].to(dtype=dtype), t_one, neg_gpu).float()
                    x0_neg0 = xs[0] - sigma * v_neg0
                    d0 = x0_neg0 + cfg * (x0_pos0 - x0_neg0)
                else:
                    d0 = x0_pos0
                denoised_step[0] = d0
                start_panel_idx = 1

            rem = list(range(start_panel_idx, n_panels))
            cs = max(1, int(chunk_size))
            for ci in range(0, len(rem), cs):
                idxs = rem[ci : ci + cs]
                bs = len(idxs)
                x_b = torch.cat([xs[k] for k in idxs], dim=0)
                pos_b = torch.cat([pos_gpu[k] for k in idxs], dim=0)
                t_b = torch.full((bs,), sigma, device=device, dtype=torch.float32)

                if use_share and kv_bank:
                    with _shared_kv_context(
                        facade.dit, "inject", kv_bank, start_blk, end_blk,
                        style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                    ):
                        v_pos = facade.dit(x_b.to(dtype=dtype), t_b, pos_b).float()
                else:
                    v_pos = facade.dit(x_b.to(dtype=dtype), t_b, pos_b).float()

                x0_pos = x_b - sigma * v_pos
                if cfg > 1.01:
                    neg_b = neg_gpu.expand(bs, -1, -1)
                    v_neg = facade.dit(x_b.to(dtype=dtype), t_b, neg_b).float()
                    x0_neg = x_b - sigma * v_neg
                    d_b = x0_neg + cfg * (x0_pos - x0_neg)
                else:
                    d_b = x0_pos

                for loc_i, pan_i in enumerate(idxs):
                    denoised_step[pan_i] = d_b[loc_i : loc_i + 1]

            kv_bank.clear()
            for i in range(n_panels):
                if sigma_next <= 1e-6:
                    xs[i] = denoised_step[i]
                else:
                    d = (xs[i] - denoised_step[i]) / max(sigma, 1e-6)
                    xs[i] = xs[i] + d * (sigma_next - sigma)

    return [x_i.squeeze(2).detach().cpu() for x_i in xs]


# ---------------------------------------------------------------------------
# 1. DiTAttention.forward inject_count & record unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "style,position_free",
    [
        ("concat_rope", False),
        ("blend", True),
        ("hybrid", True),
    ],
)
def test_dit_inject_count_positive_half_matches_split_calls(style: str, position_free: bool) -> None:
    """mode='inject' with inject_count=bs matches separate injected pos + uninjected neg calls."""
    dit = _make_tiny_dit(num_blocks=6)
    torch.manual_seed(42)
    bs = 2
    x_ref = torch.randn(1, 16, 1, 8, 8)
    t_one = torch.tensor([0.5], dtype=torch.float32)
    cond_ref = torch.randn(1, 8, 32)

    x_b = torch.randn(bs, 16, 1, 8, 8)
    t_b = torch.full((bs,), 0.5, dtype=torch.float32)
    pos_b = torch.randn(bs, 8, 32)
    neg_b = torch.randn(bs, 8, 32)

    kv_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode():
        # Record reference KV bank on blocks [2, 5)
        with _shared_kv_context(
            dit, "record", kv_bank, 2, 5,
            style=style, position_free=position_free, alpha=0.25, ref_bias=-0.9,
        ):
            _ = dit(x_ref, t_one, cond_ref)

        assert set(kv_bank.keys()) == {2, 3, 4}

        # Split reference: pos with full-batch inject, neg with no inject
        with _shared_kv_context(
            dit, "inject", kv_bank, 2, 5,
            style=style, position_free=position_free, alpha=0.25, ref_bias=-0.9,
        ):
            v_pos_split = dit(x_b, t_b, pos_b)
        v_neg_split = dit(x_b, t_b, neg_b)

        # Batched call with inject_count=bs
        with _shared_kv_context(
            dit, "inject", kv_bank, 2, 5,
            style=style, position_free=position_free, alpha=0.25, ref_bias=-0.9,
            inject_count=bs,
        ):
            v_both = dit(
                torch.cat([x_b, x_b], dim=0),
                torch.cat([t_b, t_b], dim=0),
                torch.cat([pos_b, neg_b], dim=0),
            )
        v_pos_batch, v_neg_batch = v_both.chunk(2, dim=0)

    torch.testing.assert_close(v_pos_batch, v_pos_split, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_neg_batch, v_neg_split, atol=1e-5, rtol=1e-5)


def test_dit_inject_count_edge_cases() -> None:
    """Verify inject_count=None, >= b, and == 0 (never reads k_ref/v_ref)."""
    dit = _make_tiny_dit(num_blocks=6)
    torch.manual_seed(99)
    bs = 2
    x_ref = torch.randn(1, 16, 1, 8, 8)
    t_one = torch.tensor([0.6], dtype=torch.float32)
    cond_ref = torch.randn(1, 8, 32)
    x_b = torch.randn(bs, 16, 1, 8, 8)
    t_b = torch.full((bs,), 0.6, dtype=torch.float32)
    cond_b = torch.randn(bs, 8, 32)

    kv_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode():
        with _shared_kv_context(dit, "record", kv_bank, 1, 4, style="blend", position_free=True, alpha=0.3):
            _ = dit(x_ref, t_one, cond_ref)

        # 1) Legacy caller omitting inject_count key entirely from _shared_kv dict
        for bi in range(1, 4):
            dit.blocks[bi].self_attn._shared_kv = {
                "mode": "inject",
                "block_idx": bi,
                "bank": kv_bank,
                "style": "blend",
                "position_free": True,
                "alpha": 0.3,
                "ref_bias": 0.0,
            }
        try:
            out_legacy = dit(x_b, t_b, cond_b)
        finally:
            for blk in dit.blocks:
                blk.self_attn._shared_kv = None

        # 2) inject_count=None and inject_count >= b must match legacy full-batch inject
        with _shared_kv_context(
            dit, "inject", kv_bank, 1, 4, style="blend", position_free=True, alpha=0.3, inject_count=None
        ):
            out_none = dit(x_b, t_b, cond_b)

        with _shared_kv_context(
            dit, "inject", kv_bank, 1, 4, style="blend", position_free=True, alpha=0.3, inject_count=bs + 5
        ):
            out_ge = dit(x_b, t_b, cond_b)

        torch.testing.assert_close(out_none, out_legacy, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_ge, out_legacy, atol=1e-6, rtol=1e-6)

        # 3) inject_count == 0 must match standard uninjected forward and NEVER read k_ref/v_ref
        class _NoReadBank(dict):
            def __getitem__(self, key: Any) -> Any:
                raise AssertionError(f"bank[{key!r}] must not be read when inject_count == 0")

            def __contains__(self, key: Any) -> bool:
                raise AssertionError(f"{key!r} in bank must not be checked when inject_count == 0")

        no_read_bank = _NoReadBank(kv_bank)
        out_plain = dit(x_b, t_b, cond_b)
        with _shared_kv_context(
            dit, "inject", no_read_bank, 1, 4, style="blend", position_free=True, alpha=0.3, inject_count=0
        ):
            out_zero = dit(x_b, t_b, cond_b)

        torch.testing.assert_close(out_zero, out_plain, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("position_free", [True, False])
def test_dit_record_batch2_records_only_pos_slice_and_matches_split(position_free: bool) -> None:
    """mode='record' on batch-2 [pos, neg] records only slice [:1] and matches separate batch-1 calls."""
    dit = _make_tiny_dit(num_blocks=6)
    torch.manual_seed(77)
    x0 = torch.randn(1, 16, 1, 8, 8)
    t1 = torch.tensor([0.7], dtype=torch.float32)
    t2 = torch.full((2,), 0.7, dtype=torch.float32)
    pos = torch.randn(1, 8, 32)
    neg = torch.randn(1, 8, 32)

    bank_split: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    bank_batch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    with torch.inference_mode():
        # Split calls
        with _shared_kv_context(dit, "record", bank_split, 2, 5, position_free=position_free):
            v_pos_split = dit(x0, t1, pos)
        v_neg_split = dit(x0, t1, neg)

        # Batched [pos, neg] record call
        with _shared_kv_context(dit, "record", bank_batch, 2, 5, position_free=position_free):
            v_both = dit(torch.cat([x0, x0], dim=0), t2, torch.cat([pos, neg], dim=0))
        v_pos_batch, v_neg_batch = v_both.chunk(2, dim=0)

    torch.testing.assert_close(v_pos_batch, v_pos_split, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_neg_batch, v_neg_split, atol=1e-5, rtol=1e-5)

    assert set(bank_batch.keys()) == set(bank_split.keys()) == {2, 3, 4}
    for bid in bank_split:
        k_s, v_s = bank_split[bid]
        k_b, v_b = bank_batch[bid]
        assert k_b.shape[0] == 1 and v_b.shape[0] == 1
        torch.testing.assert_close(k_b, k_s, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v_b, v_s, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Forward-count regression tests on run_consistent_cosmos_panels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_panels,steps,style,use_ref,expected_calls",
    [
        (4, 16, "concat_rope", False, 46),   # down from 92
        (6, 16, "blend", False, 60),         # down from 120
        (6, 40, "blend", False, 156),        # down from 312
        (4, 16, "blend", True, 44),          # down from 76
    ],
)
def test_run_consistent_cosmos_panels_forward_counts(
    n_panels: int,
    steps: int,
    style: str,
    use_ref: bool,
    expected_calls: int,
) -> None:
    """Confirm DiT forward call counts match batched CFG targets across presets."""
    dit = _make_tiny_dit(num_blocks=6)
    facade = _StubFacade(dit)
    call_batches: list[int] = []
    orig_forward = dit.forward

    def counting_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        call_batches.append(int(x.shape[0]))
        return orig_forward(x, *args, **kwargs)

    prompts = [f"panel {i} hero in action" for i in range(n_panels)]
    seeds = [100 + i for i in range(n_panels)]
    ref_pil = Image.new("RGB", (64, 64), (120, 140, 160)) if use_ref else None

    with patch.object(dit, "forward", side_effect=counting_forward):
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=prompts,
            character_prompt="cyberpunk hero",
            negative_prompt="blurry, low quality",
            seeds=seeds,
            width=256,
            height=256,
            steps=steps,
            cfg=4.5,
            consistency=0.65,
            layout_steps=2,
            style=style,
            reference_pil=ref_pil,
            chunk_size=2,
        )

    assert len(pils) == n_panels
    assert len(call_batches) == expected_calls


# ---------------------------------------------------------------------------
# 3. End-to-end numerical parity between batched CFG and split CFG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "style,use_ref",
    [
        ("concat_rope", False),
        ("blend", False),
        ("hybrid", False),
        ("concat_rope", True),
        ("blend", True),
        ("hybrid", True),
    ],
)
def test_run_consistent_cosmos_panels_batched_matches_split_parity(style: str, use_ref: bool) -> None:
    """Batched CFG outputs match split CFG outputs within floating-point tolerance."""
    dit = _make_tiny_dit(num_blocks=6)
    facade_batch = _StubFacade(dit)
    facade_split = _StubFacade(dit)

    prompts = ["panel 0 portrait", "panel 1 running", "panel 2 rooftop", "panel 3 closeup"]
    seeds = [201, 202, 203, 204]
    ref_pil = Image.new("RGB", (64, 64), (80, 110, 190)) if use_ref else None

    kwargs: dict[str, Any] = dict(
        panel_prompts=prompts,
        character_prompt="heroine with silver scarf",
        negative_prompt="bad anatomy",
        seeds=seeds,
        width=256,
        height=256,
        steps=5,
        cfg=4.5,
        consistency=0.65,
        layout_steps=2,
        style=style,
        reference_pil=ref_pil,
        chunk_size=2,
    )

    run_consistent_cosmos_panels(facade_batch, **kwargs)
    ref_lats = _run_split_cfg_reference(facade_split, **kwargs)

    assert len(facade_batch.vae.decoded_latents) == len(ref_lats) == 4
    for i, (batched_lat, split_lat) in enumerate(zip(facade_batch.vae.decoded_latents, ref_lats, strict=True)):
        torch.testing.assert_close(
            batched_lat,
            split_lat,
            atol=1e-4,
            rtol=1e-4,
            msg=f"Mismatch on panel {i} for style={style}, use_ref={use_ref}",
        )


def test_run_consistent_cosmos_panels_low_cfg_keeps_single_branch() -> None:
    """When cfg <= 1.01, keep single-branch forward calls (no CFG doubling)."""
    dit = _make_tiny_dit(num_blocks=6)
    facade = _StubFacade(dit)
    batch_sizes: list[int] = []
    orig_forward = dit.forward

    def spy_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        batch_sizes.append(int(x.shape[0]))
        return orig_forward(x, *args, **kwargs)

    with patch.object(dit, "forward", side_effect=spy_forward):
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=["p0", "p1", "p2", "p3"],
            character_prompt="hero",
            negative_prompt="blurry",
            seeds=[1, 2, 3, 4],
            width=256,
            height=256,
            steps=4,
            cfg=1.0,
            consistency=0.65,
            layout_steps=1,
            style="concat_rope",
            chunk_size=2,
        )

    assert len(pils) == 4
    # Max batch size should never exceed chunk_size=2 (no 2x CFG batching)
    assert max(batch_sizes) == 2
    # Step 0 unshared: 2 chunks -> 2 calls; Steps 1..3 shared: 1 (Panel 0) + 2 chunks = 3 calls/step -> 9 calls; total 11
    assert len(batch_sizes) == 11


# ---------------------------------------------------------------------------
# 4. CUDA OOM fallback regression test
# ---------------------------------------------------------------------------


def test_step_b_cuda_oom_falls_back_cleanly_to_split_cfg() -> None:
    """Simulated torch.cuda.OutOfMemoryError in batched Step B falls back to split pos/neg cleanly."""
    dit = _make_tiny_dit(num_blocks=6)
    facade_baseline = _StubFacade(dit)
    facade_oom = _StubFacade(dit)

    kwargs: dict[str, Any] = dict(
        panel_prompts=["p0", "p1", "p2", "p3"],
        character_prompt="hero",
        negative_prompt="bad",
        seeds=[301, 302, 303, 304],
        width=256,
        height=256,
        steps=4,
        cfg=4.5,
        consistency=0.65,
        layout_steps=1,
        style="concat_rope",
        chunk_size=2,
    )

    # Clean baseline run
    run_consistent_cosmos_panels(facade_baseline, **kwargs)

    # Inject OOM on first unshared batched Step B call (bs=4) and first shared-inject batched Step B call (bs=4)
    oom_triggered = {"unshared": False, "shared": False}
    call_log: list[tuple[int, bool]] = []
    orig_forward = dit.forward

    def oom_forward(x: torch.Tensor, *args: Any, **kwargs_fwd: Any) -> torch.Tensor:
        has_inject = any(
            blk.self_attn._shared_kv is not None and blk.self_attn._shared_kv.get("mode") == "inject"
            for blk in dit.blocks
        )
        b = int(x.shape[0])
        call_log.append((b, has_inject))
        if b == 4 and not has_inject and not oom_triggered["unshared"]:
            oom_triggered["unshared"] = True
            raise torch.cuda.OutOfMemoryError("Simulated OOM on unshared Step B")
        if b == 4 and has_inject and not oom_triggered["shared"]:
            oom_triggered["shared"] = True
            raise torch.cuda.OutOfMemoryError("Simulated OOM on shared Step B")
        return orig_forward(x, *args, **kwargs_fwd)

    with (
        patch.object(dit, "forward", side_effect=oom_forward),
        patch("native_runtime.consistent_char.torch.cuda.empty_cache") as mock_empty_cache,
    ):
        pils = run_consistent_cosmos_panels(facade_oom, **kwargs)

    assert len(pils) == 4
    assert oom_triggered["unshared"] is True
    assert oom_triggered["shared"] is True
    assert mock_empty_cache.call_count == 2

    # Ensure split fallback outputs match the non-OOM batched run
    for i, (oom_lat, base_lat) in enumerate(
        zip(facade_oom.vae.decoded_latents, facade_baseline.vae.decoded_latents, strict=True)
    ):
        torch.testing.assert_close(
            oom_lat,
            base_lat,
            atol=1e-4,
            rtol=1e-4,
            msg=f"OOM fallback output diverged on panel {i}",
        )
