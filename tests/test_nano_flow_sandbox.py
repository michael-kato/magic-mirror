"""Tests for zero-dependency (Python 3.12 + Pillow) tiny CPU decode and NanoFlow end-to-end generation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _run_poverty_sandbox_script(script: str) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet with numpy and torch explicitly blocked via sys.modules."""
    preamble = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "sys.modules['torch'] = None\n"
    )
    return subprocess.run(
        [sys.executable, "-c", preamble + script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


def test_tiny_cpu_decode_runs_without_numpy_or_torch() -> None:
    """Tier 1 MicroCPUColorDecoder and TieredTinyCPUDecoder(tier='micro') must work without numpy or torch."""
    script = (
        "from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder, _make_seeded_pure_latent\n"
        "dec = TieredTinyCPUDecoder(tier='micro')\n"
        "assert dec.resident_bytes < 4096\n"
        "z16 = _make_seeded_pure_latent((1, 16, 16, 16), seed=0)\n"
        "pils, tag = dec.decode_final(z16, width=128, height=128)\n"
        "assert tag == 'tiny_cpu_micro'\n"
        "assert len(pils) == 1 and pils[0].size == (128, 128)\n"
        "z48 = _make_seeded_pure_latent((1, 48, 4, 8, 10), seed=1)\n"
        "vids, vtag = dec.decode_video_final(z48, width=160, height=128, target_frames=13)\n"
        "assert vtag == 'tiny_cpu_micro' and len(vids[0]) == 13 and vids[0][0].size == (160, 128)\n"
        "print('POVERTY_DECODE_OK')\n"
    )
    proc = _run_poverty_sandbox_script(script)
    assert "POVERTY_DECODE_OK" in proc.stdout


def test_nano_flow_end_to_end_without_numpy_or_torch(tmp_path: Path) -> None:
    """End-to-end flow-matching image generation + benchmark must run with only Python + Pillow."""
    out_file = tmp_path / "sunset.png"
    script = (
        "from native_runtime.nano_flow import (\n"
        "    NanoFlowPipeline,\n"
        "    encode_rgb_field_to_wan21_latent,\n"
        "    run_sandbox_benchmark,\n"
        ")\n"
        "pipe = NanoFlowPipeline()\n"
        "steps_seen = []\n"
        "res = pipe.generate(\n"
        "    'golden sunset over alpine mountains and calm lake',\n"
        "    negative_prompt='dark monochrome',\n"
        "    width=256,\n"
        "    height=256,\n"
        "    steps=6,\n"
        "    cfg=4.0,\n"
        "    seed=42,\n"
        "    sampler='heun',\n"
        "    on_step=lambda s, tot, sig, lat, prev: steps_seen.append((s, prev.size if prev else None)),\n"
        ")\n"
        "assert res.image.size == (256, 256)\n"
        "assert res.decoder_tag == 'tiny_cpu_micro'\n"
        "assert len(steps_seen) == 6\n"
        "assert res.metrics['non_degenerate'] is True\n"
        f"res.image.save({str(out_file)!r})\n"
        "bench = run_sandbox_benchmark()\n"
        "assert bench['environment']['has_numpy'] is False\n"
        "assert bench['environment']['has_torch'] is False\n"
        "assert bench['end_to_end_256']['fidelity']['non_degenerate'] is True\n"
        "assert bench['end_to_end_512']['fidelity']['non_degenerate'] is True\n"
        "print('POVERTY_E2E_OK')\n"
    )
    proc = _run_poverty_sandbox_script(script)
    assert "POVERTY_E2E_OK" in proc.stdout
    assert out_file.is_file()
    saved = Image.open(out_file)
    assert saved.size == (256, 256)


def test_wan21_pseudoinverse_roundtrip_accuracy() -> None:
    """Encoding RGB -> 16-ch Wan2.1 latent -> MicroCPUColorDecoder must round-trip cleanly."""
    from native_runtime.nano_flow import encode_rgb_field_to_wan21_latent
    from native_runtime.tiny_cpu_decode import MicroCPUColorDecoder

    lat_h, lat_w = 8, 8
    rgb_r = [((x / 7.0) * 1.4 - 0.7) for _y in range(lat_h) for x in range(lat_w)]
    rgb_g = [((y / 7.0) * 1.4 - 0.7) for y in range(lat_h) for _x in range(lat_w)]
    rgb_b = [0.2 for _ in range(lat_h * lat_w)]

    latent = encode_rgb_field_to_wan21_latent(rgb_r, rgb_g, rgb_b, lat_h, lat_w)
    dec = MicroCPUColorDecoder(family="wan21", enhance=False)
    pils = dec.decode_image_pils(latent, width=lat_w, height=lat_h, normalized=True, enhance=False)
    raw = pils[0].tobytes()

    max_err = 0
    for idx in range(lat_h * lat_w):
        exp_r = round((rgb_r[idx] + 1.0) * 127.5)
        exp_g = round((rgb_g[idx] + 1.0) * 127.5)
        exp_b = round((rgb_b[idx] + 1.0) * 127.5)
        max_err = max(
            max_err,
            abs(raw[idx * 3] - exp_r),
            abs(raw[idx * 3 + 1] - exp_g),
            abs(raw[idx * 3 + 2] - exp_b),
        )
    assert max_err <= 1


def test_fbm_grid_2d_parity_and_edge_cases() -> None:
    """_fbm_grid_2d must match _fbm_2d within 1e-12 across offsets, bands, and 1-px dims."""
    from native_runtime.nano_flow import _fbm_2d, _fbm_grid_2d

    cases = [
        # (lat_h, lat_w, sx, sy, seed, octaves, ox, oy, y_start, y_end)
        (32, 32, 4.5, 7.5, 42, 4, 0.0, 0.0, 0, None),
        (24, 36, 6.0, 6.0, 65, 3, 4.1, -1.3, 0, None),
        (32, 32, 10.0, 10.0, 71, 2, 0.0, 0.0, 7, 21),
        (1, 1, 3.5, 3.5, 99, 3, -0.7, -1.3, 0, None),
        (1, 8, 8.0, 16.0, 13, 2, 0.0, 0.0, 0, None),
        (8, 1, 12.0, 18.0, 17, 3, 0.0, 0.0, 2, 6),
    ]
    for lat_h, lat_w, sx, sy, seed, octaves, ox, oy, y_start, y_end in cases:
        grid = _fbm_grid_2d(
            lat_h, lat_w, sx, sy, seed, octaves, ox=ox, oy=oy, y_start=y_start, y_end=y_end
        )
        assert len(grid) == lat_h * lat_w
        y0 = max(0, y_start)
        y1 = min(lat_h, lat_h if y_end is None else y_end)
        inv_w = 1.0 / max(1, lat_w - 1)
        inv_h = 1.0 / max(1, lat_h - 1)
        max_err = 0.0
        for y_idx in range(lat_h):
            v = y_idx * inv_h
            for x_idx in range(lat_w):
                px = y_idx * lat_w + x_idx
                if y0 <= y_idx < y1:
                    u = x_idx * inv_w
                    ref = _fbm_2d(u * sx + ox, v * sy + oy, seed, octaves)
                    max_err = max(max_err, abs(grid[px] - ref))
                else:
                    assert grid[px] == 0.0
        assert max_err < 1e-12

    empty_band = _fbm_grid_2d(8, 8, 4.0, 4.0, 1, 3, y_start=5, y_end=5)
    assert empty_band == [0.0] * 64


def test_prior_latent_fbm_grid_parity_across_archetypes(monkeypatch) -> None:
    """Every _fbm_grid_2d call inside _synthesize_prior_latent must match _fbm_2d within 1e-12."""
    from native_runtime import nano_flow

    orig_grid = nano_flow._fbm_grid_2d
    checked_calls = 0

    def _checked_fbm_grid_2d(
        lat_h: int,
        lat_w: int,
        sx: float,
        sy: float,
        seed: int,
        octaves: int = 4,
        ox: float = 0.0,
        oy: float = 0.0,
        y_start: int = 0,
        y_end: int | None = None,
    ) -> list[float]:
        nonlocal checked_calls
        grid = orig_grid(
            lat_h, lat_w, sx, sy, seed, octaves, ox=ox, oy=oy, y_start=y_start, y_end=y_end
        )
        y0 = max(0, y_start)
        y1 = min(lat_h, lat_h if y_end is None else y_end)
        inv_w = 1.0 / max(1, lat_w - 1)
        inv_h = 1.0 / max(1, lat_h - 1)
        max_err = 0.0
        for y_idx in range(y0, y1):
            v = y_idx * inv_h
            for x_idx in range(lat_w):
                u = x_idx * inv_w
                ref = nano_flow._fbm_2d(u * sx + ox, v * sy + oy, seed, octaves)
                max_err = max(max_err, abs(grid[y_idx * lat_w + x_idx] - ref))
        assert max_err < 1e-12
        checked_calls += 1
        return grid

    monkeypatch.setattr(nano_flow, "_fbm_grid_2d", _checked_fbm_grid_2d)

    enc = nano_flow.NanoPromptEncoder()
    archetype_prompts = [
        ("orb", "glowing crystal sphere"),
        ("space", "deep space nebula planet"),
        ("landscape", "golden sunset over alpine mountains and calm lake"),
        ("seascape", "ocean waves at sunset"),
        ("forest", "misty pine forest cabin"),
        ("desert", "golden sand dunes canyon"),
        ("city", "cyberpunk neon city skyline at night"),
    ]
    for expected_arch, prompt in archetype_prompts:
        cond = enc.encode(prompt, is_negative=False)
        assert cond.archetype == expected_arch
        latent = nano_flow._synthesize_prior_latent(cond, lat_h=16, lat_w=16, seed=42)
        assert latent.shape == (1, 16, 16, 16)

    # orb(1) + space(2) + landscape(4) + seascape(4) + forest(4) + desert(4) + city(2) = 21
    assert checked_calls >= 15


def test_negative_prior_bypass_and_neutral_fast_path(monkeypatch) -> None:
    """cfg=1.0 must skip negative prior synthesis; empty negative prompts must use neutral fast path."""
    from native_runtime import nano_flow

    enc = nano_flow.NanoPromptEncoder()
    empty_neg = enc.encode("", is_negative=True)
    assert empty_neg.archetype == "neutral"
    assert empty_neg.has_clouds is False

    non_empty_neg = enc.encode("dark monochrome", is_negative=True)
    assert non_empty_neg.archetype != "neutral"

    # Neutral fast path must not evaluate any fBm noise
    orig_fbm = nano_flow._fbm_2d
    orig_fbm_grid = nano_flow._fbm_grid_2d
    fbm_calls = 0

    def _counting_fbm(*args, **kwargs):
        nonlocal fbm_calls
        fbm_calls += 1
        return orig_fbm(*args, **kwargs)

    def _counting_fbm_grid(*args, **kwargs):
        nonlocal fbm_calls
        fbm_calls += 1
        return orig_fbm_grid(*args, **kwargs)

    monkeypatch.setattr(nano_flow, "_fbm_2d", _counting_fbm)
    monkeypatch.setattr(nano_flow, "_fbm_grid_2d", _counting_fbm_grid)
    neutral_lat = nano_flow._synthesize_prior_latent(empty_neg, lat_h=16, lat_w=16, seed=7)
    assert neutral_lat.shape == (1, 16, 16, 16)
    assert fbm_calls == 0

    # Track prior synthesis calls through NanoFlowPipeline.generate
    orig_synth = nano_flow._synthesize_prior_latent
    synth_archetypes: list[str] = []

    def _tracking_synth(cond, lat_h, lat_w, seed):
        synth_archetypes.append(cond.archetype)
        return orig_synth(cond, lat_h, lat_w, seed)

    monkeypatch.setattr(nano_flow, "_synthesize_prior_latent", _tracking_synth)

    pipe = nano_flow.NanoFlowPipeline()

    # cfg=1.0 skips negative prior even when negative_prompt is non-empty
    synth_archetypes.clear()
    res_no_cfg = pipe.generate(
        "golden sunset over alpine mountains",
        negative_prompt="dark monochrome",
        width=64,
        height=64,
        steps=2,
        cfg=1.0,
        seed=42,
        sampler="euler",
    )
    assert res_no_cfg.image.size == (64, 64)
    assert synth_archetypes == ["landscape"]

    # cfg=4.0 with empty negative prompt synthesizes neutral negative prior
    synth_archetypes.clear()
    pipe.generate(
        "golden sunset over alpine mountains",
        negative_prompt="",
        width=64,
        height=64,
        steps=2,
        cfg=4.0,
        seed=42,
        sampler="euler",
    )
    assert synth_archetypes == ["landscape", "neutral"]

    # cfg=4.0 with non-empty negative prompt runs full conditioning + prior synthesis
    synth_archetypes.clear()
    pipe.generate(
        "golden sunset over alpine mountains",
        negative_prompt="dark neon city",
        width=64,
        height=64,
        steps=2,
        cfg=4.0,
        seed=42,
        sampler="euler",
    )
    assert synth_archetypes == ["landscape", "city"]


def test_encode_ms_512_improves_over_baseline() -> None:
    """512x512 encode_ms should drop well below the 259.64 ms uncached baseline."""
    from native_runtime.nano_flow import NanoFlowPipeline

    pipe = NanoFlowPipeline()
    res = pipe.generate(
        "golden sunset over alpine mountains and calm lake",
        negative_prompt="",
        width=512,
        height=512,
        steps=1,
        cfg=4.0,
        seed=42,
        sampler="euler",
    )
    assert res.image.size == (512, 512)
    assert res.timings_ms["encode_ms"] < 200.0

