"""Tests for zero-dependency (Python 3.12 + Pillow) tiny CPU decode and NanoFlow end-to-end generation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _reference_scalar_predict_velocity(
    model: object,
    latent_x: object,
    sigma: float,
    prior_x0: object,
    cond: object,
) -> list[float]:
    """Reference scalar implementation of NanoFlowModel.predict_velocity."""
    _, channels, lat_h, lat_w = latent_x.shape  # type: ignore[attr-defined]
    plane_size = lat_h * lat_w
    inv_sigma = 1.0 / max(1e-4, float(sigma))
    scales, gates = model._timestep_adaln(sigma, cond.embedding)  # type: ignore[attr-defined]

    x_data = latent_x.data  # type: ignore[attr-defined]
    x0_data = prior_x0.data  # type: ignore[attr-defined]
    vel_data = [0.0] * (channels * plane_size)

    for ch in range(channels):
        offset = ch * plane_size
        ch_scale = scales[ch]
        ch_gate = gates[ch]

        for y_idx in range(lat_h):
            row = offset + y_idx * lat_w
            row_up = offset + (y_idx - 1 if y_idx > 0 else 0) * lat_w
            row_dn = offset + (y_idx + 1 if y_idx + 1 < lat_h else lat_h - 1) * lat_w

            for x_idx in range(lat_w):
                idx = row + x_idx
                x_val = x_data[idx]
                base_v = (x_val - x0_data[idx]) * inv_sigma

                left_val = x_data[row + (x_idx - 1 if x_idx > 0 else 0)]
                right_val = x_data[row + (x_idx + 1 if x_idx + 1 < lat_w else lat_w - 1)]
                up_val = x_data[row_up + x_idx]
                dn_val = x_data[row_dn + x_idx]
                local_avg = (left_val + right_val + up_val + dn_val + 4.0 * x_val) * 0.125
                residual = (x_val - local_avg) * ch_gate

                vel_data[idx] = base_v * ch_scale + residual

    return vel_data


def _reference_scalar_sample(
    pipe: object,
    prompt: str,
    *,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    sampler: str,
    shift: float = 3.0,
) -> list[float]:
    """Reference scalar denoising loop matching the pre-fusion NanoFlowPipeline."""
    import array
    from native_runtime.nano_flow import (
        NanoTensor,
        _synthesize_prior_latent,
        build_flow_sigmas_pure,
    )

    out_w = max(64, (int(width) // 8) * 8)
    out_h = max(64, (int(height) // 8) * 8)
    lat_w = out_w // 8
    lat_h = out_h // 8
    num_steps = max(1, int(steps))
    cfg_scale = max(1.0, float(cfg))
    sampler_key = str(sampler or "heun").strip().lower()

    cond_pos = pipe.encoder.encode(prompt, is_negative=False)  # type: ignore[attr-defined]
    cond_neg = pipe.encoder.encode(negative_prompt, is_negative=True)  # type: ignore[attr-defined]
    prior_pos = _synthesize_prior_latent(cond_pos, lat_h, lat_w, seed=seed)
    prior_neg = _synthesize_prior_latent(cond_neg, lat_h, lat_w, seed=seed + 1337)

    schedule = "karras" if sampler_key == "dpmpp_2m" else "simple"
    sigmas = build_flow_sigmas_pure(num_steps, shift=shift, schedule=schedule)
    x_lat = NanoTensor.randn((1, 16, lat_h, lat_w), seed=seed)

    sigma0 = sigmas[0]
    if sigma0 < 0.999:
        for idx in range(x_lat.numel):
            x_lat.data[idx] *= sigma0

    eff_cfg = 1.0 + min(2.5, (cfg_scale - 1.0) * 0.25)

    for step_idx in range(num_steps):
        sig = sigmas[step_idx]
        sig_next = sigmas[step_idx + 1]
        dt = sig_next - sig

        v_pos = _reference_scalar_predict_velocity(pipe.model, x_lat, sig, prior_pos, cond_pos)  # type: ignore[attr-defined]
        if eff_cfg > 1.001:
            v_neg = _reference_scalar_predict_velocity(pipe.model, x_lat, sig, prior_neg, cond_neg)  # type: ignore[attr-defined]
            v_cfg = [vn + eff_cfg * (vp - vn) for vp, vn in zip(v_pos, v_neg, strict=True)]
        else:
            v_cfg = v_pos

        if sampler_key == "heun" and sig_next > 1e-4:
            x_pred = NanoTensor(
                x_lat.shape,
                array.array("f", (x_lat.data[i] + dt * v_cfg[i] for i in range(x_lat.numel))),
            )
            v_pos_next = _reference_scalar_predict_velocity(pipe.model, x_pred, sig_next, prior_pos, cond_pos)  # type: ignore[attr-defined]
            if eff_cfg > 1.001:
                v_neg_next = _reference_scalar_predict_velocity(pipe.model, x_pred, sig_next, prior_neg, cond_neg)  # type: ignore[attr-defined]
                for i in range(x_lat.numel):
                    v2 = v_neg_next[i] + eff_cfg * (v_pos_next[i] - v_neg_next[i])
                    x_lat.data[i] += 0.5 * dt * (v_cfg[i] + v2)
            else:
                for i in range(x_lat.numel):
                    x_lat.data[i] += 0.5 * dt * (v_cfg[i] + v_pos_next[i])
        else:
            for i in range(x_lat.numel):
                x_lat.data[i] += dt * v_cfg[i]

    return list(x_lat.data)


def test_fused_pillow_plane_sampler_matches_scalar_reference() -> None:
    """Fused Pillow 'F'-plane sampler must match scalar reference within 1e-4 across samplers & CFG."""
    from native_runtime.nano_flow import NanoFlowPipeline, NanoTensor, _synthesize_prior_latent

    pipe = NanoFlowPipeline()
    prompt = "golden sunset over alpine mountains and calm lake"
    negative_prompt = "dark monochrome blur"

    # Direct predict_velocity parity
    cond = pipe.encoder.encode(prompt, is_negative=False)
    x_lat = NanoTensor.randn((1, 16, 16, 16), seed=11)
    prior = _synthesize_prior_latent(cond, 16, 16, seed=11)
    got_vel = pipe.model.predict_velocity(x_lat, 0.72, prior, cond)
    ref_vel = _reference_scalar_predict_velocity(pipe.model, x_lat, 0.72, prior, cond)
    max_vel_err = max(abs(a - b) for a, b in zip(got_vel.data, ref_vel, strict=True))
    assert max_vel_err <= 1e-4, f"predict_velocity max_abs_err={max_vel_err}"

    # Full denoising loop parity across heun, euler, dpmpp_2m with cfg=4.5 and cfg=1.0
    for sampler in ("heun", "euler", "dpmpp_2m"):
        for cfg in (4.5, 1.0):
            res = pipe.generate(
                prompt,
                negative_prompt=negative_prompt,
                width=128,
                height=128,
                steps=6,
                cfg=cfg,
                seed=19,
                sampler=sampler,
            )
            ref_latent = _reference_scalar_sample(
                pipe,
                prompt,
                negative_prompt=negative_prompt,
                width=128,
                height=128,
                steps=6,
                cfg=cfg,
                seed=19,
                sampler=sampler,
            )
            max_abs_err = max(abs(a - b) for a, b in zip(res.latent.data, ref_latent, strict=True))
            assert max_abs_err <= 1e-4, (
                f"sampler={sampler} cfg={cfg} exceeded float32 tolerance: max_abs_err={max_abs_err}"
            )


def test_cfg_heun_uses_single_laplacian_per_eval_without_scalar_loops(monkeypatch: object) -> None:
    """8-step CFG Heun must run exactly 15 spatial Laplacian passes (not 30) and zero scalar pixel loops."""
    import inspect
    from native_runtime.nano_flow import NanoFlowModel, NanoFlowPipeline

    pipe = NanoFlowPipeline()
    laplacian_calls = 0
    velocity_plane_calls = 0
    legacy_predict_calls = 0

    orig_laplacian = pipe.model._spatial_laplacian_planes
    orig_predict_planes = pipe.model.predict_velocity_planes
    orig_predict = pipe.model.predict_velocity

    def counted_laplacian(*args: object, **kwargs: object) -> object:
        nonlocal laplacian_calls
        laplacian_calls += 1
        return orig_laplacian(*args, **kwargs)  # type: ignore[arg-type]

    def counted_predict_planes(*args: object, **kwargs: object) -> object:
        nonlocal velocity_plane_calls
        velocity_plane_calls += 1
        return orig_predict_planes(*args, **kwargs)  # type: ignore[arg-type]

    def counted_predict(*args: object, **kwargs: object) -> object:
        nonlocal legacy_predict_calls
        legacy_predict_calls += 1
        return orig_predict(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipe.model, "_spatial_laplacian_planes", counted_laplacian)  # type: ignore[attr-defined]
    monkeypatch.setattr(pipe.model, "predict_velocity_planes", counted_predict_planes)  # type: ignore[attr-defined]
    monkeypatch.setattr(pipe.model, "predict_velocity", counted_predict)  # type: ignore[attr-defined]

    res = pipe.generate(
        "cyberpunk neon city skyline at night",
        width=128,
        height=128,
        steps=8,
        cfg=4.5,
        seed=7,
        sampler="heun",
    )
    assert res.metrics["non_degenerate"] is True
    assert laplacian_calls == 15, f"Expected 15 fused spatial Laplacian passes, got {laplacian_calls}"
    assert velocity_plane_calls == 15, f"Expected 15 fused velocity passes, got {velocity_plane_calls}"
    assert legacy_predict_calls == 0, "NanoFlowPipeline.generate must not invoke per-pass predict_velocity"

    # Guard against reintroducing scalar pixel loops in predict_velocity or generate
    model_src = inspect.getsource(NanoFlowModel.predict_velocity)
    gen_src = inspect.getsource(NanoFlowPipeline.generate)
    assert "for y_idx in range" not in model_src
    assert "for x_idx in range" not in model_src
    assert "for idx in range(x_lat.numel)" not in gen_src


def test_imagemath_eval_fallback_for_pillow_10(monkeypatch: object) -> None:
    """_eval_image_math must fall back cleanly to ImageMath.eval when lambda_eval is absent."""
    from PIL import ImageMath
    import native_runtime.nano_flow as nf

    pipe = nf.NanoFlowPipeline()
    expected = pipe.generate(
        "misty forest sunrise",
        width=64,
        height=64,
        steps=4,
        cfg=4.5,
        seed=5,
        sampler="heun",
    )

    monkeypatch.setattr(nf, "_HAS_IMAGEMATH_LAMBDA_EVAL", False)  # type: ignore[attr-defined]
    monkeypatch.setattr(ImageMath, "eval", ImageMath.unsafe_eval, raising=False)  # type: ignore[attr-defined]

    fallback = pipe.generate(
        "misty forest sunrise",
        width=64,
        height=64,
        steps=4,
        cfg=4.5,
        seed=5,
        sampler="heun",
    )
    max_abs_err = max(abs(a - b) for a, b in zip(expected.latent.data, fallback.latent.data, strict=True))
    assert max_abs_err == 0.0


def test_on_step_syncs_latent_without_changing_final_output() -> None:
    """on_step must receive synced NanoTensor latents and previews without altering final output."""
    from native_runtime.nano_flow import NanoFlowPipeline

    pipe = NanoFlowPipeline()
    without_cb = pipe.generate(
        "ocean lighthouse under starry sky",
        width=128,
        height=128,
        steps=5,
        cfg=4.5,
        seed=13,
        sampler="heun",
    )

    snapshots: list[tuple[int, int, float, list[float], tuple[int, int] | None]] = []

    def _cb(step: int, total: int, sig: float, lat: object, prev: Image.Image | None) -> None:
        snapshots.append((step, total, sig, list(lat.data), prev.size if prev else None))  # type: ignore[attr-defined]

    with_cb = pipe.generate(
        "ocean lighthouse under starry sky",
        width=128,
        height=128,
        steps=5,
        cfg=4.5,
        seed=13,
        sampler="heun",
        on_step=_cb,
    )

    assert len(snapshots) == 5
    for idx, (step, total, _sig, data, prev_size) in enumerate(snapshots, start=1):
        assert step == idx
        assert total == 5
        assert prev_size == (128, 128)
        if idx > 1:
            assert data != snapshots[idx - 2][3], "Intermediate latent must update between steps"

    assert list(with_cb.latent.data) == list(without_cb.latent.data)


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


def test_bulk_randn_determinism_parity_zero_length_and_stats_without_numpy_or_torch() -> None:
    """Bulk randbytes LUT sampling must be deterministic, match across helpers, handle empty shapes, and follow N(0, 1)."""
    script = (
        "import array, math\n"
        "from native_runtime.nano_flow import NanoTensor\n"
        "from native_runtime.tiny_cpu_decode import _make_seeded_pure_latent, _randn_f32_array\n"
        "\n"
        "# Zero-length shapes\n"
        "for empty_shape in ((0,), (1, 16, 0, 0), (2, 0, 8, 8)):\n"
        "    t_empty = NanoTensor.randn(empty_shape, seed=7)\n"
        "    b_empty = _make_seeded_pure_latent(empty_shape, seed=7)\n"
        "    assert isinstance(t_empty.data, array.array) and t_empty.data.typecode == 'f'\n"
        "    assert len(t_empty.data) == 0 and len(b_empty.data) == 0\n"
        "assert len(_randn_f32_array(0, seed=7)) == 0\n"
        "\n"
        "# Seeded determinism and parity across single-chunk and multi-chunk shapes\n"
        "for shape in ((1, 16, 64, 64), (1, 16, 65, 65)):\n"
        "    t1 = NanoTensor.randn(shape, seed=42)\n"
        "    t2 = NanoTensor.randn(shape, seed=42)\n"
        "    t_other = NanoTensor.randn(shape, seed=43)\n"
        "    b1 = _make_seeded_pure_latent(shape, seed=42)\n"
        "    assert t1.data == t2.data\n"
        "    assert t1.data == b1.data\n"
        "    assert t1.data != t_other.data\n"
        "\n"
        "# Standard normal statistics on 65,536-element tensor\n"
        "sample = NanoTensor.randn((1, 16, 64, 64), seed=123).data\n"
        "n = len(sample)\n"
        "assert n == 65536\n"
        "assert all(math.isfinite(v) for v in sample)\n"
        "mean = sum(sample) / n\n"
        "var = sum((v - mean) ** 2 for v in sample) / n\n"
        "std = math.sqrt(var)\n"
        "assert abs(mean) < 0.05, f'mean out of range: {mean}'\n"
        "assert 0.95 <= std <= 1.05, f'std out of range: {std}'\n"
        "print('BULK_RANDN_OK')\n"
    )
    proc = _run_poverty_sandbox_script(script)
    assert "BULK_RANDN_OK" in proc.stdout


def test_bulk_randn_pure_stdlib_fallback_without_pillow() -> None:
    """_randn_f32_array and _make_seeded_pure_latent must work via pure-stdlib LUT when PIL is absent."""
    buffers_path = REPO_ROOT / "native_runtime" / "tiny_cpu_decode" / "buffers.py"
    script = (
        "import array, importlib.util, math, sys\n"
        "sys.modules['PIL'] = None\n"
        "sys.modules['PIL.Image'] = None\n"
        "sys.modules['PIL.ImageMath'] = None\n"
        f"spec = importlib.util.spec_from_file_location('buffers_no_pil', {str(buffers_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert mod.Image is None and mod.ImageMath is None\n"
        "assert len(mod._randn_f32_array(0, seed=1)) == 0\n"
        "b1 = mod._make_seeded_pure_latent((1, 16, 64, 64), seed=99)\n"
        "b2 = mod._make_seeded_pure_latent((1, 16, 64, 64), seed=99)\n"
        "b_other = mod._make_seeded_pure_latent((1, 16, 64, 64), seed=100)\n"
        "assert isinstance(b1.data, array.array) and b1.data.typecode == 'f'\n"
        "assert len(b1.data) == 65536\n"
        "assert b1.data == b2.data and b1.data != b_other.data\n"
        "assert all(math.isfinite(v) for v in b1.data)\n"
        "mean = sum(b1.data) / len(b1.data)\n"
        "std = math.sqrt(sum((v - mean) ** 2 for v in b1.data) / len(b1.data))\n"
        "assert abs(mean) < 0.05, f'fallback mean out of range: {mean}'\n"
        "assert 0.95 <= std <= 1.05, f'fallback std out of range: {std}'\n"
        "print('STDLIB_FALLBACK_OK')\n"
    )
    proc = _run_poverty_sandbox_script(script)
    assert "STDLIB_FALLBACK_OK" in proc.stdout


def test_bulk_randn_imagemath_eval_fallback_matches_lambda_eval(monkeypatch: object) -> None:
    """_randn_f32_array must produce identical output when ImageMath.lambda_eval is absent."""
    from PIL import ImageMath
    from native_runtime.tiny_cpu_decode import buffers

    expected = buffers._randn_f32_array(70_000, seed=17)

    class _LegacyImageMath:
        @staticmethod
        def eval(expr: str, **kwargs: object) -> object:
            return ImageMath.unsafe_eval(expr, **kwargs)

    monkeypatch.setattr(buffers, "ImageMath", _LegacyImageMath)  # type: ignore[attr-defined]
    fallback = buffers._randn_f32_array(70_000, seed=17)
    assert fallback == expected


