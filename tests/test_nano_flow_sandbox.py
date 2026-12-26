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
            v_cfg = [vn + eff_cfg * (vp - vn) for vp, vn in zip(v_pos, v_neg)]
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
    max_vel_err = max(abs(a - b) for a, b in zip(got_vel.data, ref_vel))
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
            max_abs_err = max(abs(a - b) for a, b in zip(res.latent.data, ref_latent))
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
    max_abs_err = max(abs(a - b) for a, b in zip(expected.latent.data, fallback.latent.data))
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

