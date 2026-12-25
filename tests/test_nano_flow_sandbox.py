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
