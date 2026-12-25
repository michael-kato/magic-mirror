"""Tests for explicit CPU execution mode, device propagation, and CPU-aware ResourceGuard bypass."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import torch
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import device_config
import engine as engine_mod
import magic_mirror
import prompt_probe
import resource_guard
from native_runtime import backend as backend_mod
from tabs.common import MAGIC_MIRROR_STYLE


# ---------------------------------------------------------------------------
# 1. Shared compute-device resolver & CLI parsing
# ---------------------------------------------------------------------------


def test_parse_device_cli_args_flags_and_passthrough() -> None:
    dev, rest = device_config.parse_device_cli_args(["--cpu", "-style", "Fusion"])
    assert dev == "cpu"
    assert rest == ["-style", "Fusion"]

    dev, rest = device_config.parse_device_cli_args(["--device", "mps", "--foo"])
    assert dev == "mps"
    assert rest == ["--foo"]

    dev, rest = device_config.parse_device_cli_args(["--device=cuda"])
    assert dev == "cuda"
    assert rest == []

    dev, rest = device_config.parse_device_cli_args(["--device", "auto"])
    assert dev == "auto"
    assert rest == []

    dev, rest = device_config.parse_device_cli_args([])
    assert dev is None
    assert rest == []


def test_resolve_device_cpu_skips_cuda_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU mode via explicit request or MAGIC_MIRROR_DEVICE=cpu must never probe CUDA."""
    def _forbid_cuda() -> bool:
        raise AssertionError("torch.cuda.is_available() must not be called in CPU mode!")

    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda)

    assert device_config.resolve_device_name("cpu") == "cpu"
    dev, dtype, bf16, name = device_config.resolve_compute_device("cpu")
    assert (dev, dtype, bf16, name) == ("cpu", torch.float32, False, "CPU")

    monkeypatch.setenv("MAGIC_MIRROR_DEVICE", "cpu")
    assert device_config.resolve_device_name(None) == "cpu"
    dev2, dtype2, bf16_2, name2 = device_config.resolve_compute_device(None)
    assert (dev2, dtype2, bf16_2, name2) == ("cpu", torch.float32, False, "CPU")


def test_resolve_device_precedence_cli_over_env_over_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Mock GPU 16GB")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    # Env forces CPU even when CUDA is available
    monkeypatch.setenv("MAGIC_MIRROR_DEVICE", "cpu")
    assert device_config.resolve_device_name(None) == "cpu"

    # Explicit CLI `--device auto` overrides MAGIC_MIRROR_DEVICE=cpu and auto-detects CUDA
    assert device_config.resolve_device_name("auto") == "cuda"

    # Auto-detect MPS when CUDA is unavailable
    monkeypatch.delenv("MAGIC_MIRROR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_mps = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch.backends, "mps", fake_mps, raising=False)
    dev, dtype, bf16, name = device_config.resolve_compute_device(None)
    assert (dev, dtype, bf16, name) == ("mps", torch.float16, False, "Apple Silicon MPS")


def test_engine_respects_cpu_mode_even_when_cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Mock GPU 16GB")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    # Via MAGIC_MIRROR_DEVICE=cpu
    monkeypatch.setenv("MAGIC_MIRROR_DEVICE", "cpu")
    eng_env = engine_mod.DiffusionEngine()
    assert eng_env.device == "cpu"
    assert eng_env.dtype == torch.float32

    # Via explicit device="cpu"
    monkeypatch.delenv("MAGIC_MIRROR_DEVICE", raising=False)
    eng_arg = engine_mod.DiffusionEngine(device="cpu")
    assert eng_arg.device == "cpu"
    assert eng_arg.active_offload == "cpu"

    # Switching while idle unloads active model cleanly
    unloaded = []
    eng_arg.pipe = SimpleNamespace(unload=lambda: unloaded.append(True))
    eng_arg.model_id = "/tmp/fake.safetensors"
    st = eng_arg.set_device("auto")
    assert unloaded == [True]
    assert eng_arg.pipe is None
    assert eng_arg.device == "cuda"
    assert st["device"] == "cuda"

    # Switching while busy raises RuntimeError
    eng_arg.generating = True
    with pytest.raises(RuntimeError, match="Cannot switch compute device"):
        eng_arg.set_device("cpu")
    eng_arg.generating = False


def test_launcher_script_parses_cpu_and_device_flags(tmp_path: Path) -> None:
    """Verify magic-mirror.sh parses --cpu and --device and exports MAGIC_MIRROR_DEVICE."""
    import shutil

    bash_bin = shutil.which("bash")
    if sys.platform == "win32" and not bash_bin:
        pytest.skip("bash not available on Windows host")

    stub_venv = tmp_path / ".venv" / "bin"
    stub_venv.mkdir(parents=True)
    stub_py = stub_venv / "python"
    stub_py.write_text(
        "#!/usr/bin/env bash\n"
        "echo \"ENV=${MAGIC_MIRROR_DEVICE:-}\"\n"
        "echo \"ARGS=$*\"\n",
        encoding="utf-8",
        newline="\n",
    )
    stub_py.chmod(0o755)
    script_copy = tmp_path / "magic-mirror.sh"
    script_copy.write_text(
        (ROOT / "magic-mirror.sh").read_text(encoding="utf-8").replace("\r\n", "\n"),
        encoding="utf-8",
        newline="\n",
    )
    script_copy.chmod(0o755)

    cmd_prefix = [bash_bin, script_copy.as_posix()] if sys.platform == "win32" else [str(script_copy)]
    res_cpu = subprocess.run([*cmd_prefix, "--cpu"], capture_output=True, text=True, check=True)
    assert "ENV=cpu" in res_cpu.stdout
    assert "ARGS=magic_mirror.py --cpu" in res_cpu.stdout

    res_dev = subprocess.run([*cmd_prefix, "--device", "cpu", "--classic"], capture_output=True, text=True, check=True)
    assert "ENV=cpu" in res_dev.stdout
    assert "ARGS=magic_mirror.py --device cpu" in res_dev.stdout


# ---------------------------------------------------------------------------
# 2. Native backend & prompt_probe device propagation + MPS parity
# ---------------------------------------------------------------------------


def test_load_native_local_model_cpu_override_and_mps_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "CosmosTest.safetensors"
    te_file = tmp_path / "qwen_3_06b_base.safetensors"
    model_file.write_bytes(b"stub")
    te_file.write_bytes(b"stub")

    fake_meta = {
        "id": str(model_file),
        "name": model_file.name,
        "family": "cosmos_image",
        "native_supported": True,
        "default_text_encoder": str(te_file),
        "default_vae": None,
        "default_size": 512,
    }
    fake_dit = torch.nn.Linear(4, 4)
    fake_te = SimpleNamespace(t5_tokenizer=None)

    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    monkeypatch.setattr(backend_mod, "LOCAL_VAE_DIRS", [])

    # 1) CPU override even when CUDA is available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "assert_memory_safe"),
        patch.object(backend_mod, "classify_local_model", return_value=fake_meta),
        patch.object(backend_mod, "load_cosmos_image_dit", return_value=fake_dit),
        patch.object(backend_mod, "load_qwen3_encoder", return_value=fake_te),
    ):
        facade_cpu, _ = backend_mod.load_native_local_model(str(model_file), device="cpu")
    assert facade_cpu.device.type == "cpu"
    assert facade_cpu.dtype == torch.float32

    # 2) Apple Silicon MPS auto-detection parity when CUDA is unavailable
    monkeypatch.delenv("MAGIC_MIRROR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends, "mps", SimpleNamespace(is_available=lambda: True), raising=False)
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "assert_memory_safe"),
        patch.object(backend_mod, "classify_local_model", return_value=fake_meta),
        patch.object(backend_mod, "load_cosmos_image_dit", return_value=fake_dit),
        patch.object(backend_mod, "load_qwen3_encoder", return_value=fake_te),
    ):
        facade_mps, _ = backend_mod.load_native_local_model(str(model_file))
    assert facade_mps.device.type == "mps"
    assert facade_mps.dtype == torch.float16


def test_prompt_probe_respects_cpu_and_mps_device(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_devices: list[str] = []

    def _fake_encode(_pipe: Any, _phrase: str, dev: torch.device) -> torch.Tensor:
        seen_devices.append(dev.type)
        return torch.zeros((2, 8), dtype=torch.float32)

    def _fake_score(
        all_phrases: dict[str, torch.Tensor],
        _base: torch.Tensor,
        _layers: Any,
        dev: torch.device,
    ) -> tuple[dict[str, tuple[float, float, float]], dict[str, torch.Tensor]]:
        seen_devices.append(dev.type)
        stats = {k: (1.0, 1.0, 0.5) for k in all_phrases}
        sigs = {k: torch.ones(4) for k in all_phrases}
        return stats, sigs

    fake_pipe = SimpleNamespace(is_native_local=True, text_encoder=object(), device=torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with (
        patch.object(prompt_probe, "_fast_encode_phrase", side_effect=_fake_encode),
        patch.object(prompt_probe, "discover_cross_attn_layers", return_value=[]),
        patch.object(prompt_probe, "_score_embeddings_against_layers", side_effect=_fake_score),
    ):
        # Respects explicit device="cpu" even when CUDA is available
        prompt_probe.probe_model_text_activations(fake_pipe, model_id="m1", use_cache=False, device="cpu")
        assert seen_devices and all(d == "cpu" for d in seen_devices)

        # Respects MPS auto-detect when pipe has no .device and CUDA is unavailable
        seen_devices.clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends, "mps", SimpleNamespace(is_available=lambda: True), raising=False)
        pipe_no_dev = SimpleNamespace(is_native_local=True, text_encoder=object())
        prompt_probe.probe_model_text_activations(pipe_no_dev, model_id="m2", use_cache=False)
        assert seen_devices and all(d == "mps" for d in seen_devices)


# ---------------------------------------------------------------------------
# 3. CPU-aware ResourceGuard preflight & watchdog
# ---------------------------------------------------------------------------


def _make_fake_drm_gpu(tmp_path: Path, *, vram_total_gb: float = 16.0, vram_used_gb: float = 15.8, gtt_used_gb: float = 6.0, busy_pct: int = 100) -> Path:
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    gib = 1024**3
    (dev / "mem_info_vram_total").write_text(str(int(vram_total_gb * gib)), encoding="ascii")
    (dev / "mem_info_vram_used").write_text(str(int(vram_used_gb * gib)), encoding="ascii")
    (dev / "mem_info_gtt_total").write_text(str(int(16.0 * gib)), encoding="ascii")
    (dev / "mem_info_gtt_used").write_text(str(int(gtt_used_gb * gib)), encoding="ascii")
    (dev / "gpu_busy_percent").write_text(str(busy_pct), encoding="ascii")
    return dev


def test_resource_guard_preflight_cpu_bypasses_gpu_and_enforces_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_gpu = _make_fake_drm_gpu(tmp_path, vram_total_gb=16.0, vram_used_gb=15.9, gtt_used_gb=8.0, busy_pct=100)
    monkeypatch.setattr(resource_guard, "_discover_drm_gpu_device", lambda: (fake_gpu, None))
    monkeypatch.setattr(
        resource_guard,
        "_read_proc_meminfo",
        lambda: {"MemTotal": 64.0, "MemAvailable": 32.0, "SwapTotal": 8.0, "SwapFree": 8.0},
    )

    guard = resource_guard.ResourceGuard(resource_guard.GuardPolicy(), execution_device="cpu")
    snap = guard.sample_now()
    assert snap.execution_device == "cpu"
    assert snap.health == "ok"
    assert "CPU Mode" in snap.compact_label()
    assert "VRAM" not in snap.compact_label()

    # Every action must pass in CPU mode despite critical VRAM & 100% GPU busy
    assert guard.check_preflight("load_model").allowed is True
    assert guard.check_preflight("image_gen", width=1024, height=1024, grid=2).allowed is True
    assert guard.check_preflight("video_gen", width=1280, height=720, num_frames=81, is_video=True).allowed is True
    assert guard.check_preflight("resolve_snippets", is_background=True, snippet_count=4).allowed is True
    assert guard.check_preflight("scan_3d").allowed is True
    assert guard.check_preflight("rebuild_lora").allowed is True

    # GPU mode on the exact same saturated host MUST still block!
    guard_gpu = resource_guard.ResourceGuard(resource_guard.GuardPolicy(), execution_device="cuda")
    assert guard_gpu.check_preflight("image_gen").allowed is False
    assert guard_gpu.check_preflight("resolve_snippets", is_background=True).allowed is False

    # CPU mode MUST still block when System RAM falls below min_ram_avail_gb
    monkeypatch.setattr(
        resource_guard,
        "_read_proc_meminfo",
        lambda: {"MemTotal": 64.0, "MemAvailable": 3.0, "SwapTotal": 8.0, "SwapFree": 8.0},
    )
    dec_low_ram = guard.check_preflight("image_gen")
    assert dec_low_ram.allowed is False
    assert "System RAM" in dec_low_ram.reason


def test_resource_guard_watchdog_cpu_ignores_gpu_critical_but_aborts_low_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource_guard, "_discover_drm_gpu_device", lambda: (None, None))
    monkeypatch.setattr(
        resource_guard,
        "_read_proc_meminfo",
        lambda: {"MemTotal": 64.0, "MemAvailable": 32.0, "SwapTotal": 8.0, "SwapFree": 8.0},
    )

    guard = resource_guard.ResourceGuard(resource_guard.GuardPolicy(emergency_strikes=2), execution_device="cpu")
    aborts: list[str] = []
    guard.register_abort_callback(lambda reason, _snap: aborts.append(reason))
    guard.set_job_active(True)

    # Critical GPU VRAM + GTT spillover snapshot with healthy System RAM -> MUST NOT abort in CPU mode
    gpu_crit_snap = resource_guard.ResourceSnapshot(
        timestamp=1.0,
        vram_total_gb=16.0,
        vram_used_gb=15.9,
        vram_free_gb=0.1,
        gtt_used_gb=9.0,
        ram_total_gb=64.0,
        ram_avail_gb=32.0,
        health="critical",
        warnings=["Critical VRAM: only 0.10 GB free", "Heavy GPU→RAM GTT spillover (9.0 GB)"],
    )
    guard._evaluate_watchdog(gpu_crit_snap)
    guard._evaluate_watchdog(gpu_crit_snap)
    assert aborts == []
    assert guard.is_emergency() is False

    # Critical System RAM snapshot -> MUST abort after 2 strikes in CPU mode
    ram_crit_snap = resource_guard.ResourceSnapshot(
        timestamp=2.0,
        ram_total_gb=64.0,
        ram_avail_gb=2.5,
        health="critical",
        warnings=["Critical System RAM: only 2.5 GB available"],
        execution_device="cpu",
    )
    guard._evaluate_watchdog(ram_crit_snap)
    assert aborts == []
    guard._evaluate_watchdog(ram_crit_snap)
    assert len(aborts) == 1
    assert "System RAM" in aborts[0]


# ---------------------------------------------------------------------------
# 4. Headless Qt UI tests: Top-bar toggle, CPU Mode pills, decoder labels
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def test_window_cpu_mode_ui_toggle_pills_and_decoder_labels(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Mock GPU 16GB")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    vram_ceiling_mock = MagicMock(return_value=True)
    with patch.object(magic_mirror, "apply_safe_vram_ceiling", vram_ceiling_mock):
        win = magic_mirror.MagicMirrorWindow(device="cpu")
        try:
            qapp.processEvents()

            # 1) Skipped apply_safe_vram_ceiling on CPU startup
            vram_ceiling_mock.assert_not_called()
            assert win.engine.device == "cpu"
            assert win.guard.execution_device == "cpu"

            # 2) Top bar selector is set to CPU and CPU Mode indicators are shown
            assert win.combo_device.currentData() == "cpu"
            assert "CPU Mode" in win.pill_health.text()
            win._refresh_hw_pill()
            assert "CPU Mode" in win.pill_status.text()

            # 3) Switching disabled during active jobs
            win._set_busy(True)
            assert win.combo_device.isEnabled() is False
            win._set_busy(False)
            assert win.combo_device.isEnabled() is True

            def _wait_until(predicate: Any, timeout_s: float = 5.0) -> None:
                import time
                from PySide6.QtCore import QEventLoop
                deadline = time.monotonic() + timeout_s
                while not predicate():
                    if time.monotonic() >= deadline:
                        raise AssertionError("Timed out waiting for async device switch")
                    qapp.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)

            # 4) Switching from CPU -> GPU while idle unloads model and applies VRAM ceiling
            unloaded = []
            win.engine.pipe = SimpleNamespace(unload=lambda: unloaded.append(True))
            win.engine.model_id = "/tmp/model.safetensors"
            idx_gpu = win.combo_device.findData("auto")
            assert idx_gpu >= 0
            win.combo_device.setCurrentIndex(idx_gpu)
            _wait_until(lambda: not win._busy and win.engine.device == "cuda")
            assert unloaded == [True]
            assert win.engine.device == "cuda"
            assert win.guard.execution_device == "cuda"
            vram_ceiling_mock.assert_called_once()

            # 5) Switching back to CPU updates guard and pills
            idx_cpu = win.combo_device.findData("cpu")
            win.combo_device.setCurrentIndex(idx_cpu)
            _wait_until(lambda: not win._busy and win.engine.device == "cpu")
            assert win.engine.device == "cpu"
            assert win.guard.execution_device == "cpu"
            assert "CPU Mode" in win.pill_health.text()
            assert "CPU Mode" in win.pill_status.text()

            # 6) Image & Video decoder dropdowns no longer say "No GPU"
            for combo in (
                win.image_tab.combo_fast_dec,
                win.image_tab.combo_decoder,
                win.video_tab.combo_decoder,
            ):
                labels = [combo.itemText(i) for i in range(combo.count())]
                assert any(combo.itemData(i) == "tiny_cpu" for i in range(combo.count()))
                for lbl in labels:
                    assert "No GPU" not in lbl, f"Ambiguous label still present: {lbl!r}"
        finally:
            win.close()
            qapp.processEvents()
