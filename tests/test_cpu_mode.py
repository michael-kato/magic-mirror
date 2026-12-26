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

    import app_worker

    vram_ceiling_mock = MagicMock(return_value=True)
    with (
        patch.object(magic_mirror, "apply_safe_vram_ceiling", vram_ceiling_mock),
        patch.object(app_worker, "apply_safe_vram_ceiling", vram_ceiling_mock),
    ):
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


def test_resource_guard_cpu_mode_skips_torch_cuda_in_sample_and_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ResourceGuard.sample_now and emergency_release_memory must make zero torch.cuda calls in CPU mode."""
    def _forbid_cuda(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("torch.cuda must not be called in CPU mode!")

    monkeypatch.setattr(resource_guard, "_discover_drm_gpu_device", lambda: (None, None))
    monkeypatch.setattr(
        resource_guard,
        "_read_proc_meminfo",
        lambda: {"MemTotal": 32.0, "MemAvailable": 16.0, "SwapTotal": 4.0, "SwapFree": 4.0},
    )
    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda)
    monkeypatch.setattr(torch.cuda, "empty_cache", _forbid_cuda)

    guard = resource_guard.ResourceGuard(resource_guard.GuardPolicy(), execution_device="cpu")
    snap = guard.sample_now()
    assert snap.execution_device == "cpu"
    assert snap.vram_total_gb is None
    assert snap.source in ("proc", "win32")

    # emergency_release_memory skips CUDA when cpu_mode=True or execution_device="cpu"
    resource_guard.emergency_release_memory(cpu_mode=True)
    resource_guard.emergency_release_memory(execution_device="cpu")

    # Even in non-CPU mode, uninitialized CUDA skips empty_cache and is_available
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    resource_guard.emergency_release_memory(cpu_mode=False)

    # When CUDA is initialized and available in non-CPU mode, empty_cache is invoked
    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    resource_guard.emergency_release_memory(cpu_mode=False)
    assert emptied == [True]


def test_engine_and_ext_backend_propagate_cpu_device_and_guard_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DiffusionEngine.load_model forwards device=self.device to ext_backend, which respects CPU mode & guards unload."""
    import ext_backend

    ckpt = tmp_path / "custom_sdxl.safetensors"
    ckpt.write_bytes(b"stub")

    # 1) Engine forwards device="cpu" to load_external_local_model
    seen_device: list[Any] = []
    fake_facade = SimpleNamespace(
        model_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=None)),
        denoiser=None,
        unload=lambda: None,
    )
    fake_caps = {"family": "sdxl", "arch": "SDXL", "cpu_decode_default": True}

    def _fake_load_ext(
        model_path: str,
        text_encoder_path: str | None = None,
        vae_path: str | None = None,
        emit: Any = None,
        device: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        seen_device.append(device)
        return fake_facade, fake_caps

    eng = engine_mod.DiffusionEngine(device="cpu")
    with (
        patch.object(engine_mod, "is_native_supported", return_value=False),
        patch.object(ext_backend, "load_external_local_model", side_effect=_fake_load_ext),
    ):
        st = eng.load_model(str(ckpt))
    assert seen_device == ["cpu"]
    assert eng.active_offload == "cpu"
    assert st["device"] == "cpu"

    # 2) load_external_local_model configures external runtime for CPU without probing CUDA, and unload skips CUDA
    def _forbid_cuda(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("torch.cuda must not be called in CPU mode!")

    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda)
    monkeypatch.setattr(torch.cuda, "empty_cache", _forbid_cuda)

    class _FakeCPUState:
        GPU = 0
        CPU = 1

    class _FakeVRAMState:
        NORMAL_VRAM = 0
        DISABLED = 3

    fake_mm = SimpleNamespace(
        CPUState=_FakeCPUState,
        VRAMState=_FakeVRAMState,
        cpu_state=_FakeCPUState.GPU,
        vram_state=_FakeVRAMState.NORMAL_VRAM,
        unload_all_models=lambda: None,
        soft_empty_cache=lambda: None,
    )
    fake_patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=None, latent_format=None))
    fake_sd = SimpleNamespace(
        load_checkpoint_guess_config=lambda *_a, **_k: (fake_patcher, object(), object()),
    )
    fake_meta = {"local_kind": "checkpoint", "family": "sdxl", "arch": "SDXL"}

    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=(fake_sd, None, None, fake_mm, None, tmp_path)),
        patch.object(ext_backend, "classify_local_model", return_value=fake_meta),
    ):
        facade, caps = ext_backend.load_external_local_model(str(ckpt), device="cpu")
        assert fake_mm.cpu_state == _FakeCPUState.CPU
        assert fake_mm.vram_state == _FakeVRAMState.DISABLED
        assert facade.device == torch.device("cpu")
        assert caps["cpu_decode_default"] is True
        facade.unload()

    # 3) GPU-only checkpoint failure on CPU mode produces an actionable recovery message
    failing_sd = SimpleNamespace(
        load_checkpoint_guess_config=MagicMock(side_effect=RuntimeError("CUDA kernel required for FP8 weights")),
    )
    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=(failing_sd, None, None, fake_mm, None, tmp_path)),
        patch.object(ext_backend, "classify_local_model", return_value=fake_meta),
        pytest.raises(RuntimeError, match="requires a GPU and cannot be loaded in CPU mode"),
    ):
        ext_backend.load_external_local_model(str(ckpt), device="cpu")


def test_device_selector_bidirectional_tab_defaults_tiny_presets_and_comic_preflight(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching GPU <-> CPU updates all 3 tabs immediately, restores GPU defaults, exposes 64/96px, and uses grid=1."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Mock GPU 16GB")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    def _has_res(combo: Any, target: tuple[int, int]) -> bool:
        return any(combo.itemData(i) == target for i in range(combo.count()))

    import app_worker
    import engine as engine_mod

    mock_assets = {
        "models": [
            {
                "id": "mock_wan22_ti2v.gguf",
                "name": "Mock Wan 2.2 TI2V",
                "family": "wan",
                "arch": "Video DiT",
                "modality": "video",
                "input_kind": "video",
            }
        ],
        "text_encoders": [],
        "vaes": [],
    }

    with (
        patch.object(magic_mirror, "apply_safe_vram_ceiling", return_value=True),
        patch.object(app_worker, "apply_safe_vram_ceiling", return_value=True),
        patch.object(engine_mod, "discover_local_models", return_value=mock_assets),
    ):
        win = magic_mirror.MagicMirrorWindow(device="cuda")
        try:
            qapp.processEvents()

            # 1) Video and Comic resolution dropdowns include 64x64 and 96x96
            for res in ((64, 64), (96, 96)):
                assert _has_res(win.video_tab.combo_res, res)
                assert _has_res(win.comic_tab.combo_res, res)

            def _wait_device(target_dev: str) -> None:
                import time as _t

                deadline = _t.monotonic() + 5.0
                while win._busy or win.engine.device != target_dev:
                    qapp.processEvents()
                    if _t.monotonic() >= deadline:
                        break
                    _t.sleep(0.01)
                qapp.processEvents()

            # 2) Idle GPU -> CPU switch immediately updates Image, Video, and Comic tabs
            idx_cpu = win.combo_device.findData("cpu")
            assert idx_cpu >= 0
            win.combo_device.setCurrentIndex(idx_cpu)
            _wait_device("cpu")

            assert win.image_tab.combo_decoder.currentData() == "tiny_cpu"
            assert win.image_tab.combo_fast_dec.currentData() == "tiny_cpu"
            assert win.image_tab.combo_res.currentData() == (128, 128)
            assert win.image_tab.spin_steps.value() == 6

            assert win.video_tab.combo_decoder.currentData() == "tiny_cpu"
            assert win.video_tab.combo_res.currentData() == (128, 192)
            assert win.video_tab.spin_frames.value() == 1
            assert win.video_tab.spin_steps.value() == 6

            assert win.comic_tab.combo_decoder.currentData() == "tiny_cpu"
            assert win.comic_tab.combo_res.currentData() == (128, 128)
            assert win.comic_tab.spin_steps.value() == 4
            assert win.comic_tab.combo_count.currentData() == 1

            # 3) Idle CPU -> GPU switch immediately restores GPU defaults across all three tabs
            idx_gpu = win.combo_device.findData("auto")
            assert idx_gpu >= 0
            win.combo_device.setCurrentIndex(idx_gpu)
            _wait_device("cuda")

            assert win.image_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.image_tab.combo_fast_dec.currentData() == "latent_rgb"
            assert win.image_tab.combo_res.currentData() == (768, 768)
            assert win.image_tab.spin_steps.value() == 24

            assert win.video_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.video_tab.combo_res.currentData() == (832, 480)
            assert win.video_tab.spin_frames.value() == 25
            assert win.video_tab.spin_steps.value() == 24

            assert win.comic_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.comic_tab.combo_res.currentData() == (512, 512)
            assert win.comic_tab.spin_steps.value() == 16
            assert win.comic_tab.combo_count.currentData() == 4

            # 4) Bidirectional on_model_loaded restores GPU defaults after CPU model load, respecting saved overrides
            win.image_tab.on_model_loaded({"model_id": "img-cpu", "cpu_decode_default": True})
            win.video_tab.on_model_loaded({"model_id": "vid-cpu", "cpu_decode_default": True})
            win.comic_tab.on_model_loaded({"model_id": "comic-cpu", "cpu_decode_default": True})
            assert win.image_tab.combo_decoder.currentData() == "tiny_cpu"
            assert win.video_tab.combo_decoder.currentData() == "tiny_cpu"
            assert win.comic_tab.combo_decoder.currentData() == "tiny_cpu"

            win.settings_store.set_model_settings("img-gpu-saved", {"steps": 18})
            win.image_tab.spin_steps.setValue(18)
            win.image_tab.on_model_loaded({"model_id": "img-gpu-saved", "cpu_decode_default": False})
            assert win.image_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.image_tab.combo_res.currentData() == (768, 768)
            assert win.image_tab.spin_steps.value() == 18  # saved override preserved

            win.video_tab.on_model_loaded({"model_id": "vid-gpu", "cpu_decode_default": False})
            assert win.video_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.video_tab.combo_res.currentData() == (832, 480)
            assert win.video_tab.spin_frames.value() == 25
            assert win.video_tab.spin_steps.value() == 24

            win.comic_tab.on_model_loaded({"model_id": "comic-gpu", "cpu_decode_default": False})
            assert win.comic_tab.combo_decoder.currentData() == "latent_rgb"
            assert win.comic_tab.combo_res.currentData() == (512, 512)
            assert win.comic_tab.spin_steps.value() == 16
            assert win.comic_tab.combo_count.currentData() == 4

            # 5) _start_generate_comic passes grid=1 to _preflight_or_notify
            preflight_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

            def _capture_preflight(*args: Any, **kwargs: Any) -> bool:
                preflight_calls.append((args, kwargs))
                return False

            monkeypatch.setattr(win, "_preflight_or_notify", _capture_preflight)
            win._start_generate_comic({"width": 96, "height": 96})
            assert len(preflight_calls) == 1
            assert preflight_calls[0][0] == ("image_gen",)
            assert preflight_calls[0][1] == {"width": 96, "height": 96, "grid": 1}
        finally:
            win.close()
            qapp.processEvents()
