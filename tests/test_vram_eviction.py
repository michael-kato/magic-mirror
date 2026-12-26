"""Unit and headless Qt UI tests for GPU VRAM process discovery, safe eviction, and model unload."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, Qt
from PySide6.QtWidgets import QApplication, QPushButton

import engine as engine_mod
import magic_mirror
from resource_guard import (
    EvictResult,
    GuardPolicy,
    ResourceGuard,
    ResourceSnapshot,
    VramProcess,
    evict_vram_process,
    list_vram_processes,
)
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.guard_dialog import SystemGuardDialog


def _write_fake_proc(
    proc_root: Path,
    pid: int,
    *,
    comm: str,
    cmdline: str,
    uid: int,
    ppid: int = 1,
    fdinfo_entries: list[str] | None = None,
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "comm").write_text(comm + "\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmdline.replace(" ", "\x00").encode("utf-8") + b"\x00")
    (pdir / "status").write_text(f"Name:\t{comm}\nPPid:\t{ppid}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="utf-8")
    if fdinfo_entries:
        fdir = pdir / "fdinfo"
        fdir.mkdir(parents=True, exist_ok=True)
        for i, body in enumerate(fdinfo_entries):
            (fdir / str(i + 3)).write_text(body, encoding="utf-8")


def test_list_vram_processes_merges_kfd_and_drm_and_protects_compositors(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    kfd_root = tmp_path / "kfd"
    proc_root.mkdir()
    kfd_root.mkdir()

    my_pid = os.getpid()
    my_uid = getattr(os, "getuid", lambda: 1000)()
    parent_pid = 99991

    # Self (Magic Mirror) holding 4 GiB KFD + 2 GiB DRM -> max = 4 GiB, not signalable
    _write_fake_proc(
        proc_root,
        my_pid,
        comm="python3",
        cmdline="python3 magic_mirror.py",
        uid=my_uid,
        ppid=parent_pid,
        fdinfo_entries=["drm-client-id:\t10\ndrm-memory-vram:\t2048 MiB\n"],
    )
    (kfd_root / str(my_pid)).mkdir()
    (kfd_root / str(my_pid) / "vram_6659").write_text(str(4 * 1024**3), encoding="ascii")

    # Parent shell holding DRM memory -> protected ancestor
    _write_fake_proc(
        proc_root,
        parent_pid,
        comm="bash",
        cmdline="/bin/bash",
        uid=my_uid,
        ppid=1,
        fdinfo_entries=["drm-client-id:\t99\ndrm-memory-vram:\t256 MiB\n"],
    )

    # External GPU compute app (ComfyUI / Ollama) holding 10 GiB KFD -> evictable!
    app_pid = 42424
    _write_fake_proc(
        proc_root,
        app_pid,
        comm="python",
        cmdline="python /opt/comfy/main.py --listen",
        uid=my_uid,
        ppid=1,
        fdinfo_entries=[
            # Duplicate drm-client-id across two fds must NOT double-count!
            "drm-client-id:\t42\ndrm-memory-vram:\t512 MiB\n",
            "drm-client-id:\t42\ndrm-memory-vram:\t512 MiB\n",
        ],
    )
    (kfd_root / str(app_pid)).mkdir()
    (kfd_root / str(app_pid) / "vram_6659").write_text(str(10 * 1024**3), encoding="ascii")

    # Desktop compositor holding 600 MiB DRM -> protected!
    comp_pid = 31337
    _write_fake_proc(
        proc_root,
        comp_pid,
        comm="kwin_wayland",
        cmdline="/usr/bin/kwin_wayland --wayland-fd 7",
        uid=my_uid,
        ppid=1,
        fdinfo_entries=["drm-client-id:\t7\ndrm-memory-vram:\t600 MiB\n"],
    )

    # Another user's app -> cannot signal
    other_pid = 55555
    _write_fake_proc(
        proc_root,
        other_pid,
        comm="ollama",
        cmdline="/usr/bin/ollama serve",
        uid=my_uid + 1000,
        ppid=1,
        fdinfo_entries=["drm-client-id:\t8\ndrm-memory-vram:\t2 GiB\n"],
    )

    procs = list_vram_processes(min_mb=1.0, proc_root=proc_root, kfd_root=kfd_root, include_nvidia=False)
    # Sorted descending by VRAM: 10 GiB -> 4 GiB -> 2 GiB -> 600 MiB -> 256 MiB
    assert [p.pid for p in procs] == [app_pid, my_pid, other_pid, comp_pid, parent_pid]

    by_pid = {p.pid: p for p in procs}
    assert by_pid[app_pid].vram_bytes == 10 * 1024**3
    assert by_pid[app_pid].can_signal is True
    assert by_pid[app_pid].is_protected is False

    assert by_pid[my_pid].is_self is True
    assert by_pid[my_pid].can_signal is False
    assert by_pid[my_pid].vram_bytes == 4 * 1024**3

    assert by_pid[comp_pid].is_protected is True
    assert by_pid[comp_pid].can_signal is False

    assert by_pid[parent_pid].is_protected is True
    assert by_pid[parent_pid].can_signal is False

    if hasattr(os, "getuid"):
        assert by_pid[other_pid].can_signal is False


def test_evict_vram_process_guards_and_real_subprocess_termination(tmp_path: Path) -> None:
    # 1) Never terminates self or PID 1
    self_res = evict_vram_process(os.getpid())
    assert self_res.status == "skipped_self"

    init_res = evict_vram_process(1)
    assert init_res.status == "skipped_protected"

    # 2) Refuses protected desktop compositor
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    _write_fake_proc(fake_proc, 88888, comm="gnome-shell", cmdline="/usr/bin/gnome-shell", uid=getattr(os, "getuid", lambda: 1000)(), ppid=1)
    prot_res = evict_vram_process(88888, proc_root=fake_proc)
    assert prot_res.status == "skipped_protected"

    # 3) Gracefully terminates a disposable user child process via SIGTERM
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        res = evict_vram_process(victim.pid, force=False, wait_s=3.0)
        victim.wait(timeout=2.0)
        assert res.status == "exited"
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait(timeout=2.0)

    # 4) Escalates to SIGKILL when force=True on a process ignoring SIGTERM (POSIX only)
    if sys.platform != "win32":
        stubborn = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('READY', flush=True); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert stubborn.stdout is not None
            assert stubborn.stdout.readline().strip() == "READY"
            res_soft = evict_vram_process(stubborn.pid, force=False, wait_s=0.25)
            assert res_soft.status == "still_running"
            res_hard = evict_vram_process(stubborn.pid, force=True, wait_s=0.2)
            stubborn.wait(timeout=2.0)
            assert res_hard.status == "killed"
        finally:
            if stubborn.poll() is None:
                stubborn.kill()
                stubborn.wait(timeout=2.0)


def test_diffusion_engine_unload_model_clears_state() -> None:
    eng = engine_mod.DiffusionEngine()
    unloaded = {"called": False}

    class _DummyPipe:
        def unload(self) -> None:
            unloaded["called"] = True

    eng.pipe = _DummyPipe()
    eng.model_id = "/tmp/fake.safetensors"
    eng.family = "cosmos_image"
    eng.capabilities = {"family": "cosmos_image"}

    st = eng.unload_model()
    assert unloaded["called"] is True
    assert eng.pipe is None
    assert eng.model_id is None
    assert eng.family is None
    assert eng.capabilities == {}
    assert st["model_id"] is None


def test_guard_dialog_and_topbar_evict_button_headless() -> None:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)

    # 1) Global top bar includes the Free VRAM button
    win = magic_mirror.MagicMirrorWindow()
    try:
        assert hasattr(win, "btn_evict_vram")
        assert isinstance(win.btn_evict_vram, QPushButton)
        assert "VRAM" in win.btn_evict_vram.text()
    finally:
        win.close()

    # 2) SystemGuardDialog populates VRAM table, protects compositor, and triggers eviction/unload
    fake_engine = SimpleNamespace(
        pipe=object(),
        model_id="Cosmos.safetensors",
        get_status=lambda: {"device": "cuda", "model_id": "Cosmos.safetensors"},
    )
    guard = ResourceGuard(GuardPolicy())
    evicted_pids: list[int] = []
    unloaded_mirror = {"called": False}

    sample_procs = [
        VramProcess(
            pid=7001,
            name="python",
            cmdline="python comfy.py",
            vram_bytes=8 * 1024**3,
            source="kfd",
            uid=getattr(os, "getuid", lambda: 1000)(),
            is_self=False,
            is_protected=False,
            can_signal=True,
            reason="User GPU app",
        ),
        VramProcess(
            pid=os.getpid(),
            name="python3",
            cmdline="python3 magic_mirror.py",
            vram_bytes=4 * 1024**3,
            source="kfd",
            uid=getattr(os, "getuid", lambda: 1000)(),
            is_self=True,
            is_protected=False,
            can_signal=False,
            reason="Magic Mirror",
        ),
        VramProcess(
            pid=1002,
            name="kwin_wayland",
            cmdline="/usr/bin/kwin_wayland",
            vram_bytes=512 * 1024**2,
            source="drm",
            uid=getattr(os, "getuid", lambda: 1000)(),
            is_self=False,
            is_protected=True,
            can_signal=False,
            reason="Protected (desktop/system)",
        ),
    ]

    def _fake_evictor(pids: list[int], *, force: bool = False, wait_s: float = 2.0) -> list[EvictResult]:
        evicted_pids.extend(pids)
        return [EvictResult(pid, "python", 8 * 1024**3, "exited", "Terminated cleanly (SIGTERM).") for pid in pids]

    def _fake_unload() -> dict[str, Any]:
        unloaded_mirror["called"] = True
        fake_engine.pipe = None
        fake_engine.model_id = None
        return {"model_id": None}

    def _wait_until(predicate: Any, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError("Timed out waiting for async SystemGuardDialog update")
            app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)

    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        unload_model_cb=_fake_unload,
        vram_scanner=lambda: sample_procs,
        vram_evictor=_fake_evictor,
        confirm_evict=False,
    )
    try:
        _wait_until(lambda: dlg.tbl_vram_procs.rowCount() == 3 and dlg.btn_refresh_vram.isEnabled())
        assert dlg.tbl_vram_procs.rowCount() == 3
        # Protected row checkbox must not be checkable/enabled
        assert dlg.tbl_vram_procs.item(2, 0).flags() == Qt.ItemFlag.NoItemFlags
        # Evictable row checkbox is enabled; select it and click Evict Selected
        dlg.tbl_vram_procs.item(0, 0).setCheckState(Qt.CheckState.Checked)
        dlg.btn_evict_selected.click()
        _wait_until(lambda: evicted_pids == [7001] and dlg.btn_evict_selected.isEnabled())
        assert evicted_pids == [7001]

        # Clicking Unload Mirror Model calls unload callback asynchronously
        dlg.btn_unload_mirror.click()
        _wait_until(
            lambda: unloaded_mirror["called"] is True
            and not dlg._unload_busy
            and dlg.btn_refresh_vram.isEnabled()
            and dlg.btn_refresh_stats.isEnabled()
        )
        assert not dlg.btn_unload_mirror.isEnabled()
        assert unloaded_mirror["called"] is True
        # Per-row Unload button must also be disabled once no model is loaded
        row_unload_btn = dlg.tbl_vram_procs.cellWidget(1, 5)
        assert isinstance(row_unload_btn, QPushButton)
        assert row_unload_btn.text() == "Unload"
        assert not row_unload_btn.isEnabled()
    finally:
        dlg.close()


def test_cpu_mode_hides_free_vram_button_and_formats_dialog_telemetry() -> None:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)

    win = magic_mirror.MagicMirrorWindow()
    try:
        win.show()
        app.processEvents()

        # CPU Mode hides btn_evict_vram while keeping pill_health accessible
        win.engine.device = "cpu"
        cpu_snap = ResourceSnapshot(
            timestamp=1.0,
            ram_total_gb=32.0,
            ram_avail_gb=24.5,
            health="ok",
            execution_device="cpu",
        )
        win._on_telemetry_snapshot(cpu_snap)
        app.processEvents()
        assert not win.btn_evict_vram.isVisible()
        assert win.pill_health.isVisible()

        # GPU Mode restores btn_evict_vram visibility
        win.engine.device = "cuda"
        gpu_snap = ResourceSnapshot(
            timestamp=2.0,
            vram_total_gb=16.0,
            vram_used_gb=4.0,
            vram_free_gb=12.0,
            ram_total_gb=32.0,
            ram_avail_gb=24.5,
            gpu_busy_pct=15,
            gpu_temp_c=48.0,
            health="ok",
            execution_device="auto",
        )
        win._on_telemetry_snapshot(gpu_snap)
        app.processEvents()
        assert win.btn_evict_vram.isVisible()
    finally:
        win.close()

    # SystemGuardDialog telemetry formatting & per-row Unload gating when no model is loaded
    unloaded_engine = SimpleNamespace(
        pipe=None,
        model_id=None,
        device="cpu",
        get_status=lambda: {"device": "cpu", "model_id": None},
    )
    guard = ResourceGuard(GuardPolicy(), execution_device="cpu")
    self_proc = VramProcess(
        pid=os.getpid(),
        name="python3",
        cmdline="python3 magic_mirror.py",
        vram_bytes=2 * 1024**3,
        source="kfd",
        uid=getattr(os, "getuid", lambda: 1000)(),
        is_self=True,
        is_protected=False,
        can_signal=False,
        reason="Magic Mirror",
    )
    other_proc = VramProcess(
        pid=7002,
        name="blender",
        cmdline="blender --render",
        vram_bytes=3 * 1024**3,
        source="kfd",
        uid=getattr(os, "getuid", lambda: 1000)(),
        is_self=False,
        is_protected=False,
        can_signal=True,
        reason="User GPU app",
    )

    dlg = SystemGuardDialog(
        unloaded_engine,
        guard,
        vram_scanner=lambda: [self_proc, other_proc],
        confirm_evict=False,
    )
    try:
        dlg._apply_vram_processes([self_proc, other_proc])

        # Per-row Unload button must be disabled when no model is loaded; Evict stays enabled
        unload_btn = dlg.tbl_vram_procs.cellWidget(0, 5)
        evict_btn = dlg.tbl_vram_procs.cellWidget(1, 5)
        assert isinstance(unload_btn, QPushButton)
        assert unload_btn.text() == "Unload"
        assert not unload_btn.isEnabled()
        assert not dlg.btn_unload_mirror.isEnabled()
        assert isinstance(evict_btn, QPushButton)
        assert evict_btn.text() == "Evict"
        assert evict_btn.isEnabled()

        # Loading a model enables both btn_unload_mirror and per-row Unload
        unloaded_engine.model_id = "Cosmos.safetensors"
        dlg._update_evict_buttons()
        assert unload_btn.isEnabled()
        assert dlg.btn_unload_mirror.isEnabled()

        # CPU Mode telemetry uses CPU Mode RAM label without 'VRAM n/a'
        dlg.update_telemetry(
            ResourceSnapshot(
                timestamp=1.0,
                ram_total_gb=32.0,
                ram_avail_gb=24.5,
                health="ok",
                execution_device="cpu",
            )
        )
        cpu_text = dlg.lbl_live_telemetry.text()
        assert "CPU Mode" in cpu_text
        assert "VRAM n/a" not in cpu_text
        assert "RAM 24.5/32 GB free" in cpu_text

        # GPU Mode with missing VRAM readings stays labeled 'VRAM n/a' (not mislabeled as CPU Mode)
        dlg.update_telemetry(
            ResourceSnapshot(
                timestamp=2.0,
                ram_total_gb=32.0,
                ram_avail_gb=24.5,
                health="ok",
                execution_device="auto",
            )
        )
        gpu_missing_text = dlg.lbl_live_telemetry.text()
        assert "VRAM n/a" in gpu_missing_text
        assert "CPU Mode" not in gpu_missing_text
    finally:
        dlg.close()
