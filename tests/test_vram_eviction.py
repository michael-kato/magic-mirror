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
    finally:
        dlg.close()


def test_scan_drm_fdinfo_prefilters_dev_dri_symlinks_and_skips_non_gpu_fdinfo(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import resource_guard.eviction as eviction_mod

    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # Non-numeric /proc entries should be ignored before Path construction
    (proc_root / "cpuinfo").write_text("processor: 0\n", encoding="utf-8")

    # PID 101: has /proc/101/fd with 2 /dev/dri/ symlinks (duplicate client-id) + 1 /dev/dri/ card + non-GPU fds
    pid_gpu = proc_root / "101"
    (pid_gpu / "fd").mkdir(parents=True)
    (pid_gpu / "fdinfo").mkdir(parents=True)
    fd_specs = {
        "3": ("/dev/dri/renderD128", "drm-client-id:\t42\ndrm-memory-vram:\t512 MiB\n"),
        "4": ("/dev/dri/renderD128", "drm-client-id:\t42\ndrm-memory-vram:\t512 MiB\n"),
        "5": ("/dev/dri/card0", "drm-client-id:\t43\ndrm-memory-vram:\t256 MiB\n"),
        # Non-GPU descriptors with sentinel VRAM strings that must NEVER be opened or parsed
        "6": ("socket:[12345]", "drm-client-id:\t99\ndrm-memory-vram:\t999 MiB\n"),
        "7": ("pipe:[67890]", "drm-client-id:\t98\ndrm-memory-vram:\t888 MiB\n"),
        "8": ("/tmp/regular_file.txt", "drm-client-id:\t97\ndrm-memory-vram:\t777 MiB\n"),
        "9": ("/dev/dri_fake/renderD128", "drm-client-id:\t96\ndrm-memory-vram:\t666 MiB\n"),
    }
    for fd_name, (target, body) in fd_specs.items():
        os.symlink(target, pid_gpu / "fd" / fd_name)
        (pid_gpu / "fdinfo" / fd_name).write_text(body, encoding="utf-8")

    # PID 102: has /proc/102/fd with only non-GPU fds -> zero fdinfo opens
    pid_non_gpu = proc_root / "102"
    (pid_non_gpu / "fd").mkdir(parents=True)
    (pid_non_gpu / "fdinfo").mkdir(parents=True)
    for fd_name in ("0", "1", "2"):
        os.symlink(f"anon_inode:[eventfd:{fd_name}]", pid_non_gpu / "fd" / fd_name)
        (pid_non_gpu / "fdinfo" / fd_name).write_text(
            "drm-client-id:\t77\ndrm-memory-vram:\t123 MiB\n", encoding="utf-8"
        )

    # PID 103: missing fd/ directory -> falls back to scanning fdinfo/ directly
    pid_fallback = proc_root / "103"
    (pid_fallback / "fdinfo").mkdir(parents=True)
    (pid_fallback / "fdinfo" / "3").write_text(
        "drm-client-id:\t55\ndrm-memory-vram:\t128 MiB\n", encoding="utf-8"
    )

    # PID 104: PermissionError on scandir(fd) -> returns 0 immediately without touching fdinfo/
    pid_denied = proc_root / "104"
    (pid_denied / "fd").mkdir(parents=True)
    (pid_denied / "fdinfo").mkdir(parents=True)
    (pid_denied / "fdinfo" / "3").write_text(
        "drm-client-id:\t66\ndrm-memory-vram:\t512 MiB\n", encoding="utf-8"
    )

    real_scandir = os.scandir

    def _spy_scandir(path: Any) -> Any:
        if Path(path) == pid_denied / "fd":
            raise PermissionError("Permission denied")
        return real_scandir(path)

    opened_fdinfo: list[tuple[str, str]] = []
    real_read_text = Path.read_text

    def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.parent.name == "fdinfo":
            opened_fdinfo.append((self.parent.parent.name, self.name))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(eviction_mod.os, "scandir", _spy_scandir)
    monkeypatch.setattr(Path, "read_text", _spy_read_text)

    vram_map = eviction_mod._scan_drm_fdinfo_vram_bytes(proc_root)

    # Exact deduplicated totals: PID 101 = 512 + 256 MiB, PID 103 = 128 MiB; PID 102 & 104 absent
    assert vram_map == {
        101: (512 + 256) * 1024**2,
        103: 128 * 1024**2,
    }
    # Only the 3 /dev/dri/ descriptors on PID 101 and the 1 fallback descriptor on PID 103 were opened
    assert sorted(opened_fdinfo) == [
        ("101", "3"),
        ("101", "4"),
        ("101", "5"),
        ("103", "3"),
    ]


def test_evict_vram_processes_scopes_lookup_without_full_proc_scan(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import resource_guard.eviction as eviction_mod

    proc_root = tmp_path / "proc"
    kfd_root = tmp_path / "kfd"
    proc_root.mkdir()
    kfd_root.mkdir()

    my_uid = getattr(os, "getuid", lambda: 1000)()

    # Target PID 88001: protected compositor with both KFD (2 GiB) and DRM (512 MiB) -> max = 2 GiB
    target_pid = 88001
    _write_fake_proc(
        proc_root,
        target_pid,
        comm="kwin_wayland",
        cmdline="/usr/bin/kwin_wayland",
        uid=my_uid,
        ppid=1,
        fdinfo_entries=["drm-client-id:\t1\ndrm-memory-vram:\t512 MiB\n"],
    )
    (kfd_root / str(target_pid)).mkdir()
    (kfd_root / str(target_pid) / "vram_0").write_text(str(2 * 1024**3), encoding="ascii")

    # Unrelated PID 88002: must never be scanned during eviction of target_pid
    unrelated_pid = 88002
    _write_fake_proc(
        proc_root,
        unrelated_pid,
        comm="blender",
        cmdline="/usr/bin/blender",
        uid=my_uid,
        ppid=1,
        fdinfo_entries=["drm-client-id:\t2\ndrm-memory-vram:\t4096 MiB\n"],
    )

    def _fail_list_vram_processes(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evict_vram_processes must not call list_vram_processes")

    def _fail_scan_drm_all(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evict_vram_processes must not scan all of /proc")

    scanned_pids: list[str] = []
    real_scan_pid_fdinfo = eviction_mod._scan_pid_fdinfo_vram_bytes

    def _spy_scan_pid_fdinfo(pid_dir: Path) -> int:
        scanned_pids.append(pid_dir.name)
        return real_scan_pid_fdinfo(pid_dir)

    monkeypatch.setattr(eviction_mod, "list_vram_processes", _fail_list_vram_processes)
    monkeypatch.setattr(eviction_mod, "_scan_drm_fdinfo_vram_bytes", _fail_scan_drm_all)
    monkeypatch.setattr(eviction_mod, "_scan_pid_fdinfo_vram_bytes", _spy_scan_pid_fdinfo)

    results = eviction_mod.evict_vram_processes(
        [target_pid],
        proc_root=proc_root,
        kfd_root=kfd_root,
    )

    assert len(results) == 1
    assert results[0].pid == target_pid
    assert results[0].name == "kwin_wayland"
    assert results[0].vram_bytes == 2 * 1024**3
    assert results[0].status == "skipped_protected"
    assert scanned_pids == [str(target_pid)]

