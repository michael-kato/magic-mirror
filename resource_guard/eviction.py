"""Per-process GPU VRAM discovery and safe eviction (AMD KFD + DRM fdinfo + NVIDIA)."""
from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .models import EvictResult, VramProcess
from .telemetry import _read_int_file

_PROTECTED_VRAM_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "xorg",
        "x",
        "xwayland",
        "kwin_wayland",
        "kwin_x11",
        "gnome-shell",
        "mutter",
        "sway",
        "hyprland",
        "weston",
        "wayfire",
        "river",
        "labwc",
        "niri",
        "i3",
        "bspwm",
        "openbox",
        "xfwm4",
        "marco",
        "cinnamon",
        "plasmashell",
        "ksmserver",
        "kded5",
        "kded6",
        "sddm",
        "sddm-greeter",
        "gdm",
        "gdm3",
        "lightdm",
        "systemd",
        "dbus-daemon",
        "dbus-broker",
        "pipewire",
        "wireplumber",
        "pulseaudio",
        "xdg-desktop-portal",
        "xdg-desktop-portal-kde",
        "xdg-desktop-portal-gtk",
        "xdg-desktop-portal-hyprland",
        "xdg-desktop-portal-wlr",
        "dwm.exe",
        "explorer.exe",
        "csrss.exe",
        "winlogon.exe",
        "wininit.exe",
        "smss.exe",
        "svchost.exe",
        "system",
    }
)


def _parse_drm_size_bytes(raw_val: str) -> int:
    """Parse fdinfo memory value like '123456 KiB', '512 MiB', '2 GiB', or '4096' into bytes."""
    parts = raw_val.strip().split()
    if not parts:
        return 0
    try:
        num = float(parts[0])
    except ValueError:
        return 0
    unit = parts[1].lower() if len(parts) >= 2 else "b"
    mult = {
        "b": 1,
        "kib": 1024,
        "kb": 1024,
        "k": 1024,
        "mib": 1024**2,
        "mb": 1024**2,
        "m": 1024**2,
        "gib": 1024**3,
        "gb": 1024**3,
        "g": 1024**3,
    }.get(unit, 1)
    return max(0, int(round(num * mult)))


def _read_proc_status_fields(pid_dir: Path) -> tuple[int | None, int | None]:
    """Read (real_uid, ppid) from /proc/<pid>/status."""
    uid: int | None = None
    ppid: int | None = None
    try:
        for line in (pid_dir / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Uid:"):
                parts = line.split()
                if len(parts) >= 2:
                    uid = int(parts[1])
            elif line.startswith("PPid:"):
                parts = line.split()
                if len(parts) >= 2:
                    ppid = int(parts[1])
            if uid is not None and ppid is not None:
                break
    except Exception:
        pass
    return uid, ppid


def _ancestor_pids(start_pid: int | None = None, *, proc_root: Path = Path("/proc")) -> set[int]:
    """Collect ancestor PIDs of start_pid so we never mark our own parent shell/launcher as evictable."""
    cur = os.getpid() if start_pid is None else int(start_pid)
    ancestors: set[int] = set()
    seen: set[int] = {cur}
    for _ in range(64):
        _, ppid = _read_proc_status_fields(proc_root / str(cur))
        if ppid is None or ppid <= 0 or ppid in seen:
            break
        ancestors.add(ppid)
        seen.add(ppid)
        cur = ppid
    return ancestors


def _read_proc_identity(pid: int, *, proc_root: Path = Path("/proc")) -> tuple[str, str, int | None]:
    """Return (comm, cmdline, uid) for a Linux PID."""
    pid_dir = proc_root / str(pid)
    name = ""
    cmdline = ""
    try:
        name = (pid_dir / "comm").read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        pass
    try:
        raw_cmd = (pid_dir / "cmdline").read_bytes()
        if raw_cmd:
            cmdline = " ".join(
                part.decode("utf-8", errors="ignore") for part in raw_cmd.split(b"\x00") if part
            ).strip()
    except Exception:
        pass
    uid, _ = _read_proc_status_fields(pid_dir)
    if not name and cmdline:
        name = Path(cmdline.split()[0]).name
    if not name:
        name = f"pid-{pid}"
    return name, cmdline or name, uid


def _scan_pid_kfd_vram_bytes(pid_dir: Path) -> int:
    """Read AMD ROCm KFD compute VRAM allocations for a single PID sysfs directory."""
    total = 0
    try:
        for vf in pid_dir.glob("vram_*"):
            val = _read_int_file(vf)
            if val is not None and val > 0:
                total += val
    except OSError:
        return 0
    return total


def _scan_kfd_vram_bytes(kfd_root: Path = Path("/sys/class/kfd/kfd/proc")) -> dict[int, int]:
    """Read per-process AMD ROCm KFD compute VRAM allocations directly from kernel sysfs."""
    out: dict[int, int] = {}
    if not kfd_root.is_dir():
        return out
    try:
        entries = list(kfd_root.iterdir())
    except OSError:
        return out
    for entry in entries:
        if not entry.name.isdigit():
            continue
        total = _scan_pid_kfd_vram_bytes(entry)
        if total > 0:
            out[int(entry.name)] = total
    return out


def _parse_fdinfo_vram_entry(text: str) -> tuple[str, int]:
    """Extract (drm_client_id, vram_bytes) from a single /proc/<pid>/fdinfo/<fd> file."""
    client_id = ""
    vram_b = 0
    for line in text.splitlines():
        if line.startswith("drm-client-id:"):
            client_id = line.split(":", 1)[1].strip()
        elif line.startswith("drm-memory-vram:"):
            vram_b = max(vram_b, _parse_drm_size_bytes(line.split(":", 1)[1]))
    return client_id, vram_b


def _scan_pid_fdinfo_vram_bytes(pid_dir: Path) -> int:
    """Sum deduplicated DRM VRAM bytes across DRM fdinfo files for a single PID directory."""
    fd_dir = pid_dir / "fd"
    fdinfo_dir = pid_dir / "fdinfo"
    fdinfo_files: list[Path] = []
    try:
        with os.scandir(fd_dir) as it:
            for entry in it:
                try:
                    target = os.readlink(entry.path)
                except OSError:
                    continue
                if target.startswith("/dev/dri/"):
                    fdinfo_files.append(fdinfo_dir / entry.name)
    except PermissionError:
        return 0
    except (FileNotFoundError, NotADirectoryError):
        try:
            with os.scandir(fdinfo_dir) as it:
                fdinfo_files = [Path(entry.path) for entry in it]
        except OSError:
            return 0
    except OSError:
        return 0

    if not fdinfo_files:
        return 0

    client_vram: dict[str, int] = {}
    anon_idx = 0
    for fd_file in fdinfo_files:
        try:
            text = fd_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "drm-memory-vram:" not in text:
            continue
        client_id, vram_b = _parse_fdinfo_vram_entry(text)
        if vram_b > 0:
            if not client_id:
                anon_idx += 1
                client_id = f"anon-{anon_idx}"
            client_vram[client_id] = max(client_vram.get(client_id, 0), vram_b)
    return sum(client_vram.values()) if client_vram else 0


def _scan_drm_fdinfo_vram_bytes(proc_root: Path = Path("/proc")) -> dict[int, int]:
    """Read per-process DRM VRAM allocations from /proc/<pid>/fdinfo/* (deduped by drm-client-id)."""
    out: dict[int, int] = {}
    try:
        with os.scandir(proc_root) as it:
            for entry in it:
                name = entry.name
                if not name.isdigit():
                    continue
                vram_total = _scan_pid_fdinfo_vram_bytes(Path(entry.path))
                if vram_total > 0:
                    out[int(name)] = vram_total
    except OSError:
        return out
    return out


def _scan_nvidia_smi_vram_bytes() -> dict[int, int]:
    """Optional NVIDIA fallback via nvidia-smi when present on PATH."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    out: dict[int, int] = {}
    try:
        proc = subprocess.run(
            [exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode != 0:
            return out
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                try:
                    mib = float(parts[1])
                except ValueError:
                    continue
                if mib > 0:
                    pid = int(parts[0])
                    out[pid] = out.get(pid, 0) + int(round(mib * 1024 * 1024))
    except Exception:
        pass
    return out


def _is_protected_process(pid: int, name: str, ancestors: set[int]) -> bool:
    name_l = name.lower()
    return (
        pid <= 2
        or pid in ancestors
        or name_l in _PROTECTED_VRAM_PROCESS_NAMES
        or name_l.startswith("kwin")
        or name_l.startswith("xdg-desktop-portal")
    )


def _format_vram_sources(kfd_b: int, drm_b: int, nv_b: int) -> str:
    sources: list[str] = []
    if kfd_b > 0:
        sources.append("kfd")
    if drm_b > 0:
        sources.append("drm")
    if nv_b > 0:
        sources.append("nvidia")
    return "+".join(sources) or "gpu"


def _classify_vram_process(
    pid: int,
    name: str,
    uid: int | None,
    *,
    my_pid: int,
    my_uid: int | None,
    ancestors: set[int],
) -> tuple[bool, bool, bool, str]:
    """Return (is_self, is_protected, can_signal, reason) for a discovered GPU process."""
    is_self = pid == my_pid
    is_ancestor = pid in ancestors
    is_protected = _is_protected_process(pid, name, ancestors)
    same_user = (my_uid is None) or (uid is None) or (uid == my_uid) or (my_uid == 0)

    if is_self:
        return is_self, is_protected, False, "Magic Mirror (unload model instead)"
    if is_ancestor:
        return is_self, is_protected, False, "Protected (parent session)"
    if is_protected:
        return is_self, is_protected, False, "Protected (desktop/system)"
    if not same_user:
        return is_self, is_protected, False, f"Other user (uid {uid})"
    return is_self, is_protected, True, "User GPU app"


def list_vram_processes(
    min_mb: float = 1.0,
    *,
    proc_root: Path = Path("/proc"),
    kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
    include_nvidia: bool = True,
) -> list[VramProcess]:
    """
    List processes currently holding GPU VRAM, sorted largest-first.
    Combines AMD ROCm KFD sysfs, Linux DRM fdinfo, and optional nvidia-smi
    without initializing any GPU compute context.
    """
    kfd_map = _scan_kfd_vram_bytes(kfd_root=kfd_root)
    drm_map = _scan_drm_fdinfo_vram_bytes(proc_root=proc_root)
    nv_map = _scan_nvidia_smi_vram_bytes() if include_nvidia else {}

    all_pids = set(kfd_map) | set(drm_map) | set(nv_map)
    if not all_pids:
        return []

    my_pid = os.getpid()
    my_uid = os.getuid() if hasattr(os, "getuid") else None
    ancestors = _ancestor_pids(my_pid, proc_root=proc_root)
    min_bytes = max(0, int(float(min_mb) * 1024 * 1024))

    rows: list[VramProcess] = []
    for pid in all_pids:
        kfd_b = kfd_map.get(pid, 0)
        drm_b = drm_map.get(pid, 0)
        nv_b = nv_map.get(pid, 0)
        # Take max across KFD & DRM for the same PID to avoid double-counting ROCm processes
        vram_b = max(kfd_b, drm_b, nv_b)
        if pid != my_pid and vram_b < min_bytes:
            continue

        name, cmdline, uid = _read_proc_identity(pid, proc_root=proc_root)
        is_self, is_protected, can_signal, reason = _classify_vram_process(
            pid,
            name,
            uid,
            my_pid=my_pid,
            my_uid=my_uid,
            ancestors=ancestors,
        )
        rows.append(
            VramProcess(
                pid=pid,
                name=name,
                cmdline=cmdline[:240],
                vram_bytes=vram_b,
                source=_format_vram_sources(kfd_b, drm_b, nv_b),
                uid=uid,
                is_self=is_self,
                is_protected=is_protected,
                can_signal=can_signal,
                reason=reason,
            )
        )

    rows.sort(key=lambda r: r.vram_bytes, reverse=True)
    return rows


def _pid_is_alive(pid: int) -> bool:
    if sys.platform == "win32":
        process_query_limited = 0x1000
        still_active = 259
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return exit_code.value == still_active
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        # On Linux a zombie still responds to kill(0); check /proc/<pid>/stat state 'Z'
        stat_p = Path(f"/proc/{pid}/stat")
        if stat_p.is_file():
            txt = stat_p.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen >= 0:
                rest = txt[rparen + 1 :].lstrip()
                if rest.startswith("Z"):
                    return False
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _resolve_eviction_target(
    pid: int,
    ancestors: set[int],
    proc_root: Path,
    kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
) -> tuple[str, int, bool]:
    """Resolve (name, vram_bytes, is_protected) for a single target PID without scanning /proc."""
    name, _, _ = _read_proc_identity(pid, proc_root=proc_root)
    kfd_b = _scan_pid_kfd_vram_bytes(kfd_root / str(pid))
    drm_b = _scan_pid_fdinfo_vram_bytes(proc_root / str(pid))
    vram_b = max(kfd_b, drm_b)
    return name, vram_b, _is_protected_process(pid, name, ancestors)


def _send_sigterm_or_skip(
    pid: int,
    name: str,
    vram_b: int,
    is_prot: bool,
    *,
    my_pid: int,
    ancestors: set[int],
    allow_protected: bool,
) -> tuple[EvictResult | None, tuple[int, str, int] | None]:
    if pid == my_pid:
        return (
            EvictResult(pid, name, vram_b, "skipped_self", "Cannot evict Magic Mirror itself; use Unload Model."),
            None,
        )
    if pid <= 1 or pid in ancestors:
        return (
            EvictResult(pid, name, vram_b, "skipped_protected", "Refused to terminate init or parent session process."),
            None,
        )
    if is_prot and not allow_protected:
        return (
            EvictResult(pid, name, vram_b, "skipped_protected", f"Protected desktop/system process ({name})."),
            None,
        )
    try:
        os.kill(pid, signal.SIGTERM)
        return None, (pid, name, vram_b)
    except ProcessLookupError:
        return EvictResult(pid, name, vram_b, "not_found", "Process already exited."), None
    except PermissionError:
        return EvictResult(pid, name, vram_b, "permission_denied", "Permission denied (owned by another user)."), None
    except OSError as exc:
        return EvictResult(pid, name, vram_b, "error", str(exc)), None


def _wait_for_process_exit(
    pending: list[tuple[int, str, int]],
    deadline: float,
    *,
    status: str,
    message: str,
    results: dict[int, EvictResult],
) -> list[tuple[int, str, int]]:
    remaining = list(pending)
    while remaining and time.monotonic() < deadline:
        still: list[tuple[int, str, int]] = []
        for pid, name, vram_b in remaining:
            if not _pid_is_alive(pid):
                results[pid] = EvictResult(pid, name, vram_b, status, message)
            else:
                still.append((pid, name, vram_b))
        remaining = still
        if remaining:
            time.sleep(0.05)
    return remaining


def _escalate_to_sigkill(
    pending: list[tuple[int, str, int]],
    *,
    force: bool,
    results: dict[int, EvictResult],
) -> None:
    kill_pending: list[tuple[int, str, int]] = []
    for pid, name, vram_b in pending:
        if not _pid_is_alive(pid):
            results[pid] = EvictResult(pid, name, vram_b, "exited", "Terminated cleanly (SIGTERM).")
        elif force:
            try:
                kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
                os.kill(pid, kill_sig)
                kill_pending.append((pid, name, vram_b))
            except ProcessLookupError:
                results[pid] = EvictResult(pid, name, vram_b, "exited", "Exited before SIGKILL.")
            except PermissionError:
                results[pid] = EvictResult(pid, name, vram_b, "permission_denied", "Permission denied on SIGKILL.")
            except OSError as exc:
                results[pid] = EvictResult(pid, name, vram_b, "error", str(exc))
        else:
            results[pid] = EvictResult(
                pid,
                name,
                vram_b,
                "still_running",
                "Still running after SIGTERM — enable Force Kill (SIGKILL) to evict.",
            )

    if not kill_pending:
        return

    still_alive = _wait_for_process_exit(
        kill_pending,
        time.monotonic() + 1.0,
        status="killed",
        message="Force-evicted (SIGKILL).",
        results=results,
    )
    for pid, name, vram_b in still_alive:
        if not _pid_is_alive(pid):
            results[pid] = EvictResult(pid, name, vram_b, "killed", "Force-evicted (SIGKILL).")
        else:
            results[pid] = EvictResult(
                pid, name, vram_b, "still_running", "Process stuck in uninterruptible sleep (D-state)."
            )


def evict_vram_processes(
    pids: Sequence[int],
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
    kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
) -> list[EvictResult]:
    """
    Safely terminate selected GPU processes to free VRAM:
      - Always refuses Magic Mirror itself (`os.getpid()`), PID <= 1, and ancestor PIDs.
      - Refuses protected desktop/compositor processes unless `allow_protected=True`.
      - Sends graceful `SIGTERM` to all eligible PIDs, waits collectively up to `wait_s`,
        and escalates to `SIGKILL` only when `force=True` and the process is still alive.
    """
    unique_pids = list(dict.fromkeys(int(p) for p in pids))
    if not unique_pids:
        return []

    my_pid = os.getpid()
    ancestors = _ancestor_pids(my_pid, proc_root=proc_root)

    results: dict[int, EvictResult] = {}
    signaled: list[tuple[int, str, int]] = []

    for pid in unique_pids:
        name, vram_b, is_prot = _resolve_eviction_target(pid, ancestors, proc_root, kfd_root=kfd_root)
        immediate, queued = _send_sigterm_or_skip(
            pid,
            name,
            vram_b,
            is_prot,
            my_pid=my_pid,
            ancestors=ancestors,
            allow_protected=allow_protected,
        )
        if immediate is not None:
            results[pid] = immediate
        elif queued is not None:
            signaled.append(queued)

    pending = _wait_for_process_exit(
        signaled,
        time.monotonic() + max(0.0, float(wait_s)),
        status="exited",
        message="Terminated cleanly (SIGTERM).",
        results=results,
    )
    if pending:
        _escalate_to_sigkill(pending, force=force, results=results)

    return [results[pid] for pid in unique_pids if pid in results]


def evict_vram_process(
    pid: int,
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
    kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
) -> EvictResult:
    """Safely evict a single process from VRAM by PID."""
    res = evict_vram_processes(
        [pid],
        force=force,
        wait_s=wait_s,
        allow_protected=allow_protected,
        proc_root=proc_root,
        kfd_root=kfd_root,
    )
    return res[0]
