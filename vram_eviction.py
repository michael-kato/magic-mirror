"""Per-process GPU VRAM discovery and safe eviction across AMD KFD, DRM fdinfo, and NVIDIA."""
from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "VramProcess",
    "EvictResult",
    "list_vram_processes",
    "evict_vram_processes",
    "evict_vram_process",
]

_PROTECTED_VRAM_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "xorg", "x", "xwayland", "kwin_wayland", "kwin_x11", "gnome-shell",
        "mutter", "sway", "hyprland", "weston", "wayfire", "river", "labwc",
        "niri", "i3", "bspwm", "openbox", "xfwm4", "marco", "cinnamon",
        "plasmashell", "ksmserver", "kded5", "kded6", "sddm", "sddm-greeter",
        "gdm", "gdm3", "lightdm", "systemd", "dbus-daemon", "dbus-broker",
        "pipewire", "wireplumber", "pulseaudio", "xdg-desktop-portal",
        "xdg-desktop-portal-kde", "xdg-desktop-portal-gtk",
        "xdg-desktop-portal-hyprland", "xdg-desktop-portal-wlr",
        "dwm.exe", "explorer.exe", "csrss.exe", "winlogon.exe", "wininit.exe",
        "smss.exe", "svchost.exe", "system",
    }
)


@dataclass
class VramProcess:
    """A process currently occupying discrete GPU VRAM."""

    pid: int
    name: str
    cmdline: str
    vram_bytes: int
    source: str
    uid: int | None = None
    is_self: bool = False
    is_protected: bool = False
    can_signal: bool = False
    reason: str = ""

    @property
    def vram_mb(self) -> float:
        return self.vram_bytes / (1024.0 * 1024.0)

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / float(1024**3)


@dataclass
class EvictResult:
    """Outcome of attempting to evict a single process from VRAM."""

    pid: int
    name: str
    vram_bytes: int
    status: str  # "exited" | "killed" | "still_running" | "skipped_self" | "skipped_protected" | "permission_denied" | "not_found" | "error"
    message: str


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except Exception:
        return None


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
        pid = int(entry.name)
        total = 0
        try:
            for vf in entry.glob("vram_*"):
                val = _read_int_file(vf)
                if val is not None and val > 0:
                    total += val
        except OSError:
            continue
        if total > 0:
            out[pid] = total
    return out


def _scan_drm_fdinfo_vram_bytes(proc_root: Path = Path("/proc")) -> dict[int, int]:
    """Read per-process DRM VRAM allocations from /proc/<pid>/fdinfo/* (deduped by drm-client-id)."""
    out: dict[int, int] = {}
    if not proc_root.is_dir():
        return out
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return out
    for pid_dir in entries:
        if not pid_dir.name.isdigit():
            continue
        fdinfo_dir = pid_dir / "fdinfo"
        try:
            fd_files = list(fdinfo_dir.iterdir())
        except OSError:
            continue
        client_vram: dict[str, int] = {}
        anon_idx = 0
        for fd_file in fd_files:
            try:
                text = fd_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "drm-memory-vram:" not in text:
                continue
            client_id = ""
            vram_b = 0
            for line in text.splitlines():
                if line.startswith("drm-client-id:"):
                    client_id = line.split(":", 1)[1].strip()
                elif line.startswith("drm-memory-vram:"):
                    vram_b = max(vram_b, _parse_drm_size_bytes(line.split(":", 1)[1]))
            if vram_b > 0:
                if not client_id:
                    anon_idx += 1
                    client_id = f"anon-{anon_idx}"
                client_vram[client_id] = max(client_vram.get(client_id, 0), vram_b)
        if client_vram:
            out[int(pid_dir.name)] = sum(client_vram.values())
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
        is_self = pid == my_pid
        if not is_self and vram_b < min_bytes:
            continue

        sources: list[str] = []
        if kfd_b > 0:
            sources.append("kfd")
        if drm_b > 0:
            sources.append("drm")
        if nv_b > 0:
            sources.append("nvidia")

        name, cmdline, uid = _read_proc_identity(pid, proc_root=proc_root)
        name_l = name.lower()
        is_ancestor = pid in ancestors
        is_protected = (
            pid <= 2
            or is_ancestor
            or name_l in _PROTECTED_VRAM_PROCESS_NAMES
            or name_l.startswith("kwin")
            or name_l.startswith("xdg-desktop-portal")
        )
        same_user = (my_uid is None) or (uid is None) or (uid == my_uid) or (my_uid == 0)

        if is_self:
            reason = "Magic Mirror (unload model instead)"
            can_signal = False
        elif is_ancestor:
            reason = "Protected (parent session)"
            can_signal = False
        elif is_protected:
            reason = "Protected (desktop/system)"
            can_signal = False
        elif not same_user:
            reason = f"Other user (uid {uid})"
            can_signal = False
        else:
            reason = "User GPU app"
            can_signal = True

        rows.append(
            VramProcess(
                pid=pid,
                name=name,
                cmdline=cmdline[:240],
                vram_bytes=vram_b,
                source="+".join(sources) or "gpu",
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


def evict_vram_processes(
    pids: Sequence[int],
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
) -> list[EvictResult]:
    """
    Safely terminate selected GPU processes to free VRAM:
      - Always refuses Magic Mirror itself (`os.getpid()`), PID <= 1, and ancestor PIDs.
      - Refuses protected desktop/compositor processes unless `allow_protected=True`.
      - Sends graceful `SIGTERM` to all eligible PIDs, waits collectively up to `wait_s`,
        and escalates to `SIGKILL` only when `force=True` and the process is still alive.
    """
    my_pid = os.getpid()
    ancestors = _ancestor_pids(my_pid, proc_root=proc_root)
    known = {p.pid: p for p in list_vram_processes(min_mb=0.0, proc_root=proc_root, include_nvidia=False)}

    results: dict[int, EvictResult] = {}
    signaled: list[tuple[int, str, int]] = []

    unique_pids = list(dict.fromkeys(int(p) for p in pids))
    for pid in unique_pids:
        info = known.get(pid)
        if info is not None:
            name, vram_b, is_prot = info.name, info.vram_bytes, info.is_protected
        else:
            name, _, _ = _read_proc_identity(pid, proc_root=proc_root)
            vram_b = 0
            name_l = name.lower()
            is_prot = (
                pid <= 2
                or pid in ancestors
                or name_l in _PROTECTED_VRAM_PROCESS_NAMES
                or name_l.startswith("kwin")
                or name_l.startswith("xdg-desktop-portal")
            )

        if pid == my_pid:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_self", "Cannot evict Magic Mirror itself; use Unload Model.")
            continue
        if pid <= 1 or pid in ancestors:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_protected", "Refused to terminate init or parent session process.")
            continue
        if is_prot and not allow_protected:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_protected", f"Protected desktop/system process ({name}).")
            continue

        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append((pid, name, vram_b))
        except ProcessLookupError:
            results[pid] = EvictResult(pid, name, vram_b, "not_found", "Process already exited.")
        except PermissionError:
            results[pid] = EvictResult(pid, name, vram_b, "permission_denied", "Permission denied (owned by another user).")
        except OSError as exc:
            results[pid] = EvictResult(pid, name, vram_b, "error", str(exc))

    # Wait collectively for graceful exit after SIGTERM
    deadline = time.monotonic() + max(0.0, float(wait_s))
    pending = list(signaled)
    while pending and time.monotonic() < deadline:
        still: list[tuple[int, str, int]] = []
        for pid, name, vram_b in pending:
            if not _pid_is_alive(pid):
                results[pid] = EvictResult(pid, name, vram_b, "exited", "Terminated cleanly (SIGTERM).")
            else:
                still.append((pid, name, vram_b))
        pending = still
        if pending:
            time.sleep(0.05)

    # Final check + optional SIGKILL escalation for stubborn GPU processes
    if pending:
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

        if kill_pending:
            kill_deadline = time.monotonic() + 1.0
            while kill_pending and time.monotonic() < kill_deadline:
                still = []
                for pid, name, vram_b in kill_pending:
                    if not _pid_is_alive(pid):
                        results[pid] = EvictResult(pid, name, vram_b, "killed", "Force-evicted (SIGKILL).")
                    else:
                        still.append((pid, name, vram_b))
                kill_pending = still
                if kill_pending:
                    time.sleep(0.05)
            for pid, name, vram_b in kill_pending:
                if not _pid_is_alive(pid):
                    results[pid] = EvictResult(pid, name, vram_b, "killed", "Force-evicted (SIGKILL).")
                else:
                    results[pid] = EvictResult(pid, name, vram_b, "still_running", "Process stuck in uninterruptible sleep (D-state).")

    return [results[pid] for pid in unique_pids if pid in results]


def evict_vram_process(
    pid: int,
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
) -> EvictResult:
    """Safely evict a single process from VRAM by PID."""
    res = evict_vram_processes(
        [pid],
        force=force,
        wait_s=wait_s,
        allow_protected=allow_protected,
        proc_root=proc_root,
    )
    return res[0]
