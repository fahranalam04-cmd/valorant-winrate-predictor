"""When the extra fetcher may run, and whether anything else is using the key.

The API key's quota is one fixed window a minute shared by every process that
uses it (docs/API-NOTES.md). The nightly crawler spends each window down from
02:00 to 08:00, and the live dashboard needs the whole window inside agent
select. So the extra fetcher:

* never runs between 01:30 and 08:30 local time, and stops itself a few
  minutes before 01:30 (a request in flight can take TIMEOUT seconds);
* refuses to start, and pauses, while any other valwr process that fetches
  is running (crawler, supervisor, dashboard, live view, replay --fetch,
  another live `fetch_extra run`; the lock file also stops a second run);
* stands aside while VALORANT runs, exactly as the crawler does (F49).
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from typing import Callable

# The forbidden window, local time: [QUIET_START, QUIET_END).
QUIET_START = dtime(1, 30)
QUIET_END = dtime(8, 30)
# Requests stop this long before QUIET_START, so one in flight (30 s timeout)
# and the limiter's own sleep cannot carry the process past it.
STOP_MARGIN = timedelta(minutes=3)

# Command lines of valwr processes that spend the API quota. Matched on the
# command line, never on the process name alone (see stop.bat). The watchdog
# itself fetches nothing; a crawler it starts is matched on its own.
FETCHER_PATTERN = re.compile(
    r"valwr\.collect(?!\.watchdog)|valwr\.dash|valwr\.live|valwr\.check|replay_mine",
    re.IGNORECASE)
# Another fetch_extra counts only when it is a live `run`: `status`, `export`
# and `run --dry-run` send nothing, and treating them as fetchers let a status
# check stop the running pilot.
EXTRA_RUN = re.compile(r"fetch_extra\S*\s(?:.*\s)?run(?:\s|$)", re.IGNORECASE)


def _is_fetcher(cmdline: str) -> bool:
    if FETCHER_PATTERN.search(cmdline):
        return True
    return bool(EXTRA_RUN.search(cmdline)) and "--dry-run" not in cmdline


class NotAllowed(RuntimeError):
    """A guard refused: the reason is the message."""


def in_quiet_hours(now: datetime) -> bool:
    t = now.time()
    return QUIET_START <= t < QUIET_END


def deadline_for(now: datetime, until: dtime | None = None) -> datetime:
    """When requests must stop: the next QUIET_START minus the margin, or an
    earlier `until` (never a later one)."""
    if in_quiet_hours(now):
        raise NotAllowed(f"{now:%H:%M} is inside the quiet hours "
                         f"{QUIET_START:%H:%M}-{QUIET_END:%H:%M}; the crawler owns the key")
    day = now.date() if now.time() < QUIET_START else now.date() + timedelta(days=1)
    hard = datetime.combine(day, QUIET_START) - STOP_MARGIN
    if until is not None:
        day_u = now.date() if now.time() < until else now.date() + timedelta(days=1)
        soft = datetime.combine(day_u, until)
        if soft < hard:
            return soft
    return hard


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    cmdline: str


def list_python_processes() -> list[Proc]:
    """Every running python/pythonw process with its command line, via CIM
    (wmic is gone from current Windows builds; see stop.bat)."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
              "ForEach-Object { \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.CommandLine)\" }")
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as e:
        # Unable to look is not the same as nothing running: refuse.
        raise NotAllowed(f"could not list processes to check for other fetchers ({e})") from e
    procs = []
    for line in r.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0].isdigit():
            procs.append(Proc(int(parts[0]), int(parts[1] or 0), parts[2]))
    # This process is a python process, so a list without it is not the list.
    if r.returncode or os.getpid() not in {p.pid for p in procs}:
        raise NotAllowed("could not list processes to check for other fetchers "
                         f"(exit {r.returncode}, {len(procs)} found)")
    return procs


def other_fetchers(procs: list[Proc], own_pid: int | None = None,
                   own_ppid: int | None = None) -> list[Proc]:
    """Processes that spend the quota, other than this one.

    A venv's python.exe on Windows is a launcher that starts the real
    interpreter as a child with the same command line, so this process's
    parent and children are this process too, not another fetcher.
    """
    me = os.getpid() if own_pid is None else own_pid
    parent = os.getppid() if own_ppid is None else own_ppid
    mine = {me, parent} | {p.pid for p in procs if p.ppid == me}
    # The launcher's parent is the shell; only exclude the parent if it is
    # itself running fetch_extra (i.e. it is the launcher of this process).
    parent_proc = next((p for p in procs if p.pid == parent), None)
    if parent_proc is not None and "fetch_extra" not in parent_proc.cmdline.lower():
        mine.discard(parent)
    return [p for p in procs if p.pid not in mine and _is_fetcher(p.cmdline or "")]


class Lock:
    """One fetch_extra at a time: an exclusive lock file holding the pid."""

    def __init__(self, path: Path, pid_alive: Callable[[int], bool] | None = None):
        self.path = Path(path)
        self.pid_alive = pid_alive or _pid_alive
        self.held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(self.path.read_text(encoding="utf-8").split()[0])
                except (OSError, ValueError, IndexError):
                    pid = -1
                if pid > 0 and self.pid_alive(pid):
                    raise NotAllowed(
                        f"another fetch_extra holds {self.path} (pid {pid})") from None
                self.path.unlink(missing_ok=True)       # stale: its owner is gone
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()} {datetime.now():%Y-%m-%dT%H:%M:%S}\n")
            self.held = True
            return
        raise NotAllowed(f"could not take {self.path}")

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def lower_own_priority() -> str:
    """Run this process below normal priority so it never competes with the
    desktop. Only this process is touched."""
    if os.name != "nt":
        try:
            os.nice(10)
            return "nice +10"
        except OSError:
            return "priority unchanged"
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # HANDLE is pointer-sized: without these, the pseudo-handle -1 is passed
    # as a 32-bit int and the call fails on 64-bit Windows.
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.SetPriorityClass.restype = wintypes.BOOL
    BELOW_NORMAL_PRIORITY_CLASS = 0x4000
    ok = k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    return "below-normal priority" if ok else "priority unchanged"
