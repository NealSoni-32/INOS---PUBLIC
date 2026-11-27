"""Durable, observable execution of long-running commands on this
Windows / Claude Code environment.

Built after the 2026-08-29 incident (see
``Brain/06 Decisions/Decision - Long Running Task Reliability.md``): a
hand-rolled ``until grep ...; do sleep 20; done`` watcher loop was launched
as a background task to poll a ``pytest -q`` run for a "passed" line. The
run was killed before it ever wrote that line, so the loop matched nothing
and slept for ~25 hours, showing up as a permanently "running" task that
was doing no work. Separately, ``pytest -q`` buffers all output until the
end on this stdio setup, so there was zero progress visibility while it ran.

This module fixes the *class* of problem, not that one command:

* **Identity** - the wrapper records the child's PID, command, cwd and start
  time in a durable ``status.json``.
* **Progress** - it streams the child's stdout+stderr line-by-line into
  ``output.log`` (child env forced to ``PYTHONUNBUFFERED=1``) and stamps
  ``last_output_at`` / ``last_line`` on every line - a heartbeat driven by
  real output, not a fake timer. A child may emit ``CHECKPOINT: <text>``
  lines; the latest is recorded.
* **Terminal state** - on the child exiting, ``state`` becomes
  ``COMPLETED`` (rc 0) or ``FAILED`` (rc != 0), durably, with the exit code.
* **Interruption** - if the wrapper is signalled it marks ``INTERRUPTED``
  and stops the child; if the wrapper is hard-killed, ``status.json`` is
  left ``RUNNING`` with a now-dead child PID, which :func:`read_status`
  classifies as ``INTERRUPTED``. **A vanished process is never SUCCESS.**
* **No watchers** - :func:`read_status` is one synchronous read of
  ``status.json`` plus a liveness probe. It never loops, never sleeps,
  never blocks, and never kills anything. Staleness / max-runtime are
  *reported*, not enforced.
* **Duplicate guard** - starting a label that already has a ``RUNNING``
  record with a live child raises :class:`DuplicateRunError`. A ``RUNNING``
  record whose child is dead is archived and the new run proceeds.

Pure standard library. Touches no strategy / backtest / research-methodology
code. Nothing here launches a campaign, a select, a finalize, a holdout, or
any trading.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

#: Default location for run state. Under research/reports/ which is
#: git-ignored (generated-on-disk artifacts), same as the campaign heartbeat.
DEFAULT_BASE_DIR: Path = Path(__file__).resolve().parent / "reports" / "runs"

#: Rewrite status.json at most this often for progress updates (state
#: changes, checkpoints and the terminal write always flush immediately).
_STATUS_WRITE_INTERVAL_SECONDS = 2.0

#: Longest last_line we keep in status.json.
_MAX_LINE = 500


class DuplicateRunError(RuntimeError):
    """Raised by :func:`run` when a label already has a live RUNNING record."""


# --------------------------------------------------------------------------
# Process liveness (never uses os.kill on Windows - sig 0 there TERMINATES)
# --------------------------------------------------------------------------

def _pid_alive(pid: int | None) -> bool:
    """True if ``pid`` names a currently-running process.

    Windows: never use ``os.kill(pid, 0)`` - a non-CTRL signal there calls
    ``TerminateProcess``. Instead open the process with SYNCHRONIZE (always
    grantable for our own children) and ask ``WaitForSingleObject`` whether
    its object is signalled; a running process is not signalled
    (``WAIT_TIMEOUT``). Falls back to the exit-code probe if that OpenProcess
    is denied. (Limitation: a process that exits with code exactly 259 and
    whose handle we cannot open for SYNCHRONIZE would read as alive - noted
    in the decision doc; the durable COMPLETED/FAILED state written by the
    wrapper itself is unaffected.)
    """
    if not pid:
        return False
    if os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        WAIT_TIMEOUT = 0x00000102
        STILL_ACTIVE = 259

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = ctypes.c_void_p
        k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.WaitForSingleObject.restype = ctypes.c_uint32
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.GetExitCodeProcess.restype = ctypes.c_int
        k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k.CloseHandle.argtypes = [ctypes.c_void_p]

        handle = k.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if handle:
            try:
                return k.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
            finally:
                k.CloseHandle(handle)
        handle = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_uint32()
            if not k.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _now() -> str:
    return datetime.now().isoformat()


def _run_dir(label: str, base_dir: Path | str) -> Path:
    if not label or any(c in label for c in r'\/:*?"<>|' + "\0"):
        raise ValueError(f"invalid run label: {label!r}")
    return Path(base_dir) / label


def _write_status(run_dir: Path, payload: dict) -> None:
    """Atomic status write with a short bounded retry. A write failure must
    never take down the wrapped command (mirrors campaign._write_heartbeat);
    the retry covers a transient Windows sharing violation when a concurrent
    reader has status.json open at the instant of ``replace()`` - important
    for the *terminal* write, which has no later write to correct it."""
    for attempt in range(4):
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            tmp = run_dir / "status.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(run_dir / "status.json")
            return
        except OSError:
            if attempt == 3:
                return
            time.sleep(0.05)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def run(
    label: str,
    cmd: Sequence[str],
    *,
    base_dir: Path | str = DEFAULT_BASE_DIR,
    cwd: Path | str | None = None,
    stale_seconds: float | None = None,
    max_seconds: float | None = None,
    expected_seconds: float | None = None,
) -> int:
    """Run ``cmd`` to completion, recording durable status the whole time.

    Args:
        label: Unique name for this run (also the sub-directory name).
        cmd: The command + args to execute.
        base_dir: Where ``<label>/`` state lives.
        cwd: Working directory for the child (default: current).
        stale_seconds: Reported (not enforced) "no new output for this long
            while still alive" threshold. None disables the STALE check.
        max_seconds: Reported (not enforced) absolute-runtime threshold.
            None disables the MAX_EXCEEDED check.
        expected_seconds: Advisory only, stored for the operator.

    Returns:
        The child's exit code.

    Raises:
        DuplicateRunError: If ``label`` already has a RUNNING record with a
            live child process.
    """
    run_dir = _run_dir(label, base_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "output.log"
    status_path = run_dir / "status.json"

    payload: dict = {
        "label": label,
        "cmd": list(cmd),
        "cwd": str(cwd or os.getcwd()),
        "wrapper_pid": os.getpid(),
        "child_pid": None,
        "started_at": _now(),
        "state": "RUNNING",
        "exit_code": None,
        "ended_at": None,
        "lines": 0,
        "last_line": "",
        "last_output_at": _now(),
        "last_checkpoint": None,
        "last_checkpoint_at": None,
        "stale_seconds": stale_seconds,
        "max_seconds": max_seconds,
        "expected_seconds": expected_seconds,
    }

    # Atomically claim the label's status slot. O_EXCL means exactly one of
    # two racing run() calls wins; the loser re-checks and either refuses
    # (a live prior run) or archives a dead leftover and claims it. This is
    # the guard against a second concurrent launch leaving the first child
    # running untracked - the exact "untracked long process" this tool exists
    # to prevent.
    for _ in range(3):
        try:
            fd = os.open(status_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            break
        except FileExistsError:
            prior = _load_raw(run_dir)
            if (
                prior is not None
                and not prior.get("__malformed__")
                and prior.get("state") == "RUNNING"
                and (_pid_alive(prior.get("wrapper_pid")) or _pid_alive(prior.get("child_pid")))
            ):
                raise DuplicateRunError(
                    f"run {label!r} is already RUNNING "
                    f"(wrapper pid {prior.get('wrapper_pid')}, child pid {prior.get('child_pid')}); "
                    f"see {status_path}"
                )
            # a dead / malformed leftover - archive it and retry the claim.
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            try:
                status_path.replace(run_dir / f"status.{stamp}.json")
            except OSError:
                pass
    else:
        raise DuplicateRunError(f"could not claim the status slot for run {label!r} at {status_path}")

    child_env = dict(os.environ)
    child_env.setdefault("PYTHONUNBUFFERED", "1")

    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        text=True,
    )
    payload["child_pid"] = proc.pid
    _write_status(run_dir, payload)

    interrupted = threading.Event()

    def _on_signal(_signum, _frame):
        interrupted.set()
        try:
            proc.terminate()
        except OSError:
            pass

    previous_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.signal(sig, _on_signal)
        except (ValueError, OSError):  # not in main thread / unsupported
            pass

    last_write = 0.0
    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                try:
                    log.write(raw if raw.endswith("\n") else raw + "\n")
                    log.flush()
                except OSError:
                    pass  # a log-write failure must not kill the wrapped job
                payload["lines"] += 1
                payload["last_line"] = line[:_MAX_LINE]
                payload["last_output_at"] = _now()
                if line.strip().startswith("CHECKPOINT:"):
                    payload["last_checkpoint"] = line.split("CHECKPOINT:", 1)[1].strip()
                    payload["last_checkpoint_at"] = _now()
                    _write_status(run_dir, payload)
                    last_write = _monotonic()
                elif _monotonic() - last_write >= _STATUS_WRITE_INTERVAL_SECONDS:
                    _write_status(run_dir, payload)
                    last_write = _monotonic()
        proc.wait()
    finally:
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    payload["exit_code"] = proc.returncode
    payload["ended_at"] = _now()
    if interrupted.is_set():
        payload["state"] = "INTERRUPTED"
    elif proc.returncode == 0:
        payload["state"] = "COMPLETED"
    else:
        payload["state"] = "FAILED"
    _write_status(run_dir, payload)
    return proc.returncode if proc.returncode is not None else -1


def _monotonic() -> float:
    import time

    return time.monotonic()


# --------------------------------------------------------------------------
# read_status  (single synchronous read - no loop, no sleep, no kill)
# --------------------------------------------------------------------------

def _load_raw(run_dir: Path) -> dict | None:
    path = run_dir / "status.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"__malformed__": True}


def read_status(label: str, *, base_dir: Path | str = DEFAULT_BASE_DIR, now: datetime | None = None) -> dict | None:
    """Return the durable state of ``label``, with derived health fields.

    Never blocks, never loops, never sleeps, never kills. Returns ``None``
    if the label has no run directory at all.

    The ``health`` field is one of:
        ``COMPLETED`` / ``FAILED`` / ``INTERRUPTED`` - terminal, from disk.
        ``INTERRUPTED`` - state is RUNNING but the child pid is not alive
            (the wrapper was hard-killed; the job did NOT succeed).
        ``MAX_EXCEEDED`` - RUNNING, alive, elapsed > ``max_seconds``.
        ``STALE`` - RUNNING, alive, no new output for > ``stale_seconds``.
        ``HEALTHY`` - RUNNING, alive, within thresholds (or none set).
        ``UNKNOWN`` - the status file is unreadable / malformed.
        ``NOT_FOUND`` - never returned (that case yields ``None``).
    """
    run_dir = _run_dir(label, base_dir)
    raw = _load_raw(run_dir)
    if raw is None:
        return None
    now = now or datetime.now()

    if raw.get("__malformed__"):
        return {"label": label, "state": "UNKNOWN", "health": "UNKNOWN",
                "run_dir": str(run_dir), "child_alive": False}

    st = dict(raw)
    st["run_dir"] = str(run_dir)
    st["child_alive"] = _pid_alive(st.get("child_pid"))
    # The wrapper is what maintains the heartbeat. If it is gone while the
    # record still says RUNNING it died abnormally (a normal exit always
    # writes a terminal state first) - so the run is interrupted and now
    # unmonitored, even if the child was orphaned and is still executing.
    st["wrapper_alive"] = _pid_alive(st.get("wrapper_pid"))

    def _age(field: str) -> float | None:
        value = st.get(field)
        if not value:
            return None
        try:
            return (now - datetime.fromisoformat(value)).total_seconds()
        except (TypeError, ValueError):
            return None

    st["elapsed_seconds"] = _age("started_at")
    st["last_output_age_seconds"] = _age("last_output_at")

    state = st.get("state")
    if state in ("COMPLETED", "FAILED", "INTERRUPTED"):
        st["health"] = state
    elif state == "RUNNING":
        if not st["wrapper_alive"] or not st["child_alive"]:
            st["health"] = "INTERRUPTED"
        elif st.get("max_seconds") and (st["elapsed_seconds"] or 0) > st["max_seconds"]:
            st["health"] = "MAX_EXCEEDED"
        elif st.get("stale_seconds") and (st["last_output_age_seconds"] or 0) > st["stale_seconds"]:
            st["health"] = "STALE"
        else:
            st["health"] = "HEALTHY"
    else:
        st["health"] = "UNKNOWN"
    return st


def list_runs(*, base_dir: Path | str = DEFAULT_BASE_DIR) -> list[dict]:
    """Every run under ``base_dir``, newest ``started_at`` first."""
    base = Path(base_dir)
    if not base.exists():
        return []
    out = []
    for child in base.iterdir():
        if child.is_dir() and (child / "status.json").exists():
            st = read_status(child.name, base_dir=base)
            if st is not None:
                out.append(st)
    return sorted(out, key=lambda s: s.get("started_at") or "", reverse=True)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

_HEALTH_EXIT = {
    "COMPLETED": 0, "HEALTHY": 0,
    "FAILED": 1,
    "INTERRUPTED": 2,
    "STALE": 3,
    "MAX_EXCEEDED": 4,
    "UNKNOWN": 5,
}


def _fmt(st: dict) -> str:
    def _dur(s):
        if s is None:
            return "?"
        s = int(s)
        h, s = divmod(s, 3600)
        m, s = divmod(s, 60)
        return (f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s")

    return (
        f"{st.get('label'):<24} {st.get('health'):<12} state={st.get('state'):<11} "
        f"pid={st.get('child_pid')} alive={st.get('child_alive')} "
        f"elapsed={_dur(st.get('elapsed_seconds'))} "
        f"last_output={_dur(st.get('last_output_age_seconds'))} ago\n"
        f"  cmd: {' '.join(st.get('cmd', []))}\n"
        f"  last: {st.get('last_line', '')!r}"
        + (f"\n  checkpoint: {st.get('last_checkpoint')}" if st.get("last_checkpoint") else "")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research.longrun", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run a command with durable status")
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    p_run.add_argument("--cwd", default=None)
    p_run.add_argument("--stale-seconds", type=float, default=None)
    p_run.add_argument("--max-seconds", type=float, default=None)
    p_run.add_argument("--expected-seconds", type=float, default=None)
    p_run.add_argument("command", nargs=argparse.REMAINDER,
                       help="the command to run, after a '--' separator")

    p_status = sub.add_parser("status", help="print a run's durable status (single read)")
    p_status.add_argument("--label", default=None)
    p_status.add_argument("--all", action="store_true")
    p_status.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    p_status.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        command = args.command
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            parser.error("no command given (use: ... run --label X -- <cmd> <args...>)")
        try:
            return run(
                args.label, command, base_dir=args.base_dir, cwd=args.cwd,
                stale_seconds=args.stale_seconds, max_seconds=args.max_seconds,
                expected_seconds=args.expected_seconds,
            )
        except DuplicateRunError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 6

    # status
    if args.all or not args.label:
        runs = list_runs(base_dir=args.base_dir)
        if args.json:
            print(json.dumps(runs, indent=2, sort_keys=True, default=str))
        elif not runs:
            print("(no runs recorded)")
        else:
            for st in runs:
                print(_fmt(st))
                print("-" * 60)
        return 0
    st = read_status(args.label, base_dir=args.base_dir)
    if st is None:
        print(f"NOT_FOUND: no run recorded for {args.label!r}", file=sys.stderr)
        return 5
    if args.json:
        print(json.dumps(st, indent=2, sort_keys=True, default=str))
    else:
        print(_fmt(st))
    return _HEALTH_EXIT.get(st.get("health"), 5)


if __name__ == "__main__":
    raise SystemExit(main())
