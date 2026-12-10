#!/usr/bin/env python3
"""``rsi-smoke``: an engineer session's smoke test, run as a GPU job by the orchestrator.

The session machine runs no training, solver or program: ``rsi-smoke`` copies the workspace (without ``.git`` and
``.smoke``) to ``.smoke/jobs/<id>/src``, writes ``request.json`` and waits up to WAIT_S seconds; the orchestrator
submits the task's smoke command there as a job and keeps ``status.json`` current. ``rsi-smoke wait [id]`` waits again.
On completion it prints the state, exit code and the end of the job's log; the job's outputs stay in
``.smoke/jobs/<id>/out``. Standard library only: it runs inside the session sandbox. Installed by the driver as
``.smoke/bin/rsi-smoke``.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

WAIT_S = 100.0          # under the session's 2-minute command limit
POLL_S = 5.0
TERMINAL = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "LOST", "REFUSED")


def _root() -> Path:
    return Path(os.environ.get("RSI_SMOKE_JOBS") or ".smoke/jobs")


def _status(d: Path) -> dict:
    try:
        return json.loads((d / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def _report(d: Path, st: dict) -> None:
    print(f"smoke job {d.name}: {st.get('state')} exit {st.get('exit_code')} on {st.get('gpu_type') or '?'}"
          + (f" after {st['elapsed_s']:.0f} s" if isinstance(st.get("elapsed_s"), (int, float)) else ""))
    if st.get("reason"):
        print(f"reason: {st['reason']}")
    out = d / "out"
    logs = sorted(out.glob("slurm-*.out")) if out.is_dir() else []
    if logs:
        lines = logs[-1].read_text(errors="replace").splitlines()
        print(f"--- last {min(40, len(lines))} lines of {logs[-1]} ---")
        print("\n".join(lines[-40:]))
    if out.is_dir():
        print(f"outputs in {out}: " + ", ".join(sorted(p.name for p in out.iterdir())[:30]))


def _wait(d: Path) -> int:
    t0, last = time.monotonic(), None
    while True:
        st = _status(d)
        state = st.get("state") or "REQUESTED"
        if state != last:
            print(f"[{time.monotonic() - t0:5.0f} s] {state}" + (f": {st['reason']}" if st.get("reason")
                                                                 and state not in TERMINAL else ""), flush=True)
            last = state
        if state in TERMINAL:
            _report(d, st)
            return 0 if state == "COMPLETED" and st.get("exit_code") in (0, None) else 1
        if time.monotonic() - t0 >= WAIT_S:
            print(f"smoke job {d.name} is still {state}; run `rsi-smoke wait {d.name}` to keep waiting")
            return 2
        time.sleep(POLL_S)


def main(argv: list[str]) -> int:
    root = _root()
    if argv[:1] == ["wait"]:
        ids = sorted((int(p.name) for p in root.glob("*") if p.name.isdigit()), reverse=True)
        jid = argv[1] if len(argv) > 1 else (str(ids[0]) if ids else None)
        if jid is None or not (root / jid / "request.json").exists():
            print("no smoke job to wait for")
            return 2
        return _wait(root / jid)
    if argv:
        print(__doc__.strip().splitlines()[0] + "\nusage: rsi-smoke | rsi-smoke wait [id]")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    n = 1 + max((int(p.name) for p in root.glob("*") if p.name.isdigit()), default=0)
    d = root / str(n)
    shutil.copytree(".", d / "src", ignore=shutil.ignore_patterns(".git", ".smoke"), symlinks=True)
    (d / "out").mkdir()
    tmp = d / "request.json.tmp"
    tmp.write_text(json.dumps({"id": n, "ts": time.time()}))
    os.replace(tmp, d / "request.json")
    print(f"smoke job {n} requested (workspace copied to {d / 'src'})", flush=True)
    return _wait(d)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
