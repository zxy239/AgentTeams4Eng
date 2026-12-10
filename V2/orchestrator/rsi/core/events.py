"""Append-only event log: the single source of truth of a run.

Each line of ``events.jsonl`` is one JSON object ``{"seq", "ts", "type", "data"}``. Appends take an exclusive
``flock`` and are fsync'ed, so a crash can at worst leave one torn trailing line, which is repaired on open.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any, Iterator

EVENTS_FILE = "events.jsonl"


class EventLogError(RuntimeError):
    pass


class EventLog:
    def __init__(self, run_dir: str | os.PathLike, clock=time.time):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / EVENTS_FILE
        self._clock = clock
        self.path.touch(exist_ok=True)
        repaired = self._repair_tail()
        self.last_seq = self._scan_last_seq()
        if repaired is not None:
            self.append("log_repaired", {"dropped_bytes": repaired})

    # -- integrity -------------------------------------------------------------------------------------------------
    def _repair_tail(self) -> int | None:
        """Truncate a torn last line (no trailing newline or invalid JSON). Returns dropped byte count or None."""
        with open(self.path, "r+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                data = f.read()
                if not data:
                    return None
                if data.endswith(b"\n"):
                    last = data.rstrip(b"\n").rsplit(b"\n", 1)[-1]
                    try:
                        json.loads(last)
                        return None
                    except json.JSONDecodeError:
                        pass
                    keep = data.rstrip(b"\n").rfind(b"\n") + 1
                else:
                    keep = data.rfind(b"\n") + 1
                f.truncate(keep)
                f.flush()
                os.fsync(f.fileno())
                return len(data) - keep
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _scan_last_seq(self) -> int:
        last = 0
        for ev in self.iter():
            if ev["seq"] != last + 1:
                raise EventLogError(f"non-contiguous seq: {last} -> {ev['seq']} in {self.path}")
            last = ev["seq"]
        return last

    # -- write -----------------------------------------------------------------------------------------------------
    def append(self, type_: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        if not isinstance(type_, str) or not type_:
            raise ValueError("event type must be a non-empty string")
        with open(self.path, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                # Another process may have appended since we last looked: re-read the tail seq under the lock.
                seq = self._tail_seq_locked(f) + 1
                ev = {"seq": seq, "ts": round(self._clock(), 3), "type": type_, "data": data or {}}
                line = json.dumps(ev, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                f.seek(0, os.SEEK_END)
                f.write(line.encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        self.last_seq = seq
        return ev

    @staticmethod
    def _tail_seq_locked(f) -> int:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return 0
        back = min(size, 65536)
        while True:
            f.seek(size - back)
            chunk = f.read(back)
            lines = chunk.rstrip(b"\n").split(b"\n")
            if len(lines) > 1 or back == size:
                return json.loads(lines[-1])["seq"]
            back = min(size, back * 2)

    # -- read ------------------------------------------------------------------------------------------------------
    def iter(self, after_seq: int = 0, upto_seq: int | None = None) -> Iterator[dict[str, Any]]:
        with open(self.path, "rb") as f:
            for raw in f:
                if not raw.endswith(b"\n"):
                    break  # torn tail being written right now; ignore
                ev = json.loads(raw)
                if ev["seq"] <= after_seq:
                    continue
                if upto_seq is not None and ev["seq"] > upto_seq:
                    break
                yield ev

    def all(self) -> list[dict[str, Any]]:
        return list(self.iter())
