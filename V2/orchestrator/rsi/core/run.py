"""Run context: event log + artifact store + live state, with snapshots and activity recording.

``Run.emit`` is the only way components change state: it appends the event and applies it to the in-memory state
in one step, so the live state always equals ``fold(log)``. ``Run.verify()`` checks exactly that.
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Any, Callable

from . import state as S
from .artifacts import ArtifactStore
from .events import EventLog

SNAPSHOT_DIR = "snapshots"


class ActivityFailed(RuntimeError):
    pass


class Run:
    def __init__(self, run_dir: str | os.PathLike, *, clock=None, use_snapshot: bool = True):
        self.dir = Path(run_dir)
        self.log = EventLog(self.dir, **({"clock": clock} if clock else {}))
        self.artifacts = ArtifactStore(self.dir)
        self.state = self._load(use_snapshot)
        # Numbers the roles are given outside State (the task brief, set by the driver): memory prose may cite them.
        self.given_numbers: list[float] = []

    # -- state ----------------------------------------------------------------------------------------------------
    def _load(self, use_snapshot: bool) -> dict[str, Any]:
        st = None
        if use_snapshot:
            snap = self.latest_snapshot()
            if snap is not None:
                st = json.loads(snap.read_text())
        if st is None:
            st = S.empty()
        return S.fold(self.log.iter(after_seq=st["last_seq"]), st)

    def emit(self, type_: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        ev = self.log.append(type_, data)
        if ev["seq"] != self.state["last_seq"] + 1:
            # Another writer appended in between: catch up before applying ours.
            S.fold(self.log.iter(after_seq=self.state["last_seq"], upto_seq=ev["seq"] - 1), self.state)
        S.reduce(self.state, ev)
        return ev

    def refresh(self) -> None:
        S.fold(self.log.iter(after_seq=self.state["last_seq"]), self.state)

    def rebuild(self, upto_seq: int | None = None) -> dict[str, Any]:
        """Full replay from the first event (ignores snapshots). Used for rollback views and verification."""
        return S.fold(self.log.iter(upto_seq=upto_seq))

    def verify(self) -> None:
        fresh = self.rebuild()
        if _canon(fresh) != _canon(self.state):
            raise AssertionError("live state differs from a full replay of the event log")

    # -- snapshots ------------------------------------------------------------------------------------------------
    def snapshot(self) -> Path:
        d = self.dir / SNAPSHOT_DIR
        d.mkdir(exist_ok=True)
        p = d / f"state_{self.state['last_seq']:09d}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(_canon(self.state))
        os.replace(tmp, p)
        return p

    def latest_snapshot(self) -> Path | None:
        d = self.dir / SNAPSHOT_DIR
        if not d.exists():
            return None
        snaps = sorted(d.glob("state_*.json"))
        for p in reversed(snaps):  # skip snapshots ahead of the log (e.g. after a manual log truncation)
            if int(p.stem.split("_")[1]) <= self.log.last_seq:
                return p
        return None

    # -- activities -----------------------------------------------------------------------------------------------
    def activity(self, key: str, kind: str, fn: Callable[[], Any], *, store: str = "inline",
                 info: dict | None = None) -> Any:
        """Run ``fn`` at most once per key. Recorded results are returned on replay/resume without side effects.

        store="artifact" keeps the (JSON-serialisable) result in the artifact store and only its sha in the event.
        A pending intent without completion (crash mid-activity) is re-executed: callers whose side effects are not
        idempotent (job submission) must reconcile first — see ``pending_intents``.
        """
        rec = self.state["activities"].get(key)
        if rec is not None:
            return self.artifacts.get_json(rec["artifact"]) if rec.get("artifact") else rec["result"]
        if key in self.state["failed_activities"]:
            raise ActivityFailed(f"activity {key} already failed: {self.state['failed_activities'][key]['error']}")
        self.emit("intent", {"key": key, "kind": kind, "info": info})
        try:
            result = fn()
        except Exception as e:  # recorded, then re-raised
            self.emit("activity_failed", {"key": key, "kind": kind,
                                          "error": f"{type(e).__name__}: {e}"[:2000],
                                          "trace": traceback.format_exc()[-4000:]})
            raise
        if store == "artifact":
            self.emit("activity_completed", {"key": key, "kind": kind, "artifact": self.artifacts.put_json(result)})
        else:
            json.dumps(result)  # fail fast on non-serialisable inline results
            self.emit("activity_completed", {"key": key, "kind": kind, "result": result})
        return result

    def pending_intents(self, kind: str | None = None) -> dict[str, dict]:
        return {k: v for k, v in self.state["intents"].items() if kind is None or v["kind"] == kind}


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
