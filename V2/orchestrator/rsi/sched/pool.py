"""Pool of backends: backend choice, the idempotent submission protocol, polling, charging and metric ingestion.

Submission protocol (``Pool.submit``), for activity key ``submit:<spec.key>`` (``#n`` suffix for retries after a
recorded failure):
1. a job already in ``state.jobs`` -> return its id (no side effects);
2. a completed activity without ``job_submitted`` (crash after completion) -> emit ``job_submitted`` from the record;
3. a pending intent (crash between intent and completion) or a retry after a failed attempt -> ``reconcile([key])``
   on the backend recorded in the intent (all backends if unknown) and adopt the found job instead of resubmitting;
   if reconcile cannot answer (cluster unreachable) nothing is submitted now (returns None, retried next tick);
4. otherwise pick a backend with capacity and submit through ``Run.activity``; then emit ``job_submitted``.

Backend choice (``Pool.pick``) watches free GPUs on every cluster instead of a fixed order. Each backend that accepts
the job and has quota left reports ``availability`` (free GPUs per type, competing queue, our own pending jobs):
1. a GPU startable now (free minus our own pending jobs) -> the fastest such GPU (A100-equivalent factor), ties by
   configured order;
2. otherwise a backend where fewer than ``max_queued_per_backend`` of our jobs are already waiting -> fewest of ours
   waiting, then shortest competing queue per free GPU;
3. backends that cannot report availability come after those, in configured order.
When every backend is known to be busy and already holds enough of our waiting jobs, nothing is submitted now: the
job stays in the buffer and is placed as soon as a GPU frees anywhere (no job is committed to one cluster's queue
while another may free up first). The backend then picks the GPU type itself (e.g. a Slurm gres).
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import replace
from typing import Any, Callable

from rsi.core import ids
from rsi.core import state as S

from . import accounting
from .base import Backend, JobSpec, JobState, SubmitError, TransientBackendError

log = logging.getLogger("rsi.sched.pool")

SUBMIT_KIND = "submit"
METRICS_FILE = "metrics.jsonl"


def submit_activity_key(job_key: str, attempt: int = 1) -> str:
    return ids.activity_key("submit", job_key, attempt=attempt)


def spec_from_job(job: dict[str, Any]) -> JobSpec:
    """Minimal JobSpec rebuilt from a State job record (enough for sync_outputs / file checks), under the key the
    backend knows the job by."""
    od = job.get("outputs_dir") or ""
    return JobSpec(key=job.get("backend_key") or job["key"], node_id=job.get("node_id"), command="", workdir=od or ".", outputs_dir=od,
                   gpu=job.get("gpu") or "any", purpose=job.get("purpose") or "train")


class Pool:
    def __init__(self, backends: list[Backend], *, factors: dict[str, float] | None = None,
                 default_factor: float | None = None, pin_backend: str = "slurm", cost_gpu: str = "a100",
                 max_submit_attempts: int = 3,
                 max_queued_per_backend: int = 1, clock: Callable[[], float] = time.time, max_read_bytes: int = 8 << 20):
        names = [b.name for b in backends]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate backend names: {names}")
        self.order = list(backends)
        self.backends = {b.name: b for b in backends}
        self.factors = factors
        self.default_factor = default_factor
        self.pin_backend = pin_backend   # cost measurements: the reference hardware is cost_gpu on this backend
        self.cost_gpu = cost_gpu
        self.max_submit_attempts = max_submit_attempts
        self.max_queued_per_backend = max_queued_per_backend
        for b in backends:  # GPU speeds for the backends' own type choice
            if factors and not b.speed:
                b.speed = {k: float(v) for k, v in factors.items() if k != accounting.DEFAULT_FACTOR_KEY}
        self.clock = clock
        self.max_read_bytes = max_read_bytes
        self._remembered: set[tuple[str, str]] = set()
        self._synced: set[str] = set()
        self._warned: set[Any] = set()

    # -- choice ------------------------------------------------------------------------------------------------------
    def is_alt_cost(self, spec: JobSpec) -> bool:
        """A cost measurement on alternate hardware (converted to the reference by a calibrated ratio): a calibration
        run (``costcal``) or a cost job that avoids the pinned cost backend."""
        return spec.purpose == "costcal" or (spec.purpose == "cost" and self.pin_backend in (spec.avoid_backends or ()))

    def _candidates(self, spec: JobSpec) -> list[Backend]:
        if spec.purpose in ("cost", "costcal"):
            if not self.is_alt_cost(spec):
                b = self.backends.get(self.pin_backend)
                return [b] if b is not None else []
            avoid = set(spec.avoid_backends or ()) | {self.pin_backend}
            return [b for b in self.order if b.name not in avoid]
        return [b for b in self.order if b.name not in set(spec.avoid_backends or ())]

    def cost_startable_now(self, spec: JobSpec) -> bool:
        """The pinned cost backend has a free reference GPU for ``spec`` right now."""
        b = self.backends.get(self.pin_backend)
        if b is None:
            return False
        spec = self._normalise(spec)
        try:
            if not b.can_run(spec):
                return False
            labels = b.gpu_labels(spec)
            if not labels:              # no per-GPU information: its capacity check decides
                return True
            av = b.availability(spec)
        except Exception:
            return False
        return av is not None and any(av.startable(t) > 0 for t in labels)

    def pick(self, spec: JobSpec) -> Backend | None:
        """Backend to submit to now, or None (see the module docstring). Cost jobs: the pinned backend's reference GPU only."""
        spec = self._normalise(spec)
        ok: list[Backend] = []
        for b in self._candidates(spec):
            try:
                if b.can_run(spec):
                    ok.append(b)
            except Exception as e:  # a broken backend must not stop the pool
                self._warn_once(("pick", b.name, type(e).__name__), "capacity check of %s failed: %s", b.name, e)
        if spec.gpu == "none":
            return ok[0] if ok else None
        ranked = self._ranked(ok, spec)
        return ranked[0][1] if ranked else None

    def startable_now(self, spec: JobSpec, allowed: set[str] | None = None) -> list[str]:
        """Backends (among ``allowed``, minus ``spec.avoid_backends``) with a GPU free for ``spec`` right now."""
        spec = self._normalise(spec)
        out = []
        for i, b in enumerate(self.order):
            if (allowed is not None and b.name not in allowed) or b.name in set(spec.avoid_backends or ()):
                continue
            try:
                if not b.can_run(spec):
                    continue
            except Exception as e:
                self._warn_once(("pick", b.name, type(e).__name__), "capacity check of %s failed: %s", b.name, e)
                continue
            r = self._rank(b, spec, i)
            if r is not None and r[0] == 0:
                out.append(b.name)
        return out

    def _ranked(self, backends: list[Backend], spec: JobSpec) -> list[tuple[tuple, Backend]]:
        ranked = [(r, b) for i, b in enumerate(backends) if (r := self._rank(b, spec, i)) is not None]
        return sorted(ranked, key=lambda x: x[0])

    def _rank(self, b: Backend, spec: JobSpec, i: int) -> tuple | None:
        """Sort key of a backend for a GPU job (lower is better); None = hold the job rather than queue it here."""
        try:
            labels = b.gpu_labels(spec)
            av = b.availability(spec) if labels else None
        except Exception as e:
            self._warn_once(("avail", b.name, type(e).__name__), "availability of %s failed: %s", b.name, e)
            av = None
        if av is None:
            return (2, 0, 0.0, i)
        speed = b.speed
        now = [t for t in labels if av.startable(t) > 0]
        if now:
            return (0, 0, -max(speed.get(t, 0.0) for t in now), i)
        limit = getattr(b, "max_queued", None)
        if spec.purpose not in ("cost", "costcal") and av.queued >= (self.max_queued_per_backend if limit is None
                                                                     else int(limit)):
            # (cost measurements are short and decide incumbency: they always may wait in the cost hardware's queue)
            return None
        wait = min(av.backlog.get(t, 0) / (av.free.get(t, 0) + 1) for t in labels)
        return (1, av.queued, wait, i)

    def availability(self, spec: JobSpec) -> dict[str, Any]:
        """Per backend: what it reports for ``spec`` now (for status views and logs)."""
        out: dict[str, Any] = {}
        for b in self.order:
            try:
                av = b.availability(spec)
            except Exception as e:
                out[b.name] = {"error": f"{type(e).__name__}: {e}"}
                continue
            out[b.name] = None if av is None else {"free": av.free, "backlog": av.backlog, "queued": av.queued,
                                                   "age_s": round(self.clock() - av.ts, 1) if av.ts else None}
        return out

    def capacity(self) -> dict[str, int]:
        out = {}
        for b in self.order:
            try:
                out[b.name] = b.capacity()
            except Exception as e:
                self._warn_once(("cap", b.name, type(e).__name__), "capacity of %s failed: %s", b.name, e)
                out[b.name] = 0
        return out

    def _normalise(self, spec: JobSpec) -> JobSpec:
        if spec.purpose == "cost" and spec.gpu != self.cost_gpu and not self.is_alt_cost(spec):
            return replace(spec, gpu=self.cost_gpu)  # fixed hardware for cost measurement
        return spec

    # -- submit ------------------------------------------------------------------------------------------------------
    def submit(self, run, spec: JobSpec) -> str | None:
        """Submit once per spec.key. Returns the job id, or None if nothing could be submitted now (no capacity,
        cluster unreachable, transient failure). Raises SubmitError once ``max_submit_attempts`` attempts failed."""
        spec = self._normalise(spec)
        st = run.state
        job = st["jobs"].get(spec.key)
        if job is not None:
            return job["job_id"]
        attempt = 1
        while submit_activity_key(spec.key, attempt) in st["failed_activities"]:
            attempt += 1
        akey = submit_activity_key(spec.key, attempt)
        rec = st["activities"].get(akey)
        if rec is not None:  # crash after activity_completed, before job_submitted
            return self._emit_submitted(run, spec, rec["result"], akey)
        if attempt > self.max_submit_attempts:
            raise SubmitError(f"submission of {spec.key} failed {attempt - 1} times; giving up")

        base = submit_activity_key(spec.key)
        pending = {k: v for k, v in run.pending_intents(SUBMIT_KIND).items() if k == base or k.startswith(base + "#")}
        adopted: tuple[Backend, JobState] | None = None
        if pending or attempt > 1:
            names = {(v.get("info") or {}).get("backend") for v in pending.values()}
            cands = [self.backends[n] for n in names if n in self.backends] if None not in names and names \
                else self.order
            for b in cands:
                try:
                    found = b.reconcile([spec.key])
                except TransientBackendError as e:
                    log.warning("cannot reconcile %s on %s (%s); not submitting now", spec.key, b.name, e)
                    return None
                if spec.key in found:
                    adopted = (b, found[spec.key])
                    log.warning("adopting existing job %s on %s for %s (no duplicate submission)",
                                found[spec.key].job_id, b.name, spec.key)
                    break

        if adopted is not None:
            b, js = adopted

            def fn() -> dict[str, Any]:
                return {"backend": b.name, "job_id": str(js.job_id), "adopted": True}
        else:
            b = self.pick(spec)
            if b is None:
                return None

            def fn() -> dict[str, Any]:
                return {"backend": b.name, "job_id": str(b.submit(spec)), "adopted": False}

        try:
            result = run.activity(akey, SUBMIT_KIND, fn,
                                  info={"backend": b.name, "job_key": spec.key, "gpu": spec.gpu})
        except (SubmitError, TransientBackendError, OSError) as e:
            log.warning("submit %s on %s failed (attempt %d): %s", spec.key, b.name, attempt, e)
            if attempt >= self.max_submit_attempts:
                raise SubmitError(f"submission of {spec.key} failed {attempt} times: {e}") from e
            return None
        return self._emit_submitted(run, spec, result, akey)

    def _emit_submitted(self, run, spec: JobSpec, result: dict[str, Any], akey: str) -> str:
        if spec.key not in run.state["jobs"]:
            run.emit("job_submitted", {
                "key": spec.key, "node_id": spec.node_id, "backend": result["backend"], "job_id": result["job_id"],
                "gpu": spec.gpu, "purpose": spec.purpose, "seed": spec.seed, "outputs_dir": spec.outputs_dir,
                "activity": akey, "adopted": bool(result.get("adopted")),
            })
        b = self.backends.get(result["backend"])
        if b is not None:
            b.remember(result["job_id"], spec.key, spec.outputs_dir, spec.gpu)
            self._remembered.add((b.name, str(result["job_id"])))
        return result["job_id"]

    # -- poll --------------------------------------------------------------------------------------------------------
    def _ensure_hints(self, run) -> None:
        for key, j in run.state["jobs"].items():
            b, jid = self.backends.get(j["backend"]), str(j["job_id"])
            if b is None or (b.name, jid) in self._remembered:
                continue
            b.remember(jid, j.get("backend_key") or key, j.get("outputs_dir"), j.get("gpu"))
            self._remembered.add((b.name, jid))

    @staticmethod
    def _diff(job: dict[str, Any], js: JobState) -> dict[str, Any] | None:
        if js.state not in S.JOB_STATES:
            return None
        data: dict[str, Any] = {"key": job["key"], "state": js.state}
        changed = js.state != job["state"]
        for f in ("gpu_type", "start_ts", "end_ts", "exit_code"):
            v = getattr(js, f)
            if v is None:
                continue
            if isinstance(v, float):
                v = round(v, 3)
            data[f] = v
            if v != job.get(f):
                changed = True
        return data if changed else None

    def poll(self, run) -> list[dict[str, Any]]:
        """Poll every non-terminal job; emit job_state on change; sync remote outputs; charge terminal jobs. Returns
        the emitted job_state payloads. Never raises because of a backend."""
        self._ensure_hints(run)
        members: dict[str, list[tuple[str, str]]] = {}      # backend -> [(job id, job key)]
        for j in run.state["jobs"].values():
            if j["state"] not in S.TERMINAL_JOB_STATES:
                members.setdefault(j["backend"], []).append((str(j["job_id"]), j["key"]))
        emitted: list[dict[str, Any]] = []
        for name, items in members.items():
            b = self.backends.get(name)
            if b is None:
                self._warn_once(("nobackend", name), "jobs on unknown backend %s are not polled", name)
                continue
            try:
                states = b.poll([jid for jid, _ in items])
            except Exception as e:
                log.warning("poll of %s failed: %s", name, e)
                continue
            for jid, key in items:
                js, j = states.get(jid), run.state["jobs"][key]
                if js is not None and j["state"] not in S.TERMINAL_JOB_STATES:
                    d = self._diff(j, js)
                    if d is not None:
                        run.emit("job_state", d)
                        emitted.append(d)
        self._sync_remote(run)
        self.charge_terminal(run)
        return emitted

    def _sync_remote(self, run) -> None:
        for key, j in run.state["jobs"].items():
            b = self.backends.get(j["backend"])
            if b is None or not b.remote_outputs or key in self._synced or not j.get("outputs_dir"):
                continue
            try:
                b.sync_outputs(spec_from_job(j))
                if j["state"] in S.TERMINAL_JOB_STATES and getattr(b, "outputs_synced", lambda k: True)(key):
                    self._synced.add(key)
            except Exception as e:
                self._warn_once(("sync", key, type(e).__name__), "sync_outputs of %s failed: %s", key, e)

    def outputs_local(self, job: dict[str, Any]) -> bool:
        """True when a job's outputs are complete in its local outputs dir: local backend, or final sync done."""
        b = self.backends.get(job["backend"])
        return b is None or not b.remote_outputs or job["key"] in self._synced

    def charge_terminal(self, run) -> list[dict[str, Any]]:
        factors = self.factors if self.factors is not None else (run.state["run"].get("a100eq_factors") or {})
        out = []
        for key, j in list(run.state["jobs"].items()):
            if j["state"] in S.TERMINAL_JOB_STATES and not j.get("charged"):
                d = accounting.charge(run, key, factors, default=self.default_factor, clock=self.clock)
                if d is not None:
                    out.append(d)
        return out

    def cancel(self, run, job_key: str) -> None:
        """Cancel a job that is still waiting or running."""
        j = run.state["jobs"].get(job_key)
        if j is None or j["state"] in S.TERMINAL_JOB_STATES:
            return
        self._ensure_hints(run)
        b = self.backends.get(j["backend"])
        if b is None:
            raise KeyError(f"backend {j['backend']} not in pool")
        b.cancel(str(j["job_id"]))

    # -- metrics -----------------------------------------------------------------------------------------------------
    def ingest_metrics(self, run) -> int:
        """Emit ``metric`` events for complete new lines of each job's metrics.jsonl since the recorded offset.
        Idempotent across restarts (offsets live in events); a partial last line waits for its newline."""
        n = 0
        for key, j in list(run.state["jobs"].items()):
            nid, od = j.get("node_id"), j.get("outputs_dir")
            if not nid or not od or nid not in run.state["nodes"] or j.get("purpose") == "smoke":
                continue          # a smoke job's curve is the developer's, not the candidate's
            n += self._ingest_job(run, key, nid, os.path.join(od, METRICS_FILE))
        return n

    def _ingest_job(self, run, key: str, nid: str, path: str) -> int:
        try:
            size = os.path.getsize(path)
        except OSError:
            return 0
        off = int(run.state["metric_offsets"].get(key, 0))
        if size < off:
            self._warn_once(("trunc", key, size), "%s shrank below the ingested offset (%d < %d); ignoring",
                            path, size, off)
            return 0
        if size == off:
            return 0
        try:
            with open(path, "rb") as f:
                f.seek(off)
                data = f.read(min(size - off, self.max_read_bytes))
        except OSError as e:
            self._warn_once(("read", key, type(e).__name__), "cannot read %s: %s", path, e)
            return 0
        end = data.rfind(b"\n")
        if end < 0:
            return 0  # only a partial line so far
        n = 0
        pos = off
        for raw in data[:end + 1].split(b"\n")[:-1]:
            pos += len(raw) + 1
            rec = _parse_metric_line(raw)
            if rec is None:
                if raw.strip():
                    self._warn_once(("badline", key, pos), "skipping malformed metric line in %s at byte %d: %r",
                                    path, pos - len(raw) - 1, raw[:200])
                continue
            run.emit("metric", {"job_key": key, "node_id": nid, **rec, "offset": pos})
            n += 1
        return n

    def _warn_once(self, tag: Any, msg: str, *args: Any) -> None:
        if tag not in self._warned:
            self._warned.add(tag)
            log.warning(msg, *args)


def _parse_metric_line(raw: bytes) -> dict[str, Any] | None:
    """One JSON object {"step", "split", "metric", "value"} -> metric event fields, or None if malformed."""
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("metric"), str) or "value" not in obj:
        return None
    v = obj["value"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    rec: dict[str, Any] = {"metric": obj["metric"], "split": str(obj.get("split", "val"))}
    step = obj.get("step")
    rec["step"] = step if isinstance(step, int) and not isinstance(step, bool) else (
        int(step) if isinstance(step, float) and step.is_integer() else None)
    if isinstance(v, float) and not math.isfinite(v):
        rec["value"] = None
        rec["nonfinite"] = str(v)
    else:
        rec["value"] = v
    return rec
