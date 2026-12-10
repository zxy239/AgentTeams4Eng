"""In-process fake cluster for tests and dry runs.

Deterministic: every job's timeline and learning curve come from ``random.Random(f"{seed}:{key}")``, so results do
not depend on submission order. Time comes from an injectable clock (``FakeClock`` advanced in "ticks"). Jobs go
PENDING -> RUNNING -> COMPLETED (or an injected FAILED / TIMEOUT / LOST, or CANCELLED via ``cancel``). While a job
runs, ``poll`` appends synthetic learning-curve lines to ``outputs_dir/metrics.jsonl``; at completion it writes
``result.json`` and the ``_started`` / ``_exit_code`` marker files, like the real job script.

The FakeBackend object plays the role of the cluster: it survives an orchestrator "crash" (a new ``Run`` object on
the same run dir), which is what crash/resume tests need.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from rsi.core import ids

from .base import (EXIT_CODE_FILE, STARTED_FILE, Backend, JobSpec, JobState, SubmitError, TransientBackendError)


class SimulatedCrash(BaseException):
    """Raised by FakeBackend(crash_after_submit=...) right after a job was created, to mimic the orchestrator dying
    between the submission side effect and the activity_completed event (BaseException: not recorded by Run.activity).
    """


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0, tick_s: float = 60.0):
        self.t = float(t)
        self.tick_s = float(tick_s)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)

    def tick(self, n: int = 1) -> None:
        self.t += n * self.tick_s


@dataclass
class _Job:
    job_id: str
    key: str
    spec: JobSpec
    name: str
    submit_ts: float
    start_ts: float
    planned_end_ts: float
    final_state: str            # outcome if not cancelled: COMPLETED | FAILED | TIMEOUT | LOST
    exit_code: int
    gpu_type: str
    curve: dict[str, float]
    cancelled_ts: float | None = None
    lines_written: int = 0
    finalized: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class FakeBackend(Backend):
    def __init__(self, run_id: str = "fake", *, name: str = "fake", seed: int = 0,
                 clock: Callable[[], float] | None = None, max_gpus: int = 4, max_cpu_jobs: int = 8,
                 gpu_type: str = "a100", accept_gpus: tuple[str, ...] = ("a100", "any", "large", "none"),
                 pending_s: tuple[float, float] = (60, 300), run_s: tuple[float, float] = (900, 2700),
                 eval_every_s: float = 120, metric: str = "miou", split: str = "val",
                 failures: dict[str, str] | None = None, fail_rates: dict[str, float] | None = None,
                 submit_failures: int = 0, crash_after_submit: set[str] | None = None,
                 write_outputs: bool = True,
                 run_s_by_purpose: dict[str, tuple[float, float]] | None = None,
                 curve_fn: Callable[[JobSpec], dict[str, float] | None] | None = None):
        super().__init__()
        self.run_id = run_id
        self.name = name
        self.seed = seed
        self.clock = clock if clock is not None else FakeClock()
        self.max_gpus = max_gpus
        self.max_cpu_jobs = max_cpu_jobs
        self.gpu_type = gpu_type
        self.accept_gpus = tuple(accept_gpus)
        self.pending_s = pending_s
        self.run_s = run_s
        self.eval_every_s = eval_every_s
        self.metric = metric
        self.split = split                           # split of the synthetic scores (the task's selection split)
        self.failures = dict(failures or {})         # key -> FAILED | TIMEOUT | LOST
        self.fail_rates = dict(fail_rates or {})     # FAILED/TIMEOUT/LOST -> probability per job
        self.submit_failures = submit_failures       # next N submit() calls raise SubmitError
        self.crash_after_submit = set(crash_after_submit or ())
        self.write_outputs = write_outputs
        # Optional test hooks (defaults keep the original behaviour and random draws unchanged):
        # run_s_by_purpose: duration range per JobSpec.purpose (e.g. short dry-runs) instead of run_s;
        # curve_fn(spec) -> overrides of the synthetic curve parameters {"final", "tau", "noise", "loss0"}.
        self.run_s_by_purpose = dict(run_s_by_purpose or {})
        self.curve_fn = curve_fn
        self.unavailable = False                     # True -> reconcile raises, poll returns {}, capacity 0
        self.jobs: dict[str, _Job] = {}
        self.submit_calls = 0
        self._next_id = 1000

    # -- helpers -----------------------------------------------------------------------------------------------------
    def tick(self, n: int = 1) -> None:
        if isinstance(self.clock, FakeClock):
            self.clock.tick(n)
        else:
            raise TypeError("tick() needs a FakeClock")

    def _rng(self, key: str) -> random.Random:
        return random.Random(f"{self.seed}:{key}")

    def _state_at(self, j: _Job, now: float) -> str:
        if j.cancelled_ts is not None and j.cancelled_ts <= now:
            return "CANCELLED"
        if now < j.start_ts:
            return "PENDING"
        if now < j.planned_end_ts:
            return "RUNNING"
        return j.final_state

    def _active(self, now: float) -> list[_Job]:
        return [j for j in self.jobs.values() if self._state_at(j, now) in ("PENDING", "RUNNING")]

    # -- Backend -----------------------------------------------------------------------------------------------------
    def accepts(self, spec: JobSpec) -> bool:
        return spec.gpu in self.accept_gpus

    def capacity(self) -> int:
        if self.unavailable:
            return 0
        used = sum(j.spec.n_gpu for j in self._active(self.clock()))
        return max(0, self.max_gpus - used)

    def can_run(self, spec: JobSpec) -> bool:
        if not self.accepts(spec) or self.unavailable:
            return False
        if spec.gpu == "none":
            return sum(1 for j in self._active(self.clock()) if j.spec.gpu == "none") < self.max_cpu_jobs
        if spec.purpose == "smoke":
            used = sum(j.spec.n_gpu for j in self._active(self.clock()))
            return used < self.max_gpus + int(self.smoke_extra_gpus)
        return self.capacity() > 0

    def submit(self, spec: JobSpec) -> str:
        self.submit_calls += 1
        if self.submit_failures > 0:
            self.submit_failures -= 1
            raise SubmitError("fake sbatch failure (injected)")
        now = self.clock()
        rng = self._rng(spec.key)
        pend = rng.uniform(*self.pending_s)
        dur = rng.uniform(*self.run_s_by_purpose.get(spec.purpose, self.run_s))
        final, exit_code = "COMPLETED", 0
        outcome = self.failures.get(spec.key)
        if outcome is None:
            for kind in ("FAILED", "TIMEOUT", "LOST"):
                if rng.random() < self.fail_rates.get(kind, 0.0):
                    outcome = kind
                    break
        if outcome == "FAILED":
            final, exit_code, dur = "FAILED", 1, dur * rng.uniform(0.1, 0.9)
        elif outcome == "TIMEOUT":
            final, exit_code, dur = "TIMEOUT", 143, float(spec.time_limit_min) * 60.0
        elif outcome == "LOST":
            final, exit_code, dur = "LOST", -1, dur * rng.uniform(0.2, 0.8)
        elif outcome is not None:
            raise ValueError(f"bad injected failure {outcome}")
        job_id = str(self._next_id)
        self._next_id += 1
        curve = {"final": rng.uniform(0.45, 0.8), "tau": rng.uniform(0.15, 0.4), "noise": 0.01,
                 "loss0": rng.uniform(1.5, 3.0)}
        if self.curve_fn is not None:
            curve.update({k: float(v) for k, v in (self.curve_fn(spec) or {}).items()
                          if k in ("final", "tau", "noise", "loss0")})
        self.jobs[job_id] = _Job(job_id, spec.key, spec, ids.job_name(self.run_id, spec.key), now, now + pend,
                                 now + pend + dur, final, exit_code,
                                 "none" if spec.gpu == "none" else self.gpu_type, curve)
        self.remember(job_id, spec.key, spec.outputs_dir, spec.gpu)
        if spec.key in self.crash_after_submit:
            self.crash_after_submit.discard(spec.key)
            raise SimulatedCrash(f"crash after submitting {spec.key} as {job_id}")
        return job_id

    def poll(self, job_ids: list[str]) -> dict[str, JobState]:
        if self.unavailable:
            return {}
        now = self.clock()
        out: dict[str, JobState] = {}
        for jid in job_ids:
            j = self.jobs.get(str(jid))
            if j is None:
                continue  # unknown id: no information
            out[j.job_id] = self._job_state(j, now)
        return out

    def _job_state(self, j: _Job, now: float) -> JobState:
        st = self._state_at(j, now)
        if self.write_outputs:
            self._write_outputs(j, st, now)
        start = j.start_ts if now >= j.start_ts and not (j.cancelled_ts is not None and j.cancelled_ts < j.start_ts) \
            else None
        end = None
        exit_code = None
        if st == "CANCELLED":
            end, exit_code = j.cancelled_ts, 143 if start is not None else None
        elif st in ("COMPLETED", "FAILED", "TIMEOUT", "LOST"):
            end, exit_code = j.planned_end_ts, (None if st == "LOST" else j.exit_code)
        return JobState(key=j.key, backend=self.name, job_id=j.job_id, state=st,
                        gpu_type=j.gpu_type if start is not None else None,
                        start_ts=start, end_ts=end, exit_code=exit_code, info={"name": j.name})

    def cancel(self, job_id: str) -> None:
        j = self.jobs.get(str(job_id))
        if j is None:
            return
        now = self.clock()
        if self._state_at(j, now) in ("PENDING", "RUNNING"):
            j.cancelled_ts = now

    def reconcile(self, keys: list[str]) -> dict[str, JobState]:
        if self.unavailable:
            raise TransientBackendError("fake backend unavailable (injected)")
        now = self.clock()
        out: dict[str, JobState] = {}
        for j in sorted(self.jobs.values(), key=lambda x: int(x.job_id)):  # latest job per key wins
            if j.key in keys:
                out[j.key] = self._job_state(j, now)
        return out

    def sync_outputs(self, spec: JobSpec) -> None:
        return None

    # -- synthetic outputs -------------------------------------------------------------------------------------------
    def _value(self, j: _Job, frac: float, step: int) -> tuple[float, float]:
        c = j.curve
        noise = random.Random(f"{self.seed}:{j.key}:{step}").gauss(0.0, c["noise"])
        val = c["final"] * (1.0 - math.exp(-frac / c["tau"])) + noise
        loss = c["loss0"] * math.exp(-frac / c["tau"]) + 0.05 + abs(noise)
        return round(val, 6), round(loss, 6)

    def _write_outputs(self, j: _Job, st: str, now: float) -> None:
        out = j.spec.outputs_dir
        if not out or j.start_ts > now:
            return
        os.makedirs(out, exist_ok=True)
        started = os.path.join(out, STARTED_FILE)
        if not os.path.exists(started):
            with open(started, "w") as f:
                f.write(f"{int(j.start_ts)} fakehost {j.job_id}\n")
        end_of_progress = min(now, j.planned_end_ts, j.cancelled_ts if j.cancelled_ts is not None else now)
        total = j.planned_end_ts - j.start_ts if j.final_state == "COMPLETED" else \
            (j.planned_end_ts - j.start_ts) / 0.6  # failed runs stop part-way through their nominal schedule
        n_evals = int(max(0.0, end_of_progress - j.start_ts) // self.eval_every_s)
        if n_evals > j.lines_written:
            with open(os.path.join(out, "metrics.jsonl"), "a") as f:
                for i in range(j.lines_written + 1, n_evals + 1):
                    frac = min(1.0, i * self.eval_every_s / max(total, 1e-9))
                    step = i * 100
                    val, loss = self._value(j, frac, step)
                    f.write(json.dumps({"step": step, "split": "train", "metric": "loss", "value": loss}) + "\n")
                    f.write(json.dumps({"step": step, "split": self.split, "metric": self.metric, "value": val}) + "\n")
            j.lines_written = n_evals
        if st in ("PENDING", "RUNNING") or j.finalized:
            return
        j.finalized = True
        if st == "LOST":
            return  # the node died: no exit marker, no result
        if st == "COMPLETED":
            step = max(1, j.lines_written) * 100
            val, _ = self._value(j, 1.0, step)
            res = {"split": self.split, "metric": self.metric, "value": val, "steps": step}
            tmp = os.path.join(out, "result.json.tmp")
            with open(tmp, "w") as f:
                json.dump(res, f)
            os.replace(tmp, os.path.join(out, "result.json"))
        code = j.exit_code if st != "CANCELLED" else 143
        with open(os.path.join(out, EXIT_CODE_FILE), "w") as f:
            f.write(f"{code}\n")
