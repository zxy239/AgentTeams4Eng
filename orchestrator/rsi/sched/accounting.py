"""GPU-hour accounting and A100-equivalent conversion.

``gpu_h = elapsed_h * n_gpu``; ``gpu_h_a100eq = gpu_h * factors[gpu_type]`` (A100 = 1.0; factors come from the run
config and are calibrated per task). Unknown GPU types use a configurable default factor (1.0 unless configured, i.e.
conservatively charged as an A100) and log a warning.

``charge`` emits ``budget_charged`` exactly once per terminal job: the reducer's ``jobs[key]['charged']`` flag is
checked first, and the reducer itself rejects a second charge.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable

from rsi.core import state as S

log = logging.getLogger("rsi.sched.accounting")

DEFAULT_FACTOR_KEY = "default"
_warned: set[str] = set()


def gpu_hours(start_ts: float | None, end_ts: float | None, n_gpu: int = 1) -> float:
    """Elapsed wall time in hours times the number of GPUs. Missing/negative intervals count as 0."""
    if start_ts is None or end_ts is None or n_gpu <= 0:
        return 0.0
    return max(0.0, float(end_ts) - float(start_ts)) / 3600.0 * n_gpu


def a100eq_factor(gpu_type: str | None, factors: dict[str, float], default: float | None = None) -> float:
    """Conversion factor for a GPU type. ``factors['default']`` or ``default`` (else 1.0) for unknown types."""
    factors = factors or {}
    if gpu_type in ("none", "cpu"):
        return 0.0
    if gpu_type is not None and gpu_type in factors:
        return float(factors[gpu_type])
    fallback = default if default is not None else float(factors.get(DEFAULT_FACTOR_KEY, 1.0))
    tag = str(gpu_type)
    if tag not in _warned:
        _warned.add(tag)
        log.warning("no A100-eq factor for gpu_type=%r; using default factor %.3f", gpu_type, fallback)
    return float(fallback)


def to_a100eq(gpu_h: float, gpu_type: str | None, factors: dict[str, float], default: float | None = None) -> float:
    if not gpu_h:      # a job that never started (LOST before it ran) has no GPU type and costs nothing
        return 0.0
    return float(gpu_h) * a100eq_factor(gpu_type, factors, default)


def job_n_gpu(job: dict[str, Any]) -> int:
    """GPUs used by a job record from State (JobSpec has one GPU unless gpu == 'none')."""
    return 0 if job.get("gpu") == "none" or job.get("gpu_type") == "none" else 1


def compute_charge(job: dict[str, Any], factors: dict[str, float], *, default: float | None = None,
                   now: float | None = None) -> dict[str, Any]:
    """The budget_charged payload for a terminal job record (no side effects)."""
    start, end = job.get("start_ts"), job.get("end_ts")
    if start is not None and end is None:
        # Terminal without an end time (e.g. LOST): charge up to the moment we noticed.
        end = now if now is not None else time.time()
    n_gpu = job_n_gpu(job)
    gh = gpu_hours(start, end, n_gpu)
    gpu_type = job.get("gpu_type") or ("none" if n_gpu == 0 else "unknown")
    factor = a100eq_factor(gpu_type, factors, default) if n_gpu else 0.0
    return {"job_key": job["key"], "gpu_h": round(gh, 6), "gpu_h_a100eq": round(gh * factor, 6),
            "gpu_type": gpu_type, "factor": factor, "n_gpu": n_gpu,
            "elapsed_s": round(max(0.0, (end - start)), 3) if start is not None and end is not None else 0.0,
            "job_state": job.get("state")}


def refund(run, job_key: str, reason: str, *, by: str = "framework") -> dict[str, Any] | None:
    """Emit ``budget_refunded`` for a charged job lost to an infrastructure failure (not to the method): the GPU-h of
    its ``budget_charged`` event leave the ledger (total, its phase, its node). None if not charged or already
    refunded."""
    job = run.state["jobs"].get(job_key)
    if job is None or not job.get("charged") or job.get("refunded"):
        return None
    phase, rec = None, None
    for ev in run.log.iter():
        if ev["type"] == "phase_changed":
            phase = ev["data"].get("phase")
        elif ev["type"] == "budget_charged" and ev["data"].get("job_key") == job_key:
            rec = ev["data"]
            break
    if rec is None:
        return None
    data = {"job_key": job_key, "node_id": job.get("node_id"), "gpu_h": rec["gpu_h"],
            "gpu_h_a100eq": rec["gpu_h_a100eq"], "phase": rec.get("phase") or phase, "reason": reason[:500], "by": by}
    run.emit("budget_refunded", data)
    return data


def charge(run, job_key: str, factors: dict[str, float], *, default: float | None = None,
           clock: Callable[[], float] = time.time) -> dict[str, Any] | None:
    """Emit ``budget_charged`` for a terminal, not yet charged job. Returns the event data, or None if nothing to do."""
    job = run.state["jobs"].get(job_key)
    if job is None:
        raise KeyError(f"unknown job {job_key}")
    if job["state"] not in S.TERMINAL_JOB_STATES or job.get("charged"):
        return None
    data = compute_charge(job, factors, default=default, now=clock())
    run.emit("budget_charged", data)
    return data
