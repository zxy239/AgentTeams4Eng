"""Pre-submission budget checks. Pure functions over a State dict; every check returns a ``Decision``.

Limits come from the run config / task.yaml through ``BudgetLimits.from_config``:

    budget:
      gpu_h_a100eq: 200          # optional safety cap on A100-equivalent GPU-hours; omit or null for none
      job_time_cap_min: 720      # per-job wall-clock cap
      api_usd_cap: 50
      default_job_reserve_h: 4   # A100-eq reserve for an in-flight job without an explicit estimate
    inference:
      reference_s_per_img: 0.05  # human reference method, measured on the fixed cost hardware
      cap_explore: 5             # explore phase: candidate ≤ 5 × reference
      cap_final: 1               # final phase:   candidate ≤ 1 × reference
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Decision:
    ok: bool
    reason: str

    def __bool__(self) -> bool:
        return self.ok


OK = Decision(True, "ok")


@dataclass
class BudgetLimits:
    gpu_h_a100eq: float | None   # None: no run-level GPU-h cap (the stop is the manager's call)
    job_time_cap_min: float
    api_usd_cap: float = 0.0
    infer_ref_s_per_img: float | None = None
    cap_explore: float = 5.0
    cap_final: float = 1.0
    default_job_reserve_h: float = 4.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BudgetLimits":
        b = cfg.get("budget") or {}
        inf = cfg.get("inference") or {}
        if "job_time_cap_min" not in b:
            raise ValueError("budget.job_time_cap_min is required")
        ref = inf.get("reference_s_per_img")
        cap = b.get("gpu_h_a100eq")
        return cls(gpu_h_a100eq=float(cap) if cap is not None else None, job_time_cap_min=float(b["job_time_cap_min"]),
                   api_usd_cap=float(b.get("api_usd_cap", 0.0)),
                   infer_ref_s_per_img=float(ref) if ref is not None else None,
                   cap_explore=float(inf.get("cap_explore", 5.0)), cap_final=float(inf.get("cap_final", 1.0)),
                   default_job_reserve_h=float(b.get("default_job_reserve_h", 4.0)))


def reserved_gpu_h(state: dict, reservations: dict[str, float] | None = None, default_h: float = 4.0) -> float:
    """A100-eq GPU-h held by jobs that are not yet charged (in flight, or finished but not yet accounted)."""
    reservations = reservations or {}
    total = 0.0
    for key, j in state["jobs"].items():
        if j.get("charged"):
            continue
        if j.get("gpu") == "none" and key not in reservations:  # CPU-only jobs hold no GPU budget
            continue
        total += float(reservations.get(key, default_h))
    return total


def remaining_gpu_h(state: dict, limits: BudgetLimits, reservations: dict[str, float] | None = None) -> float:
    if limits.gpu_h_a100eq is None:
        return float("inf")
    return limits.gpu_h_a100eq - float(state["ledger"]["gpu_h_a100eq"]) - reserved_gpu_h(
        state, reservations, limits.default_job_reserve_h)


def check_gpu_budget(state: dict, limits: BudgetLimits, request_gpu_h_a100eq: float,
                     reservations: dict[str, float] | None = None) -> Decision:
    rem = remaining_gpu_h(state, limits, reservations)
    if request_gpu_h_a100eq < 0:
        return Decision(False, "negative GPU-h request")
    if request_gpu_h_a100eq > rem + 1e-9:
        return Decision(False, f"GPU budget: request {request_gpu_h_a100eq:.2f} A100-eq h > remaining {rem:.2f}")
    return Decision(True, f"GPU budget ok: request {request_gpu_h_a100eq:.2f} ≤ remaining {rem:.2f}")


def check_job_time(time_limit_min: float, limits: BudgetLimits) -> Decision:
    if time_limit_min <= 0:
        return Decision(False, "job time limit must be positive")
    if time_limit_min > limits.job_time_cap_min:
        return Decision(False, f"job time {time_limit_min:.0f} min > cap {limits.job_time_cap_min:.0f} min")
    return OK


def check_inference_cost(infer_s_per_img: float | None, limits: BudgetLimits, stage: str,
                         require_measured: bool | None = None) -> Decision:
    """stage: "explore" (≤ cap_explore × reference) or "final" (≤ cap_final × reference)."""
    if stage not in ("explore", "final"):
        raise ValueError(f"stage must be explore|final, not {stage}")
    if require_measured is None:
        require_measured = stage == "final"
    if limits.infer_ref_s_per_img is None:
        return Decision(False, "no human reference inference cost configured") if require_measured else Decision(
            True, "no reference inference cost configured (check skipped)")
    if infer_s_per_img is None:
        return Decision(False, "inference cost not measured yet") if require_measured else Decision(
            True, "inference cost not measured yet (allowed in explore)")
    cap = limits.cap_explore if stage == "explore" else limits.cap_final
    bound = cap * limits.infer_ref_s_per_img
    if infer_s_per_img > bound:
        return Decision(False, f"inference cost {infer_s_per_img:.4g} s/img > {cap:g}× reference ({bound:.4g})")
    return Decision(True, f"inference cost {infer_s_per_img:.4g} s/img ≤ {cap:g}× reference ({bound:.4g})")


def check_api_usd(state: dict, limits: BudgetLimits, estimate_usd: float) -> Decision:
    spent = float(state["ledger"]["api_usd"])
    if spent + estimate_usd > limits.api_usd_cap + 1e-9:
        return Decision(False, f"API budget: spent {spent:.2f} + estimate {estimate_usd:.2f} > cap "
                               f"{limits.api_usd_cap:.2f} USD")
    return OK


def check_submission(state: dict, limits: BudgetLimits, *, node_id: str | None, time_limit_min: float,
                     request_gpu_h_a100eq: float, stage: str = "explore",
                     reservations: dict[str, float] | None = None, needs_gpu: bool = True) -> Decision:
    """All hard checks before a job submission, in order; the first failure wins."""
    d = check_job_time(time_limit_min, limits)
    if not d:
        return d
    if needs_gpu:
        d = check_gpu_budget(state, limits, request_gpu_h_a100eq, reservations)
        if not d:
            return d
    if node_id is not None:
        node = state["nodes"].get(node_id)
        if node is None:
            return Decision(False, f"unknown node {node_id}")
        if node.get("status") == "invalid":
            return Decision(False, f"node {node_id} is invalid")
        if any(f.get("severity") == "high" for f in node.get("flags", [])):
            return Decision(False, f"node {node_id} has a high-severity audit flag")
        d = check_inference_cost((node.get("cost") or {}).get("infer_s_per_img"), limits, stage)
        if not d:
            return d
    return Decision(True, "all budget checks passed")


__all__ = ["Decision", "BudgetLimits", "reserved_gpu_h", "remaining_gpu_h", "check_gpu_budget", "check_job_time",
           "check_inference_cost", "check_api_usd", "check_submission"]
