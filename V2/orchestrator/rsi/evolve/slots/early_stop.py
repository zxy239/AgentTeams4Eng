"""Early stopping on learning curves against a same-setting control (successive-halving rungs)."""
from __future__ import annotations


def early_stop(view: dict, params: dict) -> dict:
    """view: {"curve": [[step, value], ...], "control": [[step, value], ...] | None, "sigma": float,
              "schedule_steps": int, "higher_is_better": bool}
    returns: {"action": "keep" | "stop", "reason": str}
    """
    curve, control = view.get("curve") or [], view.get("control") or []
    sigma = float(view.get("sigma") or 0.0)
    total = int(view.get("schedule_steps") or 0)
    if len(curve) < int(params.get("min_points", 3)) or not control or total <= 0 or sigma <= 0:
        return {"action": "keep", "reason": "insufficient data for a decision"}
    sign = 1.0 if view.get("higher_is_better", True) else -1.0
    step, value = curve[-1]
    frac = step / total
    rungs = sorted(float(r) for r in params.get("rungs", [0.25, 0.5]))
    passed = [r for r in rungs if frac >= r]
    if not passed:
        return {"action": "keep", "reason": "before the first rung"}
    # control value at the closest step not after the candidate's step
    ctrl = [v for s, v in control if s <= step]
    if not ctrl:
        return {"action": "keep", "reason": "no control point yet"}
    gap = sign * (value - ctrl[-1]) / sigma
    margin = float(params.get("kill_margin_sigma", 1.0))
    if gap < -margin:
        return {"action": "stop", "reason": f"rung {passed[-1]}: {gap:.2f} sigma below control (margin {margin})"}
    return {"action": "keep", "reason": f"rung {passed[-1]}: {gap:.2f} sigma vs control"}
