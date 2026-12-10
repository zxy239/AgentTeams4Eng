"""Curve pacing (technology S-curve): propose moving to the next stage of Loop B's move ladder on a plateau.

The slot only proposes; the manager (LLM) confirms stay / advance / stop. Two exceptions need no confirmation: the
start, and the budget backstop (a stage's cumulative budget fraction ``budget_end`` is spent, which reserves budget
for the late stages).
"""
from __future__ import annotations


def phase_switch(view: dict, params: dict) -> dict:
    """view: {"phase": str, "phases": [{"name", "budget_end"}...], "gpu_h": float, "budget_gpu_h": float,
              "rounds_since_improvement": int, "stay_at": int | None}
    ``stay_at``: rounds_since_improvement when the manager last chose to stay in this stage (None if never).
    returns: {"next_phase": str | None, "needs_confirm": bool, "reason": str}
    """
    phases = view.get("phases") or []
    names = [p["name"] for p in phases]
    cur = view.get("phase")
    if cur not in names:
        return {"next_phase": names[0] if names else None, "needs_confirm": False, "reason": "start"}
    i = names.index(cur)
    last = i == len(names) - 1
    budget = float(view.get("budget_gpu_h") or 0.0)
    end = phases[i].get("budget_end")
    if not last and end is not None and budget > 0 and float(view.get("gpu_h") or 0.0) >= float(end) * budget:
        return {"next_phase": names[i + 1], "needs_confirm": False,
                "reason": f"budget backstop: {float(end):.0%} of the budget spent"}
    stall = int(view.get("rounds_since_improvement", 0))
    need = int(params.get("stall_rounds", 3))
    stay = view.get("stay_at")
    if stall >= need and (stay is None or stall >= int(stay) + need):
        return {"next_phase": None if last else names[i + 1], "needs_confirm": True,
                "reason": f"plateau: {stall} candidates finished without a > 1 sigma improvement"}
    return {"next_phase": None, "needs_confirm": False, "reason": "continue"}
