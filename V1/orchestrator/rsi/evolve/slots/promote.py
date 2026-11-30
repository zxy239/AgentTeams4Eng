"""Promotion / extra-seed decisions (OCBA-style: spend seeds on close calls only)."""
from __future__ import annotations


def promote(view: dict, params: dict) -> dict:
    """view: {"values": [per-seed scores of the candidate], "incumbent": float | None, "sigma": float,
              "higher_is_better": bool, "extra_seeds_used": int,
              "top_fidelity": bool (optional, default True), "extra_share": float (optional, default 0)}
    returns: {"action": "accept" | "extra_seed" | "reject", "n_extra": int, "reason": str}

    With ``top_fidelity_only``, extra seeds go only to close calls at the top fidelity (a lower-fidelity score cannot
    become the incumbent, so a seed there decides nothing); with ``max_extra_share`` they stop once added seeds are that
    share of the training jobs: in the DOWSER dev run they were 40% of the training GPU-h and changed the side of the
    comparison for 11 of 105 nodes.
    """
    vals = list(view.get("values") or [])
    sigma = float(view.get("sigma") or 0.0)
    inc = view.get("incumbent")
    if not vals:
        return {"action": "reject", "n_extra": 0, "reason": "no scores"}
    if inc is None:
        return {"action": "accept", "n_extra": 0, "reason": "no incumbent yet"}
    sign = 1.0 if view.get("higher_is_better", True) else -1.0
    mean = sum(vals) / len(vals)
    gap = sign * (mean - inc) / sigma if sigma > 0 else sign * (mean - inc)
    close = float(params.get("close_call_sigma", 1.0))
    used = int(view.get("extra_seeds_used", 0))
    if abs(gap) < close and used < int(params.get("max_extra_seeds", 2)):
        why = None
        if params.get("top_fidelity_only", False) and not view.get("top_fidelity", True):
            why = "below the top fidelity"
        elif float(view.get("extra_share", 0.0)) >= float(params.get("max_extra_share", 1.0)):
            why = f"added seeds already {float(view.get('extra_share', 0.0)):.0%} of the training jobs"
        if why is None:
            return {"action": "extra_seed", "n_extra": 1, "reason": f"close call ({gap:.2f} sigma)", "gap": gap}
        if gap > 0:
            return {"action": "accept", "n_extra": 0, "reason": f"close call ({gap:.2f} sigma), no extra seed: {why}",
                    "gap": gap}
        return {"action": "reject", "n_extra": 0, "reason": f"close call ({gap:.2f} sigma), no extra seed: {why}",
                "gap": gap}
    if gap > 0:
        return {"action": "accept", "n_extra": 0, "reason": f"{gap:.2f} sigma above incumbent", "gap": gap}
    return {"action": "reject", "n_extra": 0, "reason": f"{gap:.2f} sigma vs incumbent", "gap": gap}
