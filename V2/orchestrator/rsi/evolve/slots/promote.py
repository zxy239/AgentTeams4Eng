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

    with ``confirm_at_once`` a close call gets all its remaining extra seeds in one batch, so they train in
    parallel (GPR inference stage: one seed at a time took about 6 h of wall clock to settle a 0.0004 gap). With
    ``negligible_sigma`` a gap below it is decided on the seeds already scored: such a gap barely changes the choice,
    and more seeds cost more than the choice is worth. With ``plateau_below_no_seed``, on a plateau (``plateau``: the
    stage has had ``stall_rounds`` finished candidates without a gain) a candidate below the incumbent gets no extra
    seed: GPR added 33 extra seeds (about 6.5 of 27.7 GPU-h); from n0060 on, all nine went to candidates within
    0.6 sigma of the incumbent.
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
    max_extra = int(params.get("max_extra_seeds", 2))
    if abs(gap) < close and used < max_extra:
        why = None
        if abs(gap) < float(params.get("negligible_sigma", 0.0)):
            why = f"gap below {float(params['negligible_sigma']):.2f} sigma, decided on the scored seeds"
        elif gap <= 0 and view.get("plateau") and params.get("plateau_below_no_seed", False):
            why = "below the incumbent on a plateau"
        elif params.get("top_fidelity_only", False) and not view.get("top_fidelity", True):
            why = "below the top fidelity"
        elif float(view.get("extra_share", 0.0)) >= float(params.get("max_extra_share", 1.0)):
            why = f"added seeds already {float(view.get('extra_share', 0.0)):.0%} of the training jobs"
        if why is None:
            k = max_extra - used if params.get("confirm_at_once", False) else 1
            return {"action": "extra_seed", "n_extra": k, "reason": f"close call ({gap:.2f} sigma)", "gap": gap}
        if gap > 0:
            return {"action": "accept", "n_extra": 0, "reason": f"close call ({gap:.2f} sigma), no extra seed: {why}",
                    "gap": gap}
        return {"action": "reject", "n_extra": 0, "reason": f"close call ({gap:.2f} sigma), no extra seed: {why}",
                "gap": gap}
    if gap > 0:
        return {"action": "accept", "n_extra": 0, "reason": f"{gap:.2f} sigma above incumbent", "gap": gap}
    return {"action": "reject", "n_extra": 0, "reason": f"{gap:.2f} sigma vs incumbent", "gap": gap}
