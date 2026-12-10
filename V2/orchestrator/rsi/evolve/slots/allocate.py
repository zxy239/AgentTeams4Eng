"""Allocate new proposal requests across families (PACER portfolio + appraisal).

Set-based start: while the first stage of the move ladder runs, keep at least ``min_open_families`` directions open
(new families are requested until there are). Families in the scout stage get up to ``scout_quota`` nodes. The rest
of the requests go to open families in proportion to their option value (expected improvement over the incumbent,
from the potential estimator); a share ``explore_frac`` always goes to new families (real options: a cheap look at
an unexplored direction). Families gated kill / hold / recycle and closed families get nothing.
"""
from __future__ import annotations

import math

BLOCKED = ("kill", "hold", "recycle")


def allocate(view: dict, params: dict) -> dict:
    """view: {"phase": str, "first_stage": bool, "slots_needed": int,
              "families": {name: {"n": int, "n_done": int, "stage": str, "gate": str|None,
                                  "option_value": float|None, "status": str}}}
    returns: {"requests": [{"family": name or None (None = new family), "count": int}], "reason": str}
    """
    need = int(view.get("slots_needed", 0))
    if need <= 0:
        return {"requests": [], "reason": "buffer full"}
    if params.get("managed"):
        return _managed(view, params, need)
    fams = {k: v for k, v in (view.get("families") or {}).items()
            if v.get("status") != "closed" and v.get("stage") != "closed" and v.get("gate") not in BLOCKED}
    min_open = int(params.get("min_open_families", 4))
    quota = int(params.get("scout_quota", 2))
    explore = float(params.get("explore_frac", 0.2))
    req: dict = {}
    left = need

    def take(fam, k):
        nonlocal left
        k = min(k, left)
        if k > 0:
            req[fam] = req.get(fam, 0) + k
            left -= k

    if view.get("first_stage", True):
        take(None, max(0, min_open - len(fams)))
    take(None, int(math.floor(explore * need + 1e-9)))
    # scouts first: families that have not used their scouting quota
    for name, f in sorted(fams.items(), key=lambda kv: (kv[1].get("n", 0), kv[0])):
        if f.get("stage", "scout") == "scout" and f.get("n", 0) < quota:
            take(name, quota - f.get("n", 0))
    # developing families by option value (largest remainder apportionment)
    dev = {k: max(0.0, float(v.get("option_value") or 0.0)) for k, v in fams.items()
           if v.get("stage") in ("develop",) or (v.get("stage", "scout") == "scout" and v.get("n", 0) >= quota
                                                and v.get("gate") == "go")}
    tot = sum(dev.values())
    if left > 0 and tot > 0:
        share = {k: left * v / tot for k, v in dev.items()}
        base = {k: int(math.floor(s)) for k, s in share.items()}
        rest = left - sum(base.values())
        for k, _ in sorted(share.items(), key=lambda kv: (-(kv[1] - base[kv[0]]), kv[0]))[:rest]:
            base[k] += 1
        for k in sorted(base):
            take(k, base[k])
    take(None, left)   # nothing worth developing: open new directions
    reqs = [{"family": k, "count": v} for k, v in sorted(req.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))]
    return {"requests": reqs, "reason": f"pacer: >= {min_open} open families in the first stage, scout quota {quota}, "
                                        f"explore {explore:.0%}, rest by option value"}


def _managed(view: dict, params: dict, need: int) -> dict:
    """The manager plans the work (user 2026-11-12, after dowser-A2m3b's 238 candidates): a project manager does not
    hand out a task whenever someone is idle. Before the manager's first decision the search explores distinct
    directions (``min_open_families``); after it, a family gets new candidates only as many as the manager admitted
    (a go gate's ``max_nodes``), and new directions only as many as it admitted (``new_ok``). When and how many is the
    manager's judgement, not a rule here. Free slots stay free. Only the manager's gates admit or close a family
    here: the strategist's ``status`` is a summary (a strategist that closed a family the manager still admitted
    stalled a run for two hours, the planner and the idle check reading different fields)."""
    fams = {k: v for k, v in (view.get("families") or {}).items()
            if v.get("stage") != "closed" and v.get("gate") not in BLOCKED}
    min_open = int(params.get("min_open_families", 4))
    req: dict = {}
    left = need

    def take(fam, k):
        nonlocal left
        k = min(k, left)
        if k > 0:
            req[fam] = req.get(fam, 0) + k
            left -= k

    def rank(f: dict) -> float:   # option value (PACER); the plain manager's table has none: its best score
        if "option_value" in f:
            return f.get("option_value") or 0.0
        return f["best_signed"] if f.get("best_signed") is not None else -math.inf

    for name, f in sorted(fams.items(), key=lambda kv: (-rank(kv[1]), kv[0])):
        if f.get("gate") == "go" and f.get("quota"):
            take(name, int(f["quota"]))                       # what the manager admitted in this family
    if not view.get("managed"):
        take(None, max(0, min_open - len(fams)))              # initial exploration, before the manager's first plan
    take(None, int(view.get("new_ok", 0)))                    # new directions the manager admitted
    reqs = [{"family": k, "count": v} for k, v in sorted(req.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))]
    return {"requests": reqs, "reason": "manager-planned supply: admitted candidates per family and admitted new "
                                        "directions" + ("" if view.get("managed") else
                                                        f"; initial exploration of {min_open} directions")}
