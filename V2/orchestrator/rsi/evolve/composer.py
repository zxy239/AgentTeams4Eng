"""Metric composer (optional): one decision score composed from several evaluator components.

The task declares components (``task.yaml: metric.components``, each ``{split, metric, higher_is_better}``); the
framework keeps deciding on ONE number. A composer agent writes the composition rule from a fixed template, the
driver validates it here and computes the composite for every scored job. The rule is deterministic code, never a
judgement per result, so scores stay comparable; a new rule is a new version (``composite_v<k>``) under which every
earlier job is re-scored from its stored components (driver._recompose).

Rule (JSON)::

    {"combine": "worst_of" | "weighted_sum",
     "terms": [{"key": "<split>/<metric>", "transform": "identity" | "log10", "offset": float, "scale": float > 0,
                "weight": float >= 0}],
     "sigma_prior": float | null, "reason": str}

Each term is oriented so that higher is better: z = d * (T(v) - offset) / scale, with d = +1 for a component whose
higher value is better and -1 otherwise. ``worst_of`` takes min z (one component's gain cannot pay for another's
loss); ``weighted_sum`` takes the weight-normalised sum. The composite is "higher is better".
"""
from __future__ import annotations

import math
from typing import Any

COMBINES = ("worst_of", "weighted_sum")
TRANSFORMS = ("identity", "log10")
METRIC_PREFIX = "composite_v"
LOG_FLOOR = 1e-12    # log10 of values at or below it: log10(1e-12) = -12


def components(task_metric: dict) -> list[dict]:
    """``[{key, higher_is_better}]`` of the task's declared components (empty: no composition possible)."""
    out = []
    for c in task_metric.get("components") or []:
        if isinstance(c, dict) and c.get("split") and c.get("metric"):
            out.append({"key": f"{c['split']}/{c['metric']}",
                        "higher_is_better": bool(c.get("higher_is_better", True))})
    return out


def validate(rule: Any, comps: list[dict]) -> tuple[dict | None, str | None]:
    """Normalised rule, or (None, error). Every declared component must appear exactly once."""
    if not isinstance(rule, dict):
        return None, "rule is not an object"
    comb = rule.get("combine")
    if comb not in COMBINES:
        return None, f"combine must be one of {COMBINES}"
    known = {c["key"]: c for c in comps}
    terms, seen = [], set()
    for t in rule.get("terms") or []:
        if not isinstance(t, dict) or t.get("key") not in known or t["key"] in seen:
            return None, f"bad or repeated term {t!r}; terms must be exactly the components {sorted(known)}"
        tr = t.get("transform", "identity")
        if tr not in TRANSFORMS:
            return None, f"transform must be one of {TRANSFORMS}"
        try:
            off, sc, w = float(t.get("offset", 0.0)), float(t.get("scale", 1.0)), float(t.get("weight", 1.0))
        except (TypeError, ValueError):
            return None, f"non-numeric offset/scale/weight in {t!r}"
        if not (math.isfinite(off) and math.isfinite(sc) and sc > 0 and math.isfinite(w) and w >= 0):
            return None, f"need finite offset, scale > 0 and weight >= 0 in {t!r}"
        seen.add(t["key"])
        terms.append({"key": t["key"], "transform": tr, "offset": off, "scale": sc, "weight": w,
                      "sign": 1.0 if known[t["key"]]["higher_is_better"] else -1.0})
    if seen != set(known):
        return None, f"terms must cover every component {sorted(known)}"
    if comb == "weighted_sum" and not any(t["weight"] > 0 for t in terms):
        return None, "weighted_sum needs a positive weight"
    sp = rule.get("sigma_prior")
    sp = float(sp) if isinstance(sp, (int, float)) and not isinstance(sp, bool) and math.isfinite(sp) and sp > 0 \
        else None
    return {"combine": comb, "terms": terms, "sigma_prior": sp, "reason": str(rule.get("reason") or "")[:800]}, None


def value(rule: dict, comps: dict[str, float]) -> float | None:
    """The composite for one job from its component values ``{key: value}``; None when one is missing or invalid."""
    zs, ws = [], []
    for t in rule["terms"]:
        v = comps.get(t["key"])
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            return None
        if t["transform"] == "log10":
            v = math.log10(max(float(v), LOG_FLOOR))   # an exact zero (no error, no violation) is not a missing value
        zs.append(t["sign"] * (float(v) - t["offset"]) / t["scale"])
        ws.append(t["weight"])
    if rule["combine"] == "worst_of":
        return min(zs)
    return sum(w * z for z, w in zip(zs, ws)) / sum(ws)


def describe(rule: dict, version: int) -> str:
    """One paragraph for the agents: what the decision score is."""
    parts = [f"{'+' if t['sign'] > 0 else '-'}({t['transform']}({t['key']}) - {t['offset']:g}) / {t['scale']:g}"
             + (f" x{t['weight']:g}" if rule["combine"] == "weighted_sum" else "") for t in rule["terms"]]
    how = "the worst of" if rule["combine"] == "worst_of" else "the weighted mean of"
    return (f"Decision score {METRIC_PREFIX}{version} (higher is better; composed by the framework from the task's "
            f"components): {how} " + "; ".join(parts) + f". Reason: {rule['reason'] or '-'}")
