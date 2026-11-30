"""Potential estimator v1: what a candidate would reach at full fidelity, with an uncertainty, from little compute.

Pure functions of State (no I/O), so they can be replayed on a frozen experiment tree. Version 1 borrows standard
methods; the development phase decides whether a better estimator is worth building.

* **Finished at the top fidelity**: mean over seeds, sd = sigma / sqrt(n_seeds).
* **Finished at a lower fidelity** (fidelity transfer): the gain over the same-fidelity control is carried over to
  the top-fidelity control, ``mu = ctl_top + b * (m_low - ctl_low)``. ``b`` and the transfer noise ``tau`` are fitted on
  pairs (the same commit scored at both fidelities) and shrunk towards ``b = 1`` / ``tau = sigma`` when there are
  few pairs.
* **Partial curve** (running, or killed early): control-relative extrapolation, ``final = v_t + (ctl_final - ctl_t)``
  at the same step, then the transfer above if the node is not at the top fidelity. The sd grows with the unseen
  fraction of the schedule.
* **No usable curve** (``metric.curve_comparable: false``: the program's own curves are not on the evaluator's
  scale): empirical-Bayes prior from the parent, ``gain = gain(parent) + g_family`` over the same-fidelity control,
  where ``g_family`` is the median realised gain of a child over its first parent in that family, shrunk towards the
  run-wide median (``PRIOR_PAIRS`` pseudo-children), and the sd is the matching robust spread (MAD), shrunk towards
  ``3 sigma``. With no finished children yet this is the parent's score +- 3 sigma.

Option value (real options appraisal): for X ~ N(mu, sd) and the incumbent value c,
``E[max(X - c, 0)] = (mu - c) Phi(z) + sd phi(z)`` with ``z = (mu - c) / sd`` (direction applied).
"""
from __future__ import annotations

import math
import statistics
from typing import Any

from . import phases as PH

PRIOR_PAIRS = 3.0      # pseudo-pairs pulling the transfer slope towards 1 and the noise towards sigma


def fidelity_order(task_spec: dict) -> list[str]:
    """Fidelities from cheapest to most expensive (by gpu_h_est, then steps); the last is the top fidelity."""
    fid = task_spec.get("fidelity") or {}
    return sorted(fid, key=lambda k: (float(fid[k].get("gpu_h_est") or 0.0), float(fid[k].get("steps") or 0), k))


def top_fidelity(task_spec: dict) -> str | None:
    d = task_spec.get("default_fidelity")
    order = fidelity_order(task_spec)
    if d in order:
        return d
    return order[-1] if order else None


def _control_mean(state: dict, fid: Any) -> float | None:
    c = PH.control_node(state, fid)
    return PH.node_mean(state, c) if c else None


def gain_sigma(state: dict, nid: str, sigma: float) -> float | None:
    """(mean - same-fidelity control mean) / sigma, direction applied."""
    n = state["nodes"][nid]
    c = PH.control_node(state, n.get("fidelity"))
    m, cm = PH.node_mean(state, nid), (PH.node_mean(state, c) if c else None)
    if m is None or cm is None or not sigma:
        return None
    return PH.sign(state) * (m - cm) / sigma


def gain_over_parent(state: dict, nid: str, sigma: float) -> float | None:
    """Gain of a node over its first parent in sigma, each taken over its own same-fidelity control (so a scout at a
    lower fidelity than its parent is still compared like with like); a seed/control parent counts as 0."""
    g = gain_sigma(state, nid, sigma)
    parents = [p for p in state["nodes"][nid].get("parents") or [] if p in state["nodes"]]
    if g is None or not parents:
        return g
    if state["nodes"][parents[0]]["kind"] in PH.CONTROL_KINDS:
        return g
    gp = gain_sigma(state, parents[0], sigma)
    return None if gp is None else g - gp


PRIOR_CHILD_SD = 3.0   # sigma units: spread of a child's gain over its parent before any child has finished


def _robust(xs: list[float]) -> tuple[float, float]:
    """(median, 1.4826 * MAD): a collapsed run (tens of sigma down) must not set the centre or the spread."""
    med = statistics.median(xs)
    return med, 1.4826 * statistics.median(abs(x - med) for x in xs)


def child_gain_prior(state: dict, sigma: float, nid: str | None = None) -> dict:
    """{"_all": (g, sd, n), family: (g, sd, n)}: typical gain of a finished child over its first parent (sigma units),
    per family shrunk towards the run-wide value, which is shrunk towards (0, PRIOR_CHILD_SD). Cached per log
    position (it scans every node, and is needed for every unscored node). With an adopted child_gain method and a
    node ``nid``, the node's family entry is that method's prediction for the node itself (its own inputs: expected
    gain, parent gain), as in the replay the method was adopted on."""
    hook = PRIOR_HOOKS.get(str((state.get("run") or {}).get("run_id")))
    if hook is not None:
        out = hook(state, sigma, nid)   # Loop C's adopted child_gain method (rsi.evolve.methods)
        if out is not None:
            return out
    key = (state.get("last_seq"), sigma)
    if _PRIOR_CACHE.get("state") is state and _PRIOR_CACHE.get("key") == key and key[0] is not None:
        return _PRIOR_CACHE["value"]
    out = _child_gain_prior(state, sigma)
    _PRIOR_CACHE.update(state=state, key=key, value=out)   # holds the state object, so `is` cannot match a new one
    return out


_PRIOR_CACHE: dict = {}
# run id -> fn(state, sigma) -> {"_all": (g, sd, n), family: (g, sd, n)} | None: set by the driver when the manager's
# own child_gain method (a self-modification of Loop C) has been adopted; None falls back to the built-in prior
PRIOR_HOOKS: dict = {}


def _child_gain_prior(state: dict, sigma: float) -> dict:
    by_fam: dict[str, list[float]] = {}
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or n["status"] != "done":
            continue
        g = gain_over_parent(state, nid, sigma)
        if g is not None:
            by_fam.setdefault(n["family"], []).append(g)
    k = PRIOR_PAIRS

    def shrink(xs: list[float], g0: float, sd0: float) -> tuple[float, float, int]:
        if not xs:
            return g0, sd0, 0
        med, sd = _robust(xs)
        n = len(xs)
        return (n * med + k * g0) / (n + k), math.sqrt((n * sd * sd + k * sd0 * sd0) / (n + k)), n

    allg = [x for xs in by_fam.values() for x in xs]
    g_all, sd_all, n_all = shrink(allg, 0.0, PRIOR_CHILD_SD)
    out = {"_all": (g_all, sd_all, n_all)}
    for f, xs in by_fam.items():
        out[f] = shrink(xs, g_all, sd_all)
    return out


def transfer_fit(state: dict, low: str, top: str, sigma: float) -> dict:
    """Fit ``gain_top = b * gain_low`` (gains over the same-fidelity controls) on commits scored at both fidelities.
    Returns {"b", "tau", "n_pairs"} shrunk towards b = 1, tau = sigma."""
    ctl_low, ctl_top = _control_mean(state, low), _control_mean(state, top)
    by_commit: dict[str, dict] = {}
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or not n.get("commit") or n["status"] != "done":
            continue
        m = PH.node_mean(state, nid)
        if m is not None and n.get("fidelity") in (low, top):
            by_commit.setdefault(n["commit"], {})[n["fidelity"]] = m
    pairs = []
    if ctl_low is not None and ctl_top is not None:
        for v in by_commit.values():
            if low in v and top in v:
                pairs.append((v[low] - ctl_low, v[top] - ctl_top))
    k = PRIOR_PAIRS
    sxx = sum(x * x for x, _ in pairs) + k * sigma * sigma
    sxy = sum(x * y for x, y in pairs) + k * sigma * sigma          # prior slope 1
    b = sxy / sxx if sxx > 0 else 1.0
    resid = [(y - b * x) ** 2 for x, y in pairs]
    tau = math.sqrt((sum(resid) + k * sigma * sigma) / (len(pairs) + k))
    return {"b": b, "tau": tau, "n_pairs": len(pairs)}


def _extrapolate(state: dict, nid: str, sigma: float) -> tuple[float, float, float] | None:
    """(final estimate, sd, fraction seen) from the node's longest train curve against its control curve."""
    best = None
    for j in PH.node_jobs(state, nid, "train"):
        c = PH.curve(state, nid, j["key"])
        if c and (best is None or len(c) > len(best[1])):
            best = (j["key"], c)
    if best is None:
        return None
    key, c = best
    _, ctl = PH.control_curve(state, nid, key)
    step, v = c[-1]
    if not ctl:
        return v, 2.0 * sigma, 0.0
    ctl_steps = [s for s, _ in ctl]
    total = max(ctl_steps) or 1
    before = [cv for s, cv in ctl if s <= step]
    ctl_t = before[-1] if before else ctl[0][1]
    ctl_final = ctl[-1][1]
    frac = max(0.0, min(1.0, step / total))
    sd = sigma * (1.0 + 2.0 * (1.0 - frac))
    return v + (ctl_final - ctl_t), sd, frac


def node_potential(state: dict, nid: str, task_spec: dict, sigma: float | None) -> dict | None:
    """{"mu", "sd", "basis", "fidelity"} at the top fidelity, or None without a usable signal or sigma."""
    if not sigma:
        return None
    n = state["nodes"][nid]
    top = top_fidelity(task_spec)
    fid = n.get("fidelity")
    vals = list(PH.seed_values(state, nid).values())
    if vals and n["status"] == "done":
        mu, sd, basis = statistics.fmean(vals), sigma / math.sqrt(len(vals)), "scored"
    elif not (task_spec.get("metric") or {}).get("curve_comparable", True):
        # self-reported curves are not on the evaluator's scale: empirical-Bayes prior from the first parent's gain
        # plus the family's typical child gain (else the same-fidelity control), wide uncertainty
        ctl = _control_mean(state, fid)
        if ctl is None:
            return None
        parents = [p for p in n.get("parents") or [] if p in state["nodes"]]
        par = parents[0] if parents else None
        gp = None
        if par is not None:
            gp = 0.0 if state["nodes"][par]["kind"] in PH.CONTROL_KINDS else gain_sigma(state, par, sigma)
        if gp is None:
            mu, sd, basis = ctl, PRIOR_CHILD_SD * sigma, "prior (control; curve not comparable)"
        else:
            pri = child_gain_prior(state, sigma, nid)
            fam = pri.get(n["family"])
            g, gsd, k = fam or pri["_all"]
            mu = ctl + PH.sign(state) * sigma * (gp + g)
            sd = gsd * sigma
            where = f"{k} finished in family, {pri['_all'][2]} in run" if fam else f"{k} finished in run, none in family"
            basis = f"prior (parent {par} {g:+.2f} sigma, typical child gain; {where}; curve not comparable)"
    else:
        ex = _extrapolate(state, nid, sigma)
        if ex is None:
            return None
        mu, sd, basis = ex[0], ex[1], f"curve ({ex[2]:.0%} seen)"
    if fid == top or top is None:
        return {"mu": mu, "sd": sd, "basis": basis, "fidelity": fid}
    ctl_low, ctl_top = _control_mean(state, fid), _control_mean(state, top)
    if ctl_low is None or ctl_top is None:
        return {"mu": mu, "sd": math.hypot(sd, 2.0 * sigma), "basis": basis + ", no control at both fidelities",
                "fidelity": fid}
    fit = transfer_fit(state, fid, top, sigma)
    return {"mu": ctl_top + fit["b"] * (mu - ctl_low), "sd": math.hypot(fit["b"] * sd, fit["tau"]),
            "basis": f"{basis}, transfer {fid}->{top} (b {fit['b']:.2f}, {fit['n_pairs']} pairs)", "fidelity": fid}


def option_value(mu: float, sd: float, incumbent: float | None, higher_is_better: bool = True) -> float:
    """Expected improvement over the incumbent, E[max(X - c, 0)] (direction applied)."""
    if incumbent is None:
        return max(0.0, sd)
    d = (mu - incumbent) if higher_is_better else (incumbent - mu)
    if sd <= 0:
        return max(0.0, d)
    z = d / sd
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return d * Phi + sd * phi


def family_potentials(state: dict, task_spec: dict, sigma: float | None, incumbent: float | None) -> dict:
    """{family: {"best_node", "mu", "sd", "option_value", "n_scored", "basis"}} over candidate nodes."""
    hib = PH.higher_is_better(state)
    out: dict[str, dict] = {}
    for nid in sorted(state["nodes"]):
        n = state["nodes"][nid]
        if n["kind"] in PH.CONTROL_KINDS or n["status"] in ("failed", "invalid"):
            continue
        p = node_potential(state, nid, task_spec, sigma)
        if p is None:
            continue
        ov = option_value(p["mu"], p["sd"], incumbent, hib)
        f = out.setdefault(n["family"], {"best_node": None, "mu": None, "sd": None, "option_value": -1.0,
                                         "n_scored": 0, "basis": ""})
        f["n_scored"] += 1
        if ov > f["option_value"]:
            f.update(best_node=nid, mu=p["mu"], sd=p["sd"], option_value=ov, basis=p["basis"])
    return out
