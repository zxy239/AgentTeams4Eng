"""PACER — the Loop C management framework (pure views and checks; the driver does the I/O).

Five management priors, each owning one kind of decision:

* **P**ortfolio (Stage-Gate + set-based concurrent engineering): every family (direction) moves through the stages
  scout -> develop -> confirm, or is closed; early on at least ``min_open_families`` stay open.
* **A**ppraisal (real options): gate decisions and allocation compare the option value of continuing a family
  (``potential.option_value``) with the GPU-hours it needs. Sunk cost is not part of the value.
* **C**urve pacing (technology S-curve): the best-so-far curve over GPU-hours tells when a stage has plateaued; then the
  manager decides to stay, advance to the next stage of Loop B's move ladder, or stop.
* **E**ndgame (OCBA): close calls between finalists get the extra seeds (``slots.promote``).
* **R**eview (PDCA / after-action review): every prediction is logged and checked against the outcome; the biases
  are shown to the manager at the next decision, and the audit fraction follows the estimator's calibration.

Gates, pacing and parameter edits are decided by the LLM manager from the dossier built here; the numbers in the
dossier come only from State. Hard limits (the frozen list in ``FROZEN``) are enforced in code.
"""
from __future__ import annotations

import hashlib
import math
import re
import statistics
from typing import Any, Callable

from rsi.core import state as S

from . import phases as PH
from . import potential as POT

# Parameters the manager may edit (path -> (min, max)); everything else in the policy is frozen for Loop C.
EDITABLE: dict[str, tuple[float, float]] = {
    "pacer.min_open_families": (1, 8),
    "pacer.gate_every": (1, 6),
    "pacer.scout_quota": (1, 4),
    "pacer.explore_frac": (0.0, 0.5),
    "pacer.sigma_scale": (0.25, 4.0),
    "phase_switch.stall_rounds": (2, 8),
    "early_stop.kill_margin_sigma": (0.25, 3.0),
    "early_stop.audit_p": (0.05, 0.5),
    "promote.close_call_sigma": (0.25, 3.0),
    "promote.max_extra_seeds": (0, 4),
    "promote.default_seeds": (1, 3),   # seeds of each new candidate (OCBA n0); controls keep at least 2
    "promote.max_extra_share": (0.0, 0.5),   # added seeds stop once they are this share of the training jobs
    "promote.negligible_sigma": (0.0, 1.0),  # a gap below this is decided on the seeds already scored
    "pacer.strong_signal_sigma": (1.5, 8.0),
    "pacer.max_quiet_h": (0.5, 12.0),
    "pacer.failure_burst": (2, 10),
    "pacer.hit_window": (6, 30),
}
# Editable parameters that are counts: only whole numbers are accepted.
COUNTS = {"pacer.min_open_families", "pacer.gate_every", "pacer.scout_quota", "phase_switch.stall_rounds",
          "promote.max_extra_seeds", "promote.default_seeds", "pacer.failure_burst", "pacer.hit_window"}
# Frozen limits (not editable by any agent). A stop also needs a leader verified at the top fidelity.
FROZEN = {"stop_min_rounds": 2, "audit_p_min": 0.05,
          "max_revives": 2,          # manager revives of one node (failures judged to be the environment's)
          "max_parallel": 6}         # upper bound of a go gate's min_parallel


# -- S-curve ------------------------------------------------------------------------------------------------------------
def _finish_seq(n: dict) -> int:
    return next((h["seq"] for h in n["status_history"] if h["status"] in S.TERMINAL_NODE_STATUSES), n["created_seq"])


finish_seq = _finish_seq


def _evidence(state: dict, n: dict) -> bool:
    """A finished node says something about its idea: scored (done), its own clear-failure abort, or a training
    loss that turned non-finite again in its repair. A kill before any training is a decision, not evidence
    (dowser-A2r3: 56 such kills inflated the plateau count); so is (user 2026-11-30) an early stop or a manager
    kill mid-training: the model was not trained to the end, so it says nothing about its idea. A first non-finite
    loss is most likely a bug and gets a repair (driver._health_check) before it counts."""
    if n["status"] == "done":
        return True
    if n["status"] == "failed" and (n["status_history"][-1] if n["status_history"] else {}).get("cause") == "aborted":
        return True       # its own pre-registered clear-failure abort
    return (n["status"] == "killed" and n.get("stop_cause") == "health"
            and (bool(n.get("repair_of")) or n["kind"] not in ("proposal", "composition")))


def _progress(state: dict, task_spec: dict, sigma: float | None) -> list[tuple[int, str, float | None]]:
    """(finish seq, node, value at the top fidelity) of every scored (done) or early-stopped (killed) node in
    finishing order; lower-fidelity results are carried to the top fidelity by the potential estimator (scores of
    different fidelities are not comparable), killed nodes count as no progress. Failed and invalid nodes are left
    out: a crash says nothing about whether the search has plateaued."""
    out = []
    for nid, n in state["nodes"].items():
        if not _evidence(state, n):   # failed / invalid / killed untrained: no information about the idea
            continue
        v = None
        if n["status"] == "done":
            if n.get("fidelity") == POT.top_fidelity(task_spec) or not sigma:
                v = PH.node_mean(state, nid)
            else:
                p = POT.node_potential(state, nid, task_spec, sigma)
                v = p["mu"] if p else None
        out.append((_finish_seq(n), nid, v))
    return sorted(out)


CLEAR_FAILURE_STOPS = ("abort",)   # train_report stopped_by values that mean the idea failed, not the clock
CUT_STOPS = ("time_limit", "stop_file")    # ... that mean the clock or the framework cut the training short


def training_state(node: dict) -> tuple[int, int, int, int, int]:
    """(seeds whose training report says converged, seeds that stopped on a clear failure (a pre-registered abort),
    seeds cut short by the clock or the framework (time limit, stop file), seeds that ran to their own end without
    meeting the program's own criterion, seeds with no usable report) from the node field ``training``
    (driver._emit_training). V2 (2026-12-01): an unmet criterion of the program's own is reported, not enforced
    (config.TRAINING_RULE), so such a run is a finished result of the method as implemented, not a cut one."""
    rows = [r for r in (node.get("training") or {}).values() if isinstance(r, dict)]
    yes = sum(1 for r in rows if r.get("converged") is True)
    failed = sum(1 for r in rows if r.get("converged") is False and r.get("stopped_by") in CLEAR_FAILURE_STOPS)
    cut = sum(1 for r in rows if r.get("converged") is False and r.get("stopped_by") in CUT_STOPS)
    unmet = sum(1 for r in rows if r.get("converged") is False) - failed - cut
    return yes, failed, cut, unmet, len(node.get("training") or {}) - yes - failed - cut - unmet


def valid_evidence(node: dict) -> bool:
    """One test of whether a candidate's result is evidence about its idea: not when the implementation audit found a
    bug or a confounding deviation, nor while it ran with an unresolved review concern that no audit has read, nor
    when its training was cut short by the clock or the framework on every reported seed: an under-trained model says
    little about its idea (user 2026-11-30). A run that ended on its own without meeting the program's own criterion is
    evidence about the method as implemented (2026-12-01; the agents see the unmet criterion). A clear failure (a pre-registered abort; kills by the framework's health check or
    early stop never reach a report) IS evidence and may close the idea. A missing report counts as unknown (given seed
    programs write none). Used by the plateau count (a stop needs it) and the dossier's list of invalid evidence."""
    ia = node.get("impl_audit") or {}
    if ia.get("verdict") in ("bug", "spec_deviation"):
        return False
    yes, failed, cut, unmet, _ = training_state(node)
    if cut and not (yes or failed or unmet):
        return False
    return not (node.get("review_concern") and ia.get("verdict") not in ("idea", "unclear"))


def improvement_walk(state: dict, task_spec: dict, sigma: float | None, paired: bool = False) -> list[dict]:
    """Finished candidates in order, each with ``improved``: it raised the best real top-fidelity score by more than
    one sigma (controls set the starting point and are flagged ``control``). With ``paired`` the gain must also hold
    item by item against the previous best (positive and not a tie): a mean above the best by more than one sigma that
    ties it on the paired check is selection-set noise. Lower-fidelity candidates count as finished but never move the
    best: their potential estimates had hidden 7 real top-fidelity improvements in the DOWSER dev run
    (runs/_scratch/replay_stall.py). One walk for the plateau count and the plateau method's history."""
    sg, top, group = PH.sign(state), POT.top_fidelity(task_spec), group_fn(task_spec)
    best, best_nid, out = None, None, []
    for seq, nid, v in _progress(state, task_spec, None):     # real scores only (no potential estimates)
        n = state["nodes"][nid]
        ctl = n["kind"] in PH.CONTROL_KINDS
        v = v if n.get("fidelity") == top else None
        if not ctl and not valid_evidence(n):   # neither an improvement nor a failed attempt (cut short, a bug)
            out.append({"seq": seq, "node": nid, "control": False, "improved": False, "valid": False})
            continue
        better = v is not None and (best is None or sg * (v - best) > (0.0 if ctl else (sigma or 0.0)))
        if better and paired and not ctl and best_nid is not None:
            p = paired_gap(state, nid, best_nid, group)
            better = p is None or (p["gap"] > 0 and not p["tie"])
        imp = bool(better and not ctl and best is not None)
        if better:
            best, best_nid = v, nid
        out.append({"seq": seq, "node": nid, "control": ctl, "improved": imp, "valid": valid_evidence(n)})
    return out


def stall_count(state: dict, task_spec: dict, sigma: float | None) -> int:
    """Candidates finished since the last improvement that held item by item (``improvement_walk``)."""
    count = 0
    for r in improvement_walk(state, task_spec, sigma, paired=True):
        if r["improved"]:
            count = 0
        elif not r["control"] and r["valid"]:   # a bug's result is not a failed attempt at the idea
            count += 1
    return count


def added_seed_share(state: dict) -> tuple[int, int]:
    """(trained (node, seed) pairs with a seed added after the node's creation, all trained (node, seed) pairs).
    Each node is judged by the seeds it was created with, so a later change of ``promote.default_seeds`` does not
    turn old nodes' seeds into added ones (dowser-A2r3: 2 -> 1 made the share jump from 15% to 58% and blocked every
    extra seed), and a retry of the same seed counts once."""
    pairs = {(j.get("node_id"), str(j.get("seed"))) for j in state["jobs"].values()
             if j.get("purpose") == "train" and j.get("node_id") in state["nodes"]}
    extra = sum(1 for nid, s in pairs if s not in {str(x) for x in created_seeds(state["nodes"][nid])})
    return extra, len(pairs)


def created_seeds(node: dict) -> list:
    return node["seeds_created"] if "seeds_created" in node else node.get("seeds") or []


def child_hit_rate(state: dict, sigma: float | None, window: int = 16) -> dict | None:
    """Of the last ``window`` finished Loop B children (proposals and compositions), how many beat their first parent
    by more than one sigma (like for like, each over its own same-fidelity control). It falls to zero when the ideas
    stop paying: in the DOWSER dev run no child of the second half of the run cleared one sigma, while the best-so-far
    curve still crept up on selection-set noise."""
    if not sigma:
        return None
    rows = []
    for nid, n in state["nodes"].items():
        if n["kind"] not in ("proposal", "composition") or n["status"] != "done":
            continue
        g = POT.gain_over_parent(state, nid, sigma)
        if g is not None:
            rows.append((_finish_seq(n), nid, g))
    last = sorted(rows)[-max(1, int(window)):]
    if not last:
        return None
    return {"n": len(last), "window": int(window), "hits": sum(1 for *_, g in last if g > 1.0),
            "median_gain": round(statistics.median(g for *_, g in last), 2)}


_OPEN = ("proposed", "implementing", "implemented", "dryrun", "ready", "queued", "running")


def stage_composition(state: dict, task_spec: dict, sigma: float | None, window: int = 16) -> dict | None:
    """What the plateau count and the hit-rate window are made of, and how far the current stage has got: windows
    filled by earlier-stage or pre-incumbent candidates say nothing about the current stage (dowser-A2m2: the
    inference stage was left after 67 min with 5 of its 15 candidates scored; 3 of "7 since the last gain" and 14 of
    the 16 hit-rate candidates came from the previous stage)."""
    hist = state.get("phase_history") or []
    if not hist:
        return None
    start = hist[-1]["seq"]
    nodes = state["nodes"]
    walk = improvement_walk(state, task_spec, sigma, paired=True)
    last_imp = max((i for i, r in enumerate(walk) if r["improved"]), default=-1)
    since = [r["node"] for r in walk[last_imp + 1:] if not r["control"]]
    rows = sorted((_finish_seq(n), nid) for nid, n in nodes.items()
                  if n["kind"] in ("proposal", "composition") and n["status"] == "done"
                  and sigma and POT.gain_over_parent(state, nid, sigma) is not None)
    hit = [nid for _, nid in rows[-max(1, int(window)):]]
    here = [nid for nid, n in nodes.items() if n["created_seq"] > start and n["kind"] not in PH.CONTROL_KINDS]
    scored = [nid for nid in here if nodes[nid]["status"] == "done"]
    pending = sorted(nid for nid in here if nodes[nid]["status"] in _OPEN)
    return {"stage": hist[-1]["phase"], "since": len(since),
            "since_here": sum(1 for x in since if nodes[x]["created_seq"] > start),
            "since_tune": sum(1 for x in since if nodes[x]["kind"] in ("tune", "verify")),
            "hit": len(hit), "hit_here": sum(1 for x in hit if nodes[x]["created_seq"] > start),
            "created": len(here), "scored": len(scored), "pending": pending}


def evidence_flags(state: dict) -> list[str]:
    """Finished or stuck candidates that are not valid evidence, each with the reason: a tuning trial whose per-seed
    scores equal its root's (the change did nothing), seeds with identical scores (the seed is not used), and a
    candidate with two or more attempts that ended without a score (dowser-A2m2: n0142 = n0118 to the last digit,
    n0123's two seeds identical, n0018 never ran; all were read as ties)."""
    key, nodes, out = PH.primary(state), state["nodes"], []

    def per_seed(nid):
        v = {}
        for r in nodes[nid].get("scores") or []:
            if f"{r.get('split')}/{r.get('metric')}" == key and r.get("value") is not None:
                v[str(r.get("seed"))] = round(float(r["value"]), 4)
        return v
    repairs = {n.get("repair_of"): nid for nid, n in nodes.items() if n.get("repair_of")}
    for nid in sorted(nodes, key=lambda x: nodes[x]["created_seq"]):
        n = nodes[nid]
        if n["kind"] in PH.CONTROL_KINDS:
            continue
        ia = n.get("impl_audit") or {}
        if ia.get("verdict") in ("bug", "spec_deviation"):
            out.append(f"{nid}: implementation {ia['verdict'].replace('_', ' ')} found by the audit "
                       f"({ia.get('finding', '')[:160]}); not evidence about the idea"
                       + (f"; repair {repairs[nid]}" if nid in repairs else ""))
            continue
        yes, failed, cut, unmet, _ = training_state(n)
        if cut and not (yes or failed or unmet):
            stops = sorted({str(r.get("stopped_by") or "?") for r in (n.get("training") or {}).values()
                            if isinstance(r, dict) and r.get("converged") is False})
            out.append(f"{nid}: its training was cut short before convergence on every reported seed (stopped by "
                       f"{', '.join(stops)}); not evidence for or against the idea: do not close the idea on this "
                       "result alone (a clear failure would be)")
        if n.get("review_concern") and not valid_evidence(n):
            out.append(f"{nid}: ran with an unresolved code-review concern ({n['review_concern'][:160]}); a negative "
                       f"result is not evidence against the idea until the audit has read it")
        mine = per_seed(nid)
        root = (n.get("proposal") or {}).get("root") if n["kind"] == "tune" else None
        if root in nodes and mine:
            theirs = per_seed(root)
            if all(s in theirs and theirs[s] == v for s, v in mine.items()):
                out.append(f"{nid}: scores equal its root {root} seed for seed; its change had no effect "
                           f"(not a tie of the idea)")
                continue
        if len(mine) >= 2 and len(set(mine.values())) == 1:
            out.append(f"{nid}: its {len(mine)} seeds score identically; the seed is not used (no seed evidence)")
        if n["status"] in _OPEN:
            dead = [j for j in state["jobs"].values() if j.get("node_id") == nid
                    and j.get("state") in ("FAILED", "LOST", "CANCELLED", "TIMEOUT")]
            if len(dead) >= 2:
                out.append(f"{nid}: {len(dead)} attempts ended without a score while it is still {n['status']}; "
                           f"read its job logs before using it as evidence")
    done = sorted((_finish_seq(n), k) for k, n in nodes.items()
                  if n["kind"] not in PH.CONTROL_KINDS and n["status"] == "done")
    recent = [k for _, k in done[-3:]]
    if len(recent) == 3 and all(training_state(nodes[k])[2] and not any(training_state(nodes[k])[:2])
                                and not training_state(nodes[k])[3] for k in recent):
        out.append(f"the last {len(recent)} finished candidates ({', '.join(recent)}) were all cut short before "
                   "convergence: the search is not testing ideas; make training converge (method, schedule, size) "
                   "before comparing more ideas")
    reported = [k for k, n in nodes.items() if n["status"] == "done" and n.get("training")]
    unmet = sorted(k for k in reported if training_state(nodes[k])[3])
    if unmet and not any(training_state(nodes[k])[0] for k in reported):
        out.append(f"no finished candidate has met its own convergence criterion ({', '.join(unmet[:8])}"
                   f"{'...' if len(unmet) > 8 else ''} ran to their end without it): their results are scored as they "
                   "are; the criteria may be unattainable for this problem, so revise them or measure convergence "
                   "another way")
    return out


def seed_agreement(state: dict, nid: str | None) -> dict | None:
    """How alike the seeds of one node are, item by item: the mean per-item sd across seeds against the sd of the
    item means across items, and the mean pairwise correlation of the seeds' per-item scores. Seeds that agree almost
    perfectly leave little for a seed or bagging ensemble of that line (evidence for skipping an ensemble stage)."""
    if nid is None or nid not in state["nodes"]:
        return None
    per_seed: dict[Any, dict[str, float]] = {}
    key = PH.primary(state)
    for rec in sorted((state["nodes"][nid].get("items") or {}).values(), key=lambda r: r.get("seq", 0)):
        if f"{rec.get('split')}/{rec.get('metric')}" == key:
            per_seed.setdefault(rec.get("seed"), {}).update(rec["values"])
    seeds = [s for s, v in per_seed.items() if v]
    if len(seeds) < 2:
        return None
    items = sorted(set.intersection(*(set(per_seed[s]) for s in seeds)))
    if len(items) < 3:
        return None
    within = statistics.fmean(statistics.stdev([per_seed[s][i] for s in seeds]) for i in items)
    between = statistics.stdev([statistics.fmean(per_seed[s][i] for s in seeds) for i in items])
    rs = []
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            x, y = [per_seed[seeds[a]][i] for i in items], [per_seed[seeds[b]][i] for i in items]
            sx, sy = statistics.pstdev(x), statistics.pstdev(y)
            if sx > 0 and sy > 0:
                mx, my = statistics.fmean(x), statistics.fmean(y)
                rs.append(statistics.fmean((p - mx) * (q - my) for p, q in zip(x, y)) / (sx * sy))
    return {"node": nid, "seeds": len(seeds), "items": len(items), "within_sd": round(within, 4),
            "between_sd": round(between, 4), "r": round(statistics.fmean(rs), 4) if rs else None}


def manager_triggers(state: dict, params: dict, last_seq: int, last_ts: float | None, now_ts: float,
                     sigma: float | None) -> dict:
    """Reasons to call the manager besides ``gate_every`` finished candidates: a strong signal (a child more than
    ``strong_signal_sigma`` above its first parent), a burst of failed or invalid candidates (``failure_burst``: is it
    the environment or the ideas?), and ``max_quiet_h`` hours without a decision while candidates finished. In the
    DOWSER dev run the manager was called once in the 11 h after the first trained decoder beat the seed by about
    8 points, because most candidates of that period failed for infrastructure reasons and so did not count."""
    strong = float(params.get("strong_signal_sigma", 3.0))
    burst = int(params.get("failure_burst", 3))
    quiet = float(params.get("max_quiet_h", 2.0))
    reasons, fams, fails, changed = [], set(), [], False
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or n["status"] not in S.TERMINAL_NODE_STATUSES:
            continue
        if (n["status_history"][-1]["seq"] if n["status_history"] else 0) <= last_seq:
            continue           # (latest status: a revived node that fails again counts again)
        changed = True
        if n["status"] in ("failed", "invalid") and n["status_history"][-1].get("cause") != "aborted":
            fails.append(nid)
            fams.add(n["family"])
        elif n["status"] == "done" and sigma:
            g = POT.gain_over_parent(state, nid, sigma)
            if g is not None and strong > 0 and g >= strong:
                reasons.append(f"strong signal: {nid} ({n['family']}) is {g:+.1f} sigma over its first parent")
                fams.add(n["family"])
    if burst > 0 and len(fails) >= burst:
        reasons.append(f"{len(fails)} candidates failed or were invalidated since the last decision "
                       f"({', '.join(sorted(fails)[:10])}): judge whether the environment or the ideas are at fault")
    if quiet > 0 and changed and last_ts is not None and now_ts - last_ts >= quiet * 3600.0:
        reasons.append(f"no management decision for {(now_ts - last_ts) / 3600.0:.1f} h while candidates finished")
    return {"reasons": reasons, "families": sorted(fams)}


def best_so_far(state: dict, task_spec: dict, sigma: float | None) -> list[dict]:
    """Improvement points of the best value at the top fidelity, with the GPU-h spent by nodes created up to then."""
    sg = PH.sign(state)
    by_node = state["ledger"]["gpu_h_a100eq_by_node"]
    spent = sorted((n["created_seq"], float(by_node.get(nid, 0.0))) for nid, n in state["nodes"].items())
    best, out = None, []
    for seq, nid, v in _progress(state, task_spec, sigma):
        if v is not None and (best is None or sg * (v - best) > 0):
            best = v
            out.append({"node": nid, "value": v, "gpu_h": round(sum(g for s, g in spent if s <= seq), 4)})
    return out


def unverified_leader(state: dict, task_spec: dict, sigma: float | None) -> str | None:
    """The finished node with the best value at the top fidelity when that value is only an estimate (the node ran
    at a lower fidelity); None when the leader has a real top-fidelity score."""
    sg = PH.sign(state)
    top = POT.top_fidelity(task_spec)
    best, best_v = None, None
    for _, nid, v in _progress(state, task_spec, sigma):
        if v is not None and (best_v is None or sg * (v - best_v) > 0):
            best, best_v = nid, v
    if best is None or state["nodes"][best].get("fidelity") == top:
        return None
    return best


def plateau_stats(state: dict, sigma: float | None, task_spec: dict) -> dict:
    """Signals for curve pacing: candidates finished since the last > 1 sigma improvement, the gain of the last third
    of the spent GPU-h relative to the total gain so far."""
    pts = best_so_far(state, task_spec, sigma)
    total = float(state["ledger"]["gpu_h_a100eq"])
    out = {"rounds_since_improvement": stall_count(state, task_spec, sigma), "points": pts[-8:],
           "gpu_h": round(total, 4), "late_gain_share": None}
    if len(pts) >= 2 and total > 0:
        first, last = pts[0]["value"], pts[-1]["value"]
        cut = total * 2.0 / 3.0
        before = [p["value"] for p in pts if p["gpu_h"] <= cut] or [first]
        span = PH.sign(state) * (last - first)
        if span > 0:
            out["late_gain_share"] = round(PH.sign(state) * (last - before[-1]) / span, 3)
    return out


# -- review (PDCA) ------------------------------------------------------------------------------------------------------
_gain_sigma = POT.gain_sigma
_gain_over_parent = POT.gain_over_parent


def calibration(state: dict, sigma: float | None) -> dict:
    """Predicted vs realised: researcher expected gains, gate predictions, curve extrapolations, audit spares."""
    out: dict[str, Any] = {}
    if not sigma:
        return {"note": "sigma unknown: no calibration yet"}
    pairs = []
    for nid, n in state["nodes"].items():
        exp = (n.get("proposal") or {}).get("expected_gain_sigma")
        if exp is None or n["status"] != "done":
            continue
        g = _gain_over_parent(state, nid, sigma)
        if g is not None:
            pairs.append((float(exp), g))
    if pairs:
        out["researcher (expected vs realised gain over the first parent)"] = {"n": len(pairs), "mean_expected": round(statistics.fmean(p for p, _ in pairs), 3),
                             "mean_realised": round(statistics.fmean(r for _, r in pairs), 3)}
    # gate predictions: the value the family's best top-fidelity node reaches after the gate (absolute, so the
    # reference cannot drift between parent, incumbent and control)
    sg = PH.sign(state)
    gp, legacy = [], []
    for g in state["gate_history"]:
        if g["decision"] != "go" or g.get("metric", PH.primary(state)) != PH.primary(state):
            continue      # (composer) a prediction made in another metric version is not comparable
        after = [nid for nid, n in state["nodes"].items()
                 if n["family"] == g["family"] and n["created_seq"] > g["seq"] and n["status"] == "done"]
        if g.get("predicted_best") is not None:
            top = g.get("top_fidelity")
            vals = [PH.node_mean(state, nid) for nid in after if state["nodes"][nid].get("fidelity") == top]
            vals = [v for v in vals if v is not None]
            if vals:
                real = max(vals) if sg > 0 else min(vals)
                gp.append((g["family"], float(g["predicted_best"]), real))
        elif g.get("predicted_gain_sigma") is not None:
            gains = [x for x in (_gain_sigma(state, nid, sigma) for nid in after) if x is not None]
            if gains:
                legacy.append((float(g["predicted_gain_sigma"]), max(gains)))
    if gp:
        err = [sg * (r - p) / sigma for _, p, r in gp]
        out["gates"] = {"n": len(gp), "bias_sigma (realised - predicted best, top fidelity)":
                        round(statistics.fmean(err), 3), "mean_abs_error_sigma": round(statistics.fmean(
                            abs(e) for e in err), 3),
                        "last": [f"{f}: predicted {p:.4g}, realised {r:.4g}" for f, p, r in gp[-4:]]}
    if legacy:
        out["gates_legacy (old predicted_gain_sigma, gain over the same-fidelity control; superseded)"] = {
            "n": len(legacy), "mean_predicted": round(statistics.fmean(p for p, _ in legacy), 3),
            "mean_realised": round(statistics.fmean(r for _, r in legacy), 3)}
    # curve extrapolations logged at audit time vs the final value
    cov, err = [], []
    for p in state["predictions"]:
        if p["kind"] != "curve_final" or p["target"] not in state["nodes"]:
            continue
        n = state["nodes"][p["target"]]
        m = PH.node_mean(state, p["target"]) if n["status"] == "done" else None
        if m is None:
            continue
        sd = float(p.get("sd") or 0.0)
        err.append((m - float(p["value"])) / sigma)
        cov.append(abs(m - float(p["value"])) <= 1.2816 * sd if sd > 0 else False)
    if err:
        out["curve"] = {"n": len(err), "bias_sigma": round(statistics.fmean(err), 3),
                        "coverage_80": round(sum(cov) / len(cov), 3)}
    spared = [nid for nid, n in state["nodes"].items() if (n.get("audit") or {}).get("spared")]
    finished = [nid for nid in spared if state["nodes"][nid]["status"] == "done"]
    if spared:
        wrong = [nid for nid in finished if (_gain_sigma(state, nid, sigma) or -1.0) >= 0.0]
        out["audit"] = {"spared": len(spared), "finished": len(finished), "would_be_wrong_kills": len(wrong),
                        "nodes": sorted(wrong)}
    return out


def audit_draw(run_id: str, job_key: str) -> float:
    """Deterministic uniform draw in [0, 1) for the audit lottery (replayable, logged with its propensity)."""
    h = hashlib.sha256(f"{run_id}|{job_key}|audit".encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def audit_p(params: dict, calib: dict) -> float:
    """Audit fraction: the policy value, raised when the curve extrapolation is miscalibrated or audits found wrong
    kills, never below the frozen minimum."""
    p = float(params.get("audit_p", 0.2))
    cur = calib.get("curve") or {}
    aud = calib.get("audit") or {}
    if cur.get("n", 0) >= 3 and cur.get("coverage_80", 1.0) < 0.6:
        p *= 1.5
    if aud.get("finished", 0) >= 2 and aud.get("would_be_wrong_kills", 0) / aud["finished"] > 0.3:
        p *= 1.5
    if aud.get("finished", 0) >= 4 and aud.get("would_be_wrong_kills", 0) == 0 and cur.get("coverage_80", 0) >= 0.8:
        p *= 0.5
    return max(FROZEN["audit_p_min"], min(0.5, p))


# -- portfolio ----------------------------------------------------------------------------------------------------------
def family_table(state: dict, task_spec: dict, sigma: float | None, incumbent: float | None,
                 statuses: dict[str, str] | None = None) -> dict:
    """Per family: gate stage/decision, counts, best gain, potential and option value, GPU-h spent."""
    fams = PH.families_view(state, sigma_value=sigma, statuses=statuses)
    pots = POT.family_potentials(state, task_spec, sigma, incumbent)
    by_node = state["ledger"]["gpu_h_a100eq_by_node"]
    spent: dict[str, float] = {}
    for nid, n in state["nodes"].items():
        spent[n["family"]] = spent.get(n["family"], 0.0) + float(by_node.get(nid, 0.0))
    out = {}
    for f, v in fams.items():
        g = state["gates"].get(f) or {}
        p = pots.get(f) or {}
        out[f] = dict(v, stage=g.get("stage", "scout"), gate=g.get("decision"), gpu_h=round(spent.get(f, 0.0), 4),
                      potential_mu=p.get("mu"), potential_sd=p.get("sd"), option_value=p.get("option_value"),
                      best_node=p.get("best_node"), potential_basis=p.get("basis"))
    return out


def seed_spread(state: dict) -> dict:
    """Within-node seed standard deviation of the candidates scored with two or more seeds, by fidelity (evidence for
    the noise level, next to the sigma in use): the median over nodes (the typical spread), the pooled sd, and the
    nodes whose sd is more than 3x the median (unstable training: a few collapsed seeds dominate the pooled sd)."""
    sds: dict[Any, list[float]] = {}
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or n["status"] != "done":
            continue
        vals = list(PH.seed_values(state, nid).values())
        if len(vals) >= 2:
            sds.setdefault(n.get("fidelity"), []).append(statistics.stdev(vals))
    out = {}
    for f, v in sds.items():
        med = statistics.median(v)
        out[f] = {"sd": round(math.sqrt(statistics.fmean(x * x for x in v)), 4), "median_sd": round(med, 4),
                  "nodes": len(v), "unstable": sum(x > 3 * med for x in v) if med > 0 else 0}
    return out


TIE_SE = 2.0   # a paired gap within this many image-resampling SEs is a tie (about a 95% interval)


def item_means(state: dict, nid: str) -> dict[str, float]:
    """{item id: value averaged over the node's seeds} of the per-item selection metric (``item_scores`` events)."""
    acc: dict[str, list[float]] = {}
    key = PH.primary(state)
    for rec in (state["nodes"][nid].get("items") or {}).values():
        if f"{rec.get('split')}/{rec.get('metric')}" != key:
            continue      # (composer) items of another metric would be compared with the wrong sign
        for k, v in rec["values"].items():
            acc.setdefault(k, []).append(v)
    return {k: statistics.fmean(v) for k, v in acc.items()}


def group_fn(task_spec: dict) -> Callable[[str], str] | None:
    """Item -> group from ``metric.item_group`` (a regex; its first group, else the match, is the group): items of one
    group are not independent, so the check resamples groups. Only for groups the dataset itself documents (e.g. a
    subject id in its metadata), never inferred from file names."""
    pat = (task_spec.get("metric") or {}).get("item_group")
    if not pat:
        return None
    rx = re.compile(str(pat))

    def g(item: str) -> str:
        m = rx.search(item)
        return (m.group(1) if m.groups() else m.group(0)) if m else item
    return g


def paired_gap(state: dict, a: str, b: str, group: Callable[[str], str] | None = None) -> dict | None:
    """Gap of node ``a`` over node ``b`` on the items both were scored on (sign: positive = ``a`` better), with the
    standard error of that mean gap when the items are resampled: how far the ranking could move on another sample
    of items from the same distribution, e.g. the reported split. Seed repeats do not shrink it. With ``group`` and
    at least 3 groups the SE is cluster-robust (whole groups resampled), never below the item-level SE."""
    ma, mb = item_means(state, a), item_means(state, b)
    common = sorted(set(ma) & set(mb))
    if len(common) < 3:
        return None
    sg = PH.sign(state)
    d = {k: sg * (ma[k] - mb[k]) for k in common}
    n = len(d)
    gap = statistics.fmean(d.values())
    se = statistics.stdev(d.values()) / math.sqrt(n)
    groups = None
    if group is not None:
        by: dict[str, list[float]] = {}
        for k, v in d.items():
            by.setdefault(group(k), []).append(v)
        if len(by) >= 3:
            G = len(by)
            se_c = math.sqrt(G / (G - 1) * sum((len(v) * (statistics.fmean(v) - gap)) ** 2 for v in by.values())) / n
            se, groups = max(se, se_c), G
    return {"gap": gap, "se": se, "n": n, "groups": groups, "tie": abs(gap) < TIE_SE * se}


def complementarity(state: dict, a: str, b: str) -> dict | None:
    """How much node ``a`` could add to node ``b`` item by item: the oracle gain of taking the better of the two on
    every item (an upper bound for combining or ensembling them), the share of items where ``a`` is better, and the
    correlation of their per-item scores. A node that is worse on average but strong on its own subset of items shows
    a large oracle gain with a low correlation (evidence for composition or an ensemble, and for the discussion of
    what closed directions were good for)."""
    ma, mb = item_means(state, a), item_means(state, b)
    common = sorted(set(ma) & set(mb))
    if len(common) < 3:
        return None
    sg = PH.sign(state)
    xa, xb = [sg * ma[k] for k in common], [sg * mb[k] for k in common]
    gain = statistics.fmean(max(p, q) - q for p, q in zip(xa, xb))
    sa, sb = statistics.pstdev(xa), statistics.pstdev(xb)
    r = None
    if sa > 0 and sb > 0:
        fa, fb = statistics.fmean(xa), statistics.fmean(xb)
        r = statistics.fmean((p - fa) * (q - fb) for p, q in zip(xa, xb)) / (sa * sb)
    return {"oracle_gain": gain, "a_better_share": sum(p > q for p, q in zip(xa, xb)) / len(common), "r": r,
            "n": len(common)}


def generalisation_rows(state: dict, task_spec: dict, incumbent: str | None) -> list[dict]:
    """Best node of each family at the top fidelity, paired against the incumbent over the selection items."""
    if incumbent is None:
        return []
    top = POT.top_fidelity(task_spec)
    rows = []
    for fam, byf in top_by_fidelity(state).items():
        if top not in byf:
            continue
        nid, m, k = byf[top]
        if nid == incumbent:
            continue
        rows.append({"family": fam, "node": nid, "mean": m, "seeds": k,
                     "pair": paired_gap(state, nid, incumbent, group_fn(task_spec)),
                     "comp": complementarity(state, nid, incumbent)})
    sg = PH.sign(state)
    return sorted(rows, key=lambda r: -sg * r["mean"])


def top_by_fidelity(state: dict) -> dict:
    """{family: {fidelity: (node, mean, n_seeds)}}: the best scored node of each family at each fidelity."""
    sg = PH.sign(state)
    out: dict[str, dict] = {}
    for nid, n in sorted(state["nodes"].items()):
        if n["kind"] in PH.CONTROL_KINDS or n["status"] != "done":
            continue
        m = PH.node_mean(state, nid)
        if m is None:
            continue
        cur = out.setdefault(n["family"], {}).get(n.get("fidelity"))
        if cur is None or sg * (m - cur[1]) > 0:
            out[n["family"]][n.get("fidelity")] = (nid, m, len(PH.seed_values(state, nid)))
    return out


def open_families(table: dict) -> list[str]:
    return sorted(f for f, v in table.items() if v["stage"] != "closed" and v.get("gate") not in ("kill", "hold",
                                                                                                    "recycle"))


def gate_due(state: dict, params: dict, last_manager_seq: int) -> list[str]:
    """Families with new evidence since the last manager decision (at least ``gate_every`` overall). Evidence means a
    scored (done) candidate or one killed after it trained (``_evidence``)."""
    new = []
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or not _evidence(state, n):
            continue
        seq = next((h["seq"] for h in n["status_history"] if h["status"] in S.TERMINAL_NODE_STATUSES), 0)
        if seq > last_manager_seq:
            new.append(n["family"])
    if len(new) < int(params.get("gate_every", 2)):
        return []
    return sorted(set(new))


# -- parameter edits ------------------------------------------------------------------------------------------------------
def check_param_change(change: Any, cards: dict[str, dict], policy: dict) -> tuple[dict | None, str | None]:
    """Validate one manager edit {path, value, card, reason}: the path must be editable, the value in bounds, and the
    cited card must allow the slot the path belongs to."""
    if not isinstance(change, dict):
        return None, "not an object"
    path, card, val = str(change.get("path", "")), str(change.get("card", "")), change.get("value")
    if path not in EDITABLE:
        return None, f"{path!r} is not editable"
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return None, "value must be a number"
    lo, hi = EDITABLE[path]
    if path in COUNTS and not float(val).is_integer():
        return None, f"{path} is a count: {val} is not a whole number"
    if not lo <= float(val) <= hi:
        return None, f"{path} = {val} outside [{lo}, {hi}]"
    c = cards.get(card)
    if c is None:
        return None, f"unknown card {card!r}"
    slot = path.split(".", 1)[0]
    if slot not in (c.get("may_change") or []):
        return None, f"card {card} may not change {slot}"
    section, key = path.split(".", 1)
    old = (policy.get(section) or {}).get(key)
    v = int(val) if isinstance(old, int) and not isinstance(old, bool) and float(val).is_integer() else float(val)
    return {"path": path, "section": section, "key": key, "old": old, "value": v, "card": card,
            "reason": str(change.get("reason", ""))[:500]}, None


# -- dossier --------------------------------------------------------------------------------------------------------------
SAFETY_WARN_FRAC = 0.85   # the manager hears about the run's GPU-h safety cap only from this share on


def spend_line(state: dict, cap_gpu_h: float | None, now_seq: int | None = None) -> str:
    """GPU-h spent (total and in the current stage), without a planned total: stage lengths are judged on what further
    spend buys. The run's cap is a safety limit, mentioned only once it is close."""
    led = state["ledger"]
    total = float(led["gpu_h_a100eq"])
    ph = state.get("phase")
    out = (f"GPU-h spent: {total:.3f} A100-eq in total, {float(led['gpu_h_a100eq_by_phase'].get(ph, 0.0)):.3f} in the "
           f"current stage. No GPU-h total is planned and no stage has a budget share: end a stage when further spend "
           f"in it no longer pays.")
    if cap_gpu_h and total >= SAFETY_WARN_FRAC * float(cap_gpu_h):
        out += (f" Safety limit near: the run stops at {float(cap_gpu_h):.3f} GPU-h ({float(cap_gpu_h) - total:.3f} "
                f"left), so finish the stages that still matter within it.")
    return out


def stability_line(state: dict) -> str:
    """Management-parameter stability for the dossier: how often each numeric parameter changed and reversed
    direction (a parameter that keeps going up and down follows noise), and the share of training jobs that are added
    seeds (seeds beyond the initial ones)."""
    vals: dict[str, list[float]] = {}
    for h in state["policy"].get("history") or []:
        for sec, kv in (h.get("param_changes") or {}).items():
            for k, v in (kv or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.setdefault(f"{sec}.{k}", []).append(float(v))
    parts = []
    for path, xs in sorted(vals.items()):
        d = [b - a for a, b in zip(xs, xs[1:]) if b != a]
        rev = sum(1 for a, b in zip(d, d[1:]) if (a > 0) != (b > 0))
        parts.append(f"{path} changed {len(xs)}x, {rev} reversal(s) (now {_fmt(xs[-1])})")
    extra, n_jobs = added_seed_share(state)
    share = f"{extra}/{n_jobs} training jobs ({100.0 * extra / n_jobs:.0f}%) are added seeds" if n_jobs else "no training jobs yet"
    return ("Parameter stability: " + ("; ".join(parts) if parts else "no parameter changed yet") + ". " + share
            + ". More than two reversals of one parameter in a stage, or added seeds above about 20% of training "
              "jobs, suggest the settings are chasing noise.")


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def remedy_open(items: list[dict], top: int = 2, cap: int = 12) -> list[dict]:
    """Open entries of the researcher's remedy map for the manager: every ``weak`` one, and ``untested`` ones on the
    ``top`` largest error components (the researcher lists them largest first)."""
    errors = list(dict.fromkeys(x["error"] for x in items))[:top]
    keep = [x for x in items if x["status"] == "weak" or (x["status"] == "untested" and x["error"] in errors)]
    return sorted(keep, key=lambda x: x["status"] != "weak")[:cap]


def dossier(*, state: dict, task_spec: dict, policy: dict, sigma: float | None, sigma_src: str,
            incumbent: tuple[str | None, float | None], budget_gpu_h: float | None, phases: list[dict],
            table: dict, calib: dict, plateau: dict, gate_families: list[str], pace: dict | None,
            stop_allowed: bool, triggers: list[str] | None = None,
            failures: list[dict] | None = None, hit_rate: dict | None = None, seed_agree: dict | None = None,
            stop_skip_allowed: bool = False, queued: list[dict] | None = None, methods_text: str = "",
            audits: list[dict] | None = None, finalists: list[dict] | None = None,
            last_refused: list[str] | None = None, stage: dict | None = None,
            invalid: list[str] | None = None, stop_blocker: str | None = None, remedy: dict | None = None) -> str:
    """Plain-text gate dossier for the manager (numbers from State only). ``stop_blocker``: why a stop is not offered
    now (``Driver.stop_blocker``). ``remedy``: the researcher's latest remedy map (``Driver._remedy_map``); its open
    entries are shown."""
    st = state
    inc_node, inc_v = incumbent[:2]
    provisional = len(incumbent) > 2 and bool(incumbent[2])
    names = [p["name"] for p in phases]
    lines = (["## Your previous call: requests not executed"] + [f"- {x}" for x in last_refused] + [""]
             if last_refused else [])
    lines += ["## Status",
             f"Stage of Loop B's move ladder: {st.get('phase')} (ladder: "
             f"{' -> '.join(p['name'] + (' (boosters)' if p.get('boosters_allowed') else '') for p in phases)}).",
             spend_line(st, budget_gpu_h),
             f"Seed noise sigma: {_fmt(sigma)} ({sigma_src}); every gain below is in units of sigma.",
             stability_line(st),
             "Measured seed spread of candidates (within-node sd, by fidelity): "
             + (", ".join(f"{f}: typical (median) {v['median_sd']}, pooled {v['sd']} over {v['nodes']} nodes"
                          + (f" ({v['unstable']} unstable, sd > 3x the median)" if v["unstable"] else "")
                          for f, v in seed_spread(st).items()) or "-")
             + ". pacer.sigma_scale rescales sigma when the task-level value does not fit this dataset; "
             "promote.default_seeds sets how many seeds each new candidate gets (see endgame_ocba).",
             f"Incumbent: {inc_node or '-'} ({_fmt(inc_v)} on {PH.primary(st)}, top fidelity "
             f"{POT.top_fidelity(task_spec) or '-'})"
             + ("; provisional: its inference cost is still being measured, so it cannot be final yet." if provisional
                else "."),
             "Controls (seed program) by fidelity: " + (", ".join(
                 f"{f}: {_fmt(PH.node_mean(st, c))}" for f in POT.fidelity_order(task_spec)
                 if (c := PH.control_node(st, f))) or "-") + ".",
             "Scores at different fidelities are not comparable: compare nodes within one fidelity, or use the "
             "potential column (carried to the top fidelity).",
             "", "## Best-so-far curve (S-curve)",
             f"Candidates finished since the last improvement > 1 sigma (that also holds item by item on the paired "
             f"check): {plateau['rounds_since_improvement']}.",
             f"Share of the total gain made in the last third of the GPU-h: {_fmt(plateau['late_gain_share'])}."]
    if stage:
        lines.append(f"Composition of these counts: {stage['since_here']} of the {stage['since']} candidates since the "
                     f"last improvement were created in the current stage ({stage['stage']}) and "
                     f"{stage['since_tune']} are tuning or verification children; {stage['hit_here']} of the "
                     f"{stage['hit']} in the hit-rate window were created in this stage.")
        lines.append(f"This stage so far: {stage['created']} candidates created, {stage['scored']} scored, "
                     f"{len(stage['pending'])} still open" + (f" ({', '.join(stage['pending'][:20])})"
                                                              if stage['pending'] else "") + ".")
    if invalid:
        lines.append("Not valid evidence (exclude from ties and plateau judgements):")
        lines += [f"- {x}" for x in invalid[-20:]]     # the newest (the list is oldest first)
    if hit_rate:
        lines.append(f"Child hit rate: {hit_rate['hits']} of the last {hit_rate['n']} finished proposals and "
                     f"compositions beat their first parent by > 1 sigma (median gain {hit_rate['median_gain']:+.2f} "
                     f"sigma). Zero over a full window ({hit_rate['window']}) means the ideas of this stage no longer "
                     f"pay, even if the best-so-far curve still creeps up on noise.")
    if seed_agree:
        a = seed_agree
        lines.append(f"Seed agreement of {a['node']} ({a['seeds']} seeds, {a['items']} items): per-item sd across "
                     f"seeds {a['within_sd']:.3g} against {a['between_sd']:.3g} between items, pairwise r "
                     f"{_fmt(a['r'])}. When seeds agree this closely, seed or bagging ensembles of this line can gain "
                     f"little (a training-free check before an ensemble stage).")
    for p in plateau["points"]:
        lines.append(f"- {p['node']}: {_fmt(p['value'])} at {p['gpu_h']} GPU-h")
    lines += ["", "## Families (directions)",
              "family | stage | last gate | n / done / killed / failed | best gain (sigma over the same-fidelity "
              "control) | potential mu +- sd (basis) | option value | GPU-h spent | best node per fidelity "
              "(mean, seeds)"]
    tops = top_by_fidelity(st)
    for f, v in table.items():
        best = "; ".join(f"{fid}: {nid} {_fmt(m)} ({k})" for fid, (nid, m, k) in (tops.get(f) or {}).items()) or "-"
        lines.append(f"- {f} | {v['stage']} | {v.get('gate') or '-'} | {v['n']}/{v['n_done']}/{v['n_killed']}/"
                     f"{v['n_failed']} | {_fmt(v['best_gain_sigma'])} | {_fmt(v['potential_mu'])} +- "
                     f"{_fmt(v['potential_sd'])} ({v.get('potential_basis') or '-'}) | {_fmt(v['option_value'])} | "
                     f"{v['gpu_h']} | {best}")
    opened = remedy_open((remedy or {}).get("items") or [])
    if opened:
        lines += ["", f"## Researcher's remedy map: open work (its call of round {remedy['round']}, seq "
                      f"{remedy['seq']})",
                  "weak: closed on weak evidence (a confounded test, a failure without a stated cause, or a "
                  "well-established mechanism far below its expected gain); untested: on its largest errors."]
        lines += [f"- [{x['status']}] {x['error']}: {x['type']} ({x['evidence'] or '-'})" for x in opened]
    lines += ["", "## Generalisation check (paired over the selection items)",
              "Seeds measure training noise only. Each family's best top-fidelity node against the incumbent, paired "
              "item by item (e.g. image by image): gap +- standard error when the items are resampled. A gap within "
              f"{TIE_SE:g} SE is a tie: it could reverse on new images, and more seeds do not shrink it. "
              "Where the task groups its items (metric.item_group), whole groups are resampled: items of one group "
              "are not independent."]
    grows = generalisation_rows(st, task_spec, inc_node)
    for r in grows:
        p = r["pair"]
        lines.append(f"- {r['family']}: {r['node']} {_fmt(r['mean'])} ({r['seeds']} seeds): "
                     + ("no per-item values" if p is None else
                        f"{p['gap']:+.3f} +- {p['se']:.3f} over {p['n']} items"
                        + (f" in {p['groups']} groups" if p.get("groups") else "")
                        + (" -> tie with the incumbent" if p["tie"] else
                           " -> better than the incumbent" if p["gap"] > 0 else " -> worse than the incumbent"))
                     + ("" if not r.get("comp") else
                        f"; complementarity: better on {r['comp']['a_better_share']:.0%} of items, oracle gain of "
                        f"combining {r['comp']['oracle_gain']:+.3f}, item correlation {_fmt(r['comp']['r'])}"))
    if not grows:
        lines.append("No family has a top-fidelity node besides the incumbent's.")
    lines += ["", "## Review: predictions vs outcomes"]
    if not calib:
        lines.append("No checked predictions yet.")
    for k, v in calib.items():
        lines.append(f"- {k}: {v}")
    if failures:
        lines += ["", "## Failures since the last decision (environment or idea?)",
                  "revive a node only when its log shows the environment failed (the candidate code never ran, the "
                  "evaluator or a backend broke, out of memory or time on a small GPU) and the cause is gone or a "
                  f"retry avoids it; at most {FROZEN['max_revives']} revives per node."]
        for f in failures:
            lines.append(f"- {f['node']} ({f['family']}): {f['status']}/{f.get('cause') or '-'}: "
                         f"{str(f.get('reason') or '')[:200]}"
                         + (f" | hints: {', '.join(f['hints'])}" if f.get("hints") else "")
                         + (f" | revived {f['revives']}x" if f.get("revives") else "")
                         + (f" | log: {f['log']}" if f.get("log") else ""))
    if audits:
        lines += ["", "## Audits of closed families (a random sample of kills, re-tested at the top fidelity)",
                  "An audit that ties or beats the incumbent marks a possible misjudgment: consider reopening the "
                  "family (go) and ask what in the evidence misled the kill."]
        for a in audits:
            lines.append(f"- {a['family']}: {a['node']} re-ran {a['audited']}: {a['verdict']}"
                         + (f" ({a['gap_sigma']:+.2f} sigma vs the incumbent)" if a.get("gap_sigma") is not None
                            else ""))
    if queued:
        lines += ["", "## Unfinished candidates, queued or running (node actions may kill any of them except audits)"]
        for q in queued:
            lines.append(f"- {q['node']} ({q['family']}): {q['status']}")
    if triggers:
        lines += ["", "## Why you are called now"] + [f"- {t}" for t in triggers]
    lines += ["", "## Decisions asked"]
    if gate_families:
        lines.append("Gate these families (new evidence since the last decision): " + ", ".join(gate_families) + ".")
    else:
        lines.append("No family gate is due; you may still gate any family.")
    later = names[names.index(st.get("phase")) + 1:] if st.get("phase") in names else []
    skip = (f" You may skip stages: advance with `next_phase` set to any later stage ({', '.join(later)}), or stop "
            f"from this stage with `skip_reason` saying why the remaining stages cannot pay (cite the evidence, e.g. "
            f"the seed agreement above)." if len(later) >= 1 else "")
    if pace and pace.get("retract"):
        lines.append(f"Stop check: your stop (seq {pace.get('stop_seq')}) relied on evidence that did not produce a "
                     f"valid result ({pace.get('reason')}). Decide stay (the stop is withdrawn; name the test that must "
                     f"run, e.g. with a go gate and max_nodes) or stop (the stop stands on the remaining evidence).")
    elif not pace:
        lines.append("Pace: you may advance to the next stage at any gate when you judge the current one has given what "
                     "it can (answer pace only then).")
        if stop_allowed:
            lines.append("Stop is offered now: answer pace stop in this call if the result that ends the run is in.")
    else:
        lines.append(f"Pacing: the curve-pacing trigger fired ({pace.get('reason')}). Decide stay / advance"
                     + (f" (next stage: {pace['next_phase']})" if pace.get("next_phase") else "")
                     + (" / stop" if stop_allowed or stop_skip_allowed else "") + ".")
    if skip and not (pace and pace.get("retract")):
        lines.append(skip.strip())
    if stop_blocker and not stop_allowed and not stop_skip_allowed and not (pace and pace.get("retract")):
        lines.append(f"(stop is not available yet: {stop_blocker}.)")
    lines.append("When you stop, list in `evidence` the node ids whose results the stop rests on (e.g. the decisive "
                 "test of the last stage; each must be scored or in training): if one of them ends without a valid "
                 "result, you are asked once whether the stop stands.")
    if finalists:
        lines.append("Finalists (top fidelity, not shown worse than the best on the paired check, and within the final "
                     "cost cap or not measured yet): " + "; ".join(
                         f"{f['node']} ({f['family']}) {_fmt(f['mean'])} over {f['seeds']} seeds, "
                         + (f"{_fmt(f['cost'])} s/item" if f['cost'] is not None else "cost not measured yet")
                         for f in finalists)
                     + ". When you stop, choose the final method among them in `final` and say why in `final_reason` "
                       "(the rule is yours: e.g. the most seeds, the cheapest, the simplest; the highest mean is not "
                       "by itself evidence when the gaps are within the item error). An unmeasured final is measured "
                       "before the run ends; if it exceeds the final cap, the best measured finalist is used.")
    lines.append("Write `report`: four to six sentences for the run log (what changed since your last call, the current "
                 "best and its margin, what runs next and why). No human reads or answers it while the run is going: "
                 "every decision is yours, so never wait for a confirmation.")
    if methods_text:
        lines += ["", methods_text]
    lines += ["", "## Editable parameters (current value, bounds)"]
    for path, (lo, hi) in EDITABLE.items():
        sec, key = path.split(".", 1)
        lines.append(f"- {path} = {_fmt((policy.get(sec) or {}).get(key))} in [{lo}, {hi}]")
    return "\n".join(lines)
