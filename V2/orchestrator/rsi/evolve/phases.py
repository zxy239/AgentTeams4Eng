"""Slot views: pure functions ``State -> view dict`` for the decision slots in ``rsi.evolve.slots``.

The driver never hands State itself to a slot; it builds the small, documented view below so a slot body can be
rewritten (Loop C) or replayed on a frozen experiment tree without touching the driver.

Conventions
-----------
* Scores: the primary ``split/metric`` comes from ``run_started.primary_metric``; per-seed values are the node's
  ``score`` events (best per seed, ``memory.score_stats``); a node's value is the mean over its seeds.
* Direction: ``run_started.metric_directions`` ("max" unless configured). ``sign = +1`` for max, ``-1`` for min, so
  every gain below is "positive = better".
* Controls: nodes of kind ``seed`` or ``control`` run the unchanged seed program. The control of a node is the first
  control node with the same fidelity (same setting: rule R7). Candidates are compared to it for early stopping and
  for family gains.
* sigma (seed noise, the unit of every threshold): ``task.yaml: calibration.sigma`` when present and > 0. Fallback:
  the pooled standard deviation of the per-seed values of every control node with at least two scored seeds
  (``sqrt(mean of per-node variances)``). Until such repeats exist sigma is ``None``, and the default slots then
  refuse to kill (early_stop keeps) and compare raw differences (promote). Configure ``calibration.sigma`` for
  locked runs; the fallback is meant for development.
"""
from __future__ import annotations

import math
import statistics
from typing import Any

from rsi.core import state as S
from rsi.memory._base import direction, primary_key, score_stats

CONTROL_KINDS = ("seed", "control")
PROPOSAL_KINDS = ("proposal", "composition", "tune", "verify")
# tune: Loop A config-only trial (evolve/loop_a.py); verify: a scouted commit re-run at the top fidelity
FINISHED = ("done", "killed", "failed", "invalid")


# -- scores ------------------------------------------------------------------------------------------------------------
def primary(state: dict) -> str | None:
    return primary_key(state)


def higher_is_better(state: dict) -> bool:
    key = primary(state)
    return key is None or direction(state, key) == "max"


def sign(state: dict) -> float:
    return 1.0 if higher_is_better(state) else -1.0


def seed_values(state: dict, node_id: str) -> dict[str, float]:
    """{seed: value} of the primary metric for one node (best score per seed)."""
    key = primary(state)
    if key is None:
        return {}
    st = score_stats(state, state["nodes"][node_id]).get(key)
    return dict(st["by_seed"]) if st else {}


def node_mean(state: dict, node_id: str) -> float | None:
    vals = list(seed_values(state, node_id).values())
    return statistics.fmean(vals) if vals else None


def sigma(state: dict, task_spec: dict) -> tuple[float | None, str]:
    """(sigma, source). See the module docstring for the fallback."""
    comp = (state.get("run") or {}).get("composer")
    cal = None if comp else (task_spec.get("calibration") or {}).get("sigma")
    if cal is not None and float(cal) > 0:
        return float(cal), "task.calibration"
    variances = []
    for nid in sorted(state["nodes"]):
        n = state["nodes"][nid]
        if n["kind"] in CONTROL_KINDS:
            by_seed = seed_values(state, nid)
            vals = [by_seed[s] for s in sorted(by_seed)]
            if len(vals) >= 2:
                variances.append(statistics.variance(vals))
    if variances:
        s = math.sqrt(statistics.fmean(variances))
        if s > 0:
            return s, f"control repeats ({len(variances)} nodes)"
    prior = ((comp or {}).get("rule") or {}).get("sigma_prior")   # composer: its prior only until measured
    if prior:
        return float(prior), "composer.sigma_prior"
    return None, "unavailable"


# -- jobs and curves ---------------------------------------------------------------------------------------------------
def node_jobs(state: dict, node_id: str, purpose: str | None = None) -> list[dict]:
    """Job records of a node (submission order), optionally filtered by purpose."""
    out = []
    for k in state["nodes"][node_id]["jobs"]:
        j = state["jobs"].get(k)
        if j is not None and (purpose is None or j["purpose"] == purpose):
            out.append(j)
    return out


def curve(state: dict, node_id: str, job_key: str) -> list[list]:
    """Primary-metric learning curve of one job: [[step, value], ...] (points without a step/value dropped)."""
    key = primary(state)
    if key is None:
        return []
    series = state["nodes"][node_id]["metrics"].get(job_key, {}).get(key, [])
    return [[s, v] for s, v in series if s is not None and v is not None]


def control_node(state: dict, fidelity: Any) -> str | None:
    """First control/seed node (creation order) with this fidelity that has not failed."""
    best = None
    for nid, n in state["nodes"].items():
        if n["kind"] in CONTROL_KINDS and n.get("fidelity") == fidelity and n["status"] not in ("failed", "invalid"):
            if best is None or n["created_seq"] < state["nodes"][best]["created_seq"]:
                best = nid
    return best


def control_curve(state: dict, node_id: str, job_key: str) -> tuple[str | None, list[list] | None]:
    """(control node, curve) for a candidate job: same fidelity; prefer the same seed, then completed jobs, then the
    longest curve."""
    n = state["nodes"][node_id]
    ctl = control_node(state, n.get("fidelity"))
    if ctl is None or ctl == node_id:
        return None, None
    seed = (state["jobs"].get(job_key) or {}).get("seed")
    best, best_rank = None, None
    for j in node_jobs(state, ctl, "train"):
        c = curve(state, ctl, j["key"])
        if not c:
            continue
        rank = (j.get("seed") == seed, j["state"] == "COMPLETED", len(c))
        if best_rank is None or rank > best_rank:
            best, best_rank = c, rank
    return ctl, best


# -- slot views --------------------------------------------------------------------------------------------------------
def early_stop_view(state: dict, node_id: str, job_key: str, *, sigma_value: float | None,
                    schedule_steps: int | None) -> dict:
    """View for ``slots.early_stop``: the job's curve against the same-setting control curve."""
    ctl, ctl_curve = control_curve(state, node_id, job_key)
    return {"curve": curve(state, node_id, job_key), "control": ctl_curve, "control_node": ctl,
            "sigma": sigma_value, "schedule_steps": int(schedule_steps or 0),
            "higher_is_better": higher_is_better(state)}


def incumbent(state: dict, node_id: str, exclude: Any = ()) -> tuple[str | None, float | None]:
    """Best finished ('done') node of the same fidelity other than ``node_id``, by mean over seeds. Nodes in
    ``exclude`` (e.g. measured inference cost above the explore cap) are not eligible."""
    fid = state["nodes"][node_id].get("fidelity")
    sg = sign(state)
    best, best_v = None, None
    for nid in sorted(state["nodes"]):
        n = state["nodes"][nid]
        if nid == node_id or nid in exclude or n["status"] != "done" or n.get("fidelity") != fid:
            continue
        m = node_mean(state, nid)
        if m is not None and (best_v is None or sg * m > sg * best_v):
            best, best_v = nid, m
    return best, best_v


def promote_view(state: dict, node_id: str, *, sigma_value: float | None, base_seeds: int,
                 exclude: Any = ()) -> dict:
    """View for ``slots.promote``: per-seed values, incumbent value, seeds already added beyond the default."""
    vals = seed_values(state, node_id)
    n = state["nodes"][node_id]
    inc, inc_v = incumbent(state, node_id, exclude)
    return {"values": [vals[s] for s in sorted(vals)], "incumbent": inc_v, "incumbent_node": inc,
            "sigma": sigma_value, "higher_is_better": higher_is_better(state),
            "extra_seeds_used": max(0, len(n.get("seeds") or []) - len(n["seeds_created"] if "seeds_created" in n
                                                                         else (n.get("seeds") or [])[:int(base_seeds)]))}


def families_view(state: dict, *, sigma_value: float | None, statuses: dict[str, str] | None = None) -> dict:
    """{family: {n, n_done, n_finished, n_killed, n_failed, best_gain_sigma, status}} over candidate nodes.

    ``n`` counts every candidate node of the family; ``n_done`` the scored, completed ones (status done);
    ``best_gain_sigma`` the best (mean - control mean) / sigma over done nodes, with the metric direction applied
    (None without sigma, control or a done node). ``status`` comes from the latest family summary (default open).
    """
    statuses = statuses or {}
    sg = sign(state)
    fams: dict[str, dict] = {}
    ctl_mean: dict[Any, float | None] = {}
    for nid in sorted(state["nodes"]):
        n = state["nodes"][nid]
        if n["kind"] in CONTROL_KINDS:
            continue
        f = fams.setdefault(n["family"], {"n": 0, "n_done": 0, "n_finished": 0, "n_killed": 0, "n_failed": 0,
                                          "best_gain_sigma": None, "status": statuses.get(n["family"], "open")})
        f["n"] += 1
        st = n["status"]
        if st in FINISHED:
            f["n_finished"] += 1
        f["n_killed"] += st == "killed"
        f["n_failed"] += st in ("failed", "invalid")
        if st != "done":
            continue
        f["n_done"] += 1
        fid = n.get("fidelity")
        if fid not in ctl_mean:
            c = control_node(state, fid)
            ctl_mean[fid] = node_mean(state, c) if c else None
        m, c = node_mean(state, nid), ctl_mean[fid]
        if m is None or c is None or not sigma_value:
            continue
        g = round(sg * (m - c) / sigma_value, 6)
        if f["best_gain_sigma"] is None or g > f["best_gain_sigma"]:
            f["best_gain_sigma"] = g
    return dict(sorted(fams.items()))


def finished_order(state: dict) -> list[str]:
    """Candidate nodes in the order they reached a terminal status."""
    out = []
    for nid, n in state["nodes"].items():
        if n["kind"] in CONTROL_KINDS or n["status"] not in S.TERMINAL_NODE_STATUSES:
            continue
        seq = next((h["seq"] for h in n["status_history"] if h["status"] in S.TERMINAL_NODE_STATUSES), None)
        out.append((seq, nid))
    return [nid for _, nid in sorted(out)]


def rounds_since_improvement(state: dict, sigma_value: float | None) -> int:
    """Number of candidates finished since the best mean (over all done nodes, controls included as the starting
    point) last improved by more than one sigma (any improvement when sigma is unknown)."""
    sg = sign(state)
    best = None
    for nid in sorted(state["nodes"]):
        n = state["nodes"][nid]
        if n["kind"] in CONTROL_KINDS and n["status"] == "done":
            m = node_mean(state, nid)
            if m is not None and (best is None or sg * m > sg * best):
                best = m
    count = 0
    for nid in finished_order(state):
        m = node_mean(state, nid) if state["nodes"][nid]["status"] == "done" else None
        thr = sigma_value or 0.0
        if m is not None and (best is None or sg * (m - best) > thr):
            best, count = m, 0
        else:
            count += 1
    return count


def phase_view(state: dict, phases: list[dict], *, budget_gpu_h: float | None, sigma_value: float | None) -> dict:
    """View for ``slots.phase_switch`` (curve pacing). ``budget_end``: cumulative budget fraction at which a stage is
    left without confirmation (backstop; legacy ``budget_frac`` values are accumulated). ``stay_at``: the
    rounds-since-improvement count when the manager last chose to stay in the current stage."""
    ph = state.get("phase")
    out, acc = [], 0.0
    for p in phases:
        if p.get("budget_end") is not None:
            end = float(p["budget_end"])
        elif p.get("budget_frac") is not None:
            acc += float(p["budget_frac"])
            end = acc
        else:
            end = None
        out.append({"name": p["name"], "budget_end": end})
    entered = max((h["seq"] for h in state["phase_history"] if h["phase"] == ph), default=0)
    stays = [p for p in state.get("pace", []) if p["decision"] == "stay" and p["phase"] == ph and p["seq"] > entered]
    if not stays:   # just entered: the stall it was entered with is already answered (dowser-A2r3 was asked again
        # 2 minutes after advancing, on the old stage's count)
        stays = [p for p in state.get("pace", []) if p["decision"] == "advance" and p.get("next_phase") == ph
                 and p.get("seq", 0) <= entered]
    return {"phase": ph, "phases": out, "gpu_h": float(state["ledger"]["gpu_h_a100eq"]),
            "phase_gpu_h": float(state["ledger"]["gpu_h_a100eq_by_phase"].get(ph, 0.0)) if ph else 0.0,
            "budget_gpu_h": float(budget_gpu_h or 0.0), "rounds_since_improvement": rounds_since_improvement(state,
                                                                                                    sigma_value),
            "stay_at": stays[-1].get("stall") if stays else None}


def best_node(state: dict, eligible: Any = None) -> tuple[str | None, float | None]:
    """Best 'done' node by mean over seeds (any fidelity); ties go to the earlier node id. ``eligible``: optional
    predicate ``fn(node_id) -> bool`` restricting the candidates (cost caps)."""
    sg = sign(state)
    best, best_v = None, None
    for nid in sorted(state["nodes"]):
        if state["nodes"][nid]["status"] != "done" or (eligible is not None and not eligible(nid)):
            continue
        m = node_mean(state, nid)
        if m is not None and (best_v is None or sg * m > sg * best_v):
            best, best_v = nid, m
    return best, best_v
