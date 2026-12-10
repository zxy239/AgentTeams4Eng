"""L1 experiment cards: one card per finished node; numbers from State, prose from the analyst LLM.

``numbers`` is a deterministic function of State (``build_card_numbers``) and is re-checked on every write and by
``store.audit_memory`` (replay at the card's own event seq). The analyst writes only ``change_summary``, ``verdict``
and ``lesson``; every number in that prose must be traceable to the node's recorded values.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import numcheck as N
from ._base import (MemoryValidationError, already_written, better, canon, check_version, commit, direction,
                    est_tokens, from_payload, is_terminal, mem_config, next_version, primary_key, r6, score_stats,
                    to_payload)

KIND = "card"
VERDICTS = ("improved", "no_gain", "worse", "failed", "inconclusive")
FAILED_STATUSES = ("failed", "invalid")


def card_id(node_id: str) -> str:
    return f"card-{node_id}"


@dataclass
class Card:
    id: str
    node_id: str
    family: str
    hypothesis: str
    change_summary: str
    verdict: str
    lesson: str
    numbers: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    supersedes: str | None = None

    def to_payload(self) -> dict:
        return to_payload(self, KIND)

    @classmethod
    def from_payload(cls, d: dict) -> "Card":
        return from_payload(cls, d)


def build_card_numbers(state: dict, node_id: str) -> dict[str, Any]:
    """Deterministic numeric summary of a node, computed from State only."""
    if node_id not in state["nodes"]:
        raise ValueError(f"unknown node {node_id}")
    n = state["nodes"][node_id]
    own = score_stats(state, n)
    parents = [p for p in n["parents"] if p in state["nodes"]]
    v2 = mem_config(state).get("card_reference") == "v2"
    if v2:   # scores of different fidelities are not comparable
        parents = [p for p in parents if state["nodes"][p].get("fidelity") == n.get("fidelity")]
    parent_stats = [score_stats(state, state["nodes"][p]) for p in parents]
    stat = "mean" if v2 else "best"
    for key, st in own.items():
        d = st["direction"]
        pref = None
        for ps in parent_stats:
            if key in ps and (pref is None or better(ps[key][stat], pref[stat], d)):
                pref = ps[key]
        pbest = pref[stat] if pref else None
        st["parent_best"] = pbest
        if v2:
            st["reference"] = "mean vs the best same-fidelity parent's mean"
            st["diff_se"] = None
            if pref and st["std"] is not None and pref["std"] is not None:
                st["diff_se"] = r6(math.sqrt(st["std"] ** 2 / st["n_seeds"] + pref["std"] ** 2 / pref["n_seeds"]))
        if pbest is None:
            st["delta"] = st["gain"] = st["delta_rel"] = None
        else:
            delta = st[stat] - pbest
            st["delta"] = r6(delta)
            st["gain"] = r6(delta if d == "max" else -delta)
            st["delta_rel"] = r6(delta / abs(pbest)) if pbest != 0 else None
    jobs = [state["jobs"][k] for k in n["jobs"] if k in state["jobs"]]
    steps = [s for curves in n["metrics"].values() for series in curves.values() for s, _ in series if s is not None]
    cost = n.get("cost") or {}
    tok = n.get("tokens") or {}
    out = {
        "status": n["status"],
        "early_stopped": n["status"] == "killed",
        "stop_cause": n.get("stop_cause"),
        "fidelity": n.get("fidelity"),
        "seeds": list(n.get("seeds") or []),
        "n_jobs": len(jobs),
        "jobs_by_state": dict(sorted(Counter(j["state"] for j in jobs).items())),
        "gpu_h_a100eq": r6(state["ledger"]["gpu_h_a100eq_by_node"].get(node_id, 0.0)),
        "infer_s_per_img": r6(cost.get("infer_s_per_img")),
        "peak_mem_gb": r6(cost.get("peak_mem_gb")),
        "tokens": {"input": int(tok.get("input", 0)), "output": int(tok.get("output", 0)),
                   "cost_usd": r6(tok.get("cost_usd", 0.0))},
        "max_step": max(steps) if steps else None,
        "primary": primary_key(state),
        "scores": own,
    }
    # the evaluator's error profile (when the task's scorer writes one): the node's own and its first same-fidelity
    # parent's, so the card can say which errors moved; both are fixed once scored (the incumbent's is not: it would
    # make every card stale when the incumbent changes)
    prof = (n.get("diagnostics") or {}).get("profile")
    if prof:
        out["error_profile"] = dict(prof)
        pp = next(((state["nodes"][p].get("diagnostics") or {}).get("profile") for p in parents
                   if (state["nodes"][p].get("diagnostics") or {}).get("profile")), None)
        if pp:
            out["error_profile_vs_parent"] = {k: r6(v - pp[k]) for k, v in prof.items()
                                              if isinstance(v, (int, float)) and isinstance(pp.get(k), (int, float))}
    return out


def auto_verdict(numbers: dict, cfg: dict) -> str:
    """The verdict implied by the numbers alone (also used by process metrics, identically for every arm)."""
    if numbers["status"] in FAILED_STATUSES:
        return "failed"
    s = numbers["scores"].get(numbers.get("primary") or "")
    if not s or s.get("gain") is None:
        return "inconclusive"
    tol = max(cfg["verdict_abs_tol"], cfg["verdict_rel_tol"] * abs(s["parent_best"]), s.get("diff_se") or 0.0)
    if s["gain"] > tol:
        return "improved"
    if s["gain"] < -tol:
        return "worse"
    return "no_gain"


def verdict_problem(verdict: str, numbers: dict, cfg: dict) -> str | None:
    if verdict not in VERDICTS:
        return f"verdict {verdict!r} not in {VERDICTS}"
    status = numbers["status"]
    if status in FAILED_STATUSES:
        return None if verdict == "failed" else f"node status is {status}; verdict must be 'failed'"
    if verdict == "failed":
        return f"verdict 'failed' requires node status failed/invalid (status is {status})"
    if verdict == "inconclusive":
        return None
    auto = auto_verdict(numbers, cfg)
    if auto == "inconclusive" and cfg.get("card_reference") == "v2":
        return None   # no comparable (same-fidelity) parent score: the analyst's judgement stands
    if auto == "inconclusive":
        return (f"verdict {verdict!r} needs a primary score ({numbers.get('primary')}) on the node and its parent; "
                f"use 'inconclusive'")
    ok = {"improved": auto == "improved", "worse": auto == "worse", "no_gain": auto in ("no_gain", "worse")}[verdict]
    if not ok:
        g = numbers["scores"][numbers["primary"]]["gain"]
        return f"verdict {verdict!r} contradicts the numbers (primary gain {g:+.6g} -> {auto!r})"
    return None


def prose_pool(state: dict, node_id: str, numbers: dict) -> list[float]:
    """Values a card's prose may cite: its numbers, the node's config, its hypothesis, curve steps and seeds."""
    n = state["nodes"][node_id]
    pool = N.numeric_leaves(numbers)
    pool += N.numeric_leaves(n.get("config") or {}, parse_strings=True)
    pool += [p.value for p in N.extract_numbers(n.get("hypothesis") or "")]
    pool += [float(s) for curves in n["metrics"].values() for series in curves.values() for s, _ in series
             if isinstance(s, (int, float)) and not isinstance(s, bool)]
    return pool


def make_card(state: dict, node_id: str, *, change_summary: str, verdict: str, lesson: str) -> Card:
    """Assemble a card: state-derived fields filled by the orchestrator, prose from the analyst."""
    n = state["nodes"][node_id]
    cid = card_id(node_id)
    version, sup = next_version(state, KIND, cid)
    return Card(id=cid, node_id=node_id, family=n["family"], hypothesis=n.get("hypothesis") or "",
                change_summary=change_summary.strip(), verdict=verdict, lesson=lesson.strip(),
                numbers=build_card_numbers(state, node_id), version=version, supersedes=sup)


def validate_card(card: Card, state: dict, given: tuple | list = ()) -> list[str]:
    """Reasons to reject the card (empty list = valid)."""
    cfg = mem_config(state)
    n = state["nodes"].get(card.node_id)
    if n is None:
        return [f"unknown node {card.node_id}"]
    out = []
    if card.id != card_id(card.node_id):
        out.append(f"card id must be {card_id(card.node_id)}")
    if card.family != n["family"]:
        out.append(f"family {card.family!r} != node family {n['family']!r}")
    if card.hypothesis != (n.get("hypothesis") or ""):
        out.append("hypothesis must be copied verbatim from the node")
    if not is_terminal(n):
        out.append(f"node {card.node_id} is not finished (status {n['status']})")
    expected = build_card_numbers(state, card.node_id)
    if canon(card.numbers) != canon(expected):
        diff = sorted(k for k in set(expected) | set(card.numbers or {})
                      if canon((card.numbers or {}).get(k)) != canon(expected.get(k)))
        out.append(f"numbers differ from state in {diff}")
    out += check_version(state, KIND, card.id, card.version, card.supersedes)
    for name in ("change_summary", "lesson"):
        if not str(getattr(card, name) or "").strip():
            out.append(f"{name} is empty")
    toks = est_tokens(card.change_summary) + est_tokens(card.lesson)
    if toks > cfg["card_max_tokens"]:
        out.append(f"prose too long: ~{toks} tokens > {cfg['card_max_tokens']}")
    pool = prose_pool(state, card.node_id, expected) + list(given)   # given: numbers in the task brief
    for name in ("change_summary", "lesson"):
        out += N.check_prose(getattr(card, name), pool, field=name, small_int_max=cfg["small_int_max"])
    vp = verdict_problem(card.verdict, expected, cfg)
    if vp:
        out.append(vp)
    return out


def write_card(run, card: Card) -> str:
    """Validate against the live state, store the JSON artifact and emit ``memory_written``. Returns the sha."""
    done = already_written(run, KIND, card.id, card.to_payload())
    if done:
        return done
    reasons = validate_card(card, run.state, getattr(run, "given_numbers", ()))
    if reasons:
        raise MemoryValidationError(KIND, card.id, reasons)
    return commit(run, KIND, card.id, card.to_payload(), supersedes=card.supersedes, node_id=card.node_id,
                  family=card.family)


def is_stale(card: Card, state: dict) -> bool:
    """True if the node has gained results since the card was written (its numbers no longer equal State)."""
    if card.node_id not in state["nodes"]:
        return True
    return canon(card.numbers) != canon(build_card_numbers(state, card.node_id))
