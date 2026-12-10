"""Loop C's own control methods (the C in "C0 -> C1 -> ..."): versioned Python functions the manager may rewrite.

Loop C works on three levels, kept apart on purpose:

1. **State updates**: gates, pace, node actions (every manager call).
2. **Threshold tuning**: bounded edits of management parameters, each citing a knowledge card (``pacer.EDITABLE``).
3. **Method self-improvement** (this module): the manager replaces a control method itself (how gains are predicted,
   when diminishing returns are declared) with new code grounded in a hypothesis. The knowledge library is a set of
   starting points, not a menu: the manager may adapt or combine cards or derive a method of its own, and says where
   the idea comes from (cited cards, ``source``). A new version
   takes over only after a fixed evaluator says it is better, in two steps:

   * **replay**: scored against the active version on every case the run has already resolved, each case built "as
     of" the moment the decision would have been taken (no later information);
   * **shadow**: then run beside the active version on the next ``SHADOW_CASES`` newly resolved cases (prospective:
     the hypothesis was written before these outcomes existed). Only if it is still better is it adopted.

   After adoption it is monitored against the version it replaced and rolled back if it falls behind. The scoring
   rules, the evaluation protocol, the inputs and the sandbox are frozen (not editable by any agent); the quality
   target, cost accounting and inference-cost rules of the run are untouched by any method.

Methods are pure functions ``run(inputs: list, params: dict) -> list`` executed by ``method_runner`` in a separate
process inside the OS sandbox (no network, no file access through the namespace, computation-only imports).

Initial methods (C0) reproduce the framework's built-in behaviour:

* ``child_gain``: predicts the gain (in sigma) of a new candidate over its first parent before it runs, as a normal
  {mu, sd}. Used for the option values of families without a usable curve (allocation and gates). Scored by CRPS.
* ``plateau``: given the finished candidates in order, returns the positions where the diminishing-returns pace
  question is asked. Scored by false alarms (a question followed by a real top-fidelity improvement within one
  window) and late or missed alarms on flat stretches.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from . import pacer as PC
from . import phases as PH
from . import potential as POT

SHADOW_CASES = 8          # newly resolved cases a candidate must face after its proposal (frozen)
MONITOR_CASES = 8         # newly resolved cases between checks of an adopted version (frozen)
REPLAY_MIN_CASES = 10     # a replay comparison needs at least this many resolved cases (child_gain)
RUN_TIMEOUT_S = 30.0
PLATEAU_SCORE_WINDOW = 16  # the evaluator's window for false / late alarms (frozen; independent of any method)
EVAL_FIELDS = ("n", "loss_new", "loss_old", "diff", "se", "rank_new", "rank_old", "error")
RANK_TOL = 0.1            # a child_gain version may not rank the cases worse than this (Spearman, frozen)
RUNNER = Path(__file__).with_name("method_runner.py")

C0_SOURCES: dict[str, str] = {
    "child_gain": '''
def run(inputs, params):
    """Empirical-Bayes child gain: the family's median child gain over its first parent, shrunk towards the run-wide
    median (prior_pairs pseudo-children), which is shrunk towards (0, prior_sd); robust spread (1.4826 MAD)."""
    import math, statistics
    k = float(params.get("prior_pairs", 3.0))
    sd0 = float(params.get("prior_sd", 3.0))

    def robust(xs):
        med = statistics.median(xs)
        return med, 1.4826 * statistics.median([abs(x - med) for x in xs])

    def shrink(xs, g0, s0):
        if not xs:
            return g0, s0
        med, sd = robust(xs)
        n = len(xs)
        return (n * med + k * g0) / (n + k), math.sqrt((n * sd * sd + k * s0 * s0) / (n + k))

    out = []
    for c in inputs:
        g_all, sd_all = shrink(c["run_prev"], 0.0, sd0)
        g, sd = shrink(c["family_prev"], g_all, sd_all)
        out.append({"mu": g, "sd": max(sd, 1e-3)})
    return out
''',
    "plateau": '''
def run(inputs, params):
    """Diminishing returns: ask when none of the last `window` finished children beat its parent by > 1 sigma, at most
    once per half window of newly finished children."""
    w = int(params.get("window", 16))
    out = []
    for c in inputs:
        h = c["history"]
        kids = [i for i, x in enumerate(h) if x["child"] and x["gain"] is not None]
        fires, last = [], -1
        for j in range(w - 1, len(kids)):
            if all(h[i]["gain"] <= 1.0 for i in kids[j - w + 1:j + 1]):
                i = kids[j]
                fresh = sum(1 for q in kids if last < q <= i)
                if last < 0 or fresh >= max(3, w // 2):
                    fires.append(i)
                    last = i
        out.append(fires)
    return out
''',
}
C0_PARAMS = {"child_gain": {"prior_pairs": 3.0, "prior_sd": 3.0}, "plateau": {"window": 16}}
CONTRACTS = {
    "child_gain": "inputs: [{family, kind (proposal|composition|tune|verify), fidelity, expected_gain (researcher, sigma, may be null), parent_gain "
                  "(first parent over its control, sigma, may be null), n_parents, family_prev: [gains of earlier "
                  "finished children of the family over their first parent, sigma, in order], run_prev: [the same "
                  "over the whole run]}] -> outputs: [{mu, sd}] (gain over the first parent in sigma). Scored by "
                  "CRPS against the realised gain (lower is better).",
    "plateau": "inputs: [{history: [{node, child (bool: a proposal or composition), gain (over its first parent, sigma, "
               "null if unknown), improved (bool: this candidate improved the best real top-fidelity score by > 1 "
               "sigma), fidelity, family}] in finishing order}] -> outputs: [[positions in history where the pace "
               "question is asked]]. Scored by false alarms (a question followed by an improvement within one window "
               "of finished children) plus late or missed questions on flat stretches (lower is better).",
}


# -- inputs (as of the decision time) ---------------------------------------------------------------------------------
def _children(state: dict, sigma: float) -> list[tuple[int, str, float]]:
    """(finish seq, node, realised gain over the first parent) of every finished candidate (proposals, compositions,
    tuning trials, verifications: the same set as the built-in prior), in finishing order."""
    out = []
    for nid, n in state["nodes"].items():
        if n["kind"] in PH.CONTROL_KINDS or n["status"] != "done":
            continue
        g = POT.gain_over_parent(state, nid, sigma)
        if g is not None:
            out.append((PC._finish_seq(n), nid, g))
    return sorted(out)


def child_case(state: dict, sigma: float, nid: str | None, family: str | None, as_of: int,
               kids: list[tuple[int, str, float]] | None = None) -> dict:
    kids = _children(state, sigma) if kids is None else kids
    prev = [(s, k, g) for s, k, g in kids if s < as_of]
    n = state["nodes"].get(nid) if nid else None
    par_gain = None
    if n is not None:
        parents = [p for p in n.get("parents") or [] if p in state["nodes"]]
        if parents:
            p = state["nodes"][parents[0]]
            if p["kind"] in PH.CONTROL_KINDS:
                par_gain = 0.0
            elif PC._finish_seq(p) < as_of:
                par_gain = POT.gain_sigma(state, parents[0], sigma)
    fam = n["family"] if n is not None else family
    return {"family": fam, "kind": n["kind"] if n is not None else "proposal",
            "fidelity": n.get("fidelity") if n is not None else None,
            "expected_gain": (n.get("proposal") or {}).get("expected_gain_sigma") if n is not None else None,
            "parent_gain": par_gain, "n_parents": len(n.get("parents") or []) if n is not None else 1,
            "family_prev": [g for _, k, g in prev if state["nodes"][k]["family"] == fam],
            "run_prev": [g for *_, g in prev]}


def child_gain_cases(state: dict, sigma: float) -> tuple[list[dict], list[float], list[str], list[int]]:
    """Resolved cases: every finished child, with its inputs as of its creation."""
    kids = _children(state, sigma)
    cases, ys, ids, seqs = [], [], [], []
    for s, nid, g in kids:
        cases.append(child_case(state, sigma, nid, None, state["nodes"][nid]["created_seq"], kids))
        ys.append(g)
        ids.append(nid)
        seqs.append(s)
    return cases, ys, ids, seqs


def plateau_history(state: dict, task_spec: dict, sigma: float) -> list[dict]:
    """Finished candidates in order with the child gain and whether each improved the best real top-fidelity score by
    more than one sigma (``pacer.improvement_walk``, without the paired check)."""
    out = []
    for r in PC.improvement_walk(state, task_spec, sigma):
        if r["control"]:
            continue
        n = state["nodes"][r["node"]]
        child = n["kind"] in ("proposal", "composition")
        g = POT.gain_over_parent(state, r["node"], sigma) if child and n["status"] == "done" else None
        out.append({"node": r["node"], "child": child, "gain": g, "improved": r["improved"],
                    "fidelity": n.get("fidelity"), "family": n["family"]})
    return out


# -- frozen scoring ---------------------------------------------------------------------------------------------------
def crps_normal(y: float, mu: float, sd: float) -> float:
    sd = max(float(sd), 1e-6)
    z = (y - mu) / sd
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return sd * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))


def child_losses(outputs: list, ys: list[float]) -> list[float] | None:
    out = []
    for o, y in zip(outputs, ys):
        if not isinstance(o, dict):
            return None
        try:
            mu, sd = float(o["mu"]), float(o["sd"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (math.isfinite(mu) and math.isfinite(sd)) or sd <= 0:
            return None
        out.append(crps_normal(y, mu, sd))
    return out


def plateau_loss(fires: Any, history: list[dict], window: int = PLATEAU_SCORE_WINDOW) -> float | None:
    """False alarms (a question followed by a real improvement within ``window`` finished children) count 1 each;
    each flat stretch of at least ``window`` children adds the delay of its first question beyond ``window`` (or the
    whole remainder when none was asked), in windows; normalised by the number of flat stretches and alarms."""
    if not isinstance(fires, list) or not all(isinstance(i, int) and 0 <= i < len(history) for i in fires):
        return None
    kids = [i for i, x in enumerate(history) if x["child"] and x["gain"] is not None]
    pos = {i: k for k, i in enumerate(kids)}
    imp_at = [i for i, x in enumerate(history) if x["improved"]]
    fa = 0
    for f in fires:
        k = pos.get(f)
        if k is None:
            continue
        horizon = kids[min(len(kids) - 1, k + window)] if kids else f
        if any(f < i <= horizon for i in imp_at):
            fa += 1
    # flat stretches: between consecutive improvements (and after the last), measured in finished children
    bounds = [-1] + imp_at + [len(history)]
    delay, segs = 0.0, 0
    for a, b in zip(bounds, bounds[1:]):
        seg = [i for i in kids if a < i < b]
        if len(seg) < window:
            continue
        segs += 1
        first = next((k for k, i in enumerate(seg) if i in set(fires)), None)
        lag = (len(seg) if first is None else first + 1) - window
        delay += max(0, lag) / float(window)
    return (fa + delay) / max(1, segs + fa)


# -- sandboxed execution ------------------------------------------------------------------------------------------------
class MethodError(Exception):
    pass


def run_method(code: str, params: dict, inputs: list, *, wrap: Callable[[list[str]], list[str]] | None = None,
               timeout: float = RUN_TIMEOUT_S) -> list:
    argv = [sys.executable, "-I", "-c", RUNNER.read_text()]
    if wrap is not None:
        argv = wrap(argv)
    try:
        p = subprocess.run(argv, input=json.dumps({"code": code, "params": params, "inputs": inputs}),
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise MethodError(f"timed out after {timeout:g} s") from None
    line = (p.stdout.strip().splitlines() or [""])[-1]
    try:
        res = json.loads(line)
    except ValueError:
        raise MethodError(f"no result (exit {p.returncode}): {p.stderr.strip()[-300:]}") from None
    if not res.get("ok"):
        raise MethodError(str(res.get("error"))[:500])
    return res["outputs"]


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float | None:
    """Rank correlation of predicted and realised gains (ties share their mean rank); None when undefined."""
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / math.sqrt(va * vb)


def _paired(diff: list[float]) -> tuple[float, float]:
    m = statistics.fmean(diff)
    se = statistics.stdev(diff) / math.sqrt(len(diff)) if len(diff) >= 2 else float("inf")
    return m, se


def compare(method: str, new: dict, old: dict, state: dict, task_spec: dict, sigma: float, runner: Callable,
            since_seq: int | None = None) -> dict:
    """Score ``new`` against ``old`` ({code, params}) on the resolved cases (all, or only those resolved after
    ``since_seq``). Returns {"n", "loss_new", "loss_old", "diff", "se", "better": bool, "error"?}."""
    if method == "child_gain":
        cases, ys, _, seqs = child_gain_cases(state, sigma)
        if since_seq is not None:
            keep = [i for i, s in enumerate(seqs) if s > since_seq]
            cases, ys = [cases[i] for i in keep], [ys[i] for i in keep]
        if not cases:
            return {"n": 0, "better": False, "error": "no resolved cases"}
        try:
            on = runner(new["code"], new["params"], cases)
            ln = child_losses(on, ys)
        except MethodError as e:
            return {"n": len(cases), "better": False, "error": f"new: {e}"}
        oo = runner(old["code"], old["params"], cases)
        lo = child_losses(oo, ys)
        if ln is None or lo is None:
            return {"n": len(cases), "better": False, "error": "malformed output (need {mu, sd > 0})"}
        m, se = _paired([a - b for a, b in zip(ln, lo)])
        # a lower CRPS alone did not change a decision (offline replay, 11-22: the adopted GPR version kept the
        # top-ranked direction in 47 of 48 states), and the adopted PINN version ranked the cases worse
        # (Spearman 0.56 -> 0.20) and did not transfer. The new version must also rank the cases no worse.
        rn = spearman([float(o["mu"]) for o in on], ys)
        ro = spearman([float(o["mu"]) for o in oo], ys)
        rank_ok = rn is None or ro is None or rn >= ro - RANK_TOL
        return {"n": len(cases), "loss_new": round(statistics.fmean(ln), 4), "loss_old": round(statistics.fmean(lo), 4),
                "diff": round(m, 4), "se": round(se, 4) if math.isfinite(se) else None,
                "rank_new": None if rn is None else round(rn, 3), "rank_old": None if ro is None else round(ro, 3),
                # better by more than its standard error, on replay and in shadow alike (dowser-A2r3 adopted a
                # version in shadow at -0.37 +- 0.94 and rolled it back later), and ranking no worse
                "better": m < 0 and m < -se and rank_ok and (since_seq is not None or len(cases) >= REPLAY_MIN_CASES),
                **({} if rank_ok else {"error": f"ranks the cases worse (Spearman {rn:.2f} vs {ro:.2f})"})}
    if method == "plateau":
        h = plateau_history(state, task_spec, sigma)
        w = PLATEAU_SCORE_WINDOW
        try:
            fn = runner(new["code"], new["params"], [{"history": h}])[0]
        except MethodError as e:
            return {"n": len(h), "better": False, "error": f"new: {e}"}
        fo = runner(old["code"], old["params"], [{"history": h}])[0]
        ln, lo = plateau_loss(fn, h, w), plateau_loss(fo, h, w)
        if ln is None or lo is None:
            return {"n": len(h), "better": False, "error": "malformed output (need a list of history positions)"}
        return {"n": len(h), "loss_new": round(ln, 4), "loss_old": round(lo, 4), "diff": round(ln - lo, 4),
                "se": None, "better": ln < lo}
    return {"n": 0, "better": False, "error": f"unknown method {method}"}


def resolved_count(method: str, state: dict, task_spec: dict, sigma: float) -> int:
    """Number of resolved cases (finished children for both methods): the clock of the shadow and monitor phases."""
    return len(_children(state, sigma))


def plateau_c0(history: list[dict], window: int = 16) -> list[int]:
    """Native twin of the C0 ``plateau`` source (used while C0 is active: no subprocess per decision)."""
    kids = [i for i, x in enumerate(history) if x["child"] and x["gain"] is not None]
    fires, last = [], -1
    for j in range(window - 1, len(kids)):
        if all(history[i]["gain"] <= 1.0 for i in kids[j - window + 1:j + 1]):
            i = kids[j]
            fresh = sum(1 for q in kids if last < q <= i)
            if last < 0 or fresh >= max(3, window // 2):
                fires.append(i)
                last = i
    return fires


# -- registry (versions, candidates, protocol) ------------------------------------------------------------------------
class MethodRegistry:
    """Versions of each control method, rebuilt from ``note`` events (``method_proposed / _evaluated / _adopted /
    _rejected / _rolled_back``); the code of manager versions lives in the artifact store. The driver feeds events
    through ``observe`` (replay and live) and calls ``propose`` / ``step``."""

    def __init__(self, artifacts, emit_note: Callable[..., None], runner: Callable[[str, dict, list], list]):
        self.artifacts, self.emit_note, self.runner = artifacts, emit_note, runner
        self.m: dict[str, dict] = {}
        for name in C0_SOURCES:
            self.m[name] = {"versions": {0: {"v": 0, "code": C0_SOURCES[name], "params": dict(C0_PARAMS[name]),
                                             "by": "C0"}},
                            "active": 0, "prev": None, "pending": None, "adopted_seq": None, "adopted_count": None,
                            "last_check": None, "proposals": 0, "last": None}

    # replay of the log
    def observe(self, d: dict, seq: int) -> None:
        k, name = d.get("kind"), d.get("method")
        if name not in self.m:
            return
        m = self.m[name]
        if k == "method_proposed":
            code = self.artifacts.get_text(d["code_sha"]) if d.get("code_sha") else ""
            m["versions"][int(d["v"])] = {"v": int(d["v"]), "code": code, "params": dict(d.get("params") or {}),
                                          "by": d.get("by", "manager"), "hypothesis": d.get("hypothesis"),
                                          "card": d.get("card"), "source": d.get("source"), "seq": seq,
                                          "call": d.get("call")}
            m["proposals"] += 1
        elif k == "method_evaluated":
            m["last"] = d
            if d.get("stage") == "replay" and d.get("decision") == "shadow":
                m["pending"] = {"v": int(d["v"]), "seq": m["versions"].get(int(d["v"]), {}).get("seq", seq),
                                "start_count": int(d.get("count", 0))}
            if d.get("stage") == "monitor":
                m["last_check"] = int(d.get("count", 0))
        elif k == "method_adopted":
            m.update(prev=m["active"], active=int(d["v"]), pending=None, adopted_seq=seq,
                     adopted_count=int(d.get("count", 0)), last_check=int(d.get("count", 0)))
        elif k == "method_rejected":
            if m["pending"] and m["pending"]["v"] == int(d["v"]):
                m["pending"] = None
        elif k == "method_rolled_back":
            self._rolled_back(m, int(d["to"]), seq, int(d.get("count", 0)))

    @staticmethod
    def _rolled_back(m: dict, to: int, seq: int, count: int) -> None:
        """Back to version ``to``; a manager version is from then on monitored against C0 (dowser-A2r3: after a
        rollback nothing compared the restored version with C0 any more)."""
        if to == 0:
            m.update(active=0, prev=None, adopted_seq=None, adopted_count=None, last_check=None)
        else:
            m.update(active=to, prev=0, adopted_seq=seq, adopted_count=count, last_check=count)

    def active(self, name: str) -> dict:
        m = self.m[name]
        return m["versions"][m["active"]]

    def _note(self, kind: str, **data: Any) -> int | None:
        ev = self.emit_note(kind, **data)
        return ev.get("seq") if isinstance(ev, dict) else None

    def next_call(self, name: str, spacing: int) -> int:
        """First manager call at which ``name`` may get a new candidate: one per ``spacing`` calls, so each idea is
        judged on its replay before the next one is written."""
        calls = [int(v["call"]) for v in self.m[name]["versions"].values() if v.get("call") is not None]
        return max(calls) + spacing if calls else 0

    def propose(self, change: dict, *, cards: set[str], state: dict, task_spec: dict, sigma: float,
                call: Any = None, spacing: int = 0) -> dict:
        """Validate a manager ``method_change`` {method, hypothesis, code, params?, cards?, source?}, record it, run
        the replay comparison and put it in shadow or reject it. ``cards`` (or ``card``) names library or core cards
        the method builds on, ``source`` where else the idea comes from; both are optional (a method of the
        manager's own is allowed). Returns {"method", "v", "decision", "reason"|"result"}."""
        name = str(change.get("method", ""))
        if name not in self.m:
            return {"error": f"unknown method {name!r} (known: {', '.join(self.m)})"}
        m = self.m[name]
        if m["pending"] is not None:
            return {"error": f"{name} already has a candidate in shadow (v{m['pending']['v']})"}
        if call is not None and int(call) < self.next_call(name, spacing):
            return {"error": f"{name}: next candidate from manager call {self.next_call(name, spacing)} "
                             f"(one per {spacing} calls)"}
        cited = change.get("cards") if isinstance(change.get("cards"), list) else [change.get("card")]
        cited = [str(c) for c in cited if c]
        unknown = [c for c in cited if c not in cards]
        if unknown:
            return {"error": f"unknown card(s) {unknown}: cite library or core cards by name, or describe the "
                             "origin in source"}
        card, source = ", ".join(cited), str(change.get("source") or "").strip()[:500]
        hyp = str(change.get("hypothesis", "")).strip()
        code = str(change.get("code", ""))
        if not hyp or "def run" not in code or len(code) > 12000:
            return {"error": "need a hypothesis and code defining run(inputs, params) (at most 12000 characters)"}
        params = change.get("params") if isinstance(change.get("params"), dict) else {}
        if name == "child_gain":
            n_cases = len(child_gain_cases(state, sigma)[0])
            if n_cases < REPLAY_MIN_CASES:   # not recorded: it does not use up the proposal spacing
                return {"error": f"only {n_cases} resolved children so far; a replay needs at least "
                                 f"{REPLAY_MIN_CASES}: propose it again later"}
        v = max(m["versions"]) + 1
        sha = self.artifacts.put_text(code)
        pseq = self._note("method_proposed", method=name, v=v, code_sha=sha, params=params, hypothesis=hyp[:1500],
                          card=card, source=source, by="manager", call=call)
        m["versions"][v] = {"v": v, "code": code, "params": params, "by": "manager", "hypothesis": hyp, "card": card,
                            "source": source, "seq": pseq, "call": call}
        m["proposals"] += 1
        res = compare(name, m["versions"][v], self.active(name), state, task_spec, sigma, self.runner)
        count = resolved_count(name, state, task_spec, sigma)
        decision = "shadow" if res.get("better") else "rejected"
        self._note("method_evaluated", method=name, v=v, stage="replay", against=m["active"], decision=decision,
                   count=count, **{k: res.get(k) for k in EVAL_FIELDS})
        if decision == "shadow":
            m["pending"] = {"v": v, "seq": pseq, "start_count": count}
        else:
            self._note("method_rejected", method=name, v=v, reason=res.get("error") or "not better on replay")
        return {"method": name, "v": v, "decision": decision, "result": res}

    def step(self, state: dict, task_spec: dict, sigma: float, seq_now: int) -> list[dict]:
        """Shadow and monitor checks once enough new cases are resolved. Returns the decisions taken."""
        out = []
        for name, m in self.m.items():
            count = resolved_count(name, state, task_spec, sigma)
            p = m["pending"]
            if p is not None and count - p["start_count"] >= SHADOW_CASES:
                since = p["seq"] if p.get("seq") is not None else self._proposal_seq(name, p["v"])
                res = compare(name, m["versions"][p["v"]], self.active(name), state, task_spec, sigma, self.runner,
                              since_seq=since if name == "child_gain" else None)
                ok = bool(res.get("better"))
                self._note("method_evaluated", method=name, v=p["v"], stage="shadow", against=m["active"],
                           decision="adopted" if ok else "rejected", count=count,
                           **{k: res.get(k) for k in EVAL_FIELDS})
                if ok:
                    self._note("method_adopted", method=name, v=p["v"], prev=m["active"], count=count)
                    m.update(prev=m["active"], active=p["v"], pending=None, adopted_seq=seq_now, adopted_count=count,
                             last_check=count)
                else:
                    self._note("method_rejected", method=name, v=p["v"], reason=res.get("error") or
                               "not better on the newly resolved cases")
                    m["pending"] = None
                out.append({"method": name, "v": p["v"], "adopted": ok})
                continue
            if m["active"] != 0 and m["prev"] is not None and m["last_check"] is not None \
                    and count - m["last_check"] >= MONITOR_CASES:
                res = compare(name, self.active(name), m["versions"][m["prev"]], state, task_spec, sigma,
                              self.runner, since_seq=m["adopted_seq"] if name == "child_gain" else None)
                worse = res.get("diff") is not None and res["diff"] > 0 and (
                    res.get("se") is None or res["diff"] > res["se"])
                self._note("method_evaluated", method=name, v=m["active"], stage="monitor", against=m["prev"],
                           decision="rolled_back" if worse else "kept", count=count,
                           **{k: res.get(k) for k in EVAL_FIELDS})
                m["last_check"] = count
                if worse:
                    ev = self._note("method_rolled_back", method=name, v=m["active"], to=m["prev"], count=count)
                    self._rolled_back(m, int(m["prev"]), ev or seq_now, count)
                    out.append({"method": name, "rolled_back": True})
        return out

    def _proposal_seq(self, name: str, v: int) -> int | None:
        return self.m[name]["versions"].get(v, {}).get("seq")

    def summary(self) -> dict:
        return {name: {"active": m["active"], "pending": (m["pending"] or {}).get("v"), "proposals": m["proposals"],
                       "versions": sorted(m["versions"])} for name, m in self.m.items()}
