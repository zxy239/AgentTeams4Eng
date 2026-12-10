"""Offline components for dry runs and tests: a scripted ``FakeLLM`` that plays every role and a ``FakeBackend``
whose learning curves follow the candidate code. No GPU, no network, no tokens.

The fake roles are pure functions of the request (key and prompt), so a call repeated after a crash returns the same
answer, and two runs with the same configuration produce identical event logs.

* researcher: answers the allocation request in the prompt ("Free slots: up to N ...", one line per family) with N
  proposals (one for the first program of a run without a seed program); the candidate's quality is ``quality(round, i, family)`` and travels in the proposal's ``targets`` field
  as ``q=<value>``; a two-entry ``remedy_map`` (one ``weak``, one ``untested``) exercises its persistence.
* developer: writes ``quality.txt`` (the q value) and ``change_<node>.py`` in its working directory (the node's
  worktree) and reports success. ``FakeBackend(curve_fn=quality_curve)`` reads ``quality.txt`` from the job's
  working directory, so the code a node commits decides its learning curve.
* cluster: ``TrustedFakeBackend`` also plays the trusted half of each job script: a completed train/dry-run job gets
  ``trusted_result.json`` (the true final value, as the task's evaluator would compute it) next to the candidate's own
  claims, and a cost job gets ``cost.json`` (``cost_fn``; default: ``cost.txt`` in the worktree, else 0.04 s/img).
* reviewer: approves. analyst: verdict ``failed`` for failed/invalid nodes, else ``inconclusive``.
* strategist: a notebook update, a summary per family listed in the phase report, one evidence-backed global rule.
* manager: PACER gates (develop, or kill below -1 sigma), pacing (advance when offered, else stop/stay); the plain
  manager (``plain_manager_fn``): admit one more per family, advance, stop in the last stage.
* baseline_agent: as many proposals as the prompt allows, no stops, a one-line reflection.
Every behaviour can be replaced per role with ``overrides={"role": callable(req) -> response}``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from rsi.llm.fake import FakeLLM
from rsi.sched.base import JobSpec
from rsi.sched.base import EXIT_CODE_FILE, STARTED_FILE
from rsi.sched.fake import FakeBackend, FakeClock

FAMILIES = ("augment", "loss", "decoder", "sampling", "regularise", "attention", "pretrain", "schedule")
_NEW_RE = re.compile(r"- up to (\d+) in NEW method families")
_OLD_RE = re.compile(r"- up to (\d+) in the existing family '([^']+)'")
_EXACT_RE = re.compile(r"Free slots: up to (\d+) experiment")
_UPTO_RE = re.compile(r"You may propose up to (\d+) new experiment")
_FIRST_RE = re.compile(r"Propose the FIRST program of this task")   # genesis: one proposal ...
_FIRST_K_RE = re.compile(r"propose up to (\d+) first programs")      # ... or several after a failed attempt
_ROUND_RE = re.compile(r"(?:b?round):(\d+):")
_Q_RE = re.compile(r"q=([0-9]*\.?[0-9]+)")


def reply(obj: Any) -> str:
    return "Done.\n```json\n" + json.dumps(obj, sort_keys=True) + "\n```\n"


def default_quality(r: int, i: int, family: str) -> float:
    h = int(hashlib.sha256(f"{r}:{i}:{family}".encode()).hexdigest()[:8], 16)
    return round(0.56 + (h % 1000) / 1000 * 0.14, 3)   # 0.56 .. 0.70 around a seed of 0.60


def _round(key: str) -> int:
    m = _ROUND_RE.search(key)
    return int(m.group(1)) if m else 0


def _proposal(r: int, i: int, family: str, q: float) -> dict:
    return {"family": family, "title": f"{family} idea {r}-{i}", "kind": "proposal", "parents": [],
            "hypothesis": f"Change the {family} component of the seed program to improve the score.",
            "targets": f"q={q:.3f}", "bound": "oracle bound from earlier outputs", "expected_gain_sigma": 1.0,
            "predicted_cost_multiple": 1.0, "budget_gpu_h": 1.0, "abort_rule": "one sigma below control at a rung",
            "tags": [family]}


def researcher_fn(quality: Callable[[int, int, str], float] = default_quality) -> Callable:
    def fn(req) -> str:
        r = _round(req.key)
        fams: list[str | None] = []
        for m in _OLD_RE.finditer(req.prompt):
            fams += [m.group(2)] * int(m.group(1))
        for m in _NEW_RE.finditer(req.prompt):
            fams += [None] * int(m.group(1))
        m = _EXACT_RE.search(req.prompt)
        k = _FIRST_K_RE.search(req.prompt)
        n = (int(k.group(1)) if k else 1) if _FIRST_RE.search(req.prompt) else int(m.group(1)) if m else len(fams)
        fams = (fams + [None] * n)[:n]
        props = []
        for i, f in enumerate(fams):
            fam = f or FAMILIES[(r * 3 + i) % len(FAMILIES)] + ("" if r <= 2 else f"-r{r}i{i}")   # new: unused name
            props.append(_proposal(r, i, fam, quality(r, i, fam)))
        rmap = [{"error": "largest error component", "type": "remedy type A", "status": "weak",
                 "evidence": f"round {r}: its test changed another component as well"},
                {"error": "largest error component", "type": "remedy type B", "status": "untested", "evidence": ""}]
        return reply({"diagnosis": f"Round {r}: the seed program leaves headroom.", "remedy_map": rmap,
                      "proposals": props})
    return fn


def developer_fn(tool_calls: Callable[[Any], list] | None = None) -> Callable:
    def fn(req) -> Any:
        m = _Q_RE.search(req.prompt)
        q = m.group(1) if m else "0.6"
        wd = Path(req.workdir)
        (wd / "quality.txt").write_text(f"{q}\n")
        (wd / f"change_{req.node_id}.py").write_text(f"# candidate {req.node_id}\nQUALITY = {q}\n")
        out = {"text": reply({"status": "implemented", "commit_message": f"implement candidate {req.node_id}",
                              "files_changed": ["quality.txt", f"change_{req.node_id}.py"], "smoke_test": "passed",
                              "notes": ""})}
        if tool_calls is not None:
            out["tool_calls"] = tool_calls(req) or []
        return out
    return fn


def analyst_fn(req) -> str:
    m = re.search(r'"status": "(\w+)"', req.prompt)
    status = m.group(1) if m else ""
    verdict = "failed" if status in ("failed", "invalid") else "inconclusive"
    return reply({"change_summary": "Changed the component named in the proposal.", "verdict": verdict,
                  "lesson": "Compare candidates against the same-fidelity control before drawing conclusions."})


def strategist_fn(req) -> str:
    fams = sorted(set(re.findall(r"^- ([a-z0-9_-]+): ", req.prompt, re.M)))
    first_node = re.search(r"\b(n\d{4})\b", req.prompt)
    rules = []
    if first_node:
        rules.append({"id": "S1", "text": "Compare every candidate against its same-fidelity control.",
                      "scope": ["global"], "evidence": [first_node.group(1)], "confidence": "medium"})
    return reply({"notebook": {"phase": "-", "plan": "Continue with the strongest families; close dead ones.",
                               "open_questions": ["Which family transfers to full fidelity?"],
                               "decisions": ["Keep the ready buffer full."]},
                  "families": [{"family": f, "status": "open", "summary": "Family under exploration."}
                               for f in fams if f != "seed"],
                  "rules": rules})


_PLAIN_ROW = re.compile(r"^- ([a-z0-9_-]+) \| ([a-z-]+) \| (\d+) / (\d+) / (\d+) / (\d+) / (\d+) \| ", re.M)


def plain_manager_fn(req) -> str:
    """Scripted plain manager (``rsi.evolve.plain``): one more candidate for every open family with a result and
    nothing open (hold once it has four), one new family per call in the first stage; advance after four finished
    candidates in a stage (or when nothing is planned), and in the last stage stop when a stop is possible and two
    candidates finished there (or nothing is planned), naming the first finalist."""
    p = req.prompt
    gates = []
    for m in _PLAIN_ROW.finditer(p):
        fam, dec, total, done, open_ = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(7))
        if dec in ("kill", "hold") or not done or open_:
            continue
        gates.append({"family": fam, "decision": "hold", "reason": "scripted: tested enough"} if total >= 4 else
                     {"family": fam, "decision": "go", "max_nodes": 1, "reason": "scripted: one more candidate"})
    st = re.search(r"^Current stage: ([a-z0-9_-]+) \((\d+) of (\d+)\)", p, re.M)
    i, n = (int(st.group(2)), int(st.group(3))) if st else (1, 1)
    fin = re.search(r"^This stage: (\d+) candidates finished", p, re.M)
    here = int(fin.group(1)) if fin else 0
    idle = "- nothing is in flight and nothing is admitted" in p
    out: dict = {"gates": gates, "report": "Scripted plain manager decision.",
                 "new_families": {"count": 1 if i == 1 else 0, "reason": "scripted"}}
    if "Stop check:" in p:
        out["pace"] = {"decision": "stop", "reason": "scripted: the stop stands"}
    elif i < n and (here >= 4 or idle):
        out["pace"] = {"decision": "advance", "reason": "scripted: the stage has given its results"}
    elif i == n and "A stop is possible now." in p and (here >= 2 or idle):
        final = re.search(r"^Finalists .*?: (n\d{4}) ", p, re.M)
        out["pace"] = {"decision": "stop", "reason": "scripted: converged",
                       **({"final": final.group(1), "final_reason": "scripted: the first finalist"} if final else {})}
    return reply(out)


def manager_fn(req) -> str:
    """Scripted PACER manager: develop every family asked for unless its best gain is below -1 sigma (kill);
    advance on a pacing question when a next stage is offered, else stop when offered, else stay. The plain manager's
    prompt goes to ``plain_manager_fn``."""
    if req.prompt.startswith("You lead an algorithm-search project"):
        return plain_manager_fn(req)
    asked = re.search(r"^Gate these families \(new evidence since the last decision\): (.+)\.$", req.prompt, re.M)
    fams = [f.strip() for f in asked.group(1).split(",")] if asked else []
    gains = {m.group(1): m.group(2) for m in re.finditer(r"^- ([a-z0-9_-]+) \| [a-z]+ \| [a-z-]+ \| [0-9/]+ \| "
                                                         r"([-0-9.e]+|-) \|", req.prompt, re.M)}
    gates = []
    for f in fams:
        g = gains.get(f, "-")
        bad = g not in ("-", "") and float(g) < -1.0
        gates.append({"family": f, "decision": "kill" if bad else "go", "stage": "closed" if bad else "develop",
                      "reason": "below the control by more than 1 sigma" if bad else "keep developing",
                      **({} if bad else {"predicted_best": 0.75, "max_nodes": 2})})
    out: dict = {"summary": "Scripted manager decision.", "cards_used": ["portfolio_stage_gate"], "gates": gates,
                 "new_families": {"count": 1, "reason": "scripted: one new direction per decision"}}
    pace = re.search(r"^Pacing: .*Decide stay / advance(?: \(next stage: ([a-z0-9_-]+)\))?( / stop)?\.$",
                     req.prompt, re.M)
    if pace:
        out["pace"] = {"decision": "advance" if pace.group(1) else ("stop" if pace.group(2) else "stay"),
                       "reason": "scripted pacing"}
    return reply(out)


def tuner_fn(req) -> str:
    """Scripted tuner: the lower quartile point of the first numeric setting of the space."""
    import yaml as _yaml
    m = re.search(r"# Tunable space\n(.*?)\n# ", req.prompt, re.S)
    space = _yaml.safe_load(m.group(1)) if m else {}
    for k, spec in sorted((space or {}).items()):
        if isinstance(spec, dict) and spec.get("type") in ("float", "int"):
            v = spec["low"] + 0.25 * (spec["high"] - spec["low"])
            return reply({"patch": {k: int(v) if spec["type"] == "int" else v}, "rationale": "lower quartile"})
    return reply({"patch": {}, "rationale": "nothing numeric to tune"})


def baseline_fn(quality: Callable[[int, int, str], float] = default_quality,
                stop: Callable[[Any], list] | None = None) -> Callable:
    def fn(req) -> str:
        r = _round(req.key)
        m = _UPTO_RE.search(req.prompt)
        n = int(m.group(1)) if m else 1
        props = []
        for i in range(n):
            fam = FAMILIES[(r * 3 + i) % len(FAMILIES)]
            p = _proposal(r, i, fam, quality(r, i, fam))
            props.append({k: p[k] for k in ("family", "title", "parents", "hypothesis", "predicted_cost_multiple")}
                         | {"hypothesis": p["hypothesis"] + f" Target {p['targets']}."})
        return reply({"proposals": props, "stop": list(stop(req) if stop else []),
                      "notes_append": f"Round {r}: proposed {n} experiment(s); keep the best families."})
    return fn


def reviewer_fn(req) -> str:
    return reply({"decision": "approve", "reason": "Implements the proposal; no data-rule problem seen."})


def auditor_fn(req) -> str:
    return reply({"verdict": "idea", "finding": "The code implements the proposal; the result is about the idea.",
                  "repair": ""})


_COMP_RE = re.compile(r"^- (\S+/\S+) \((higher|lower) is better\)", re.M)


def composer_fn(req) -> str:
    """composer: the first rule is worst_of over the listed components (identity, unit scale); later questions
    keep the rule."""
    if "none yet" not in req.prompt:
        return reply({"decision": "keep", "reason": "scripted: the rule in force ranks as intended"})
    terms = [{"key": k, "transform": "identity", "offset": 0.0, "scale": 1.0, "weight": 1.0}
             for k, _ in _COMP_RE.findall(req.prompt)]
    return reply({"decision": "compose", "reason": "scripted: worst of the components",
                  "rule": {"combine": "worst_of", "sigma_prior": None, "terms": terms}})


def fake_script(*, quality: Callable[[int, int, str], float] = default_quality,
                overrides: dict[str, Callable] | None = None) -> dict[str, Callable]:
    script: dict[str, Callable] = {
        "researcher": researcher_fn(quality), "developer": developer_fn(), "reviewer": reviewer_fn,
        "analyst": analyst_fn, "strategist": strategist_fn, "manager": manager_fn,
        "tuner": tuner_fn, "prechecker": reviewer_fn, "baseline_agent": baseline_fn(quality),
        "auditor": auditor_fn, "composer": composer_fn}
    script.update(overrides or {})
    return script


def fake_llm(*, quality: Callable[[int, int, str], float] = default_quality,
             overrides: dict[str, Callable] | None = None, name: str = "fake") -> FakeLLM:
    return FakeLLM(fake_script(quality=quality, overrides=overrides), name=name)


def quality_curve(spec: JobSpec) -> dict | None:
    """FakeBackend curve_fn: the job's code (quality.txt in its working directory) sets the final value."""
    try:
        q = float((Path(spec.workdir) / "quality.txt").read_text().strip())
    except (OSError, ValueError):
        return None
    return {"final": q, "tau": 0.2, "noise": 0.001}


DEFAULT_COST_S = 0.04   # fake measured cost (s/img) when the worktree has no cost.txt


def default_cost(spec: JobSpec) -> dict:
    """Fake cost meter: ``cost.txt`` (seconds per image) in the node's worktree, else ``DEFAULT_COST_S``."""
    try:
        v = float((Path(spec.workdir) / "cost.txt").read_text().strip())
    except (OSError, ValueError):
        v = DEFAULT_COST_S
    return {"infer_s_per_img_mean": v, "infer_s_per_img_median": round(v * 0.98, 6), "peak_mem_gb": 3.0,
            "device": "fake-a100", "n_images": 4, "repeats": 3}


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


class TrustedFakeBackend(FakeBackend):
    """FakeBackend that also simulates the trusted phase of the job scripts the driver builds.

    * train / dry-run jobs: at completion the candidate's outputs are written as before (``metrics.jsonl``, its own
      ``result.json`` claim — ``claim_fn(spec) -> dict`` replaces that claim, e.g. a fake perfect score), and the
      'evaluator' writes ``trusted_result.json`` with the job's true final value.
    * cost jobs: no learning curve; ``cost.json`` from ``cost_fn(spec)`` (default ``default_cost``).
    """

    def __init__(self, *a: Any, cost_fn: Callable[[JobSpec], dict] | None = None,
                 claim_fn: Callable[[JobSpec], dict | None] | None = None, **kw: Any):
        super().__init__(*a, **kw)
        self.cost_fn = cost_fn or default_cost
        self.claim_fn = claim_fn

    def _write_outputs(self, j, st: str, now: float) -> None:
        if j.spec.purpose == "cost":
            self._write_cost(j, st, now)
            return
        was_final = j.finalized
        super()._write_outputs(j, st, now)
        if was_final or not j.finalized or st != "COMPLETED":
            return
        out = Path(j.spec.outputs_dir)
        claim = self.claim_fn(j.spec) if self.claim_fn is not None else None
        if claim is not None:
            _write_json(out / "result.json", claim)
        step = max(1, j.lines_written) * 100
        val, _ = self._value(j, 1.0, step)
        _write_json(out / "trusted_result.json", {"split": self.split, "metric": self.metric, "value": val, "n": 4})
        if j.spec.purpose == "dryrun" and not (out / "train_report.json").exists():
            # a dry run trains its reduced job to the full run's criterion (config.TRAINING_RULE)
            _write_json(out / "train_report.json", {"converged": True, "criterion": "fake", "achieved": "fake",
                                                    "stopped_by": "converged", "iterations": step})

    def _write_cost(self, j, st: str, now: float) -> None:
        out = j.spec.outputs_dir
        if not out or j.start_ts > now:
            return
        os.makedirs(out, exist_ok=True)
        started = os.path.join(out, STARTED_FILE)
        if not os.path.exists(started):
            with open(started, "w") as f:
                f.write(f"{int(j.start_ts)} fakehost {j.job_id}\n")
        if st in ("PENDING", "RUNNING") or j.finalized:
            return
        j.finalized = True
        if st == "LOST":
            return
        if st == "COMPLETED":
            _write_json(Path(out) / "cost.json", self.cost_fn(j.spec))
        with open(os.path.join(out, EXIT_CODE_FILE), "w") as f:
            f.write(f"{j.exit_code if st != 'CANCELLED' else 143}\n")


def fake_backend(run_id: str, clock: FakeClock, *, metric: str = "score", cost_device: str | None = None,
                 **kw: Any) -> TrustedFakeBackend:
    """``cost_device``: the device the fake cost meter reports (a task's ``cost_meter.reference_device``, so a dry
    run measures on the reference and its incumbent, stop and final path run end to end)."""
    opts: dict[str, Any] = {"max_gpus": 4, "pending_s": (60, 120), "run_s": (1200, 1200), "eval_every_s": 120,
                            "run_s_by_purpose": {"dryrun": (60, 60), "cost": (300, 300)},
                            "curve_fn": quality_curve}
    opts.update(kw)
    if "run_s_by_purpose" in kw and kw["run_s_by_purpose"] is not None:
        opts["run_s_by_purpose"] = {k: tuple(v) for k, v in kw["run_s_by_purpose"].items()}
    for k in ("pending_s", "run_s"):
        opts[k] = tuple(opts[k])
    if cost_device and "cost_fn" not in opts:
        opts["cost_fn"] = lambda spec: dict(default_cost(spec), device=cost_device)
    return TrustedFakeBackend(run_id, clock=clock, metric=metric, **opts)
