"""Plain LLM manager (arm A0, the Loop C ablation; run config ``policy_variant: plain``).

The plain manager takes the decisions of PACER's manager (what work is admitted, holds and kills, the pace through the
stage ladder, the stop and the final, revives and node kills) from the results alone: its dossier (built here, numbers
from State only) shows the stage ladder, the families with their counts and best scores, the newest results, failures,
implementation checks, the work in flight and admitted, and, when a stop is possible, the finalists. No seed-noise
units, potentials, option values, hit rates, plateau counts or management parameters, and no knowledge cards
(``framework/plain/prompts/manager.md`` says only what the goal and the actions are). The driver calls it every
``plain_manager.call_every`` newly finished candidates, when nothing is planned and when a stage was entered
(``Driver._manage_plain``); Loop A and Loop B are unchanged.
"""
from __future__ import annotations

from typing import Any

from rsi.core import state as S

from . import phases as PH
from . import potential as POT

GATE_DECISIONS = ("go", "kill", "hold")
ANSWER_FIELDS = ("gates", "new_families", "pace", "revive", "node_actions", "report")
GATE_FIELDS = ("family", "decision", "max_nodes", "reason")
SAFETY_WARN_FRAC = 0.85   # the GPU-h safety cap is mentioned only from this share on (as in PACER's dossier)
RECENT = 15               # newest finished candidates listed


def strip_answer(s: dict) -> tuple[dict, list[str]]:
    """The answer reduced to the plain manager's fields, and the names of what was dropped (PACER's fields: stages,
    predictions, minimum parallelism, parameter, method or selection changes)."""
    s = s if isinstance(s, dict) else {}
    out = {k: v for k, v in s.items() if k in ANSWER_FIELDS}
    dropped = sorted(k for k in s if k not in ANSWER_FIELDS)
    gates = []
    for g in out.get("gates") or []:
        if isinstance(g, dict):
            extra = sorted(k for k in g if k not in GATE_FIELDS)
            dropped += [f"gates.{k}" for k in extra if f"gates.{k}" not in dropped]
            g = {k: v for k, v in g.items() if k in GATE_FIELDS}
        gates.append(g)
    if "gates" in out:
        out["gates"] = gates
    return out, dropped


def finish_seq(n: dict) -> int | None:
    """Seq of the node's latest status when it is terminal (a revived node that ends again counts again)."""
    h = n["status_history"][-1] if n["status_history"] else None
    return h["seq"] if h and n["status"] in S.TERMINAL_NODE_STATUSES else None


def finished(state: dict, n: dict) -> bool:
    """A candidate that finished with a result or a failure: done, failed, or killed after its training started. A
    kill or rejection before any training is a decision, not a result."""
    if n["kind"] in PH.CONTROL_KINDS or n["status"] not in ("done", "failed", "killed"):
        return False
    return n["status"] != "killed" or any(
        (state["jobs"].get(k) or {}).get("purpose") == "train" and (state["jobs"].get(k) or {}).get("start_ts")
        for k in n["jobs"])


def finished_since(state: dict, seq: int) -> int:
    return sum(1 for n in state["nodes"].values() if finished(state, n) and (finish_seq(n) or 0) > seq)


def _fmt(x: Any) -> str:
    return "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))


def _title(n: dict) -> str:
    t = (n.get("proposal") or {}).get("title") or n.get("hypothesis") or "-"
    return " ".join(str(t).split())[:120]


def _result(state: dict, nid: str) -> str:
    n = state["nodes"][nid]
    if n["status"] == "done":
        vals = list(PH.seed_values(state, nid).values())
        return f"{sum(vals) / len(vals):.4g} ({len(vals)} seed{'s' if len(vals) != 1 else ''})" if vals else "done"
    last = n["status_history"][-1] if n["status_history"] else {}
    if n["status"] in S.TERMINAL_NODE_STATUSES:
        return f"{n['status']} ({last.get('cause') or '-'}: {' '.join(str(last.get('reason') or '').split())[:140]})"
    return n["status"]


def family_rows(state: dict, task_spec: dict, statuses: dict[str, str] | None = None) -> dict:
    """Per family: counts, latest gate, best score at the top fidelity (``best_signed``: with the metric direction
    applied, for ordering) and its newest results. The same keys the supply uses from PACER's family table, without
    potentials or option values."""
    statuses = statuses or {}
    sg, top = PH.sign(state), POT.top_fidelity(task_spec)
    out: dict[str, dict] = {}
    for nid in sorted(state["nodes"], key=lambda x: state["nodes"][x]["created_seq"]):
        n = state["nodes"][nid]
        if n["kind"] in PH.CONTROL_KINDS:
            continue
        g = state["gates"].get(n["family"]) or {}
        f = out.setdefault(n["family"], {"n": 0, "n_done": 0, "n_finished": 0, "n_killed": 0, "n_failed": 0,
                                         "status": statuses.get(n["family"], "open"), "stage": g.get("stage", "scout"),
                                         "gate": g.get("decision"), "best": None, "best_node": None,
                                         "best_signed": None, "last": []})
        f["n"] += 1
        st = n["status"]
        f["n_finished"] += st in S.TERMINAL_NODE_STATUSES
        f["n_killed"] += st == "killed"
        f["n_failed"] += st in ("failed", "invalid")
        f["n_done"] += st == "done"
        if st == "done" and (top is None or n.get("fidelity") == top):
            m = PH.node_mean(state, nid)
            if m is not None and (f["best"] is None or sg * m > sg * f["best"]):
                f.update(best=m, best_node=nid, best_signed=sg * m)
    for fam, f in out.items():
        fin = sorted((finish_seq(n), nid) for nid, n in state["nodes"].items()
                     if n["family"] == fam and n["kind"] not in PH.CONTROL_KINDS and finish_seq(n) is not None)
        f["last"] = [nid for _, nid in fin[-3:]]
    return dict(sorted(out.items()))


def spend_line(state: dict, cap_gpu_h: float | None) -> str:
    led = state["ledger"]
    total = float(led["gpu_h_a100eq"])
    out = (f"GPU-h spent: {total:.3f} A100-eq in total, "
           f"{float(led['gpu_h_a100eq_by_phase'].get(state.get('phase'), 0.0)):.3f} in the current stage.")
    if cap_gpu_h and total >= SAFETY_WARN_FRAC * float(cap_gpu_h):
        out += f" The run stops at {float(cap_gpu_h):.3f} GPU-h ({float(cap_gpu_h) - total:.3f} left)."
    return out


def dossier(*, state: dict, task_spec: dict, phases: list[dict], rows: dict, incumbent: tuple, control: str,
            spend: str, failures: list[dict], checks: list[str], impl_pending: dict[str, str], queued: list[dict],
            admitted: str, triggers: list[str], stop_allowed: bool, skip_allowed: bool, stop_blocker: str | None,
            finalists: list[dict] | None, last_refused: list[str], retract: dict | None) -> str:
    st, nodes = state, state["nodes"]
    names = [p["name"] for p in phases]
    cur = st.get("phase")
    i = names.index(cur) if cur in names else -1
    lines = (["## Your previous call: requests not executed"] + [f"- {x}" for x in last_refused] + [""]
             if last_refused else [])
    entered = max([h["seq"] for h in st["phase_history"] if h["phase"] == cur] or [0])
    n_fin = sum(1 for n in nodes.values() if finished(st, n) and (finish_seq(n) or 0) > entered)
    n_open = sum(1 for n in nodes.values() if n["kind"] not in PH.CONTROL_KINDS
                 and n["status"] not in S.TERMINAL_NODE_STATUSES)
    inc_node, inc_v = incumbent[0], incumbent[1]
    lines += ["## Status",
              f"Current stage: {cur or '-'} ({i + 1} of {len(names)}). Stages in order, with the moves each allows:"]
    for k, p in enumerate(phases):
        mark = " (current)" if p["name"] == cur else ""
        mark += " (last)" if k == len(phases) - 1 else ""
        lines.append(f"- {p['name']}{mark}: {' '.join(str(p.get('moves') or '-').split())}")
    lines += [f"This stage: {n_fin} candidates finished since it began; {n_open} candidates open in the whole search.",
              spend,
              f"Primary metric: {PH.primary(st) or '-'} ({'higher' if PH.higher_is_better(st) else 'lower'} is "
              f"better), compared at fidelity {POT.top_fidelity(task_spec) or '-'}.",
              f"Seed program (control): {control}.",
              f"Best result so far: {inc_node or '-'}" + (f" {inc_v:.6g}" if inc_v is not None else "")
              + (" (its inference cost is still being measured)" if len(incumbent) > 2 and incumbent[2] else "") + ".",
              "", "## Families",
              "family | last decision | candidates: total / done / failed / killed / open | best score (node) | "
              "newest results"]
    for fam, r in rows.items():
        newest = ", ".join(f"{x} {_result(st, x)}" for x in r.get("last") or []) or "-"
        lines.append(f"- {fam} | {r.get('gate') or '-'} | {r['n']} / {r['n_done']} / {r['n_failed']} / "
                     f"{r['n_killed']} / {r.get('open', r['n'] - r['n_finished'])} | {_fmt(r.get('best'))} "
                     f"({r.get('best_node') or '-'}) | {newest}")
    if not rows:
        lines.append("(no candidates yet)")
    fin = sorted((finish_seq(n), nid) for nid, n in nodes.items()
                 if n["kind"] not in PH.CONTROL_KINDS and finish_seq(n) is not None)[-RECENT:]
    lines += ["", f"## Newest finished candidates (up to {RECENT}, newest last)"]
    for _, nid in fin:
        n = nodes[nid]
        par = (n.get("parents") or [None])[0]
        lines.append(f"- {nid} [{n['family']}, {n['kind']}] {_title(n)}: {_result(st, nid)}; parent "
                     + (f"{par} {_result(st, par)}" if par in nodes else "seed program"))
    if not fin:
        lines.append("(none yet)")
    if failures:
        lines += ["", "## Failures since your last call (job hints and the end of the log)"]
        for f in failures:
            lines.append(f"- {f['node']} ({f['family']}): {f['status']}/{f.get('cause') or '-'}: "
                         f"{str(f.get('reason') or '')[:200]}"
                         + (f" | hints: {', '.join(f['hints'])}" if f.get("hints") else "")
                         + (f" | revived {f['revives']}x" if f.get("revives") else "")
                         + (f" | log: {f['log']}" if f.get("log") else ""))
    if checks or impl_pending:
        lines += ["", "## Implementation checks"]
        lines += [f"- {x}" for x in checks[:20]]
        lines += [f"- family {fam} cannot be killed yet: {why}" for fam, why in sorted(impl_pending.items())]
    lines += ["", "## Work in flight and admitted"]
    lines += [f"- {q['node']} ({q['family']}): {q['status']}" for q in queued] or ["- nothing in flight"]
    lines.append(admitted)
    if triggers:
        lines += ["", "## Why you are called now"] + [f"- {t}" for t in triggers]
    lines += ["", "## Stop"]
    if retract:
        lines.append(f"Stop check: your stop (seq {retract.get('stop_seq')}) rests on evidence that ended without a "
                     f"valid result ({retract.get('reason')}). Answer pace stay (the stop is withdrawn and the search "
                     f"goes on) or stop (the stop stands on the remaining evidence).")
    elif stop_allowed:
        lines.append("A stop is possible now.")
    elif skip_allowed:
        lines.append(f"A stop is possible now with skip_reason (stages after this one: {', '.join(names[i + 1:])}).")
    else:
        lines.append(f"A stop is not possible yet: {stop_blocker or '-'}.")
    if finalists:
        lines.append("Finalists (the final is chosen among them; an unmeasured cost is measured after the stop, and if "
                     "it exceeds the final cap the best measured finalist is used): " + "; ".join(
                         f"{f['node']} ({f['family']}) {_fmt(f['mean'])} over {f['seeds']} seeds, "
                         + (f"cost {_fmt(f['cost'])} s/item" if f.get("cost") is not None else "cost not measured yet")
                         for f in finalists) + ".")
    return "\n".join(lines)
