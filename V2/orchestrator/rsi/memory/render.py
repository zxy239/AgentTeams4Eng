"""Compact, deterministic markdown renderers (used for the human-readable views and for LLM contexts).

Renderers only format values; they never compute or invent numbers. Tree-table numbers come straight from State.
"""
from __future__ import annotations

from typing import Any

from ._base import better, direction, primary_key, score_stats
from .cards import Card, build_card_numbers
from .families import FamilySummary, all_families, build_family_numbers, family_nodes
from .notebook import Notebook
from .rules import Rule


def fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def fmt_signed(x: Any) -> str:
    return "-" if x is None else f"{x:+.4g}"


def _score_line(key: str, s: dict, *, full: bool) -> str:
    parts = [f"{key} best {fmt(s['best'])}"]
    if full or s["n_seeds"] > 1:
        parts[0] += f" (seed {s['best_seed']})"
    if s["n_seeds"] > 1:
        parts.append(f"mean {fmt(s['mean'])}±{fmt(s['std'])} over {s['n_seeds']} seeds")
    if s.get("delta") is not None:
        parts.append(f"Δparent {fmt_signed(s['delta'])}")
    return ", ".join(parts)


def render_numbers(n: dict, *, full: bool = False) -> str:
    parts = [f"status {n['status']}" + (" (early-stopped)" if n.get("early_stopped") else "")]
    keys = sorted(n["scores"], key=lambda k: (k != n.get("primary"), k))
    if not full:
        keys = keys[:3]
    parts += [_score_line(k, n["scores"][k], full=full) for k in keys]
    parts.append(f"{fmt(n['gpu_h_a100eq'])} A100-h")
    if n.get("infer_s_per_img") is not None:
        parts.append(f"{fmt(n['infer_s_per_img'])} s/img")
    parts.append(f"{n['n_jobs']} jobs")
    if n.get("max_step") is not None:
        parts.append(f"max step {fmt(n['max_step'])}")
    if n.get("fidelity") is not None:
        parts.append(f"fidelity {fmt(n['fidelity'])}")
    if full:
        t = n.get("tokens") or {}
        parts.append(f"LLM tokens in {t.get('input', 0)} / out {t.get('output', 0)}")
    return "; ".join(parts)


def render_card(card: Card, *, stale: bool = False, full: bool = False) -> str:
    head = f"### {card.id} v{card.version} | {card.node_id} [{card.family}] | {card.verdict}"
    if stale:
        head += " | STALE: node has newer results, see the table"
    return "\n".join([head, f"Hypothesis: {card.hypothesis}", f"Change: {card.change_summary}",
                      f"Numbers: {render_numbers(card.numbers, full=full)}", f"Lesson: {card.lesson}"])


def _one_line(s: str) -> str:
    return " ".join(s.split())


def render_rule(rule: Rule, *, full: bool = False) -> str:
    scope = ",".join(rule.scope)
    head = f"- **{rule.id}**" + (f" {rule.title}" if rule.title else "")
    head += f" [{scope}; {rule.confidence}; {rule.source}]"
    if not rule.active:
        head += " (retired)"
    lines = [head + f": {_one_line(rule.text)}"]
    if rule.how_to_apply:
        lines.append(f"  How to apply: {_one_line(rule.how_to_apply)}")
    if rule.why:
        lines.append(f"  Why: {_one_line(rule.why)}")
    if rule.evidence:
        lines.append(f"  Evidence: {', '.join(rule.evidence)}")
    if full:
        lines.append(f"  Version {rule.version}")
    return "\n".join(lines)


def render_rules(rules: list[Rule], *, full: bool = False) -> str:
    glob = [r for r in rules if r.is_global]
    scoped = [r for r in rules if not r.is_global]
    out = ["## Rules"]
    if not rules:
        out.append("(none yet)")
    if glob:
        out.append("Global:")
        out += [render_rule(r, full=full) for r in glob]
    if scoped:
        out.append("Scoped:")
        out += [render_rule(r, full=full) for r in scoped]
    return "\n".join(out)


def _family_numbers_line(n: dict) -> str:
    best = (f"best {n['best_node']} {n['primary']} {fmt(n['best_score'])}" if n["best_node"]
            else "no score yet")
    return f"{n['n_nodes']} nodes ({n['n_done']} done, {n['n_killed']} killed, {n['n_failed']} failed); {best}"


def render_family(fs: FamilySummary, *, stale: bool = False) -> str:
    head = f"### Family {fs.family} [{fs.status}] v{fs.version}"
    if stale:
        head += " | STALE: counts changed, see the table"
    return "\n".join([head, _family_numbers_line(fs.__dict__), fs.summary])


def render_family_line(fs: FamilySummary) -> str:
    first = fs.summary.strip().split("\n", 1)[0]
    if len(first) > 200:
        first = first[:200].rsplit(" ", 1)[0] + " ..."
    return f"- {fs.family} [{fs.status}]: {_family_numbers_line(fs.__dict__)}. {first}"


def render_family_from_state(state: dict, family: str) -> str:
    return f"### Family {family} (no summary yet)\n" + _family_numbers_line(build_family_numbers(state, family))


def render_notebook(nb: Notebook | None) -> str:
    if nb is None:
        return "## Notebook\n(empty: no plan written yet)"
    out = [f"## Notebook (phase {nb.phase or '-'}, v{nb.version})", nb.plan]
    if nb.open_questions:
        out.append("Open questions:")
        out += [f"- {q}" for q in nb.open_questions]
    if nb.decisions:
        out.append("Decisions:")
        out += [f"- {d}" for d in nb.decisions]
    return "\n".join(out)


def render_notes(text: str) -> str:
    return "## Notes\n" + (text if text.strip() else "(empty)")


# -- experiment tree table ----------------------------------------------------------------------------------------
TABLE_HEADER = ("| node | parents | status | best | mean±std (n) | Δparent | A100-h | s/img |\n"
                "|---|---|---|---|---|---|---|---|")


def ranked_family_nodes(state: dict, family: str) -> list[str]:
    """Nodes of a family, best primary score first (unscored last), ties by node id."""
    key = primary_key(state)
    d = direction(state, key) if key else "max"
    scored, unscored = [], []
    for nid in family_nodes(state, family):
        s = score_stats(state, state["nodes"][nid]).get(key) if key else None
        (scored if s else unscored).append((s["best"] if s else None, nid))
    scored.sort(key=lambda t: ((-t[0] if d == "max" else t[0]), t[1]))
    return [nid for _, nid in scored] + [nid for _, nid in sorted(unscored)]


def render_tree_row(state: dict, nid: str) -> str:
    n = state["nodes"][nid]
    num = build_card_numbers(state, nid)
    s = num["scores"].get(num["primary"] or "") or {}
    ms = "-" if not s else (f"{fmt(s['mean'])}±{fmt(s['std'])} ({s['n_seeds']})" if s["n_seeds"] > 1
                            else f"{fmt(s['mean'])} (1)")
    status = n["status"] + (" ES" if num["early_stopped"] else "")
    return (f"| {nid} | {','.join(n['parents']) or '-'} | {status} | {fmt(s.get('best'))} | {ms} | "
            f"{fmt_signed(s.get('delta'))} | {fmt(num['gpu_h_a100eq'])} | {fmt(num['infer_s_per_img'])} |")


def render_family_table_header(state: dict, family: str) -> str:
    return f"**{family}**: " + _family_numbers_line(build_family_numbers(state, family))


def tree_rows(state: dict, *, per_family: int = 3) -> list[tuple[str, str, int]]:
    """(family, rendered row, rank within family) for the top ``per_family`` nodes of every family."""
    out = []
    for f in all_families(state):
        for rank, nid in enumerate(ranked_family_nodes(state, f)[:per_family]):
            out.append((f, nid, rank))
    return out


def render_tree_table(state: dict, *, per_family: int = 3) -> str:
    key = primary_key(state)
    out = [f"## Experiment tree (top {per_family} per family by {key or 'score'}; numbers from the event log)"]
    for f in all_families(state):
        out.append(render_family_table_header(state, f))
        out.append(TABLE_HEADER)
        out += [render_tree_row(state, nid) for nid in ranked_family_nodes(state, f)[:per_family]]
    if len(out) == 1:
        out.append("(no experiments yet)")
    return "\n".join(out)


def best_overall(state: dict) -> str | None:
    key = primary_key(state)
    if key is None:
        return None
    d = direction(state, key)
    best = None
    for nid in sorted(state["nodes"]):
        s = score_stats(state, state["nodes"][nid]).get(key)
        if s and (best is None or better(s["best"], best[0], d)):
            best = (s["best"], nid)
    return best[1] if best else None


__all__ = ["fmt", "fmt_signed", "render_numbers", "render_card", "render_rule", "render_rules", "render_family",
           "render_family_line", "render_family_from_state", "render_notebook", "render_notes", "render_tree_table",
           "render_tree_row", "render_family_table_header", "ranked_family_nodes", "tree_rows", "best_overall",
           "TABLE_HEADER"]
