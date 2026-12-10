"""Role context assembly: a deterministic, budgeted view of memory + experiment tree for one LLM call.

Determinism: the text is a pure function of State + artifacts (stable sorting, no timestamps, no seq numbers), so
building twice, or after a full rebuild from events, yields identical text. ``refs`` lists exactly which memory
versions (and tree nodes) made it into the text, so the caller can log what the agent saw.

Budget: items are dropped lowest-``keep`` first until the estimate fits. The header, focus, notebook (or baseline
notes), the rules header and the L0 pointers are never dropped. Drop order (first to last): non-best tree rows,
other-family one-liners, cards from the lowest-ranked up, the best tree row of each family (compact facts outlive
prose), low-confidence scoped rules, the focus family summary, global rules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ._base import est_tokens
from . import cards as C
from . import families as F
from . import render as RD
from . import store
from .metrics import jaccard, node_tags, tokenize
from .notebook import NOTEBOOK_ID
from .notes import NOTES_ID

DEFAULT_SECTIONS = ("focus", "notebook", "rules", "families", "cards", "tree", "pointers")
DEFAULT_POINTERS = (
    "## Raw data (L0)\n"
    "Memory above is a summary. Raw records are kept in full in the run directory {run}; read them there with your\n"
    "file tools when you need them. Open or search the directories listed here; {run} itself cannot be listed (a\n"
    "search or glob from it fails with EACCES), and everything above it is out of bounds:\n"
    "- `{run}/memory/`: tree.md (every node), cards/ (one card per node), families.md, rules.md, notebook.md.\n"
    "- `{run}/jobs/<node>_<purpose>[_s<seed>]/`: a job's log, outputs and learning curve.\n"
    "- `{run}/worktrees/` and `{run}/workspace/`: the candidates' code (git)."
)
BASELINE_POINTERS = (   # the baseline keeps no structured memory: only the raw records exist
    "## Raw data (L0)\n"
    "The table above is a summary. Raw records are kept in full in the run directory {run}; read them there with your\n"
    "file tools when you need them. Open or search the directories listed here; {run} itself cannot be listed (a\n"
    "search or glob from it fails with EACCES), and everything above it is out of bounds:\n"
    "- `{run}/jobs/<node>_<purpose>[_s<seed>]/`: a job's log, outputs and learning curve.\n"
    "- `{run}/worktrees/` and `{run}/workspace/`: the candidates' code (git)."
)
_CONF = {"low": 0, "medium": 1, "high": 2}
_DROP_LABELS = {"cards": "cards", "families": "family lines", "tree": "tree rows", "rules": "rules"}
_SECTION_TITLES = {"cards": "## Experiment cards (most relevant first)", "families": "## Families"}


@dataclass
class ContextPack:
    role: str
    text: str
    sections: dict[str, str]
    est_tokens: int
    refs: list[dict]
    dropped: list[dict] = field(default_factory=list)
    over_budget: bool = False
    as_of_seq: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Item:
    section: str
    text: str
    keep: float           # higher = kept longer; float("inf") = never dropped
    ref: dict | None = None
    order: int = 0


def _assemble(items: list[_Item], section_order: list[str], n_dropped: dict[str, int]) -> tuple[str, dict]:
    by_sec: dict[str, list[str]] = {s: [] for s in section_order}
    for it in sorted(items, key=lambda i: i.order):
        by_sec[it.section].append(it.text)
    sections = {}
    for s in section_order:
        parts = by_sec[s]
        if not parts:
            continue
        if s in _SECTION_TITLES and len(parts) > 0:
            parts = [_SECTION_TITLES[s]] + parts
        sections[s] = "\n".join(parts)
    if n_dropped:
        sections["omitted"] = ("(Omitted for the token budget: " +
                               ", ".join(f"{v} {_DROP_LABELS.get(k, k)}" for k, v in sorted(n_dropped.items())) +
                               ". Fetch them with the tools below if needed.)")
    order = [s for s in section_order if s in sections and s != "pointers"]
    if "omitted" in sections:
        order.append("omitted")
    if "pointers" in sections:
        order.append("pointers")
    return "\n\n".join(sections[s] for s in order) + "\n", {s: sections[s] for s in order}


def _fit(role: str, items: list[_Item], section_order: list[str], budget: int, as_of_seq: int) -> ContextPack:
    for i, it in enumerate(items):
        it.order = i
    kept = list(items)
    dropped: list[_Item] = []
    counts: dict[str, int] = {}
    text, secs = _assemble(kept, section_order, counts)
    while est_tokens(text) > budget:
        cands = [it for it in kept if it.keep != float("inf")]
        if not cands:
            break
        victim = min(cands, key=lambda it: (it.keep, -it.order))
        kept.remove(victim)
        dropped.append(victim)
        counts[victim.section] = counts.get(victim.section, 0) + 1
        text, secs = _assemble(kept, section_order, counts)
    toks = est_tokens(text)
    return ContextPack(role=role, text=text, sections=secs, est_tokens=toks,
                       refs=[it.ref for it in sorted(kept, key=lambda i: i.order) if it.ref],
                       dropped=[it.ref for it in sorted(dropped, key=lambda i: i.order) if it.ref],
                       over_budget=toks > budget, as_of_seq=as_of_seq)


def _ancestors(state: dict, nid: str) -> set[str]:
    out, todo = set(), list(state["nodes"][nid]["parents"])
    while todo:
        p = todo.pop()
        if p in out or p not in state["nodes"]:
            continue
        out.add(p)
        todo.extend(state["nodes"][p]["parents"])
    return out


def rank_cards(run, *, node_id: str | None, family: str | None) -> list[tuple[float, C.Card]]:
    """All latest cards with a relevance score: same family (3), ancestor of the focus node (2) or sibling (1),
    hypothesis token-set Jaccard (x2), recency by write seq (x1). Sorted best first, ties by card id."""
    st = run.state
    bucket = st["memory"]["card"]
    cards = [c for c in store.all_latest(run, "card") if c.node_id != node_id]
    by_seq = sorted(cards, key=lambda c: (bucket[c.id][-1]["seq"], c.id))
    recency = {c.id: (i + 1) / len(by_seq) for i, c in enumerate(by_seq)}
    anc, sib, query = set(), set(), frozenset()
    if node_id:
        anc = _ancestors(st, node_id)
        parents = set(st["nodes"][node_id]["parents"])
        sib = {n for n, v in st["nodes"].items() if n != node_id and parents & set(v["parents"])}
        query = tokenize(st["nodes"][node_id].get("hypothesis") or "")
    out = []
    for c in cards:
        s = 3.0 * (family is not None and c.family == family)
        s += 2.0 if c.node_id in anc else (1.0 if c.node_id in sib else 0.0)
        s += 2.0 * jaccard(query, tokenize(c.hypothesis)) + 1.0 * recency[c.id]
        out.append((round(s, 9), c))
    out.sort(key=lambda t: (-t[0], t[1].id))
    return out


def _header(state: dict, role: str, node_id: str | None, family: str | None, phase: bool = True) -> str:
    focus = []
    if family:
        focus.append(f"family {family}")
    if node_id:
        focus.append(f"node {node_id}")
    key = C.primary_key(state)
    d = ((state.get("run") or {}).get("metric_directions") or {}).get(key or "")
    way = {"max": " (higher is better)", "min": " (lower is better)"}.get(str(d), "")
    ph = f"Phase: {state.get('phase') or '-'}. " if phase else ""
    return (f"# Context for role: {role}\n{ph}Primary metric: "
            f"{key or '-'}{way}." + (f" Focus: {', '.join(focus)}." if focus else ""))


def _focus(state: dict, node_id: str) -> str:
    n = state["nodes"][node_id]
    return (f"## Focus node {node_id}\nFamily {n['family']}; kind {n['kind']}; status {n['status']}; parents "
            f"{', '.join(n['parents']) or '-'}.\nHypothesis: {n.get('hypothesis') or '-'}")


def _tree_items(state: dict, per_family: int, base_order: int = 0) -> list[_Item]:
    key = C.primary_key(state)
    items = [_Item("tree", f"## Experiment tree (top {per_family} per family by {key or 'score'}; numbers from the "
                           f"event log)", float("inf"))]
    fams = F.all_families(state)
    if not fams:
        items.append(_Item("tree", "(no experiments yet)", float("inf")))
    for f in fams:
        ranked = RD.ranked_family_nodes(state, f)[:per_family]
        head = "\n".join([RD.render_family_table_header(state, f), RD.TABLE_HEADER])
        if ranked:
            head += "\n" + RD.render_tree_row(state, ranked[0])
        items.append(_Item("tree", head, 75.0, {"kind": "node", "id": ranked[0]} if ranked else None))
        for rank, nid in enumerate(ranked[1:], 1):
            items.append(_Item("tree", RD.render_tree_row(state, nid), 30.0 - rank, {"kind": "node", "id": nid}))
    return items


def _mem_ref(run, kind: str, id_: str) -> dict:
    r = store.latest_ref(run, kind, id_)
    return {k: r[k] for k in ("kind", "id", "version", "sha")}


def build_context(run, role: str, *, node_id: str | None = None, family: str | None = None,
                  token_budget: int = 6000, k_cards: int = 8, include=None, tree_per_family: int = 3,
                  pointers: str = DEFAULT_POINTERS) -> ContextPack:
    """Structured-memory context (our arm). See the module docstring for content, ranking and drop order."""
    st = run.state
    if node_id is not None and node_id not in st["nodes"]:
        raise ValueError(f"unknown node {node_id}")
    if family is None and node_id is not None:
        family = st["nodes"][node_id]["family"]
    inc = set(DEFAULT_SECTIONS if include is None else include)
    inf = float("inf")
    items: list[_Item] = [_Item("header", _header(st, role, node_id, family), inf)]
    if "focus" in inc and node_id:
        items.append(_Item("focus", _focus(st, node_id), inf))
    nb = store.latest(run, "notebook", NOTEBOOK_ID)
    items.append(_Item("notebook", RD.render_notebook(nb), inf,
                       _mem_ref(run, "notebook", NOTEBOOK_ID) if nb else None))

    if "rules" in inc:
        rules = store.active_rules(run)
        scope_keys = {family} if family else set()
        if node_id:
            scope_keys |= set(node_tags(st["nodes"][node_id]))
        glob = [r for r in rules if r.is_global]
        scoped = [r for r in rules if not r.is_global and (role in ("strategist", "manager") or scope_keys & set(r.scope))]
        items.append(_Item("rules", "## Rules" + ("" if glob or scoped else "\n(none yet)"), inf))
        for r in glob:
            items.append(_Item("rules", RD.render_rule(r), 90.0 + _CONF[r.confidence], _mem_ref(run, "rule", r.id)))
        for r in scoped:
            items.append(_Item("rules", RD.render_rule(r), 80.0 + _CONF[r.confidence], _mem_ref(run, "rule", r.id)))

    if "families" in inc:
        fams = {fs.family: fs for fs in store.all_latest(run, "family")}
        if family:
            if family in fams:
                fs = fams[family]
                items.append(_Item("families", RD.render_family(fs, stale=F.is_stale(fs, st)), 85.0,
                                   _mem_ref(run, "family", family)))
            elif family in F.all_families(st):
                items.append(_Item("families", RD.render_family_from_state(st, family), 85.0))
        others = [fs for f, fs in sorted(fams.items()) if f != family and fs.status in ("open", "promising")]
        for i, fs in enumerate(others):
            line = ("Other open families:\n" if i == 0 else "") + RD.render_family_line(fs)
            items.append(_Item("families", line, 39.0 - i * 1e-3, _mem_ref(run, "family", fs.family)))

    if "cards" in inc and k_cards > 0:
        ranked = rank_cards(run, node_id=node_id, family=family)[:k_cards]
        for i, (_, c) in enumerate(ranked):
            keep = 70.0 - 30.0 * i / max(len(ranked), 1)
            items.append(_Item("cards", RD.render_card(c, stale=C.is_stale(c, st)), keep, _mem_ref(run, "card", c.id)))

    if "tree" in inc:
        items += _tree_items(st, tree_per_family)
    if "pointers" in inc and pointers:
        items.append(_Item("pointers", pointers.replace("{run}", str(run.dir)), inf))
    order = ["header", "focus", "notebook", "rules", "families", "cards", "tree", "pointers"]
    return _fit(role, items, order, token_budget, st["last_seq"])


def build_baseline_context(run, role: str, *, node_id: str | None = None, token_budget: int = 6000,
                           tree_per_family: int = 3, pointers: str = BASELINE_POINTERS) -> ContextPack:
    """Baseline arm: the notes file + the same experiment table and L0 pointers (same raw facts, no structure)."""
    st = run.state
    if node_id is not None and node_id not in st["nodes"]:
        raise ValueError(f"unknown node {node_id}")
    inf = float("inf")
    items = [_Item("header", _header(st, role, node_id, None, phase=False), inf)]   # no stage ladder in this arm
    if node_id:
        items.append(_Item("focus", _focus(st, node_id), inf))
    text = store.latest(run, "notes", NOTES_ID) or ""
    items.append(_Item("notes", RD.render_notes(text), inf, _mem_ref(run, "notes", NOTES_ID) if text else None))
    items += _tree_items(st, tree_per_family)
    if pointers:
        items.append(_Item("pointers", pointers.replace("{run}", str(run.dir)), inf))
    return _fit(role, items, ["header", "focus", "notes", "tree", "pointers"], token_budget, st["last_seq"])


def store_context(run, pack: ContextPack, name: str) -> str:
    """Store the exact pack (text + refs) as an artifact and write ``contexts/<name>.md``; returns the sha."""
    sha = run.artifacts.put_json(pack.to_dict())
    d = run.dir / "contexts"
    d.mkdir(exist_ok=True)
    p = d / f"{name}.md"
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(pack.text, encoding="utf-8")
    tmp.replace(p)
    return sha
