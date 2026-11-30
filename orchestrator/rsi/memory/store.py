"""Read API over State (memory index) + artifacts, views, and consistency audit.

The index of memory versions lives in ``state["memory"][kind][id]`` (built from ``memory_written`` events); the
content lives in write-once artifacts. Markdown files under ``runs/<id>/memory/`` are *views*: regenerated from the
latest versions at any time and never read back as a source of truth.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rsi.core import state as S

from . import cards as C
from . import families as F
from . import notebook as NB
from . import notes as NT
from . import rules as R
from . import render as RD
from ._base import KINDS, canon, load_artifact, versions

_CLASSES = {"card": C.Card, "rule": R.Rule, "family": F.FamilySummary, "notebook": NB.Notebook}
_VALIDATORS = {"card": C.validate_card, "rule": R.validate_rule, "family": F.validate_family_summary,
               "notebook": NB.validate_notebook}


def _load(run, kind: str, sha: str) -> Any:
    if kind == "notes":
        return load_artifact(run.artifacts, sha, text=True)
    d = load_artifact(run.artifacts, sha)
    if d.get("kind") != kind:
        raise ValueError(f"artifact {sha} has kind {d.get('kind')!r}, expected {kind!r}")
    return _CLASSES[kind].from_payload(d)


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown memory kind {kind!r}")


def latest(run, kind: str, id_: str) -> Any | None:
    _check_kind(kind)
    v = versions(run.state, kind, id_)
    return _load(run, kind, v[-1]["sha"]) if v else None


def latest_ref(run, kind: str, id_: str) -> dict | None:
    v = versions(run.state, kind, id_)
    return {"kind": kind, "id": id_, "version": len(v), "sha": v[-1]["sha"], "seq": v[-1]["seq"]} if v else None


def all_latest(run, kind: str) -> list[Any]:
    """Latest version of every id of ``kind``, sorted by id."""
    _check_kind(kind)
    return [_load(run, kind, run.state["memory"][kind][i][-1]["sha"]) for i in sorted(run.state["memory"][kind])]


def history(run, kind: str, id_: str) -> list[Any]:
    """All versions, oldest first."""
    _check_kind(kind)
    return [_load(run, kind, v["sha"]) for v in versions(run.state, kind, id_)]


def active_rules(run) -> list[R.Rule]:
    return [r for r in all_latest(run, "rule") if r.active]


def cards_for_family(run, family: str) -> list[C.Card]:
    return [c for c in all_latest(run, "card") if c.family == family]


def recent_cards(run, k: int) -> list[C.Card]:
    """The ``k`` most recently written cards (latest version seq, newest first; ties by id)."""
    bucket = run.state["memory"]["card"]
    ids = sorted(bucket, key=lambda i: (-bucket[i][-1]["seq"], i))[:k]
    return [_load(run, "card", bucket[i][-1]["sha"]) for i in ids]


def stale_cards(run) -> list[str]:
    """Ids of cards whose numbers no longer equal State (the node or its parent got new results)."""
    return [c.id for c in all_latest(run, "card") if C.is_stale(c, run.state)]


# -- audit -----------------------------------------------------------------------------------------------------------
def audit_memory(run) -> list[str]:
    """Replay the log and re-validate every memory write against the State *as it was just before that write*.

    Catches writes that bypassed validation, broken supersede chains, missing or corrupted artifacts, and
    reducer/validator drift. Returns a list of problems (empty = consistent).
    """
    problems = []
    st = S.empty()
    for ev in run.log.iter():
        if ev["type"] == "memory_written":
            d = ev["data"]
            where = f"seq {ev['seq']} {d.get('kind')}:{d.get('id')}"
            prev = st["memory"].get(d.get("kind"), {}).get(d.get("id"), [])
            exp_sup = prev[-1]["sha"] if prev else None
            if d.get("supersedes") != exp_sup:
                problems.append(f"{where}: event supersedes {d.get('supersedes')} != previous sha {exp_sup}")
            try:
                obj = _load(run, d["kind"], d["sha"])
            except Exception as e:  # missing / corrupted / wrong kind
                problems.append(f"{where}: cannot load artifact: {e}")
                obj = None
            if obj is not None and d["kind"] in _VALIDATORS:
                problems += [f"{where}: {r}" for r in _VALIDATORS[d["kind"]](obj, st)]
                if getattr(obj, "id", None) != d["id"]:
                    problems.append(f"{where}: artifact id {getattr(obj, 'id', None)} != event id")
        S.reduce(st, ev)
    if canon(st["memory"]) != canon(run.state["memory"]):
        problems.append("live memory index differs from a full replay")
    return problems


# -- views -----------------------------------------------------------------------------------------------------------
VIEW_HEADER = "<!-- Generated view (read-only). Source of truth: events.jsonl + artifacts. Regenerate, never edit. -->"


def render_views(run) -> dict[str, str]:
    """Relative path -> markdown text for every view (pure function of State + artifacts)."""
    st = run.state
    views: dict[str, str] = {}
    cards = all_latest(run, "card")
    for c in cards:
        views[f"cards/{c.id}.md"] = "\n".join([VIEW_HEADER, RD.render_card(c, stale=C.is_stale(c, st), full=True)])
    views["rules.md"] = "\n".join([VIEW_HEADER, RD.render_rules(all_latest(run, "rule"), full=True)])
    fams = {fs.family: fs for fs in all_latest(run, "family")}
    fam_text = ["## Families"]
    for f in F.all_families(st):
        fam_text.append(RD.render_family(fams[f], stale=F.is_stale(fams[f], st)) if f in fams
                        else RD.render_family_from_state(st, f))
    if len(fam_text) == 1:
        fam_text.append("(no families yet)")
    views["families.md"] = "\n".join([VIEW_HEADER, "\n\n".join(fam_text)])
    views["notebook.md"] = "\n".join([VIEW_HEADER, RD.render_notebook(latest(run, "notebook", NB.NOTEBOOK_ID))])
    views["notes.md"] = "\n".join([VIEW_HEADER, RD.render_notes(latest(run, "notes", NT.NOTES_ID) or "")])
    views["tree.md"] = "\n".join([VIEW_HEADER, RD.render_tree_table(st, per_family=10 ** 6)])
    return {k: v.rstrip("\n") + "\n" for k, v in views.items()}


def rebuild_views(run, out_dir: str | os.PathLike | None = None) -> list[str]:
    """(Re)write the markdown views from the latest memory versions; remove card views that no longer exist.
    Files are replaced atomically and only when their content changes. Returns the relative paths of all views."""
    out = Path(out_dir) if out_dir is not None else run.dir / "memory"
    views = render_views(run)
    (out / "cards").mkdir(parents=True, exist_ok=True)
    for p in (out / "cards").glob("*.md"):
        if f"cards/{p.name}" not in views:
            p.unlink()
    for rel, text in sorted(views.items()):
        p = out / rel
        if p.exists() and p.read_text(encoding="utf-8") == text:
            continue
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
    return sorted(views)
