"""Process metrics for the paper, as pure functions over State (+ events/artifacts where noted).

All outcome definitions use State numbers only (``cards.auto_verdict``), never LLM-written card verdicts, so the
metrics are computed identically for the baseline arm (which has no cards) and for ours.

- repeat-failure rate: fraction of new proposals that near-duplicate an earlier node whose negative outcome
  (failed / killed / no_gain / worse) was already known when the proposal was created;
- duplicate-idea rate: fraction of new proposals that near-duplicate any earlier node;
- context tokens per call by role (from ``llm_call`` events; falls back to the stored context pack);
- memory size over time (items and estimated tokens of the latest versions after every memory write).

Near-duplicate: token-set Jaccard of hypotheses >= threshold, or same family with the same non-empty change-tag set.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Iterable

from rsi.core import state as S

from ._base import est_tokens, load_artifact, mem_config
from .cards import auto_verdict, build_card_numbers

NEGATIVE_VERDICTS = ("failed", "no_gain", "worse")
_STOP = frozenset("""a an the and or of to in on for with without by from at as is are be be use using via into than
then this that these those it its we our vs per""".split())
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOK.findall((text or "").lower()) if t not in _STOP)


def jaccard(a: frozenset | set, b: frozenset | set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def node_tags(node: dict) -> list[str]:
    """Change tags of a node: ``config["tags"]`` and ``proposal["tags"]`` (convention; State has no tags field)."""
    tags = []
    for src in (node.get("config"), node.get("proposal")):
        if isinstance(src, dict) and isinstance(src.get("tags"), list):
            tags += [str(t) for t in src["tags"]]
    return sorted(set(tags))


def near_duplicate(a: dict, b: dict, threshold: float) -> bool:
    if jaccard(tokenize(a.get("hypothesis") or ""), tokenize(b.get("hypothesis") or "")) >= threshold:
        return True
    ta, tb = node_tags(a), node_tags(b)
    return bool(ta) and a["family"] == b["family"] and ta == tb


def negative_known_at(state: dict) -> dict[str, int]:
    """node_id -> seq at which its negative outcome became known (first terminal status), for negative nodes."""
    cfg = mem_config(state)
    out = {}
    for nid, n in state["nodes"].items():
        term = next((h["seq"] for h in n["status_history"] if h["status"] in S.TERMINAL_NODE_STATUSES), None)
        if term is None:
            continue
        if n["status"] == "killed" or auto_verdict(build_card_numbers(state, nid), cfg) in NEGATIVE_VERDICTS:
            out[nid] = term
    return out


def _proposals(state: dict, exclude_kinds: Iterable[str]) -> list[dict]:
    ex = set(exclude_kinds)
    return sorted((n for n in state["nodes"].values() if n["kind"] not in ex), key=lambda n: n["created_seq"])


def repeat_failure_rate(state: dict, *, threshold: float = 0.6, exclude_kinds=("seed",)) -> dict:
    neg = negative_known_at(state)
    props = _proposals(state, exclude_kinds)
    pairs = []
    for n in props:
        for m_id in sorted(neg):
            if m_id != n["id"] and neg[m_id] < n["created_seq"] and near_duplicate(n, state["nodes"][m_id],
                                                                                  threshold):
                pairs.append((n["id"], m_id))
                break
    return {"rate": len(pairs) / len(props) if props else 0.0, "n_proposals": len(props), "n_repeats": len(pairs),
            "pairs": pairs}


def duplicate_idea_rate(state: dict, *, threshold: float = 0.6, exclude_kinds=("seed",)) -> dict:
    props = _proposals(state, exclude_kinds)
    pairs = []
    for n in props:
        for m in sorted(state["nodes"].values(), key=lambda x: x["created_seq"]):
            if m["created_seq"] >= n["created_seq"]:
                break
            if near_duplicate(n, m, threshold):
                pairs.append((n["id"], m["id"]))
                break
    return {"rate": len(pairs) / len(props) if props else 0.0, "n_proposals": len(props), "n_duplicates": len(pairs),
            "pairs": pairs}


def context_tokens_by_role(events: Iterable[dict], artifacts=None) -> dict[str, dict]:
    """Mean prompt tokens per LLM call by role. Uses input + cache_read + cache_write tokens of ``llm_call`` events;
    if a call reports none and ``artifacts`` is given, falls back to the estimate of its stored context
    (``context_sha``: a ContextPack JSON or plain text)."""
    acc: dict[str, list[int]] = defaultdict(list)
    for ev in events:
        if ev["type"] != "llm_call":
            continue
        d = ev["data"]
        toks = sum(int(d.get(k, 0) or 0) for k in ("input_tokens", "cache_read", "cache_write"))
        if toks == 0 and artifacts is not None and d.get("context_sha"):
            toks = _context_tokens(artifacts, d["context_sha"])
        acc[d["role"]].append(toks)
    return {r: {"calls": len(v), "mean_tokens": sum(v) / len(v), "total_tokens": sum(v)}
            for r, v in sorted(acc.items())}


def _context_tokens(artifacts, sha: str) -> int:
    txt = load_artifact(artifacts, sha, text=True)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and "est_tokens" in obj:
            return int(obj["est_tokens"])
    except ValueError:
        pass
    return est_tokens(txt)


def memory_size_over_time(run) -> list[dict]:
    """After every memory write: number of latest items and their estimated rendered tokens, per kind."""
    from . import render as RD
    from . import store

    renders = {
        "card": lambda o: RD.render_card(o),
        "rule": lambda o: RD.render_rule(o),
        "family": lambda o: RD.render_family(o),
        "notebook": lambda o: RD.render_notebook(o),
        "notes": lambda o: o,
    }
    events = sorted(((v["seq"], kind, id_, v["sha"]) for kind, b in run.state["memory"].items()
                     for id_, vs in b.items() for v in vs))
    cur: dict[tuple[str, str], int] = {}
    out = []
    for seq, kind, id_, sha in events:
        cur[(kind, id_)] = est_tokens(renders[kind](store._load(run, kind, sha)))
        items: dict[str, int] = defaultdict(int)
        toks: dict[str, int] = defaultdict(int)
        for (k, _), t in cur.items():
            items[k] += 1
            toks[k] += t
        out.append({"seq": seq, "items": dict(sorted(items.items())), "tokens": dict(sorted(toks.items())),
                    "total_tokens": sum(toks.values())})
    return out


def process_metrics(run, *, threshold: float = 0.6, exclude_kinds=("seed",)) -> dict:
    st = run.state
    size = memory_size_over_time(run)
    return {
        "repeat_failure": repeat_failure_rate(st, threshold=threshold, exclude_kinds=exclude_kinds),
        "duplicate_idea": duplicate_idea_rate(st, threshold=threshold, exclude_kinds=exclude_kinds),
        "context_tokens_by_role": context_tokens_by_role(run.log.iter(), run.artifacts),
        "memory_size_final": size[-1] if size else None,
        "memory_size_over_time": size,
    }
