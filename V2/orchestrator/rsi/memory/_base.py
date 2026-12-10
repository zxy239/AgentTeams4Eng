"""Shared helpers of the memory package: config, token estimates, score statistics and versioned writes.

Every memory object is stored as a write-once artifact and announced by one ``memory_written`` event. Versions of
one ``(kind, id)`` form a chain: version ``k`` must carry ``version == k`` and ``supersedes == sha(version k-1)``.
Nothing is ever overwritten, so any past memory state can be rebuilt from the event log.
"""
from __future__ import annotations

import copy
import json
import math
import statistics
from dataclasses import asdict, fields
from typing import Any

from rsi.core import state as S

KINDS = ("card", "rule", "family", "notebook", "notes")
SCHEMA = 1

# Defaults; a run may override any key through ``run_started.data["memory"]`` (so validation is reproducible from
# the event log alone: the config used to validate a memory write is part of the state it was validated against).
DEFAULTS: dict[str, Any] = {
    "card_max_tokens": 300,        # change_summary + lesson
    "family_max_tokens": 250,      # family summary prose
    "rule_max_tokens": 150,        # text + why + how_to_apply
    "notebook_max_tokens": 800,    # plan + open questions + decisions
    "notebook_max_items": 12,      # per list
    "notebook_check_numbers": True,
    "notes_token_cap": 2000,       # baseline notes file
    "small_int_max": 10,           # bare integers up to this value are allowed in prose (counts, steps, seeds)
    "verdict_abs_tol": 1e-4,       # verdict tolerance on the primary-metric gain: max(abs, rel * |parent best|)
    "verdict_rel_tol": 0.005,
    # card gain reference. v1 (runs recorded before it existed): best seed vs the best seed of any parent, any
    # fidelity. v2: seed mean vs the mean of the best same-fidelity parent, tolerance also >= the standard error of
    # the difference; no same-fidelity parent -> no numeric verdict check (scores of different fidelities are not
    # comparable). New runs record v2 in run_started (Driver._memory_caps).
    "card_reference": "v1",
}


class MemoryValidationError(ValueError):
    def __init__(self, kind: str, id_: str, reasons: list[str]):
        self.kind, self.id, self.reasons = kind, id_, list(reasons)
        super().__init__(f"{kind} {id_} rejected: " + "; ".join(reasons))


def mem_config(state: dict) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update((state.get("run") or {}).get("memory") or {})
    return cfg


def est_tokens(text: str) -> int:
    """Cheap, deterministic token estimate: words * 1.3 (rounded up)."""
    return math.ceil(len(text.split()) * 1.3)


def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def r6(x: Any) -> float | None:
    return None if x is None else round(float(x), 6)


# -- scores ----------------------------------------------------------------------------------------------------------
def primary_key(state: dict) -> str | None:
    """Primary ``split/metric``. Configured by ``run_started.data["primary_metric"]`` ("split/metric" or
    {split, metric}); if absent, the lexicographically first key over all scores (deterministic, but runs should
    configure it)."""
    p = (state.get("run") or {}).get("primary_metric")
    if isinstance(p, dict):
        p = f"{p['split']}/{p['metric']}"
    if p:
        return str(p)
    keys = sorted({f"{s['split']}/{s['metric']}" for n in state["nodes"].values() for s in n["scores"]})
    return keys[0] if keys else None


def direction(state: dict, key: str) -> str:
    """'max' (default) or 'min', from ``run_started.data["metric_directions"]`` keyed by "split/metric" or metric."""
    dirs = (state.get("run") or {}).get("metric_directions") or {}
    d = dirs.get(key) or dirs.get(key.split("/", 1)[-1]) or "max"
    if d not in ("max", "min"):
        raise ValueError(f"bad metric direction {d!r} for {key}")
    return d


def better(a: float, b: float, d: str) -> bool:
    """True if a is strictly better than b."""
    return a > b if d == "max" else a < b


_COMMON_CACHE: dict = {}


def common_items(state: dict, fidelity: Any, split: str, metric: str) -> frozenset[str] | None:
    """Items every job of this fidelity was scored on (per-item ``item_scores``), or None without item scores. A
    growing selection pool (``selection_expanded``) scores later jobs on more items, while a node that reuses models
    trained earlier keeps the version of its sources (the added items were in their training pool), so the plain
    means of two nodes can cover different items: in dowser-A2r3 the 199 added items scored about 1.4 mIoU lower than
    the first 86, so every node on the larger pool lost about 4 sigma against the incumbent line. Cached per log
    position."""
    key = (state.get("last_seq"), fidelity, split, metric)
    if _COMMON_CACHE.get("state") is not state or _COMMON_CACHE.get("seq") != state.get("last_seq"):
        _COMMON_CACHE.clear()
        _COMMON_CACHE.update(state=state, seq=state.get("last_seq"))
    if key not in _COMMON_CACHE:
        common = None
        for n in state["nodes"].values():
            if n.get("fidelity") != fidelity:
                continue
            for rec in (n.get("items") or {}).values():
                if rec["split"] == split and rec["metric"] == metric:
                    ks = frozenset(rec["values"])
                    common = ks if common is None else common & ks
        _COMMON_CACHE[key] = common or None
    return _COMMON_CACHE[key]


def score_stats(state: dict, node: dict) -> dict[str, dict]:
    """Per ``split/metric``: best value per seed, best over seeds, mean/std over seeds' bests. A score whose job has
    per-item values on more items than every job of the node's fidelity shares is the mean over the shared items
    (``common_items``), so nodes are ranked and compared on the same items."""
    by_key: dict[str, dict[str, float]] = {}
    items = node.get("items") or {}
    for s in node["scores"]:
        key = f"{s['split']}/{s['metric']}"
        d = direction(state, key)
        seed = "none" if s.get("seed") is None else str(s["seed"])
        cur = by_key.setdefault(key, {})
        v = float(s["value"])
        rec = items.get(s.get("job_key"))
        if rec and rec["split"] == s["split"] and rec["metric"] == s["metric"]:
            common = common_items(state, node.get("fidelity"), s["split"], s["metric"])
            if common and len(rec["values"]) > len(common) and common <= rec["values"].keys():
                v = statistics.fmean(rec["values"][k] for k in common)
        if seed not in cur or better(v, cur[seed], d):
            cur[seed] = v
    out = {}
    for key in sorted(by_key):
        d = direction(state, key)
        seeds = by_key[key]
        best_seed = None
        for sd in sorted(seeds):
            if best_seed is None or better(seeds[sd], seeds[best_seed], d):
                best_seed = sd
        vals = [seeds[sd] for sd in sorted(seeds)]
        out[key] = {
            "direction": d,
            "best": r6(seeds[best_seed]),
            "best_seed": best_seed,
            "by_seed": {sd: r6(seeds[sd]) for sd in sorted(seeds)},
            "n_seeds": len(seeds),
            "mean": r6(statistics.fmean(vals)),
            "std": r6(statistics.stdev(vals)) if len(vals) >= 2 else None,
        }
    return out


def node_best(state: dict, node: dict, key: str | None) -> float | None:
    if key is None:
        return None
    st = score_stats(state, node).get(key)
    return st["best"] if st else None


def is_terminal(node: dict) -> bool:
    return node["status"] in S.TERMINAL_NODE_STATUSES


# -- dataclass <-> payload ---------------------------------------------------------------------------------------------
def to_payload(obj: Any, kind: str) -> dict:
    d = asdict(obj)
    d["kind"] = kind
    d["schema"] = SCHEMA
    return d


def from_payload(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: copy.deepcopy(v) for k, v in d.items() if k in names})


# -- versions ----------------------------------------------------------------------------------------------------------
def versions(state: dict, kind: str, id_: str) -> list[dict]:
    return state["memory"][kind].get(id_, [])


def next_version(state: dict, kind: str, id_: str) -> tuple[int, str | None]:
    v = versions(state, kind, id_)
    return len(v) + 1, (v[-1]["sha"] if v else None)


def check_version(state: dict, kind: str, id_: str, version: Any, supersedes: Any) -> list[str]:
    exp_v, exp_sup = next_version(state, kind, id_)
    out = []
    if version != exp_v:
        out.append(f"version is {version}, expected {exp_v} (append-only chain)")
    if supersedes != exp_sup:
        out.append(f"supersedes is {supersedes}, expected {exp_sup} (sha of the latest version)")
    return out


def commit(run, kind: str, id_: str, content: dict | str, *, supersedes: str | None,
           node_id: str | None = None, family: str | None = None) -> str:
    """Store ``content`` as an artifact and emit ``memory_written``. Idempotent: if this exact content is already a
    version of ``(kind, id)`` (e.g. a retry after a crash between artifact write and event), nothing is emitted."""
    sha = run.artifacts.put_text(content) if isinstance(content, str) else run.artifacts.put_json(content)
    if any(v["sha"] == sha for v in versions(run.state, kind, id_)):
        return sha
    data = {"kind": kind, "id": id_, "sha": sha, "supersedes": supersedes}
    if node_id is not None:
        data["node_id"] = node_id
    if family is not None:
        data["family"] = family
    run.emit("memory_written", data)
    return sha


def already_written(run, kind: str, id_: str, content: dict | str) -> str | None:
    """sha of ``content`` if it is already a version of ``(kind, id)`` (retry after a crash), else None."""
    sha = run.artifacts.put_text(content) if isinstance(content, str) else run.artifacts.put_json(content)
    return sha if any(v["sha"] == sha for v in versions(run.state, kind, id_)) else None


_CACHE: dict[tuple[str, str], Any] = {}
_CACHE_MAX = 8192


def load_artifact(artifacts, sha: str, *, text: bool = False) -> Any:
    """Read a (write-once, hash-verified) artifact; cached because content never changes for a given sha."""
    key = (str(artifacts.root), sha, text)
    if key not in _CACHE:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = artifacts.get_text(sha) if text else artifacts.get_json(sha)
    return copy.deepcopy(_CACHE[key])
