"""L2 family summaries: strategist prose + status, with all numeric fields recomputed from State."""
from __future__ import annotations

from dataclasses import dataclass

from . import numcheck as N
from ._base import (MemoryValidationError, already_written, better, check_version, commit, direction, est_tokens,
                    from_payload, mem_config, next_version, node_best, primary_key, to_payload)
from .cards import FAILED_STATUSES

KIND = "family"
FAMILY_STATUS = ("open", "closed", "promising")
NUMERIC_FIELDS = ("best_node", "n_nodes", "n_done", "n_killed", "n_failed", "best_score", "primary")


@dataclass
class FamilySummary:
    family: str
    summary: str
    status: str
    best_node: str | None = None
    n_nodes: int = 0
    n_done: int = 0
    n_killed: int = 0
    n_failed: int = 0
    best_score: float | None = None
    primary: str | None = None
    version: int = 1
    supersedes: str | None = None

    @property
    def id(self) -> str:
        return self.family

    def numbers(self) -> dict:
        return {k: getattr(self, k) for k in NUMERIC_FIELDS}

    def to_payload(self) -> dict:
        return to_payload(self, KIND)

    @classmethod
    def from_payload(cls, d: dict) -> "FamilySummary":
        return from_payload(cls, d)


def family_nodes(state: dict, family: str) -> list[str]:
    return sorted(nid for nid, n in state["nodes"].items() if n["family"] == family)


def all_families(state: dict) -> list[str]:
    return sorted({n["family"] for n in state["nodes"].values()})


def build_family_numbers(state: dict, family: str) -> dict:
    key = primary_key(state)
    nodes = family_nodes(state, family)
    best_node, best = None, None
    for nid in nodes:  # sorted ids: ties go to the earliest node
        v = node_best(state, state["nodes"][nid], key)
        if v is not None and (best is None or better(v, best, direction(state, key))):
            best_node, best = nid, v
    st = [state["nodes"][nid]["status"] for nid in nodes]
    return {"best_node": best_node, "n_nodes": len(nodes), "n_done": st.count("done"), "n_killed": st.count("killed"),
            "n_failed": sum(s in FAILED_STATUSES for s in st), "best_score": best, "primary": key}


def make_family_summary(state: dict, family: str, *, summary: str, status: str) -> FamilySummary:
    version, sup = next_version(state, KIND, family)
    return FamilySummary(family=family, summary=summary.strip(), status=status, version=version, supersedes=sup,
                         **build_family_numbers(state, family))


def validate_family_summary(fs: FamilySummary, state: dict, given: tuple | list = ()) -> list[str]:
    """``given``: numbers the strategist was given outside State (the task brief); prose may cite them too."""
    cfg = mem_config(state)
    nodes = family_nodes(state, fs.family)
    if not nodes:
        return [f"family {fs.family!r} has no nodes in state"]
    out = []
    expected = build_family_numbers(state, fs.family)
    diff = [k for k in NUMERIC_FIELDS if getattr(fs, k) != expected[k]]
    if diff:
        out.append(f"numeric fields differ from state: {diff}")
    if fs.status not in FAMILY_STATUS:
        out.append(f"status {fs.status!r} not in {FAMILY_STATUS}")
    if not (fs.summary or "").strip():
        out.append("summary is empty")
    toks = est_tokens(fs.summary)
    if toks > cfg["family_max_tokens"]:
        out.append(f"summary too long: ~{toks} tokens > {cfg['family_max_tokens']}")
    out += check_version(state, KIND, fs.family, fs.version, fs.supersedes)
    from .notebook import state_number_pool   # (import cycle) a summary may compare with any node of the run
    pool = [v for v in expected.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    pool += state_number_pool(state) + list(given)
    out += N.check_prose(fs.summary, pool, field="summary", small_int_max=cfg["small_int_max"])
    return out


def write_family_summary(run, fs: FamilySummary) -> str:
    done = already_written(run, KIND, fs.family, fs.to_payload())
    if done:
        return done
    reasons = validate_family_summary(fs, run.state, getattr(run, "given_numbers", ()))
    if reasons:
        raise MemoryValidationError(KIND, fs.family, reasons)
    return commit(run, KIND, fs.family, fs.to_payload(), supersedes=fs.supersedes, family=fs.family)


def is_stale(fs: FamilySummary, state: dict) -> bool:
    return fs.numbers() != build_family_numbers(state, fs.family)
