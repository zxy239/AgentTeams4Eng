"""L3 run notebook: the strategist's current phase plan, open questions and decisions (one versioned object)."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import numcheck as N
from ._base import (MemoryValidationError, already_written, check_version, commit, est_tokens, from_payload,
                    mem_config, next_version, to_payload)
from .cards import build_card_numbers, prose_pool
from .families import all_families, build_family_numbers

KIND = "notebook"
NOTEBOOK_ID = "notebook"


@dataclass
class Notebook:
    phase: str | None
    plan: str
    open_questions: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    version: int = 1
    supersedes: str | None = None

    @property
    def id(self) -> str:
        return NOTEBOOK_ID

    def to_payload(self) -> dict:
        return to_payload(self, KIND)

    @classmethod
    def from_payload(cls, d: dict) -> "Notebook":
        return from_payload(cls, d)


def state_number_pool(state: dict) -> list[float]:
    """Every value the run has recorded: node numbers/configs/steps, family numbers, ledger and budget."""
    pool: list[float] = []
    for nid in sorted(state["nodes"]):
        pool += prose_pool(state, nid, build_card_numbers(state, nid))
    for f in all_families(state):
        pool += N.numeric_leaves(build_family_numbers(state, f))
    led = state["ledger"]
    pool += N.numeric_leaves({k: led[k] for k in ("gpu_h", "gpu_h_a100eq", "gpu_h_a100eq_by_phase", "api_usd")})
    pool += N.numeric_leaves({k: led["llm"][k] for k in ("calls", "cost_usd")})
    pool += N.numeric_leaves((state.get("run") or {}).get("budget") or {}, parse_strings=True)
    pool += N.numeric_leaves(state.get("budget") or {}, parse_strings=True)
    return pool


def make_notebook(state: dict, *, plan: str, open_questions=(), decisions=()) -> Notebook:
    version, sup = next_version(state, KIND, NOTEBOOK_ID)
    return Notebook(phase=state.get("phase"), plan=plan.strip(),
                    open_questions=[q.strip() for q in open_questions], decisions=[d.strip() for d in decisions],
                    version=version, supersedes=sup)


def notebook_tokens(nb: Notebook) -> int:
    return est_tokens(nb.plan) + sum(est_tokens(x) for x in nb.open_questions + nb.decisions)


def validate_notebook(nb: Notebook, state: dict, given: tuple | list = ()) -> list[str]:
    """``given``: numbers the strategist was given outside State (the task brief); prose may cite them too."""
    cfg = mem_config(state)
    out = []
    items_ok = True
    if nb.phase != state.get("phase"):
        out.append(f"phase {nb.phase!r} != current phase {state.get('phase')!r}")
    if not (nb.plan or "").strip():
        out.append("plan is empty")
    for name in ("open_questions", "decisions"):
        items = getattr(nb, name)
        if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
            out.append(f"{name} must be a list of non-empty strings")
            items_ok = False
        elif len(items) > cfg["notebook_max_items"]:
            out.append(f"{name} has {len(items)} items > {cfg['notebook_max_items']}")
    toks = notebook_tokens(nb) if items_ok else 0
    if toks > cfg["notebook_max_tokens"]:
        out.append(f"notebook too long: ~{toks} tokens > {cfg['notebook_max_tokens']}")
    out += check_version(state, KIND, NOTEBOOK_ID, nb.version, nb.supersedes)
    if cfg["notebook_check_numbers"] and items_ok:
        pool = state_number_pool(state) + list(given)
        out += N.check_prose(nb.plan, pool, field="plan", small_int_max=cfg["small_int_max"])
        for name in ("open_questions", "decisions"):
            for i, x in enumerate(getattr(nb, name)):
                out += N.check_prose(x, pool, field=f"{name}[{i}]", small_int_max=cfg["small_int_max"])
    return out


def write_notebook(run, nb: Notebook) -> str:
    done = already_written(run, KIND, NOTEBOOK_ID, nb.to_payload())
    if done:
        return done
    reasons = validate_notebook(nb, run.state, getattr(run, "given_numbers", ()))
    if reasons:
        raise MemoryValidationError(KIND, NOTEBOOK_ID, reasons)
    return commit(run, KIND, NOTEBOOK_ID, nb.to_payload(), supersedes=nb.supersedes)
