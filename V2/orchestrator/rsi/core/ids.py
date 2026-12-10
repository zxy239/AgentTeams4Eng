"""Deterministic identifiers. Keys must be reproducible on resume, so they never depend on wall-clock or randomness."""
from __future__ import annotations

import hashlib
import re


def short_hash(*parts: object, n: int = 10) -> str:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:n]


def node_id(state: dict, prefix: str = "n") -> str:
    """Next node id: n0001, n0002, ... (derived from the number of nodes already in state)."""
    return f"{prefix}{len(state['nodes']) + 1:04d}"


def activity_key(*parts: object, attempt: int = 1) -> str:
    base = ":".join(str(p) for p in parts)
    return base if attempt == 1 else f"{base}#{attempt}"


def job_name(run_id: str, key: str) -> str:
    """Slurm job name embedding the idempotency key hash (used to reconcile after a crash)."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "", run_id)[:16]
    return f"rsi-{safe}-{short_hash(run_id, key, n=12)}"
