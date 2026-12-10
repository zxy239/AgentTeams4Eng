"""Loop A: hyper-parameter / training-configuration tuning of a fixed composition.

A composition (a candidate's code) declares its tunable settings in ``hp_space.yaml`` next to ``config.yaml``::

    mlp.lr:       {type: float, low: 1.0e-5, high: 1.0e-2, log: true}
    mlp.epochs:   {type: int, low: 30, high: 400}
    fusion.alpha: {type: float, low: 0.0, high: 1.0}
    fusion.threshold: {type: float, low: 0.3, high: 0.8, stage: inference}   # tunable from that ladder stage on
    proto.topk_fg: {type: choice, choices: [8, 16, 32, 64]}

A *tune* node is the composition's commit plus a patch of ``config.yaml`` (dotted keys, values inside the space). The
orchestrator applies the patch and commits it itself (no developer call). Each tuned composition gets the same number
of trials (``loop_a.trials_per_composition``), alternating between a seeded random sample of the space and the LLM
tuner, which reads the learning curves and earlier trials and proposes the next patch (sequentially, one at a time).
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any

import yaml

SPACE_FILE = "hp_space.yaml"
CONFIG_FILE = "config.yaml"
TYPES = ("float", "int", "choice")


class SpaceError(ValueError):
    pass


def parse_space(text: str | None, stage_order: list[str], stage: str | None) -> dict[str, dict]:
    """Space entries usable in ``stage`` (entries with a later ``stage`` are dropped). Raises SpaceError."""
    if not text:
        return {}
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise SpaceError(f"{SPACE_FILE}: {e}") from None
    if not isinstance(raw, dict):
        raise SpaceError(f"{SPACE_FILE} must be a mapping")
    cur = stage_order.index(stage) if stage in stage_order else 0
    out = {}
    for key, spec in raw.items():
        if not isinstance(spec, dict) or spec.get("type") not in TYPES:
            raise SpaceError(f"{SPACE_FILE}: bad entry {key!r}")
        st = spec.get("stage")
        if st is not None and st in stage_order and stage_order.index(st) > cur:
            continue
        if spec["type"] == "choice":
            if not isinstance(spec.get("choices"), list) or not spec["choices"]:
                raise SpaceError(f"{SPACE_FILE}: {key} needs choices")
        else:
            lo, hi = spec.get("low"), spec.get("high")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lo, hi)) or lo >= hi:
                raise SpaceError(f"{SPACE_FILE}: {key} needs low < high")
            if spec.get("log") and lo <= 0:
                raise SpaceError(f"{SPACE_FILE}: {key} log scale needs low > 0")
        out[str(key)] = spec
    return out


def check_patch(patch: Any, space: dict[str, dict]) -> tuple[dict | None, str | None]:
    """Normalise a patch {dotted key: value}; every key must be in the space and every value inside it."""
    if not isinstance(patch, dict) or not patch:
        return None, "patch must be a non-empty object"
    out = {}
    for k, v in patch.items():
        spec = space.get(str(k))
        if spec is None:
            return None, f"{k} is not in the tunable space"
        if spec["type"] == "choice":
            if v not in spec["choices"]:
                return None, f"{k} = {v!r} is not one of {spec['choices']}"
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return None, f"{k} must be a number"
            if not spec["low"] <= float(v) <= spec["high"]:
                return None, f"{k} = {v} outside [{spec['low']}, {spec['high']}]"
            v = int(round(float(v))) if spec["type"] == "int" else float(v)
        out[str(k)] = v
    return out, None


def _u(key: str, i: int, name: str) -> float:
    h = hashlib.sha256(f"{key}|{i}|{name}".encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def sample(space: dict[str, dict], key: str, max_keys: int = 3) -> dict:
    """Seeded random patch: up to ``max_keys`` settings of the space, each drawn uniformly (log-uniform when
    ``log``); deterministic in ``key`` so a re-run after a crash proposes the same patch."""
    names = sorted(space)
    if not names:
        return {}
    order = sorted(names, key=lambda n: _u(key, 0, n))
    k = 1 + int(_u(key, 1, "k") * min(max_keys, len(names)))
    out = {}
    for n in order[:k]:
        spec, u = space[n], _u(key, 2, n)
        if spec["type"] == "choice":
            out[n] = spec["choices"][min(int(u * len(spec["choices"])), len(spec["choices"]) - 1)]
            continue
        lo, hi = float(spec["low"]), float(spec["high"])
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if spec.get("log") else lo + u * (hi - lo)
        out[n] = int(round(v)) if spec["type"] == "int" else float(f"{v:.6g}")
    return out


def apply_patch(config_text: str, patch: dict) -> str:
    """config.yaml text with the dotted-key patch applied (keys must already exist)."""
    cfg = yaml.safe_load(config_text) or {}
    new = copy.deepcopy(cfg)
    for k, v in patch.items():
        cur = new
        parts = k.split(".")
        for p in parts[:-1]:
            if not isinstance(cur, dict) or p not in cur:
                raise SpaceError(f"{k}: {p!r} not found in {CONFIG_FILE}")
            cur = cur[p]
        if not isinstance(cur, dict) or parts[-1] not in cur:
            raise SpaceError(f"{k}: not found in {CONFIG_FILE}")
        cur[parts[-1]] = v
    return yaml.safe_dump(new, sort_keys=False, allow_unicode=True)


def get_value(config_text: str, key: str) -> Any:
    cur = yaml.safe_load(config_text) or {}
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def is_noop(config_text: str, patch: dict) -> bool:
    """True when every patched key already has that value."""
    return all(get_value(config_text, k) == v for k, v in patch.items())
