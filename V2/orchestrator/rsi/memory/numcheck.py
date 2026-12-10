"""Number-in-prose checks: every number an LLM writes must be traceable to a value recorded in State.

A prose number matches a recorded value ``v`` if it equals ``|v|`` up to the precision it is written with (rounded or
truncated); percentages match ``|v|*100``, numbers >= 1 may also match ``|v|*100`` ("points") and numbers < 1 may
match ``|v|/100`` (a metric stored in percent). Bare small integers (counts, steps, seeds) are allowed.
Numbers glued to identifiers (``n0003``, ``SAM2``, ``ResNet-50``, ``ViT-B/16``, ``3x3``, ``512px``) are not claims and
are skipped; signs are ignored (a "drop of 0.02" and a delta of -0.02 agree).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

_NUM = re.compile(
    r"""
    (?<![\w.])(?<![A-Za-z][-/])                      # not inside an identifier like n0003, R-50, B/16
    (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)
    (?P<exp>[eE][-+]?\d+)?
    (?P<suf>%|[xX×](?!\w)|[kKM](?!\w))?
    (?!\w)
    """,
    re.X,
)


@dataclass(frozen=True)
class ProseNumber:
    token: str
    value: float       # absolute value, suffix applied (k = 1e3, M = 1e6)
    decimals: int      # digits after the decimal point as written
    scale: float       # 1, 1e3 or 1e6
    percent: bool
    sci: bool          # written in scientific notation


def extract_numbers(text: str) -> list[ProseNumber]:
    out = []
    for m in _NUM.finditer(text or ""):
        num = m.group("num").replace(",", "")
        exp = m.group("exp") or ""
        suf = m.group("suf") or ""
        dec = len(num.split(".", 1)[1]) if "." in num else 0
        scale = {"k": 1e3, "K": 1e3, "M": 1e6}.get(suf, 1.0)
        out.append(ProseNumber(m.group(0), abs(float(num + exp)) * scale, dec, scale, suf == "%", bool(exp)))
    return out


def numeric_leaves(obj: Any, *, parse_strings: bool = False) -> list[float]:
    """All numbers inside a JSON-like object (bools excluded); optionally numbers written inside string leaves."""
    out: list[float] = []

    def walk(o):
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            if math.isfinite(o):
                out.append(float(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str) and parse_strings:
            out.extend(p.value for p in extract_numbers(o))

    walk(obj)
    return out


def _trunc(x: float, d: int) -> float:
    f = 10 ** d
    return math.floor(x * f + 1e-9) / f


def _matches(p: ProseNumber, pool: Iterable[float]) -> bool:
    tol = 0.5 * 10 ** (-p.decimals) * p.scale
    for v in pool:
        av = abs(v)
        if p.percent:  # "6.5%": a fraction written as percent, or a value already stored in percent
            cands = (av * 100.0, av)
        elif p.value >= 1.0:  # "65.5": a fraction written as points (mIoU 65.5 for 0.655)
            cands = (av, av * 100.0)
        else:  # "0.655": a value stored in percent written as a fraction
            cands = (av, av / 100.0)
        for c in cands:
            if p.sci:
                if math.isclose(c, p.value, rel_tol=1e-6, abs_tol=1e-15):
                    return True
            elif abs(c - p.value) <= tol + 1e-9 * max(1.0, p.value):
                return True
            elif p.scale == 1.0 and abs(_trunc(c, p.decimals) - p.value) <= 1e-9 * max(1.0, p.value):
                return True
    return False


def is_small_int(p: ProseNumber, small_int_max: int) -> bool:
    return (p.decimals == 0 and not p.percent and not p.sci and p.scale == 1.0
            and p.value == int(p.value) and p.value <= small_int_max)


def check_prose(text: str, pool: Iterable[float], *, field: str, small_int_max: int) -> list[str]:
    """Reasons for every number in ``text`` that matches no pooled value (empty list = OK)."""
    pool = list(pool)
    bad = []
    for p in extract_numbers(text):
        if is_small_int(p, small_int_max) or _matches(p, pool):
            continue
        bad.append(f"number '{p.token}' in {field} does not match any value recorded in state")
    return bad


def unsafe_constants(text: str, *, small_int_max: int) -> list[str]:
    """Numbers other than small integers (used to keep task-specific constants out of global rules)."""
    return [p.token for p in extract_numbers(text) if not is_small_int(p, small_int_max)]
