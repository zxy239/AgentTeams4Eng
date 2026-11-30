"""L2 rules: short, scoped, evidence-linked guidance written by the strategist (or seeded/curated by humans).

Validation: evidence ids must exist in State (strategist rules need at least one); numbers in a strategist rule must
match the cited nodes' card numbers; a *global* strategist rule may not carry task-specific constants (any number
other than a small integer); versions form an append-only supersede chain per rule id. A rule is retired by writing
a new version with ``active=False``.

``load_initial_rules`` parses the curated markdown format::

    ## R1: Short title
    Rule: one or more lines of rule text
    Why: the reason (optional)
    How to apply: when/how it applies (optional)
    Scope: global | family_a, tag_b (optional, default global)
    Confidence: low | medium | high (optional, default high)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import numcheck as N
from ._base import (MemoryValidationError, already_written, check_version, commit, est_tokens, from_payload,
                    mem_config, next_version, to_payload, versions)
from .cards import build_card_numbers, prose_pool

KIND = "rule"
CONFIDENCE = ("low", "medium", "high")
SOURCES = ("initial", "strategist", "human")
GLOBAL = "global"
_ID = re.compile(r"^[A-Za-z][\w.-]*$")


@dataclass
class Rule:
    id: str
    text: str
    scope: list[str] = field(default_factory=lambda: [GLOBAL])
    evidence: list[str] = field(default_factory=list)
    confidence: str = "medium"
    supersedes: str | None = None
    source: str = "strategist"
    version: int = 1
    title: str = ""
    why: str = ""
    how_to_apply: str = ""
    active: bool = True

    @property
    def is_global(self) -> bool:
        return GLOBAL in self.scope

    def to_payload(self) -> dict:
        return to_payload(self, KIND)

    @classmethod
    def from_payload(cls, d: dict) -> "Rule":
        return from_payload(cls, d)

    def content_key(self) -> tuple:
        """Everything except the version bookkeeping (used to skip re-seeding an unchanged rule)."""
        return (self.text, tuple(self.scope), tuple(self.evidence), self.confidence, self.source, self.title,
                self.why, self.how_to_apply, self.active)


def normalize_scope(scope) -> list[str]:
    if scope is None or scope == "" or scope == []:
        return [GLOBAL]
    if isinstance(scope, str):
        scope = [s for s in (x.strip() for x in scope.split(",")) if s]
    out = sorted(set(str(s).strip() for s in scope if str(s).strip()))
    return [GLOBAL] if GLOBAL in out else out


def make_rule(state: dict, id_: str, text: str, *, scope=None, evidence=(), confidence: str = "medium",
              source: str = "strategist", title: str = "", why: str = "", how_to_apply: str = "",
              active: bool = True) -> Rule:
    version, sup = next_version(state, KIND, id_)
    return Rule(id=id_, text=text.strip(), scope=normalize_scope(scope), evidence=list(evidence),
                confidence=confidence, supersedes=sup, source=source, version=version, title=title.strip(),
                why=why.strip(), how_to_apply=how_to_apply.strip(), active=active)


def validate_rule(rule: Rule, state: dict) -> list[str]:
    cfg = mem_config(state)
    out = []
    if not _ID.match(rule.id or ""):
        out.append(f"bad rule id {rule.id!r}")
    if rule.source not in SOURCES:
        out.append(f"source {rule.source!r} not in {SOURCES}")
    if rule.confidence not in CONFIDENCE:
        out.append(f"confidence {rule.confidence!r} not in {CONFIDENCE}")
    if not isinstance(rule.scope, list) or not rule.scope or rule.scope != normalize_scope(rule.scope):
        out.append(f"scope must be a sorted non-empty list of tags/families or ['global'], got {rule.scope!r}")
    if not (rule.text or "").strip():
        out.append("text is empty")
    out += check_version(state, KIND, rule.id, rule.version, rule.supersedes)
    missing = [e for e in rule.evidence if e not in state["nodes"]]
    if missing:
        out.append(f"evidence ids not in state: {missing}")
    if len(set(rule.evidence)) != len(rule.evidence):
        out.append("duplicate evidence ids")
    if rule.source == "strategist" and not rule.evidence and rule.active:
        out.append("strategist rules need at least one evidence node id")
    toks = est_tokens(rule.text) + est_tokens(rule.why) + est_tokens(rule.how_to_apply)
    if toks > cfg["rule_max_tokens"]:
        out.append(f"rule too long: ~{toks} tokens > {cfg['rule_max_tokens']}")
    if rule.source == "strategist":
        prose = {"text": rule.text, "why": rule.why, "how_to_apply": rule.how_to_apply, "title": rule.title}
        if rule.is_global:
            for name, txt in prose.items():
                bad = N.unsafe_constants(txt, small_int_max=cfg["small_int_max"])
                if bad:
                    out.append(f"global strategist rule carries task-specific constants {bad} in {name}; "
                               f"scope it to families/tags or state it without numbers")
        elif not missing:
            pool: list[float] = []
            for e in rule.evidence:
                pool += prose_pool(state, e, build_card_numbers(state, e))
            for name, txt in prose.items():
                out += N.check_prose(txt, pool, field=name, small_int_max=cfg["small_int_max"])
    return out


def write_rule(run, rule: Rule) -> str:
    done = already_written(run, KIND, rule.id, rule.to_payload())
    if done:
        return done
    reasons = validate_rule(rule, run.state)
    if reasons:
        raise MemoryValidationError(KIND, rule.id, reasons)
    return commit(run, KIND, rule.id, rule.to_payload(), supersedes=rule.supersedes)


def seed_rules(run, rules: list[Rule]) -> list[str]:
    """Write initial/human rules, skipping those whose latest version already has identical content."""
    from .store import latest  # local import: store imports this module

    shas = []
    for r in rules:
        cur = latest(run, KIND, r.id)
        if cur is not None and cur.content_key() == r.content_key():
            shas.append(versions(run.state, KIND, r.id)[-1]["sha"])
            continue
        version, sup = next_version(run.state, KIND, r.id)
        r = Rule(**{**r.__dict__, "version": version, "supersedes": sup})
        shas.append(write_rule(run, r))
    return shas


# -- markdown parser ---------------------------------------------------------------------------------------------------
_HEAD = re.compile(r"^##\s+(?P<id>[A-Za-z][\w.-]*)\s*:\s*(?P<title>.*?)\s*$")
_FIELD = re.compile(r"^(?P<name>Rule|Why|How to apply|Scope|Confidence|Evidence)\s*:\s*(?P<val>.*)$", re.I)
_FIELD_KEYS = {"rule": "text", "why": "why", "how to apply": "how_to_apply", "scope": "scope",
               "confidence": "confidence", "evidence": "evidence"}


def parse_rules_markdown(text: str, *, source: str = "initial", default_confidence: str = "high") -> list[Rule]:
    """Parse ``## <id>: <title>`` sections with ``Field: value`` lines (continuation lines extend the last field)."""
    rules: list[Rule] = []
    seen: set[str] = set()
    cur: dict | None = None
    cur_field: str | None = None

    def finish():
        if cur is None:
            return
        f = cur["fields"]
        if not f.get("text", "").strip():
            raise ValueError(f"line {cur['line']}: rule {cur['id']} has no 'Rule:' field")
        conf = (f.get("confidence") or default_confidence).strip().lower()
        if conf not in CONFIDENCE:
            raise ValueError(f"line {cur['line']}: rule {cur['id']} has bad confidence {conf!r}")
        ev = [e for e in re.split(r"[,\s]+", f.get("evidence", "")) if e]
        rules.append(Rule(id=cur["id"], text=_clean(f["text"]), scope=normalize_scope(f.get("scope", "").strip()),
                          evidence=ev, confidence=conf, source=source, title=cur["title"],
                          why=_clean(f.get("why", "")), how_to_apply=_clean(f.get("how_to_apply", ""))))

    for i, line in enumerate(text.splitlines(), 1):
        s = line.rstrip()
        h = _HEAD.match(s)
        if h:
            finish()
            rid = h.group("id")
            if rid in seen:
                raise ValueError(f"line {i}: duplicate rule id {rid}")
            seen.add(rid)
            cur, cur_field = {"id": rid, "title": h.group("title"), "line": i, "fields": {}}, None
            continue
        if s.startswith("#") or cur is None:
            continue  # preamble and other headings
        if s.strip() in ("", "---"):
            if cur_field:
                cur["fields"][cur_field] += "\n"
            continue
        m = _FIELD.match(s.strip())
        if m:
            key = _FIELD_KEYS[m.group("name").lower()]
            if key in cur["fields"]:
                raise ValueError(f"line {i}: field {m.group('name')!r} repeated in rule {cur['id']}")
            cur["fields"][key] = m.group("val")
            cur_field = key
        elif cur_field is None:
            raise ValueError(f"line {i}: text outside a field in rule {cur['id']}: {s.strip()[:60]!r}")
        else:
            cur["fields"][cur_field] += "\n" + s.strip()
    finish()
    if not rules:
        raise ValueError("no '## <id>: <title>' rule sections found")
    return rules


def _clean(s: str) -> str:
    lines = [ln.strip() for ln in s.strip().splitlines()]
    out, blank = [], False
    for ln in lines:
        if not ln:
            blank = True
            continue
        if blank and out:
            out.append("")
        out.append(ln)
        blank = False
    return "\n".join(out)


def load_initial_rules(path) -> list[Rule]:
    return parse_rules_markdown(Path(path).read_text(encoding="utf-8"), source="initial")
