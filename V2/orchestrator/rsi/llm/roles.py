"""Role registry: role name → prompt template, tools, limits and output schema.

Templates live in ``<framework_root>/prompts/<role>.md`` and use ``str.format`` named fields (``{context}``).
Literal braces in a template must be doubled (``{{`` / ``}}``). Rendering is strict: every field used by the template
must be provided, no unused field may be passed (catches typos), and only plain identifiers are allowed as fields
(no ``{a.b}``, ``{a[0]}``, conversions or format specs).
"""
from __future__ import annotations

import copy
import dataclasses
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import LLMRequest, check_schema_definition

DEFAULT_FRAMEWORK_ROOT = str(Path(__file__).resolve().parents[3] / "framework")
READ_TOOLS = ["Read", "Glob", "Grep"]
EDIT_TOOLS = ["Read", "Glob", "Grep", "Edit", "Write", "Bash"]


class TemplateError(ValueError):
    pass


@dataclass
class Role:
    name: str
    allowed_tools: list[str]
    max_turns: int
    timeout_s: float
    output_schema: dict | None = None
    template: str | None = None          # path relative to <framework_root>/prompts, default "<name>.md"
    model: str | None = None
    effort: str | None = None

    def template_name(self) -> str:
        return self.template or f"{self.name}.md"


def _obj(required: list[str], props: dict[str, Any]) -> dict:
    return {"type": "object", "required": required, "properties": props}


_STR = {"type": "string"}
_STRS = {"type": "array", "items": {"type": "string"}}

_NUM = {"type": "number"}
_PROPOSAL = _obj(
    ["family", "title", "hypothesis"],
    {"family": _STR, "title": _STR, "kind": {"type": "string", "enum": ["proposal", "composition"]},
     "parents": _STRS, "hypothesis": _STR, "targets": _STR, "bound": _STR, "expected_gain_sigma": _NUM,
     "predicted_cost_multiple": _NUM, "budget_gpu_h": _NUM, "abort_rule": _STR, "tags": _STRS})

# Output schemas mirror the fenced json blocks requested by framework/prompts/<role>.md.
DEFAULT_ROLES: dict[str, Role] = {
    # remedy_map: optional and untyped on purpose (only described), so a malformed map never fails the call; the
    # driver keeps its valid items (driver.clean_remedy_map)
    "researcher": Role("researcher", READ_TOOLS, max_turns=30, timeout_s=1800, output_schema=_obj(
        ["diagnosis", "proposals"], {"diagnosis": _STR, "proposals": {"type": "array", "items": _PROPOSAL},
                                     "remedy_map": {"description": "optional array of {error, type, status: tested|"
                                                                   "weak|untested|outside_phase|ruled_out, evidence}"}})),
    # developer at medium effort (user 2026-11-08, to save tokens; it was 74% of the LLM cost of the DOWSER dev run):
    # the same for every arm of every case, so the comparison stays fair; the other roles keep the backend default
    "developer": Role("developer", EDIT_TOOLS, max_turns=50, timeout_s=3600, effort="medium", output_schema=_obj(
        ["status", "commit_message", "smoke_test"],
        {"status": {"type": "string", "enum": ["implemented", "blocked"]}, "commit_message": _STR,
         "files_changed": _STRS, "smoke_test": {"type": "string", "enum": ["passed", "failed"]}, "notes": _STR})),
    "analyst": Role("analyst", READ_TOOLS, max_turns=20, timeout_s=1200, output_schema=_obj(
        ["change_summary", "verdict", "lesson"],
        {"change_summary": _STR, "lesson": _STR,
         "verdict": {"type": "string", "enum": ["improved", "no_gain", "worse", "failed", "inconclusive"]}})),
    # repair: the code does not test the proposal as written (a bug, an unenforced rule, a deviation); reject: a data
    # rule or cap is breached (dowser-A2m2 replays: a stricter review must not turn implementation defects into kills)
    "reviewer": Role("reviewer", READ_TOOLS, max_turns=20, timeout_s=1200, output_schema=_obj(
        ["decision", "reason"],
        {"decision": {"type": "string", "enum": ["approve", "repair", "reject"]}, "reason": _STR})),
    # implementation audit of a negative or abnormal first result before it counts against an idea (dowser-A2m2)
    "auditor": Role("auditor", READ_TOOLS, max_turns=20, timeout_s=1200, output_schema=_obj(
        ["verdict", "finding", "repair"],
        {"verdict": {"type": "string", "enum": ["bug", "spec_deviation", "idea", "unclear"]}, "finding": _STR,
         "repair": _STR})),
    "strategist": Role("strategist", READ_TOOLS, max_turns=20, timeout_s=1800, output_schema=_obj(
        ["notebook"],
        {"notebook": _obj(["phase", "plan"], {"phase": _STR, "plan": _STR, "open_questions": _STRS,
                                               "decisions": _STRS}),
         "families": {"type": "array", "items": _obj(["family", "status", "summary"], {
             "family": _STR, "summary": _STR, "status": {"type": "string", "enum": ["open", "closed", "promising"]}})},
         "rules": {"type": "array", "items": _obj(["id", "text", "scope", "evidence"], {
             "id": _STR, "text": _STR, "scope": _STRS, "evidence": _STRS,
             "confidence": {"type": "string", "enum": ["low", "medium", "high"]}})}})),
    "prechecker": Role("prechecker", [], max_turns=2, timeout_s=600, output_schema=_obj(
        ["decision", "reason"],
        {"decision": {"type": "string", "enum": ["approve", "reject"]}, "reason": _STR})),
    # optional metric composer (rsi.evolve.composer): one decision score from the task's declared components
    "composer": Role("composer", [], max_turns=2, timeout_s=900, output_schema=_obj(
        ["decision", "reason"],
        {"decision": {"type": "string", "enum": ["compose", "keep"]}, "rule": {"type": "object"}, "reason": _STR})),
    "tuner": Role("tuner", READ_TOOLS, max_turns=10, timeout_s=900, output_schema=_obj(
        ["patch", "rationale"], {"patch": {"type": "object"}, "rationale": _STR})),
    "manager": Role("manager", READ_TOOLS, max_turns=20, timeout_s=1800, output_schema=_obj(
        ["summary", "gates"],
        {"summary": _STR, "cards_used": _STRS,
         "gates": {"type": "array", "items": _obj(["family", "decision", "stage", "reason"], {
             "family": _STR, "reason": _STR, "predicted_best": _NUM,
             "max_nodes": {"type": "integer"}, "min_parallel": {"type": "integer"},
             "decision": {"type": "string", "enum": ["go", "kill", "hold", "recycle"]},
             "stage": {"type": "string", "enum": ["scout", "develop", "confirm", "closed"]}})},
         "pace": _obj(["decision", "reason"], {"decision": {"type": "string", "enum": ["stay", "advance", "stop"]},
                                               "reason": _STR, "next_phase": _STR, "skip_reason": _STR,
                                               "evidence": _STRS, "final": _STR, "final_reason": _STR}),
         "new_families": _obj(["count", "reason"], {"count": {"type": "integer"}, "reason": _STR}),
         "revive": {"type": "array", "items": _obj(["node", "reason"], {"node": _STR, "reason": _STR})},
         "node_actions": {"type": "array", "items": _obj(["node", "action"], {
             "node": _STR, "action": {"type": "string", "enum": ["kill"]}, "reason": _STR})},
         "report": _STR,
         "selection_change": _obj(["expand", "reason"], {"expand": {"type": "integer"}, "reason": _STR}),
         # as the prompt and MethodEvolution ask: {method, hypothesis, code, params?, cards?, source?} (the required
         # "card" left over from before level 3 was opened failed a Sonnet manager that followed the prompt, dowser-A2m2)
         "method_change": _obj(["method", "hypothesis", "code"], {
             "method": {"type": "string", "enum": ["child_gain", "plateau"]}, "hypothesis": _STR, "card": _STR,
             "cards": _STRS, "source": _STR, "code": _STR, "params": {"type": "object"}}),
         "param_changes": {"type": "array", "items": _obj(["path", "value", "card", "reason"], {
             "path": _STR, "value": _NUM, "card": _STR, "reason": _STR})}})),
    "baseline_agent": Role("baseline_agent", READ_TOOLS, max_turns=30, timeout_s=1800, output_schema=_obj(
        ["proposals", "notes_append"],
        {"proposals": {"type": "array", "items": _obj(["family", "title", "hypothesis"], {
            "family": _STR, "title": _STR, "parents": _STRS, "checkpoints": _STRS, "hypothesis": _STR,
            "predicted_cost_multiple": _NUM})},
         "stop": _STRS, "notes_append": _STR, "finish": {"type": "boolean"}, "finish_reason": _STR})),
}

# Output schemas of a policy variant's roles (``RoleRegistry.variant``). "plain" (the Loop C ablation): the manager
# answers with a subset of the PACER manager's fields (no stages, predictions, parameter or method changes).
VARIANT_SCHEMAS: dict[str, dict[str, dict]] = {
    "plain": {"manager": _obj(["gates"], {
        "gates": {"type": "array", "items": _obj(["family", "decision", "reason"], {
            "family": _STR, "reason": _STR, "max_nodes": {"type": "integer"},
            "decision": {"type": "string", "enum": ["go", "kill", "hold"]}})},
        "new_families": _obj(["count", "reason"], {"count": {"type": "integer"}, "reason": _STR}),
        "pace": _obj(["decision", "reason"], {"decision": {"type": "string", "enum": ["stay", "advance", "stop"]},
                                              "reason": _STR, "next_phase": _STR, "skip_reason": _STR,
                                              "evidence": _STRS, "final": _STR, "final_reason": _STR}),
        "revive": {"type": "array", "items": _obj(["node", "reason"], {"node": _STR, "reason": _STR})},
        "node_actions": {"type": "array", "items": _obj(["node", "action"], {
            "node": _STR, "action": {"type": "string", "enum": ["kill"]}, "reason": _STR})},
        "report": _STR})},
}


def template_fields(template: str) -> set[str]:
    """Named fields used by a template; raises TemplateError for anything but plain identifiers."""
    names: set[str] = set()
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as e:
        raise TemplateError(f"malformed template: {e} (double literal braces: {{{{ }}}})") from None
    for _literal, fname, spec, conv in parsed:
        if fname is None:
            continue
        if not fname.isidentifier():
            raise TemplateError(f"template field {{{fname}}} must be a plain identifier")
        if spec or conv:
            raise TemplateError(f"template field {{{fname}}} may not use a conversion or format spec")
        names.add(fname)
    return names


def render_template(template: str, fields: dict[str, Any]) -> str:
    used = template_fields(template)
    missing = sorted(used - set(fields))
    extra = sorted(set(fields) - used)
    if missing:
        raise TemplateError(f"missing template fields: {missing}")
    if extra:
        raise TemplateError(f"unused template fields (typo?): {extra}")
    return template.format(**{k: str(v) for k, v in fields.items()})


class RoleRegistry:
    def __init__(self, framework_root: str | Path = DEFAULT_FRAMEWORK_ROOT,
                 roles: dict[str, Role] | None = None, overrides: dict[str, dict[str, Any]] | None = None):
        self.framework_root = Path(framework_root)
        self.roles: dict[str, Role] = {k: copy.deepcopy(v) for k, v in (roles or DEFAULT_ROLES).items()}
        for name, ov in (overrides or {}).items():
            base = self.roles.get(name)
            if base is None:
                self.roles[name] = Role(name=name, **ov)
            else:
                unknown = set(ov) - {f.name for f in dataclasses.fields(Role)}
                if unknown:
                    raise ValueError(f"unknown role fields for {name}: {sorted(unknown)}")
                self.roles[name] = dataclasses.replace(base, **ov)
        for r in self.roles.values():
            if r.output_schema is not None:
                check_schema_definition(r.output_schema)

    def variant(self, name: str) -> "RoleRegistry":
        """A copy for a policy variant (``<framework_root>/<name>/``): a role whose template exists in the variant's
        ``prompts/`` uses it, and the variant's output schemas (``VARIANT_SCHEMAS``) replace the defaults."""
        out = copy.copy(self)
        out.roles = {k: copy.deepcopy(v) for k, v in self.roles.items()}
        for r in out.roles.values():
            if (self.framework_root / name / "prompts" / r.template_name()).is_file():
                r.template = f"../{name}/prompts/{r.template_name()}"
        for role, schema in (VARIANT_SCHEMAS.get(name) or {}).items():
            if role in out.roles:
                check_schema_definition(schema)
                out.roles[role].output_schema = copy.deepcopy(schema)
        return out

    def get(self, name: str) -> Role:
        if name not in self.roles:
            raise KeyError(f"unknown role {name!r}; known: {sorted(self.roles)}")
        return self.roles[name]

    def template_path(self, name: str) -> Path:
        return self.framework_root / "prompts" / self.get(name).template_name()

    def render(self, name: str, **fields: Any) -> str:
        path = self.template_path(name)
        if not path.is_file():
            raise TemplateError(f"prompt template for role {name!r} not found: {path}")
        return render_template(path.read_text(encoding="utf-8"), fields)

    def request(self, name: str, *, key: str, workdir: str, fields: dict[str, Any],
                settings_path: str | None = None, run_dir: str | None = None, node_id: str | None = None,
                add_dirs: list[str] | None = None, **overrides: Any) -> LLMRequest:
        """Build an LLMRequest for a role (prompt rendered strictly from the role's template)."""
        r = self.get(name)
        req = LLMRequest(key=key, role=name, prompt=self.render(name, **fields), workdir=str(workdir),
                         allowed_tools=list(r.allowed_tools), settings_path=settings_path, max_turns=r.max_turns,
                         output_schema=copy.deepcopy(r.output_schema), timeout_s=r.timeout_s, model=r.model,
                         effort=r.effort, run_dir=run_dir, node_id=node_id, add_dirs=list(add_dirs or []))
        return dataclasses.replace(req, **overrides) if overrides else req
