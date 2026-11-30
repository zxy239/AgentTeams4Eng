"""LLM request/result types, the backend interface, and structured-output helpers.

An ``LLMBackend`` performs exactly one model session per ``call``; it never raises for model-side failures but
returns an ``LLMResult`` with ``is_error=True`` and an ``error_kind``. Retry and fallback decisions belong to
``rsi.llm.router``.

Structured output: when ``LLMRequest.output_schema`` is set, ``build_prompt`` appends an instruction to end the reply
with a fenced ```json block; ``extract_structured`` pulls that block out and validates it with ``validate_schema``,
a deliberately small JSON-schema subset (type / required / properties / enum / items / additionalProperties).
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any

ERROR_KINDS = ("rate_limit", "auth", "api", "timeout", "schema", "crash", "max_turns", "budget", "cancelled")
BACKENDS = ("subscription", "api", "fake")


@dataclass
class LLMRequest:
    key: str                                   # idempotency key of the activity (attempt suffix "#n" allowed)
    role: str
    prompt: str
    workdir: str                               # cwd of the session (the agent workspace)
    allowed_tools: list[str] = field(default_factory=list)   # [] = no tools at all
    settings_path: str | None = None           # Claude Code settings JSON (rsi.supervise.permissions)
    max_turns: int = 30
    output_schema: dict | None = None
    timeout_s: float = 1800.0                  # hard wall-clock limit for the whole session
    model: str | None = None                   # None = backend default
    effort: str | None = None                  # None = backend default
    run_dir: str | None = None                 # where per-call temp dirs and artifacts go (router fills it in)
    add_dirs: list[str] = field(default_factory=list)        # extra readable dirs (e.g. the data view)
    env: dict[str, str] = field(default_factory=dict)        # extra env vars (never auth variables)
    max_budget_usd: float | None = None
    node_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class LLMResult:
    text: str = ""
    structured: Any = None
    usage: dict[str, int] = field(default_factory=dict)  # input_tokens, output_tokens, cache_read, cache_write, ...
    cost_usd: float = 0.0
    backend: str = "fake"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {id, name, input, denied, is_error}
    is_error: bool = False
    error_kind: str | None = None
    raw_ref: str | None = None                 # artifact sha of the raw (redacted) stream
    error_detail: str = ""                     # short, secret-free description of a failure
    model: str | None = None
    num_turns: int = 0
    session_id: str | None = None
    duration_s: float = 0.0
    exit_code: int | None = None
    cost_known: bool = True                    # False when no final result object reported a cost
    redacted: bool = False                     # True when a secret was found and scrubbed from the stream
    permission_denials: list[dict[str, Any]] = field(default_factory=list)
    stream_types: dict[str, int] = field(default_factory=dict)  # count of stream event types (diagnostics)
    rate_limit_info: dict | None = None        # {status, resetsAt, rateLimitType, utilization{window: frac}}
    sandbox: dict | None = None                # OS sandbox of the session: {engine, enforced, ...} (None = not used)
    call_dir: str | None = None                # the session's own temp dir (config, TMPDIR): its own files, not hidden

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LLMResult":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @property
    def ok(self) -> bool:
        return not self.is_error

    def tokens(self) -> dict[str, int]:
        u = self.usage or {}
        return {"input_tokens": int(u.get("input_tokens", 0) or 0),
                "output_tokens": int(u.get("output_tokens", 0) or 0),
                "cache_read": int(u.get("cache_read", 0) or 0),
                "cache_write": int(u.get("cache_write", 0) or 0)}


class LLMBackend:
    """One model session per call. Must not raise for model-side failures (return is_error results instead)."""
    name: str = "base"

    def call(self, req: LLMRequest) -> LLMResult:  # pragma: no cover - interface
        raise NotImplementedError

    def redact(self, text: str) -> str:
        """Remove any secret this backend knows about from ``text`` (used before storing contexts)."""
        return text


# -- errors raised by the router -----------------------------------------------------------------------------------
class LLMError(RuntimeError):
    error_kind: str = "api"

    def __init__(self, message: str, *, result: LLMResult | None = None):
        super().__init__(message)
        self.result = result


class RateLimited(LLMError):
    error_kind = "rate_limit"

    def __init__(self, message: str, *, retry_at: float, delay_s: float, result: LLMResult | None = None,
                 self_imposed: bool = False):
        super().__init__(f"{message} (retry in {delay_s:.0f}s)", result=result)
        self.retry_at = retry_at
        self.delay_s = delay_s
        self.self_imposed = self_imposed   # the router's own reserve rule, not a backend rejection


class AuthError(LLMError):
    error_kind = "auth"


class SchemaError(LLMError):
    error_kind = "schema"


class LLMCallFailed(LLMError):
    def __init__(self, message: str, *, error_kind: str, result: LLMResult | None = None):
        super().__init__(message, result=result)
        self.error_kind = error_kind


# -- structured output ---------------------------------------------------------------------------------------------
SCHEMA_SUFFIX = (
    "\n\n---\nOUTPUT FORMAT (mandatory): end your final reply with exactly one fenced code block that starts with "
    "```json and contains a single JSON value conforming to this JSON schema:\n```json\n{schema}\n```\n"
    "Do not put anything after that final block."
)


def build_prompt(req: LLMRequest) -> str:
    """The exact prompt text sent to the model (base prompt + structured-output instruction)."""
    if req.output_schema is None:
        return req.prompt
    return req.prompt + SCHEMA_SUFFIX.format(schema=json.dumps(req.output_schema, indent=1, sort_keys=True))


_FENCE_RE = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.DOTALL | re.IGNORECASE)


def extract_json_block(text: str) -> Any:
    """Return the JSON value of the LAST fenced ```json block; fall back to the whole text being JSON.

    Raises ValueError when nothing parseable is found.
    """
    blocks = _FENCE_RE.findall(text or "")
    if blocks:
        try:
            return json.loads(blocks[-1])
        except json.JSONDecodeError as e:
            raise ValueError(f"last ```json block is not valid JSON: {e}") from None
    stripped = (text or "").strip()
    if stripped[:1] in ("{", "["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    raise ValueError("no ```json block found in the reply")


_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,), "null": (type(None),),
    "number": (int, float), "integer": (int,),
}
_SUPPORTED_KEYWORDS = {"type", "required", "properties", "enum", "items", "additionalProperties",
                       "description", "title", "$schema"}


class SchemaDefinitionError(ValueError):
    """The schema itself uses something outside the supported subset."""


def check_schema_definition(schema: Any, path: str = "$") -> None:
    if not isinstance(schema, dict):
        raise SchemaDefinitionError(f"{path}: schema must be an object")
    unknown = set(schema) - _SUPPORTED_KEYWORDS
    if unknown:
        raise SchemaDefinitionError(f"{path}: unsupported schema keywords {sorted(unknown)}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        for t in types:
            if t not in _TYPES:
                raise SchemaDefinitionError(f"{path}: unknown type {t!r}")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise SchemaDefinitionError(f"{path}: enum must be a list")
    if "required" in schema and not (isinstance(schema["required"], list)
                                     and all(isinstance(r, str) for r in schema["required"])):
        raise SchemaDefinitionError(f"{path}: required must be a list of strings")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise SchemaDefinitionError(f"{path}: only boolean additionalProperties is supported")
    for name, sub in (schema.get("properties") or {}).items():
        check_schema_definition(sub, f"{path}.{name}")
    if "items" in schema:
        check_schema_definition(schema["items"], f"{path}[]")


def _type_ok(value: Any, t: str) -> bool:
    if t in ("number", "integer") and isinstance(value, bool):
        return False
    if t == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, _TYPES[t])


def validate_schema(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Validate ``value`` against the supported JSON-schema subset. Returns a list of error messages (empty = ok)."""
    errors: list[str] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, t) for t in types):
            return [f"{path}: expected {'|'.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for r in schema.get("required", []):
            if r not in value:
                errors.append(f"{path}: missing required property {r!r}")
        for k, v in value.items():
            if k in props:
                errors.extend(validate_schema(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property {k!r}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            errors.extend(validate_schema(v, schema["items"], f"{path}[{i}]"))
    return errors


def apply_output_schema(result: LLMResult, schema: dict | None) -> LLMResult:
    """Fill ``result.structured`` from the reply text, or turn the result into a ``schema`` error."""
    if schema is None or result.is_error:
        return result
    try:
        value = extract_json_block(result.text)
    except ValueError as e:
        result.is_error, result.error_kind, result.error_detail = True, "schema", str(e)[:500]
        return result
    errs = validate_schema(value, schema)
    if errs:
        result.is_error, result.error_kind = True, "schema"
        result.error_detail = "; ".join(errs)[:1000]
        result.structured = value
        return result
    result.structured = value
    return result
