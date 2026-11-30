"""Deterministic scripted LLM backend for tests and dry runs.

``FakeLLM({"researcher": ["text 1", fake_error("rate_limit"), {...}], "analyst": callable})``

Each role maps to either a list consumed in order or a callable ``fn(req) -> response``. A response is
- a ``str`` (successful reply text),
- a ``dict`` of LLMResult fields (e.g. ``{"text": ..., "usage": {...}, "cost_usd": 0.5, "tool_calls": [...]}``),
- an ``LLMResult``,
- or ``fake_error(kind)`` for rate_limit / auth / timeout / api / crash / schema.
Structured output goes through the same ``apply_output_schema`` path as the real backend.
"""
from __future__ import annotations

import copy
from typing import Any, Callable

from .base import ERROR_KINDS, LLMBackend, LLMRequest, LLMResult, apply_output_schema, build_prompt


class FakeScriptExhausted(AssertionError):
    pass


def fake_error(kind: str, detail: str = "", **fields: Any) -> dict[str, Any]:
    if kind not in ERROR_KINDS:
        raise ValueError(f"unknown error kind {kind}")
    if kind == "schema":  # a reply without the required JSON block
        return {"text": detail or "I forgot the JSON block.", **fields}
    return {"is_error": True, "error_kind": kind, "error_detail": detail or f"fake {kind}", "text": "", **fields}


class FakeLLM(LLMBackend):
    def __init__(self, script: dict[str, list | Callable[[LLMRequest], Any]] | None = None, *,
                 name: str = "fake", default: Any = None, secrets: list[str] | None = None):
        self.name = name
        self._script = {k: (list(v) if isinstance(v, list) else v) for k, v in (script or {}).items()}
        self._default = default
        self._secrets = list(secrets or [])
        self.calls: list[LLMRequest] = []

    def add(self, role: str, *responses: Any) -> None:
        cur = self._script.setdefault(role, [])
        if not isinstance(cur, list):
            raise TypeError(f"role {role} is scripted by a callable")
        cur.extend(responses)

    def remaining(self, role: str) -> int:
        cur = self._script.get(role)
        return len(cur) if isinstance(cur, list) else -1

    def redact(self, text: str) -> str:
        for s in self._secrets:
            text = text.replace(s, "[REDACTED-SECRET]")
        return text

    def _next(self, req: LLMRequest) -> Any:
        entry = self._script.get(req.role)
        if callable(entry):
            return entry(req)
        if isinstance(entry, list) and entry:
            item = entry.pop(0)
            return item(req) if callable(item) else item
        if self._default is not None:
            return self._default(req) if callable(self._default) else self._default
        raise FakeScriptExhausted(f"FakeLLM has no scripted response left for role {req.role!r}")

    def call(self, req: LLMRequest) -> LLMResult:
        resp = self._next(req)
        self.calls.append(copy.deepcopy(req))  # only calls that were served
        prompt = build_prompt(req)
        if isinstance(resp, LLMResult):
            res = copy.deepcopy(resp)
        elif isinstance(resp, str):
            res = LLMResult(text=resp)
        elif isinstance(resp, dict):
            res = LLMResult.from_dict(copy.deepcopy(resp))
        else:
            raise TypeError(f"unsupported fake response {type(resp).__name__}")
        res.backend = self.name if self.name in ("subscription", "api") or str(self.name).startswith("api:") \
            else "fake"
        if not res.usage:
            out_toks = 0 if res.is_error else max(1, len(res.text) // 4)
            in_toks = 0 if res.error_kind in ("rate_limit", "auth") else max(1, len(prompt) // 4)
            res.usage = {"input_tokens": in_toks, "output_tokens": out_toks, "cache_read": 0, "cache_write": 0}
        if res.model is None:
            res.model = req.model or "fake-model"
        for s in self._secrets:
            if s in res.text:
                res.text = res.text.replace(s, "[REDACTED-SECRET]")
                res.redacted = True
        return apply_output_schema(res, req.output_schema)
