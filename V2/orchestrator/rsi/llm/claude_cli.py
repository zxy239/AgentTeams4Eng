"""Claude Code CLI backend: one ``claude -p`` session per call, in a fresh, throw-away config dir.

Isolation per call:
- ``CLAUDE_CONFIG_DIR`` is a new empty dir under ``<run_dir>/.llm_tmp/`` (removed afterwards), so transcripts,
  todos and project state never land in the shared ``~/.claude``; ``--no-session-persistence`` as well.
- All inherited ``ANTHROPIC_*`` / ``CLAUDE*`` variables are dropped; exactly one auth variable is set
  (``CLAUDE_CODE_OAUTH_TOKEN`` for mode="subscription", ``ANTHROPIC_API_KEY`` for mode="api").
- ``--settings`` (permission rules from rsi.supervise.permissions), ``--setting-sources user`` (the empty config
  dir, so a ``.claude/settings.json`` planted in the workspace is ignored), ``--permission-mode dontAsk``,
  ``--tools`` restricted to the role's tools, no MCP, no slash commands, optional ``--restricted``, auto-memory off.
- The prompt goes through stdin (no argv length limit, not visible in ``ps``).
- Hard wall-clock timeout: the whole process group is terminated, then killed.

Credential handling: the secret is read from its file at call time and, by default (``token_via="fd"``), handed to
the CLI through an anonymous pipe (``CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR`` / ``CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR``)
so it never appears in any process environment (the CLI drops the fd variable after reading it). Note:
``CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1`` is NOT used: Claude Code then insists on its own bubblewrap isolation and
refuses to start where bwrap is missing (e.g. compute nodes without user namespaces). With ``token_via="env"`` the agent's tool
subprocesses can see the credential; keep the default. Secrets are scrubbed from the raw stream / stderr before
anything is parsed or stored.

OS sandbox (``sandbox``; default: on when bwrap or Landlock works on this host, see ``rsi.supervise.sandbox``): the
CLI process itself runs inside the sandbox, so the agent's Bash commands and scripts are confined too. Readable:
everything except the hidden paths, i.e. the ``Read(//...)`` deny targets of the role's settings file, the
credential files, ``sandbox_hidden``, other calls' temp dirs and the launcher defaults (``~/.ssh``, ``~/.claude``,
``~/.config/rsi``, /tmp, ...); re-exposed read-only: the settings file, ``add_dirs``, ``sandbox_visible``.
Writable: the workdir (+ its git worktree metadata) and this call's temp dir (config dir, TMPDIR, XDG cache/state).
Network stays on (the CLI must reach the API). With Landlock, the agent's shell commands run in a nested Landlock
domain (``CLAUDE_CODE_SHELL_PREFIX`` -> ``rsi/supervise/nest_shell``) so they cannot read the CLI's memory.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from ..core.artifacts import ArtifactStore
from ..supervise import sandbox as SB
from .base import LLMBackend, LLMRequest, LLMResult, apply_output_schema, build_prompt, git_metadata_dirs  # noqa: F401

log = logging.getLogger("rsi.llm.claude_cli")

DEFAULT_CLAUDE_BIN = shutil.which("claude") or "claude"
DEFAULT_TOKEN_FILE = os.path.expanduser("~/.config/rsi/claude_oauth_token")
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
TMP_DIRNAME = ".llm_tmp"
REDACTED = "[REDACTED-SECRET]"

# Rate-limit output has not been observed live yet; keep all heuristics here, with fixtures in tests/fixtures/llm.
RATE_LIMIT_RE = re.compile(r"rate.?limit|usage limit|too many requests|overloaded|\b529\b", re.IGNORECASE)
AUTH_RE = re.compile(
    r"failed to authenticate|authentication_error|authentication_failed|authentication failed|oauth|invalid api key|invalid x-api-key|"
    r"unauthori[sz]ed|please run /login|not logged in|invalid bearer token|credentials? (?:are |is )?(?:missing|"
    r"invalid|expired)", re.IGNORECASE)
_STRIP_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE")


def cache_env(req, api: bool = False) -> dict[str, str]:
    """The request's env, plus 5-minute prompt caching for a session without Bash. The CLI writes its cache with a 1-hour
    lifetime by default, at 2x the input price (5 minutes: 1.25x); cache writes were most of the LLM cost of the DOWSER
    runs. A session without Bash makes its requests seconds apart, so 5 minutes loses nothing; a Bash session keeps the
    default, because its smoke tests outlast 5 minutes (dowser-A2m2: 18% of the developer's gaps, which would turn
    cheap cache reads into rewrites)."""
    env = dict(req.env)
    if "Bash" not in req.allowed_tools:
        env.setdefault("FORCE_PROMPT_CACHING_5M", "1")
    elif api:   # with an API key the CLI's default is 5 minutes: a Bash session asks for 1 hour (smoke-test gaps)
        env.setdefault("ENABLE_PROMPT_CACHING_1H", "1")
    return env
BASH_TIMEOUT_MS = 120_000   # 2 min: sessions run no training or solver; smoke tests run as jobs (`rsi-smoke`)
_AUTH_ENV = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_FD_ENV = {"CLAUDE_CODE_OAUTH_TOKEN": "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR",
           "ANTHROPIC_API_KEY": "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR"}
NEST_SHELL = str(Path(SB.LAUNCHER_PATH).with_name("nest_shell"))
_READ_RULE = re.compile(r"^Read\(//(.*)\)$")


# -- error classification -------------------------------------------------------------------------------------------
def classify_error(result_obj: dict | None, *, stderr: str = "", returncode: int | None = None,
                   timed_out: bool = False, api_errors: list[str] | tuple = (),
                   rate_limit_info: dict | None = None) -> str | None:
    """Map the outcome of one CLI session to an ``error_kind`` (None = success). Single source of truth.

    ``api_errors`` are the ``error`` codes of assistant stream events (observed: "authentication_failed"; the SDK
    also documents rate_limit, billing_error, invalid_request, server_error, unknown, max_output_tokens).
    Note: a failed session can report ``subtype: "success"`` with ``is_error: true`` (observed on auth failure).
    ``rate_limit_info`` is the last ``rate_limit_event`` of the stream (observed with status "allowed"; a rejection
    is assumed to carry status "rejected" — unverified).
    """
    if timed_out:
        return "timeout"
    codes = " ".join(str(e) for e in api_errors)
    rl_rejected = str((rate_limit_info or {}).get("status", "")).lower() == "rejected"
    if result_obj is not None:
        subtype = str(result_obj.get("subtype") or "")
        is_error = bool(result_obj.get("is_error")) or subtype.startswith("error")
        if not is_error:
            return None
        status = result_obj.get("api_error_status")
        text = " ".join(str(x) for x in (result_obj.get("result") or "", result_obj.get("errors") or "", codes))
        if status == 429 or status == "429" or rl_rejected or RATE_LIMIT_RE.search(text):
            return "rate_limit"
        if status in (401, 403, "401", "403") or AUTH_RE.search(text) or "billing_error" in codes:
            return "auth"  # billing problems also need a human: no retry storm
        if subtype == "error_max_turns" or result_obj.get("terminal_reason") == "max_turns":
            return "max_turns"
        if subtype == "error_max_budget_usd":
            return "budget"
        return "api"
    text = f"{stderr or ''} {codes}"
    if rl_rejected or RATE_LIMIT_RE.search(text):
        return "rate_limit"
    if AUTH_RE.search(text) or "billing_error" in codes:
        return "auth"
    return "crash"


# -- stream parsing --------------------------------------------------------------------------------------------------
IDLE_TIMEOUT_S = 1200.0  # a session whose stream has not grown for this long is stalled (a Bash call runs <= 2 min)


def _wait_or_idle(proc: subprocess.Popen, out: Any, timeout_s: float, idle_s: float | None,
                  poll_s: float = 30.0) -> tuple[int | None, float | None]:
    """Wait for the CLI process: (return code, None) when it exits; (None, None) at the wall-clock limit; (None, idle
    seconds) when its output stream has not grown for ``idle_s`` (a stalled session: it is retried, not waited out)."""
    t0 = time.monotonic()
    deadline = t0 + max(1.0, timeout_s)
    size, changed = -1, t0
    while True:
        now = time.monotonic()
        if now >= deadline:
            return None, None
        try:
            return proc.wait(timeout=min(poll_s, deadline - now)), None
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        try:
            cur = os.fstat(out.fileno()).st_size
        except OSError:
            cur = size
        if cur != size:
            size, changed = cur, now
        elif idle_s and now - changed >= idle_s:
            return None, now - changed


@dataclass
class StreamParse:
    result: dict | None = None
    init: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    usage_sum: dict[str, int] = field(default_factory=dict)  # from assistant messages, de-duplicated by message id
    types: dict[str, int] = field(default_factory=dict)
    api_errors: list[str] = field(default_factory=list)       # "error" codes of assistant events
    rate_limit: dict | None = None                             # rate_limit_info of the last rate_limit_event
    bad_lines: int = 0


def _tool_result_preview(content: Any) -> str:
    if isinstance(content, str):
        return content[:300]
    if isinstance(content, list):
        parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        return " ".join(parts)[:300]
    return ""


def parse_stream(raw: str) -> StreamParse:
    """Parse ``--output-format stream-json --verbose`` output. Unknown event types are counted, never fatal."""
    sp = StreamParse()
    by_id: dict[str, dict] = {}
    seen_msgs: dict[str, dict] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            sp.bad_lines += 1
            continue
        if not isinstance(ev, dict):
            sp.bad_lines += 1
            continue
        t = str(ev.get("type"))
        label = t if not ev.get("subtype") else f"{t}/{ev.get('subtype')}"
        sp.types[label] = sp.types.get(label, 0) + 1
        if t == "result":
            sp.result = ev
        elif t == "system" and ev.get("subtype") == "init":
            sp.init = ev
        elif t == "rate_limit_event" and isinstance(ev.get("rate_limit_info"), dict):
            sp.rate_limit = ev["rate_limit_info"]
        elif t in ("assistant", "user"):
            msg = ev.get("message") or {}
            if t == "assistant" and ev.get("error"):
                sp.api_errors.append(str(ev["error"]))
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            if t == "assistant":
                mid = msg.get("id")
                if mid and isinstance(msg.get("usage"), dict):
                    seen_msgs[mid] = msg["usage"]  # the same message may be streamed once per content block
            for block in content:
                if not isinstance(block, dict):
                    continue
                bt = block.get("type")
                if t == "assistant" and bt == "tool_use":
                    tid = block.get("id") or f"anon{len(sp.tool_calls)}"
                    if tid not in by_id:
                        tc = {"id": tid, "name": block.get("name"), "input": block.get("input") or {},
                              "parent_tool_use_id": ev.get("parent_tool_use_id"), "denied": False,
                              "is_error": None, "result_preview": ""}
                        by_id[tid] = tc
                        sp.tool_calls.append(tc)
                elif t == "assistant" and bt == "text":
                    if ev.get("parent_tool_use_id") is None:
                        sp.texts.append(block.get("text") or "")
                elif t == "user" and bt == "tool_result":
                    tc = by_id.get(block.get("tool_use_id"))
                    if tc is not None:
                        tc["is_error"] = bool(block.get("is_error"))
                        tc["result_preview"] = _tool_result_preview(block.get("content"))
    for u in seen_msgs.values():
        for src, dst in (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                         ("cache_read_input_tokens", "cache_read"), ("cache_creation_input_tokens", "cache_write")):
            sp.usage_sum[dst] = sp.usage_sum.get(dst, 0) + int(u.get(src, 0) or 0)
    if sp.result is not None:
        for d in sp.result.get("permission_denials") or []:
            tc = by_id.get(d.get("tool_use_id"))
            if tc is not None:
                tc["denied"] = True
            else:  # a denial we did not see as a tool_use block: still record it for the audit
                tc = {"id": d.get("tool_use_id"), "name": d.get("tool_name"), "input": d.get("tool_input") or {},
                      "parent_tool_use_id": None, "denied": True, "is_error": True, "result_preview": ""}
                by_id[str(tc["id"])] = tc
                sp.tool_calls.append(tc)
    return sp


def _rate_limit_summary(info: dict | None) -> dict | None:
    if not info:
        return None
    out = {k: info.get(k) for k in ("status", "resetsAt", "rateLimitType", "isUsingOverage")}
    windows = info.get("unifiedWindows")
    if isinstance(windows, dict):
        out["utilization"] = {k: (v or {}).get("utilization") for k, v in windows.items() if isinstance(v, dict)}
    return out


def usage_from_result(result_obj: dict) -> dict[str, int]:
    u = result_obj.get("usage") or {}
    details = u.get("output_tokens_details") or {}
    return {"input_tokens": int(u.get("input_tokens", 0) or 0),
            "output_tokens": int(u.get("output_tokens", 0) or 0),
            "cache_read": int(u.get("cache_read_input_tokens", 0) or 0),
            "cache_write": int(u.get("cache_creation_input_tokens", 0) or 0),
            "thinking_tokens": int(details.get("thinking_tokens", 0) or 0)}


def result_from_stream(raw: str, *, backend: str, stderr: str = "", returncode: int | None = None,
                       timed_out: bool = False, duration_s: float = 0.0) -> LLMResult:
    """Build an LLMResult (without schema handling) from an already-redacted stream."""
    sp = parse_stream(raw)
    r = sp.result
    kind = classify_error(r, stderr=stderr, returncode=returncode, timed_out=timed_out, api_errors=sp.api_errors,
                          rate_limit_info=sp.rate_limit)
    res = LLMResult(backend=backend, tool_calls=sp.tool_calls, stream_types=sp.types, exit_code=returncode,
                    duration_s=round(duration_s, 3), rate_limit_info=_rate_limit_summary(sp.rate_limit))
    if r is not None and not timed_out:
        res.text = str(r.get("result") or "")
        res.usage = usage_from_result(r)
        res.cost_usd = float(r.get("total_cost_usd", 0.0) or 0.0)
        res.cost_known = "total_cost_usd" in r
        res.num_turns = int(r.get("num_turns", 0) or 0)
        res.session_id = r.get("session_id")
        res.permission_denials = list(r.get("permission_denials") or [])
        mu = r.get("modelUsage") or {}
        res.model = next(iter(mu), None) if isinstance(mu, dict) else None
    else:
        res.text = "\n".join(sp.texts)
        res.usage = dict(sp.usage_sum)
        res.cost_known = False
        res.num_turns = sum(1 for _ in sp.texts)
    if res.model is None and sp.init is not None:
        res.model = sp.init.get("model")
    if kind is not None:
        res.is_error, res.error_kind = True, kind
        if kind == "timeout":
            res.error_detail = f"wall-clock timeout after {duration_s:.0f}s"
        elif r is not None:
            res.error_detail = (str(r.get("result") or "") or str(r.get("subtype") or ""))[:500]
            if r.get("api_error_status") is not None:
                res.error_detail = f"[status {r.get('api_error_status')}] " + res.error_detail
        else:
            tail = (stderr or "").strip()[-500:]
            res.error_detail = f"exit code {returncode}; no result event; stderr: {tail}"
    return res


# -- secrets --------------------------------------------------------------------------------------------------------
class SecretFileError(RuntimeError):
    pass


def read_secret_file(path: str | os.PathLike) -> str:
    """Read a credential file. Refuses group/world-readable files. Errors never contain the value."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        raise SecretFileError(f"credential file {p} is missing or unreadable") from None
    if st.st_mode & 0o077:
        raise SecretFileError(f"credential file {p} must not be group/world accessible (chmod 600)")
    try:
        value = p.read_text().strip()
    except OSError:
        raise SecretFileError(f"credential file {p} is unreadable") from None
    if not value or len(value) < 16 or any(c.isspace() for c in value):
        raise SecretFileError(f"credential file {p} does not contain a single credential")
    return value


def redact_secrets(data: str, secrets: list[str]) -> tuple[str, int]:
    """Replace every secret (and any run of >= 16 leading characters of one) with a marker."""
    n = 0
    for s in secrets:
        if not s:
            continue
        pat = re.compile(re.escape(s[:16]) + r"[A-Za-z0-9_\-.~+/=]*")
        data, k = pat.subn(REDACTED, data)
        n += k
        if s in data:  # defensive: should be impossible after the prefix replacement
            data = data.replace(s, REDACTED)
            n += 1
    return data, n


# -- process helpers ------------------------------------------------------------------------------------------------
def _kill_group(proc: subprocess.Popen, grace_s: float) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        pgid = None
    if proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
    if pgid is not None:  # also reap stray children left in the group after a normal exit
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass


def cleanup_stale_tmp(run_dir: str | os.PathLike, older_than_s: float = 2 * 86400) -> int:
    """Remove per-call temp dirs left behind by a crashed orchestrator. Returns the number removed."""
    root = Path(run_dir) / TMP_DIRNAME
    if not root.is_dir():
        return 0
    n, now = 0, time.time()
    for d in root.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > older_than_s:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            pass
    return n


def hidden_from_settings(settings_path: str | os.PathLike | None) -> list[str]:
    """Absolute paths denied to the Read tool by a settings file (``Read(//abs)`` rules; ``/**`` forms skipped)."""
    if not settings_path:
        return []
    try:
        with open(settings_path) as f:
            deny = (json.load(f).get("permissions") or {}).get("deny") or []
    except (OSError, ValueError, AttributeError):
        return []
    out: list[str] = []
    for rule in deny:
        m = _READ_RULE.match(str(rule))
        if m and not m.group(1).endswith("/**"):
            p = "/" + m.group(1).lstrip("/")
            if p != "/" and p not in out:
                out.append(p)
    return out




class ClaudeCLIBackend(LLMBackend):
    def __init__(self, mode: str = "subscription", *, claude_bin: str = DEFAULT_CLAUDE_BIN,
                 model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 token_file: str | os.PathLike = DEFAULT_TOKEN_FILE, api_key_file: str | os.PathLike | None = None,
                 restricted: bool = False, require_settings: bool = True, extra_args: list[str] | None = None,
                 kill_grace_s: float = 10.0, clock: Callable[[], float] = time.monotonic,
                 idle_timeout_s: float | None = IDLE_TIMEOUT_S,
                 sandbox: bool | None = None, sandbox_engines: list[str] | tuple[str, ...] = SB.DEFAULT_ENGINES,
                 sandbox_hidden: list[str] | tuple[str, ...] = (), sandbox_visible: list[str] | tuple[str, ...] = (),
                 nest_shell: bool = True, token_via: str = "fd", base_url: str | None = None,
                 model_map: dict[str, str] | None = None, name: str | None = None):
        if mode not in ("subscription", "api"):
            raise ValueError(f"mode must be 'subscription' or 'api', not {mode!r}")
        if token_via not in ("fd", "env"):
            raise ValueError(f"token_via must be 'fd' or 'env', not {token_via!r}")
        if mode == "api" and api_key_file is None:
            raise ValueError("mode='api' needs api_key_file")
        self.mode = mode
        # the backend's name in the records: the mode, or "api:<label>" for one of several API accounts
        self.name = name or mode
        if name and not (name == mode or (mode == "api" and name.startswith("api:"))):
            raise ValueError(f"an API backend's name must be 'api' or 'api:<label>', not {name!r}")
        self.claude_bin = claude_bin
        self.model = model
        self.effort = effort
        self.token_file = Path(token_file)
        self.api_key_file = Path(api_key_file) if api_key_file is not None else None
        self.restricted = restricted
        self.require_settings = require_settings
        self.extra_args = list(extra_args or [])
        self.kill_grace_s = kill_grace_s
        self.idle_timeout_s = idle_timeout_s
        self._procs: dict[str, subprocess.Popen] = {}   # activity key -> running session (for cancel)
        self._cancelled: set[str] = set()
        self._procs_lock = threading.Lock()
        self._clock = clock
        self.sandbox = sandbox                 # None = auto (on iff an engine works here), True = required, False = off
        self.sandbox_engines = list(sandbox_engines)
        self.sandbox_hidden = [str(p) for p in sandbox_hidden]
        self.sandbox_visible = [str(p) for p in sandbox_visible]
        self.nest_shell = nest_shell
        self.token_via = token_via
        # an API gateway (ANTHROPIC_BASE_URL) and the names it gives the models (e.g. claude-sonnet-5.5)
        self.base_url = base_url
        self.model_map = dict(model_map or {})
        self._warned_unsandboxed = False

    def __repr__(self) -> str:  # never include anything secret
        return f"ClaudeCLIBackend(mode={self.mode!r}, model={self.model!r}, effort={self.effort!r})"

    # -- secrets ---------------------------------------------------------------------------------------------------
    def _auth_secret(self) -> tuple[str, str]:
        if self.mode == "subscription":
            return "CLAUDE_CODE_OAUTH_TOKEN", read_secret_file(self.token_file)
        assert self.api_key_file is not None
        return "ANTHROPIC_API_KEY", read_secret_file(self.api_key_file)

    def _known_secrets(self) -> list[str]:
        out = []
        for p in (self.token_file, self.api_key_file):
            if p is None:
                continue
            try:
                out.append(read_secret_file(p))
            except SecretFileError:
                pass
        return out

    def redact(self, text: str) -> str:
        return redact_secrets(text, self._known_secrets())[0]

    # -- command ---------------------------------------------------------------------------------------------------
    def build_command(self, req: LLMRequest) -> list[str]:
        tools = ",".join(req.allowed_tools)
        cmd = [self.claude_bin, "-p", "--output-format", "stream-json", "--verbose",
               "--model", self.model_map.get(req.model or self.model, req.model or self.model),
               "--effort", req.effort or self.effort,
               "--max-turns", str(int(req.max_turns)),
               "--permission-mode", "dontAsk", "--permission-prompts", "none",
               "--setting-sources", "user", "--strict-mcp-config", "--no-session-persistence",
               "--disable-slash-commands",
               "--tools", tools]
        if tools:
            cmd += ["--allowedTools", tools]
        if req.settings_path:
            cmd += ["--settings", str(req.settings_path)]
        for d in req.add_dirs:
            cmd += ["--add-dir", str(d)]
        if req.max_budget_usd is not None:
            cmd += ["--max-budget-usd", f"{float(req.max_budget_usd):.4f}"]
        if self.restricted:
            cmd += ["--restricted"]
        cmd += self.extra_args
        return cmd

    def build_env(self, config_dir: str, auth_var: str, secret: str | None, extra: dict[str, str], *,
                  secret_fd: int | None = None) -> dict[str, str]:
        """Child environment. With ``secret_fd`` the credential is passed as a pipe fd (``secret`` unused)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_ENV_PREFIXES)}
        for k in extra:
            if k.startswith(_STRIP_ENV_PREFIXES) or k in _AUTH_ENV:
                raise ValueError(f"request env may not set {k}")
        env.update(extra)
        env.update({"CLAUDE_CONFIG_DIR": config_dir, "DISABLE_AUTOUPDATER": "1",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    # the config dir (and so any auto-memory) is per call and deleted afterwards: memory is dead weight,
                    # and its per-call path in the system prompt kept every call from reusing the cached prompt prefix
                    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                    # one cap for every command (2 min; the nest shell also caps each process's CPU time)
                    "BASH_DEFAULT_TIMEOUT_MS": str(BASH_TIMEOUT_MS), "BASH_MAX_TIMEOUT_MS": str(BASH_TIMEOUT_MS)})
        if self.base_url:
            env["ANTHROPIC_BASE_URL"] = self.base_url
        if secret_fd is not None:
            env[_FD_ENV[auth_var]] = str(secret_fd)
        else:
            env[auth_var] = str(secret)
        return env

    # -- sandbox ---------------------------------------------------------------------------------------------------
    def sandbox_engine(self) -> str | None:
        """Engine this backend will use here, or None when the session runs unsandboxed. Raises if required."""
        if self.sandbox is False:
            return None
        eng = SB.local_engine(self.sandbox_engines)
        if eng is None and self.sandbox:
            raise RuntimeError("sandbox required but no engine (bwrap/landlock) is usable on this host")
        if eng is None and not self._warned_unsandboxed:
            log.warning("no OS sandbox engine usable on this host: Claude CLI sessions run UNSANDBOXED")
            self._warned_unsandboxed = True
        return eng

    def install_dirs(self) -> list[str]:
        """The CLI's installation (the resolved ``claude`` binary's package dir)."""
        b = shutil.which(self.claude_bin)
        if not b:
            return []
        real = Path(os.path.realpath(b))
        return [str(real.parent if real.parent.name != "bin" else real.parent.parent)]

    def preflight(self, req: LLMRequest, *, parent_branch: str | None = None) -> str | None:
        """The git checks, and the worktree's git metadata is not among the session's hidden paths."""
        why = super().preflight(req, parent_branch=parent_branch)
        if why or not req.workdir:
            return why
        hidden = hidden_from_settings(req.settings_path)
        for d in git_metadata_dirs(req.workdir):
            if any(d == h or d.startswith(h.rstrip("/") + "/") for h in hidden):
                return f"git metadata dir {d} is hidden from the session"
        return None

    def sandbox_paths(self, req: LLMRequest, tmp: Path) -> dict[str, list[str]]:
        hidden = hidden_from_settings(req.settings_path) + self.sandbox_hidden
        hidden += [str(self.token_file), str(Path(req.run_dir) / TMP_DIRNAME)]
        if self.api_key_file is not None:
            hidden.append(str(self.api_key_file))
        visible = [str(d) for d in req.add_dirs] + self.sandbox_visible + [SB.LAUNCHER_PATH, NEST_SHELL]
        if req.settings_path:
            visible.append(str(req.settings_path))
        writable = [str(req.workdir), str(tmp)] + git_metadata_dirs(req.workdir)
        return {"hidden": hidden, "visible": visible, "writable": writable}

    # -- call ------------------------------------------------------------------------------------------------------
    def cancel(self, key: str) -> bool:
        """Stop the running session of activity ``key`` (any thread). Returns True if one was running."""
        with self._procs_lock:
            self._cancelled.add(key)
            proc = self._procs.get(key)
        if proc is not None:
            _kill_group(proc, self.kill_grace_s)
        return proc is not None

    def available(self) -> bool:
        """The credential this backend needs exists and is non-empty (checked without reading it)."""
        f = self.api_key_file if self.mode == "api" else self.token_file
        try:
            return f is not None and f.is_file() and f.stat().st_size > 0
        except OSError:
            return False

    @staticmethod
    def _own_settings(req: LLMRequest, tmp_root: Path, path: Path) -> LLMRequest:
        """The role's settings without the rules on the per-call temp root: Claude Code keeps the session's own files
        there (large tool results, background-task output, its memory dir) and the agent is told to read them. The
        OS sandbox still hides the root and re-exposes only this call's dir, so other calls stay unreadable. Written
        next to the call's dir, not inside it: the agent cannot edit its own rules."""
        s = json.loads(Path(req.settings_path).read_text())
        root = str(tmp_root).lstrip("/")
        perms = s.get("permissions") or {}
        perms["deny"] = [r for r in perms.get("deny") or [] if root not in str(r)]
        path.write_text(json.dumps(s, indent=1, sort_keys=True))
        os.chmod(path, 0o444)
        return replace(req, settings_path=str(path))

    def call(self, req: LLMRequest) -> LLMResult:
        t0 = self._clock()
        if req.run_dir is None:
            return self._fail("crash", "LLMRequest.run_dir is required for the CLI backend", t0)
        if self.require_settings and not req.settings_path:
            return self._fail("crash", "refusing to run without a permission settings file", t0)
        if req.settings_path and not Path(req.settings_path).is_file():
            return self._fail("crash", f"settings file {req.settings_path} does not exist", t0)
        if not Path(req.workdir).is_dir():
            return self._fail("crash", f"workdir {req.workdir} does not exist", t0)
        try:
            engine = self.sandbox_engine()
        except RuntimeError as e:
            return self._fail("crash", str(e), t0)
        try:
            auth_var, secret = self._auth_secret()
        except SecretFileError as e:
            return self._fail("auth", str(e), t0)
        secrets = [secret] + [s for s in self._known_secrets() if s != secret]

        tmp_root = Path(req.run_dir) / TMP_DIRNAME
        tmp_root.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", req.key)[:40]
        tmp = Path(tempfile.mkdtemp(prefix=f"{safe}-{os.getpid()}-", dir=tmp_root))  # mode 0700
        # outside the call's (agent-writable) temp dir, so the agent cannot forge it
        report_path = tmp_root / f"{tmp.name}.sandbox.json"
        own_settings = tmp_root / f"{tmp.name}.settings.json"
        rfd = wfd = None
        sandbox_info: dict[str, Any] | None = None
        try:
            config_dir = tmp / "config"
            config_dir.mkdir(mode=0o700)
            out_path, err_path = tmp / "stdout.jsonl", tmp / "stderr.txt"
            if self.token_via == "fd":
                rfd, wfd = os.pipe()
                os.write(wfd, secret.encode("utf-8"))  # far below the pipe buffer: never blocks
                os.close(wfd)
                wfd = None
            try:
                env = self.build_env(str(config_dir), auth_var, None if rfd is not None else secret,
                                     cache_env(req, api=self.mode == "api"), secret_fd=rfd)
            except ValueError as e:
                return self._fail("crash", str(e), t0)
            role_settings = req.settings_path
            if engine is not None and req.settings_path:
                req = self._own_settings(req, tmp_root, own_settings)
            cmd = self.build_command(req)
            if engine is not None:
                for sub in ("tmp", "cache", "state"):
                    (tmp / sub).mkdir(mode=0o700)
                env.update({"XDG_CACHE_HOME": str(tmp / "cache"), "XDG_STATE_HOME": str(tmp / "state")})
                if self.nest_shell and os.access(NEST_SHELL, os.X_OK):
                    env["CLAUDE_CODE_SHELL_PREFIX"] = NEST_SHELL
                    env[SB.PYTHON_ENV] = sys.executable
                paths = self.sandbox_paths(req, tmp)
                if role_settings:
                    paths["visible"].append(str(role_settings))
                cmd, info = SB.argv_wrap(cmd, hidden=paths["hidden"], visible=paths["visible"],
                                         writable=paths["writable"], network=True, gpu=False,
                                         keep_env=sorted(set(env) - set(os.environ) | set(req.env) |
                                                         {k for k in env if k.startswith(_STRIP_ENV_PREFIXES)}),
                                         tmp_dir=str(tmp / "tmp"), engines=self.sandbox_engines, required=True,
                                         report=str(report_path))
                sandbox_info = {"engine": engine, "enforced": True}
            prompt = build_prompt(req)
            timed_out, rc, idle_for = False, None, None
            with open(out_path, "wb") as out, open(err_path, "wb") as err:
                try:
                    proc = subprocess.Popen(cmd, cwd=req.workdir, env=env, stdin=subprocess.PIPE, stdout=out,
                                            stderr=err, start_new_session=True, close_fds=True,
                                            pass_fds=(rfd,) if rfd is not None else ())
                except OSError as e:
                    return self._fail("crash", f"cannot start claude CLI: {type(e).__name__}: {e.strerror}", t0)
                del env
                with self._procs_lock:
                    self._procs[req.key] = proc
                    stop_now = req.key in self._cancelled
                if stop_now:
                    _kill_group(proc, self.kill_grace_s)
                if rfd is not None:
                    os.close(rfd)
                    rfd = None
                writer = threading.Thread(target=_feed_stdin, args=(proc, prompt.encode("utf-8")), daemon=True)
                writer.start()
                try:
                    rc, idle_for = _wait_or_idle(proc, out, float(req.timeout_s), self.idle_timeout_s)
                    timed_out = rc is None
                finally:
                    _kill_group(proc, self.kill_grace_s)
                    rc = proc.returncode if rc is None else rc
                    with self._procs_lock:
                        self._procs.pop(req.key, None)
                        was_cancelled = req.key in self._cancelled
                        self._cancelled.discard(req.key)
                writer.join(timeout=5)
                if was_cancelled:
                    return self._fail("cancelled", "session cancelled by the orchestrator (its node was closed)", t0)
            raw = out_path.read_bytes().decode("utf-8", errors="replace")
            stderr = err_path.read_bytes()[-20000:].decode("utf-8", errors="replace")
            if sandbox_info is not None:
                rep = SB.read_report(report_path) or {}
                sandbox_info = {"engine": rep.get("engine", engine), "enforced": bool(rep.get("enforced")),
                                **{k: rep[k] for k in ("abi", "rules", "network_isolated", "killed_leftovers",
                                                       "error", "errors") if k in rep}}
        finally:
            for fd in (rfd, wfd):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            shutil.rmtree(tmp, ignore_errors=True)
            for p in (report_path, own_settings):
                try:
                    p.unlink()
                except OSError:
                    pass

        raw, n1 = redact_secrets(raw, secrets)
        stderr, n2 = redact_secrets(stderr, secrets)
        store = ArtifactStore(req.run_dir)
        data = raw.encode("utf-8")
        for s in secrets:
            if s.encode("utf-8") in data:  # unreachable unless redaction is broken: never store it
                raise RuntimeError("secret still present after redaction; refusing to store the stream")
        raw_ref = store.put_bytes(data)
        res = result_from_stream(raw, backend=self.name, stderr=stderr, returncode=rc, timed_out=timed_out,
                                 duration_s=self._clock() - t0)
        if timed_out and idle_for is not None:
            res.error_detail = f"no output for {idle_for:.0f}s (stalled session)"
        res.raw_ref = raw_ref
        res.redacted = (n1 + n2) > 0
        res.sandbox = sandbox_info
        res.call_dir = str(tmp)
        if sandbox_info is not None and rc in (SB.EXIT_UNAVAILABLE, SB.EXIT_POLICY) and not sandbox_info["enforced"]:
            res.is_error, res.error_kind = True, "crash"
            res.error_detail = ("OS sandbox could not be applied: " +
                                str(sandbox_info.get("error") or sandbox_info.get("errors") or stderr[-300:]))[:500]
        return apply_output_schema(res, req.output_schema)

    def _fail(self, kind: str, detail: str, t0: float) -> LLMResult:
        return LLMResult(backend=self.name, is_error=True, error_kind=kind, error_detail=detail[:500],
                         cost_known=True, duration_s=round(self._clock() - t0, 3))


def _feed_stdin(proc: subprocess.Popen, data: bytes) -> None:
    try:
        assert proc.stdin is not None
        proc.stdin.write(data)
        proc.stdin.close()
    except (BrokenPipeError, OSError, ValueError):
        pass
