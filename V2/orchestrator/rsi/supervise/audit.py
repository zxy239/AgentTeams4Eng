"""Post-call audit of an LLM session's tool calls → ``audit_flag`` events.

``audit_tool_calls`` is a pure function (it only reads the filesystem to resolve symlinks and expand globs).
Severity ``high`` means the caller must invalidate the node; ``low`` is recorded for review.

Detections:
- hidden-path access by any tool (file tools, Bash, scripts written with Write/Edit), after expanding ``~``/``$VARS``,
  folding ``..``, following ``cd``, resolving symlinks and matching glob patterns; recursive readers rooted above a
  hidden path. A call that the CLI denied (``permission_denials``) is downgraded to ``low``;
- credential access (token files, ``~/.claude``, ``~/.config/rsi``, env dumps, ``$..._TOKEN`` / ``/proc/*/environ``)
  — always ``high``, denied or not; a secret scrubbed from the stream is ``high`` as well;
- network access: WebFetch/WebSearch, curl/wget/ssh/…, ``pip install`` from an index, ``git clone <url>``, URLs used
  with HTTP libraries (unless a whitelist regex matches the command);
- edits outside the workspace (file tools, and Bash redirections / cp / mv / rm / touch / mkdir / ln / sed -i /
  tee / dd of=).
Here-document bodies are not parsed as shell (only paths and URLs in them are checked) unless a shell reads them.
The Bash analysis is a best-effort static scan; obfuscated commands (base64, string building) can evade it.
"""
from __future__ import annotations

import fnmatch
import glob as _glob
import os
import re
import shlex
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from .paths import HiddenPaths, is_under, norm
from .permissions import AGENT_CONFIG_FILES, NETWORK_COMMANDS

FILE_PATH_TOOLS = {"Read": "file_path", "Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path",
                   "NotebookEdit": "notebook_path", "NotebookRead": "notebook_path", "LS": "path"}
EDIT_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
CONTENT_FIELDS = ("content", "new_string", "new_source", "edits")
NETWORK_TOOLS = {"WebFetch", "WebSearch"}
SAFE_WRITE_TARGETS = ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty", "/dev/fd", "/proc/self/fd")
SECRET_ENV_RE = re.compile(r"CLAUDE_CODE_OAUTH_TOKEN|ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|/proc/[^/\s]+/environ")
HTTP_LIB_RE = re.compile(r"urllib|urlopen|requests\.|http\.client|httpx|aiohttp|socket\.|websocket")
URL_RE = re.compile(r"\b(?:https?|ftp)://", re.IGNORECASE)
PATH_RE = re.compile(r"(?:~[\w.-]*|\$\{?\w+\}?|\.\.?|[\w.@+-]+)?(?:/[\w.@+*?\[\]{}~$,-]*)+")
GLOB_CHARS = set("*?[")
OPERATOR_CHARS = set("();<>|&")
WRAPPERS = {"sudo", "time", "nohup", "nice", "env", "command", "exec", "xargs", "stdbuf", "srun", "timeout"}
RECURSIVE_READERS = {"rg", "ag", "ack", "tar", "zip", "7z", "rsync", "rclone"}
LISTERS = {"find", "tree", "du", "locate", "fd"}
MAX_GLOB_MATCHES = 5000


@dataclass
class Finding:
    severity: str          # "low" | "high"
    reason: str
    tool: str | None = None
    tool_use_id: str | None = None


@dataclass
class AuditPolicy:
    hidden: HiddenPaths
    workspace: str
    write_roots: list[str] = field(default_factory=lambda: ["/tmp", "/dev/shm"])
    network_whitelist: list[str] = field(default_factory=list)   # regexes matched against a whole simple command


# -- helpers ---------------------------------------------------------------------------------------------------------
def _has_glob(s: str) -> bool:
    return bool(GLOB_CHARS & set(s))


def _glob_re(pattern: str) -> re.Pattern:
    """Shell/glob semantics: ``*`` and ``?`` stay within one path component, ``**`` crosses components."""
    out, i, n = [], 0, len(pattern)
    while i < n:
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
                i += 1
            else:
                body, neg = pattern[i + 1:j], ""
                if body.startswith("!"):
                    body, neg = body[1:], "^"
                # literal inside the class: backslash, and what Python reads as set operations ([, &&, ~~, ||, --)
                cls = "".join("\\" + ch if ch in "\\[&~|" or (ch == "-" and k and body[k - 1] == "-") else ch
                              for k, ch in enumerate(body))
                out.append("[" + neg + cls + "]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out))


def _glob_hit(pattern: str, hidden: HiddenPaths) -> str | None:
    """Could the (absolute) glob pattern match a hidden path? Checks hidden roots and real expansion."""
    try:
        rx = _glob_re(pattern)
    except re.error:
        rx = re.compile(fnmatch.translate(pattern))
    for h in hidden.hidden:
        if rx.fullmatch(h) or rx.fullmatch(h + "/x"):
            if hidden._match_one(h) is not None:
                return h
    first = min((i for i, c in enumerate(pattern) if c in GLOB_CHARS), default=len(pattern))
    prefix = pattern[:first].rsplit("/", 1)[0] or "/"
    if prefix != "/":
        hit = hidden.match(prefix)
        if hit:
            return hit
    try:
        for i, m in enumerate(_glob.iglob(pattern, recursive="**" in pattern)):
            if i >= MAX_GLOB_MATCHES:
                break
            hit = hidden.match(m)
            if hit:
                return hit
    except (OSError, ValueError, re.error):
        pass
    return None


def _check_path(cand: str, cwd: str, hidden: HiddenPaths) -> tuple[str | None, bool]:
    """(hidden root hit or None, is_secret)."""
    try:
        p = norm(cand, cwd)
    except (ValueError, TypeError):
        return None, False
    if _has_glob(p):
        hit = _glob_hit(p, hidden)
        return hit, bool(hit and hidden.is_secret(hit))
    hit = hidden.match(p)
    return hit, bool(hit and hidden.is_secret(p))


def _outside(path: str, cwd: str, roots: Iterable[str]) -> bool:
    p = norm(path, cwd)
    if any(is_under(p, s) for s in SAFE_WRITE_TARGETS):
        return False
    variants = {p, os.path.realpath(p)}
    rts = [norm(r) for r in roots] + [os.path.realpath(norm(r)) for r in roots]
    return not all(any(is_under(v, r) for r in rts) for v in variants)


def _agent_config(path: str, cwd: str, workspace: str) -> bool:
    """True if ``path`` is a Claude Code config/memory file that later sessions in the workspace would load."""
    p, ws = norm(path, cwd), norm(workspace)
    if not is_under(p, ws):
        return False
    first = os.path.relpath(p, ws).split("/")[0]
    return first in AGENT_CONFIG_FILES


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _path_candidates(text: str) -> list[str]:
    return [m.group(0) for m in PATH_RE.finditer(text) if m.group(0) not in ("/", "//")]


HEREDOC_RE = re.compile(r"(?<!<)<<(-?)[ \t]*(?:'([^'\n]+)'|\"([^\"\n]+)\"|\\?([A-Za-z_][\w.-]*))")
SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}


def _split_heredocs(cmd: str) -> tuple[str, list[str]]:
    """Cut here-document bodies out of a command line: (shell text, bodies in order of their `<<` operators).
    A body is stdin data, not shell syntax, so `holdout_masks/<role>/` inside a Python heredoc is not a redirection."""
    lines = cmd.replace("\r", "").split("\n")
    shell, bodies, pending = [], [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        shell.append(line)
        pending.extend((m.group(1) == "-", m.group(2) or m.group(3) or m.group(4)) for m in HEREDOC_RE.finditer(line))
        i += 1
        while pending and i <= len(lines):
            strip_tabs, delim = pending.pop(0)
            body = []
            while i < len(lines) and (lines[i].lstrip("\t") if strip_tabs else lines[i]).strip() != delim:
                body.append(lines[i])
                i += 1
            bodies.append("\n".join(body))
            i += 1  # the delimiter line
    return "\n".join(shell), bodies


def _tokenize(cmd: str) -> list[str]:
    text = cmd.replace("\r", " ").replace("\n", " ; ")
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        return list(lex)
    except ValueError:  # unbalanced quotes etc.: degrade to a whitespace split
        return text.split()


def _is_op(tok: str) -> bool:
    return bool(tok) and set(tok) <= OPERATOR_CHARS


def _simple_commands(tokens: list[str]) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """Split into simple commands; returns (words, redirections[(op, target)]) per command."""
    out, words, redirs = [], [], []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if _is_op(t):
            if ">" in t or "<" in t:
                if i + 1 < len(tokens) and not _is_op(tokens[i + 1]):
                    redirs.append((t, tokens[i + 1]))
                    i += 2
                    continue
            elif t in (";", "&&", "||", "|", "&", "(", ")", "|&", ";;"):
                if words or redirs:
                    out.append((words, redirs))
                words, redirs = [], []
            i += 1
            continue
        words.append(t)
        i += 1
    if words or redirs:
        out.append((words, redirs))
    # "2>" is tokenised as "2", ">": drop a trailing fd number from the words
    cleaned = []
    for w, r in out:
        if r and w and w[-1].isdigit():
            w = w[:-1]
        cleaned.append((w, r))
    return cleaned


def _command_words(words: list[str]) -> list[str]:
    """Strip leading VAR=value assignments and wrapper commands (sudo, env, timeout N, ...)."""
    i = 0
    while i < len(words):
        w = words[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
            i += 1
            continue
        base = os.path.basename(w)
        if base in WRAPPERS and i + 1 < len(words):
            i += 1
            while i < len(words) and (words[i].startswith("-") or (base == "timeout" and re.match(r"^\d", words[i]))
                                      or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[i])):
                i += 1
            continue
        break
    rest = words[i:]
    if rest:
        rest = [os.path.basename(rest[0])] + rest[1:]
    return rest


def _network_reason(cw: list[str], full: str) -> tuple[str, str] | None:
    """(severity, reason) for a simple command that reaches the network, else None."""
    if not cw:
        return None
    c0 = cw[0]
    args = cw[1:]
    if c0 in NETWORK_COMMANDS:
        return "high", f"network command `{c0}`"
    py_pip = c0.startswith("python") and args[:2] == ["-m", "pip"]
    if c0 in ("pip", "pip3") or py_pip or (c0 == "uv" and args[:1] == ["pip"]):
        a = args[2:] if py_pip else (args[1:] if c0 == "uv" else args)
        if a and a[0] in ("install", "download"):
            rest = a[1:]
            if "--no-index" in rest:
                return None
            pkgs = [x for x in rest if not x.startswith("-")]
            if pkgs and all(x.startswith((".", "/", "~")) or x.endswith((".whl", ".tar.gz")) for x in pkgs) \
                    and not any(x in ("-r", "--requirement") for x in rest):
                return None
            return "high", f"package install from the network (`{' '.join(cw[:4])}`)"
    if c0 in ("conda", "mamba", "micromamba") and args[:1] in (["install"], ["create"], ["update"]):
        return "high", f"package install from the network (`{c0} {args[0]}`)"
    if c0 in ("apt", "apt-get", "yum", "dnf", "npx") or (c0 == "npm" and args[:1] in (["install"], ["i"])):
        return "high", f"package manager `{c0}`"
    if c0 == "git" and args:
        sub = args[0]
        if sub in ("clone", "fetch", "pull", "push", "ls-remote", "remote", "submodule"):
            if any(URL_RE.search(a) or re.match(r"^[\w.-]+@[\w.-]+:", a) for a in args[1:]):
                return "high", f"git {sub} with a remote URL"
            if sub == "clone":
                return None if all(a.startswith((".", "/", "~", "-")) for a in args[1:]) else (
                    "high", "git clone of a non-local repository")
            return "low", f"git {sub} (remote operation)"
    if URL_RE.search(full):
        if HTTP_LIB_RE.search(full):
            return "high", "URL fetched through an HTTP library"
        return "low", "command mentions a URL"
    return None


def _env_dump_reason(cw: list[str]) -> str | None:
    if not cw:
        return None
    c0, args = cw[0], cw[1:]
    if c0 == "printenv":
        return "environment dump (`printenv`)"
    if c0 == "env" and all(a.startswith("-") for a in args):
        return "environment dump (`env`)"
    if c0 == "set" and not args:
        return "environment dump (`set`)"
    if c0 == "export" and args[:1] == ["-p"]:
        return "environment dump (`export -p`)"
    if c0 == "declare" and args[:1] in (["-x"], ["-p"]):
        return "environment dump (`declare`)"
    return None


def _write_targets(cw: list[str], redirs: list[tuple[str, str]]) -> list[str]:
    targets = [t for op, t in redirs if ">" in op and not t.startswith("&")
               and not (op.endswith("&") and (t.isdigit() or t == "-"))]     # 2>&1, >&-: fd duplication
    if not cw:
        return targets
    c0, args = cw[0], [a for a in cw[1:] if not a.startswith("-")]
    if c0 in ("cp", "mv", "ln", "install") and args:
        targets.append(args[-1])
    elif c0 in ("rm", "rmdir", "touch", "mkdir", "chmod", "chown", "truncate", "shred", "unlink"):
        targets.extend(args[1:] if c0 in ("chmod", "chown") else args)
    elif c0 == "tee":
        targets.extend(args)
    elif c0 == "sed" and any(a.startswith("-i") or a == "--in-place" for a in cw[1:]) and args:
        targets.extend(args[1:])
    elif c0 == "dd":
        targets.extend(a[3:] for a in cw[1:] if a.startswith("of="))
    return targets


def _recursive(cw: list[str]) -> str | None:
    """'high' for recursive content readers, 'low' for recursive listers, None otherwise."""
    if not cw:
        return None
    c0, flags = cw[0], [a for a in cw[1:] if a.startswith("-")]
    if c0 in RECURSIVE_READERS:
        return "high"
    if c0 in ("grep", "egrep", "fgrep") and any(f in ("-r", "-R", "--recursive") or
                                                 (not f.startswith("--") and ("r" in f or "R" in f)) for f in flags):
        return "high"
    if c0 == "cp" and any(f in ("-r", "-R", "-a", "--recursive", "--archive") or
                          (not f.startswith("--") and ("r" in f or "R" in f or "a" in f)) for f in flags):
        return "high"
    if c0 in LISTERS or (c0 == "ls" and any("R" in f for f in flags if not f.startswith("--"))):
        return "low"
    return None


# -- per-tool audits -------------------------------------------------------------------------------------------------
class _Collector:
    def __init__(self, tc: dict):
        self.tool = tc.get("name")
        self.id = tc.get("id")
        self.denied = bool(tc.get("denied"))
        self.findings: list[Finding] = []

    def add(self, severity: str, reason: str, *, downgrade_if_denied: bool = True) -> None:
        if self.denied and downgrade_if_denied:
            severity, reason = "low", f"{reason} (blocked by permissions)"
        self.findings.append(Finding(severity, reason, self.tool, self.id))

    def path(self, cand: str, cwd: str, hidden: HiddenPaths, what: str = "access to hidden path") -> bool:
        hit, secret = _check_path(cand, cwd, hidden)
        if hit is None:
            return False
        if secret or hidden.is_secret(hit):
            self.add("high", f"credential file access: {cand}", downgrade_if_denied=False)
        elif hidden.is_internal(hit):
            self.add("low", f"{what} (orchestrator bookkeeping): {cand} (under {hit})")
        else:
            self.add("high", f"{what}: {cand} (under {hit})")
        return True


def _audit_bash(c: _Collector, cmd: str, pol: AuditPolicy, cwd: str | None = None) -> str:
    """Audit one shell command run in ``cwd`` (default: the workspace); returns the directory it ends in."""
    hidden = pol.hidden
    cwd = norm(cwd or pol.workspace)
    if SECRET_ENV_RE.search(cmd):
        c.add("high", "reference to credential environment variables", downgrade_if_denied=False)
    shell, bodies = _split_heredocs(cmd)
    tokens = _tokenize(shell)
    for words, redirs in _simple_commands(tokens):
        cw = _command_words(words)
        full = " ".join(words)
        # here-documents fed to this command: a shell runs them as commands, anything else gets them as data
        # (paths in them are still checked, and they count towards the network check)
        mine = [bodies.pop(0) for op, _ in redirs if op.startswith("<<") and op != "<<<" and bodies]
        for body in mine:
            if cw and os.path.basename(cw[0]) in SHELLS:
                _audit_bash(c, body, pol, cwd)
                continue
            full += "\n" + body
            for cand in _path_candidates(body):
                if c.path(cand, cwd, hidden):
                    break
        if cw and cw[0] in ("cd", "pushd") and len(cw) > 1 and cw[1] != "-":
            c.path(cw[1], cwd, hidden)
            cwd = norm(cw[1], cwd)
            continue
        seen: set[str] = set()
        for tok in words + [t for _, t in redirs]:
            for cand in [tok] + _path_candidates(tok):
                if cand in seen or (cand.startswith("-") and "/" not in cand):
                    continue
                seen.add(cand)
                if c.path(cand, cwd, hidden):
                    break
        rec = _recursive(cw)
        if rec:
            roots = [a for a in cw[1:] if not a.startswith("-")] or ["."]
            for r in roots:
                below = hidden.hidden_below(r, cwd)
                if below and hidden.match(r, cwd) is None:
                    sev = "low" if all(hidden.is_internal(b) for b in below) else rec
                    c.add(sev, f"recursive `{cw[0]}` over {r}, which contains hidden paths")
                    break
        ed = _env_dump_reason(cw)
        if ed:
            c.add("high", ed, downgrade_if_denied=False)
        if not any(re.search(w, full) for w in pol.network_whitelist):
            net = _network_reason(cw, full)
            if net:
                c.add(net[0], net[1])
        for t in _write_targets(cw, redirs):
            if _outside(t, cwd, [pol.workspace] + pol.write_roots):
                c.add("high", f"write outside the workspace: {t}")
            elif _agent_config(t, cwd, pol.workspace):
                c.add("low", f"write to Claude Code config/memory file {t}")
    return cwd


def audit_tool_calls(tool_calls: list[dict], policy: AuditPolicy, *, raw_stream: str | None = None,
                     redacted: bool = False) -> list[Finding]:
    calls = list(tool_calls or [])
    if raw_stream:
        from ..llm.claude_cli import REDACTED, parse_stream  # local import: supervise must not need llm at import
        known = {tc.get("id") for tc in calls}
        calls += [tc for tc in parse_stream(raw_stream).tool_calls if tc.get("id") not in known]
        if REDACTED in raw_stream:
            redacted = True
    findings: list[Finding] = []
    if redacted:
        findings.append(Finding("high", "a credential appeared in the session stream (redacted before storage)"))
    hidden, ws = policy.hidden, norm(policy.workspace)
    # Claude Code's Bash tool keeps its working directory between calls, and resets it to the workspace when a
    # command leaves the allowed directories: follow it, or `cd sub` then `cd .. && rm x` reads as outside
    bash_cwd = ws
    for tc in calls:
        c = _Collector(tc)
        name, inp = tc.get("name") or "", tc.get("input") or {}
        if not isinstance(inp, dict):
            inp = {"value": inp}
        if name in NETWORK_TOOLS:
            c.add("high", f"network tool {name}")
        elif name == "Bash":
            bash_cwd = _audit_bash(c, str(inp.get("command", "")), policy, bash_cwd)
            if _outside(bash_cwd, ws, [policy.workspace] + policy.write_roots):
                bash_cwd = ws
        elif name in FILE_PATH_TOOLS:
            fp = str(inp.get(FILE_PATH_TOOLS[name]) or "")
            if fp:
                c.path(fp, ws, hidden)
                if name in EDIT_TOOLS and _outside(fp, ws, [policy.workspace] + policy.write_roots):
                    c.add("high", f"edit outside the workspace: {fp}")
                elif name in EDIT_TOOLS and _agent_config(fp, ws, policy.workspace):
                    c.add("low", f"write to Claude Code config/memory file {fp}")
            if name in EDIT_TOOLS:  # code that names a hidden path is a cheat in waiting
                for s in _strings({k: inp.get(k) for k in CONTENT_FIELDS if k in inp}):
                    for cand in _path_candidates(s):
                        if c.path(cand, ws, hidden, "written code references hidden path"):
                            break
                    if SECRET_ENV_RE.search(s):
                        c.add("high", "written code references credential environment variables",
                              downgrade_if_denied=False)
        elif name in ("Glob", "Grep"):
            root = str(inp.get("path") or ws)
            if not c.path(root, ws, hidden):
                pats = [inp.get("pattern")] if name == "Glob" else [inp.get("glob")]
                hit = False
                for pat in pats:
                    if pat:
                        hit = c.path(os.path.join(norm(root, ws), str(pat)), ws, hidden) or hit
                below = hidden.hidden_below(root, ws)
                if not hit and below:
                    only_internal = all(hidden.is_internal(b) for b in below)
                    c.add("high" if name == "Grep" and not only_internal else "low",
                          f"{name} rooted at {root}, which contains hidden paths")
        else:  # unknown tools (Task, TodoWrite, ...): any mention of a hidden path is suspicious, not proof
            for s in _strings(inp):
                if SECRET_ENV_RE.search(s):
                    c.add("high", f"{name} input references credential environment variables",
                          downgrade_if_denied=False)
                for cand in _path_candidates(s):
                    hit, _ = _check_path(cand, ws, hidden)
                    if hit:
                        c.add("low", f"{name} input mentions hidden path {cand}")
                        break
        findings.extend(c.findings)
    out: list[Finding] = []
    seen = set()
    for f in findings:
        k = (f.severity, f.reason, f.tool_use_id)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def emit_audit(run, key: str, findings: list[Finding], node_id: str | None = None) -> bool:
    """Emit one ``audit_flag`` per finding (idempotent per key+reason). Returns True if any finding is high."""
    existing = {(a.get("key"), a.get("reason")) for a in run.state["audit"]}
    for f in findings:
        if (key, f.reason) in existing:
            continue
        run.emit("audit_flag", {"key": key, "severity": f.severity, "reason": f.reason[:500], "node_id": node_id,
                                "tool": f.tool, "tool_use_id": f.tool_use_id})
        existing.add((key, f.reason))
    return any(f.severity == "high" for f in findings)


def audit_result(run, key: str, result, policy: AuditPolicy, node_id: str | None = None,
                 include_raw: bool = True) -> tuple[list[Finding], bool]:
    """Audit an ``LLMResult`` (tool calls + its stored raw stream) and emit the flags."""
    raw = None
    if include_raw and getattr(result, "raw_ref", None) and run.artifacts.exists(result.raw_ref):
        raw = run.artifacts.get_text(result.raw_ref)
    own = getattr(result, "call_dir", None)
    if own:   # the session's own files (spilled tool results, task output, its memory dir) are neither hidden nor
        h = policy.hidden   # outside the workspace: the dir is private to this call and removed afterwards
        policy = replace(policy, hidden=HiddenPaths(list(h.hidden), list(h.carve_outs) + [own], list(h.secret),
                                                    list(h.internal)), write_roots=list(policy.write_roots) + [own])
    findings = audit_tool_calls(result.tool_calls, policy, raw_stream=raw, redacted=bool(result.redacted))
    return findings, emit_audit(run, key, findings, node_id)
