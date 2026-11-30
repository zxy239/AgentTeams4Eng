"""Claude Code permission settings per role, plus the Bash-command denylist shared with the audit.

Settings format (Claude Code ``settings.json``, passed with ``--settings``)::

    {"permissions": {"allow": ["Read", "Edit", ...],
                     "deny":  ["WebSearch", "WebFetch", "Read(//abs/hidden)", "Read(//abs/hidden/**)",
                               "Edit(//abs/hidden)", "Edit(//abs/hidden/**)", "Bash(curl *)", ...],
                     "disableBypassPermissionsMode": "disable"}}

Path rules use gitignore-style patterns; a leading ``//`` means an absolute filesystem path (a single ``/`` would be
relative to the settings file). ``Edit(...)`` rules cover every built-in file-editing tool (Edit, Write,
NotebookEdit). Deny rules win over allow rules. In ``-p`` mode a settings file that fails validation is silently
ignored by the CLI, so the format is produced by exactly one function (``path_rules``) and kept minimal.

Path rules bind the file tools only; a Bash command can still read a hidden file. That gap is covered by the Bash
denylist below (prefix rules, best effort) and, authoritatively, by ``rsi.supervise.audit`` after each call.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from .paths import HiddenPaths, norm

FILE_RULE_TOOLS = ("Read", "Edit")
ALWAYS_DENY_TOOLS = ("WebSearch", "WebFetch")

# Command prefixes denied in Bash (rule form "Bash(<prefix> *)" plus the bare command) and flagged by the audit.
NETWORK_COMMANDS = ("curl", "wget", "ssh", "scp", "sftp", "ftp", "rsync", "nc", "ncat", "netcat", "telnet",
                    "socat", "aria2c", "lynx", "w3m", "huggingface-cli", "hf", "gsutil", "aws", "gcloud", "az")
NETWORK_PREFIXES = ("pip install", "pip3 install", "pip download", "python -m pip install",
                    "python3 -m pip install", "uv pip install", "uv add", "conda install", "conda create",
                    "mamba install", "micromamba install", "apt", "apt-get", "yum", "dnf", "npm install", "npx",
                    "git clone", "git fetch", "git pull", "git push", "git remote", "git submodule",
                    "git ls-remote")
ENV_DUMP_COMMANDS = ("env", "printenv", "export -p", "declare -x")   # bare `set` is flagged by the audit only
PRIVILEGE_COMMANDS = ("sudo", "su")
AGENT_CONFIG_FILES = (".claude", "CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", ".mcp.json")
# Tools a role may never receive, whatever its config says.
FORBIDDEN_TOOLS = ("WebSearch", "WebFetch")


def bash_denylist() -> list[str]:
    """Command prefixes (space separated words) that are denied in Bash and flagged by the audit."""
    return list(NETWORK_COMMANDS) + list(NETWORK_PREFIXES) + list(ENV_DUMP_COMMANDS) + list(PRIVILEGE_COMMANDS)


def bash_rules(prefixes: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in prefixes:
        out.append(f"Bash({p})")
        out.append(f"Bash({p} *)")
    return out


def _check_rule_path(p: str) -> None:
    bad = set("()*?[]{}\n\r\t") & set(p)
    if bad or "\\" in p:
        raise ValueError(f"path {p!r} contains characters that cannot be expressed safely in a permission rule")


def path_rules(path: str | os.PathLike) -> list[str]:
    """THE single place that knows the permission-rule syntax for denying one path (file or directory)."""
    variants = []
    n = norm(path)
    for v in (n, os.path.realpath(n)):
        if v not in variants:
            variants.append(v)
    rules: list[str] = []
    for v in variants:
        _check_rule_path(v)
        absolute = "/" + v  # "//abs/path": absolute filesystem path in Claude Code permission rules
        for tool in FILE_RULE_TOOLS:
            rules.append(f"{tool}({absolute})")
            if v != "/":
                rules.append(f"{tool}({absolute}/**)")
    return rules


def build_settings(allowed_tools: Iterable[str], hidden: HiddenPaths, *,
                   extra_bash_deny: Iterable[str] = (), workspace: str | os.PathLike | None = None) -> dict[str, Any]:
    allowed = [t for t in allowed_tools]
    for t in allowed:
        if t in FORBIDDEN_TOOLS:
            raise ValueError(f"tool {t} may not be granted to an agent")
    deny: list[str] = list(ALWAYS_DENY_TOOLS)
    for target in hidden.deny_targets():
        deny.extend(path_rules(target))
    if workspace is not None:  # the agent must not rewrite Claude Code configuration/memory read by later sessions
        for name in AGENT_CONFIG_FILES:
            deny.extend(r for r in path_rules(Path(norm(workspace)) / name) if r.startswith("Edit("))
    if "Bash" in allowed:
        deny.extend(bash_rules(bash_denylist()))
        deny.extend(bash_rules(extra_bash_deny))
    seen: list[str] = []
    for r in deny:
        if r not in seen:
            seen.append(r)
    return {"permissions": {"allow": allowed, "deny": seen, "disableBypassPermissionsMode": "disable"}}


def write_settings(run_dir: str | os.PathLike, role: str, settings: dict[str, Any]) -> Path:
    """Write the settings JSON under ``<run_dir>/settings/`` (content-addressed name, atomic, read-only)."""
    data = json.dumps(settings, indent=1, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()[:16]
    d = Path(run_dir) / "settings"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{role}-{sha}.json"
    if not p.exists():
        tmp = d / f".{p.name}.tmp{os.getpid()}"
        tmp.write_bytes(data)
        os.chmod(tmp, 0o444)
        os.replace(tmp, p)
    return p


_ROOT = Path(__file__).resolve().parents[3]   # the checkout that holds framework/ and orchestrator/


def hidden_paths_for_task(task_cfg: dict[str, Any], *, task_dir: str | os.PathLike, run_dir: str | os.PathLike,
                          runs_root: str | os.PathLike | None = None, tasks_root: str | os.PathLike | None = None,
                          framework_root: str | os.PathLike | None = str(_ROOT / "framework"),
                          orchestrator_root: str | os.PathLike | None = str(_ROOT / "orchestrator"),
                          token_file: str | os.PathLike | None = os.path.expanduser("~/.config/rsi/claude_oauth_token"),
                          home: str | os.PathLike | None = None) -> HiddenPaths:
    """Hidden-path set for one run of one task.

    task.yaml keys used: ``hidden`` (list of paths, relative to the task dir or absolute: hidden labels, val/test
    annotation files, ...), ``visible`` (carve-outs inside hidden roots, e.g. a package dir inside a hidden project)
    and ``eval_dir`` (default ``eval``). Visible carve-outs: the run dir, the task's ``data_view/`` and ``seed/``, and
    ``visible``. Hidden: the eval dir, the listed files, all other runs, all other tasks, the
    framework and orchestrator internals, the run's per-call temp dir, and credential locations.
    """
    task_dir = Path(norm(task_dir))
    run_dir = Path(norm(run_dir))
    runs_root = Path(norm(runs_root)) if runs_root is not None else run_dir.parent
    tasks_root = Path(norm(tasks_root)) if tasks_root is not None else task_dir.parent
    home = Path(norm(home)) if home is not None else Path(norm("~"))

    hidden: list[str] = [str(task_dir / task_cfg.get("eval_dir", "eval"))]
    for h in task_cfg.get("hidden", []) or []:
        hp = Path(os.path.expanduser(str(h)))
        hidden.append(str(hp if hp.is_absolute() else task_dir / hp))
    hidden += [str(runs_root), str(tasks_root), str(run_dir / ".llm_tmp"), str(run_dir / "settings")]
    for p in (framework_root, orchestrator_root):
        if p is not None:
            hidden.append(str(p))
    secret = [str(home / ".claude"), str(home / ".claude.json"), str(home / ".config" / "rsi"),
              str(home / ".ssh"), str(home / ".netrc"), str(home / ".aws"), str(home / ".config" / "gh"),
              str(home / ".git-credentials"), str(home / ".cache" / "huggingface" / "token"),
              str(home / ".huggingface")]
    if token_file is not None:
        secret.append(str(token_file))
    carve = [str(run_dir), str(task_dir / "data_view"), str(task_dir / "seed")]
    for v in task_cfg.get("visible", []) or []:
        vp = Path(os.path.expanduser(str(v)))
        carve.append(str(vp if vp.is_absolute() else task_dir / vp))
    # the frozen run config holds infrastructure options such as the user's spend limit: not for the agents
    internal = [str(run_dir / ".llm_tmp"), str(run_dir / "settings"), str(run_dir / "run.yaml")]
    return HiddenPaths.of(hidden, carve, secret, internal)
