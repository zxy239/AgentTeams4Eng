"""OS-level sandbox for agent-controlled processes (LLM CLI sessions and candidate code in jobs).

Permission rules (``permissions.py``) only bind the Claude Code file tools; a Bash command or a Python script run by
the agent or by candidate code executes as the same Unix user as everything else. This module closes that gap at the
OS level. ``wrap_command`` / ``argv_wrap`` return a command that runs ``rsi/supervise/sandbox_launch.py`` (a
self-contained, stdlib-only launcher that is also embedded in job scripts) with a policy; the launcher picks an
engine on the node where the command actually runs:

* ``bwrap`` (bubblewrap; needs unprivileged user namespaces);
* ``landlock`` (Linux Landlock LSM, ABI >= 1; no namespaces needed, e.g. Ubuntu 24.04 nodes where AppArmor
  forbids unprivileged user namespaces and bwrap is not installed).

The sandbox is fail-closed by default (``required=True``): when no engine works the command is not run (exit 97).
See ``sandbox_launch`` for the exact semantics of each engine and the path model (hidden / visible / writable, most
specific rule wins). Paths may use ``~`` and ``$VAR``: they are expanded by the launcher at run time on the target
node, so ``writable=["$RSI_OUTPUTS_DIR", "$RSI_WORKDIR"]`` works unchanged on every backend.

Preferred use for jobs: set ``JobSpec.candidate_command`` (+ ``JobSpec.sandbox``) and let ``render_script`` wrap
it; ``JobSpec.command`` then is the trusted phase (evaluator) that runs after the candidate, outside the sandbox.
A caller may also embed ``wrap_command(...)`` output in ``JobSpec.command`` itself: ``render_script`` notices the
``RSI_SANDBOX_LAUNCHER`` reference and ships the launcher with the script (so it also works on clusters without
the orchestrator).
"""
from __future__ import annotations

import functools
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import sandbox_launch as L
from .paths import HiddenPaths

LAUNCHER_PATH = str(Path(__file__).with_name("sandbox_launch.py"))
LAUNCHER_ENV = "RSI_SANDBOX_LAUNCHER"     # job scripts export the path of their embedded copy of the launcher
PYTHON_ENV = "RSI_SANDBOX_PYTHON"         # interpreter for the launcher (default: python3 on PATH)
DEFAULT_ENGINES = ("bwrap", "landlock")
EXIT_UNAVAILABLE = L.EXIT_UNAVAILABLE
EXIT_POLICY = L.EXIT_POLICY
DEFAULT_HIDDEN = L.DEFAULT_HIDDEN
_SHELL_WORD = re.compile(r"^[A-Za-z0-9_./~+@:=-]*(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?[A-Za-z0-9_./+@:=-]*)*$")


@dataclass
class SandboxInfo:
    enforced: bool                         # the command cannot run unsandboxed (fail-closed policy)
    tool: str = "none"                     # engine preference ("bwrap|landlock"), or the locally usable engine
    hidden: list[str] = field(default_factory=list)
    note: str = ""
    writable: list[str] = field(default_factory=list)
    gpu: bool = False
    network: bool = True
    policy: dict[str, Any] = field(default_factory=dict)


@functools.lru_cache(maxsize=1)
def probe_local() -> dict[str, Any]:
    """Which engines work on this host (cached for the process): {"bwrap": bool, "landlock_abi": int, ...}."""
    try:
        return L.probe()
    except Exception as e:  # never let a probe crash the caller
        return {"bwrap": False, "landlock_abi": 0, "error": f"{type(e).__name__}: {e}"}


def local_engine(engines: Iterable[str] = DEFAULT_ENGINES) -> str | None:
    """First engine in ``engines`` that is usable on this host, else None."""
    p = probe_local()
    for e in engines:
        if e == "bwrap" and p.get("bwrap"):
            return "bwrap"
        if e == "landlock" and int(p.get("landlock_abi") or 0) >= 1:
            return "landlock"
    return None


def available() -> bool:
    return local_engine() is not None


def _paths(items: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for p in items or ():
        s = str(p)
        if not s:
            continue
        if not (s.startswith("~") or s.startswith("$") or os.path.isabs(s)):
            s = os.path.abspath(s)
        if "\x00" in s:
            raise ValueError(f"bad sandbox path {s!r}")
        if s not in out:
            out.append(s)
    return out


def make_policy(*, hidden: Iterable[Any] | HiddenPaths, writable: Iterable[Any], gpu: bool = False,
                network: bool = True, visible: Iterable[Any] = (), keep_env: Iterable[str] = (),
                set_env: Mapping[str, str] | None = None, tmp_dir: str | None = None,
                engines: Iterable[str] = DEFAULT_ENGINES, required: bool = True,
                report: str | None = None) -> dict[str, Any]:
    """The JSON policy understood by ``sandbox_launch`` (``DEFAULT_HIDDEN`` is added by the launcher itself)."""
    vis = list(visible or ())
    if isinstance(hidden, HiddenPaths):
        vis += list(hidden.carve_outs)
        hid = list(hidden.hidden)
    else:
        hid = list(hidden or ())
    engines = [e for e in engines]
    for e in engines:
        if e not in L.ENGINES:
            raise ValueError(f"unknown sandbox engine {e!r}")
    for k, v in (set_env or {}).items():
        if L.secret_env_name(k):
            raise ValueError(f"set_env must not carry secrets ({k}); pass them through the environment + keep_env")
    pol: dict[str, Any] = {"v": L.VERSION, "hidden": _paths(hid), "visible": _paths(vis),
                           "writable": _paths(writable), "gpu": bool(gpu), "network": bool(network),
                           "keep_env": sorted(set(keep_env or ())), "set_env": dict(set_env or {}),
                           "engines": engines, "required": bool(required)}
    if tmp_dir:
        pol["tmp_dir"] = str(tmp_dir)
    if report:
        pol["report"] = str(report)
    return pol


def _word(s: str) -> str:
    """Shell word: ``$VAR`` references stay expandable (double quotes), everything else is single-quoted."""
    if "$" in s:
        if not _SHELL_WORD.match(s):
            raise ValueError(f"unsupported characters in {s!r}")
        return f'"{s}"'
    return shlex.quote(s)


def _info(pol: dict[str, Any], tool: str | None = None, note: str = "") -> SandboxInfo:
    engines = "|".join(pol["engines"])
    return SandboxInfo(enforced=bool(pol["required"]), tool=tool or engines, hidden=list(pol["hidden"]),
                       writable=list(pol["writable"]), gpu=pol["gpu"], network=pol["network"], policy=pol,
                       note=note or ("fail-closed" if pol["required"] else "best effort: may run unsandboxed"))


def wrap_command(cmd: str, *, hidden: list[str] | HiddenPaths, writable: list[str], gpu: bool = False,
                 network: bool = True, visible: Iterable[str] = (), keep_env: Iterable[str] = (),
                 set_env: Mapping[str, str] | None = None, tmp_dir: str | None = None,
                 engines: Iterable[str] = DEFAULT_ENGINES, required: bool = True, report: str | None = None,
                 python: str | None = None, launcher: str | None = None) -> tuple[str, SandboxInfo]:
    """Return (shell command, info). ``cmd`` is a bash string; the result is a POSIX-shell string that runs it with
    every path in ``hidden`` unreadable, only ``writable`` paths (+ ``tmp_dir``) writable, and the environment
    scrubbed of secrets except ``keep_env``.

    ``hidden`` may be a ``HiddenPaths`` (its carve-outs become ``visible``). ``network=False`` isolates the network
    (bwrap: new net namespace; Landlock ABI >= 4: TCP bind/connect denied). ``python`` / ``launcher`` default to
    ``${RSI_SANDBOX_PYTHON:-python3}`` and ``${RSI_SANDBOX_LAUNCHER:-<this checkout's launcher>}``.
    """
    pol = make_policy(hidden=hidden, writable=writable, gpu=gpu, network=network, visible=visible,
                      keep_env=keep_env, set_env=set_env, tmp_dir=tmp_dir, engines=engines, required=required,
                      report=report)
    py = _word(python) if python else f'"${{{PYTHON_ENV}:-python3}}"'
    la = _word(launcher) if launcher else f'"${{{LAUNCHER_ENV}:-{LAUNCHER_PATH}}}"'
    if not launcher and not _SHELL_WORD.match(LAUNCHER_PATH):
        raise ValueError(f"launcher path {LAUNCHER_PATH!r} needs quoting; pass launcher=")
    line = " ".join([py, la, "--policy-b64", shlex.quote(L.encode_policy(pol)), "--", "bash", "-c",
                     shlex.quote(cmd)])
    return line, _info(pol)


def argv_wrap(argv: list[str], *, hidden: list[str] | HiddenPaths, writable: list[str], gpu: bool = False,
              network: bool = True, visible: Iterable[str] = (), keep_env: Iterable[str] = (),
              set_env: Mapping[str, str] | None = None, tmp_dir: str | None = None,
              engines: Iterable[str] = DEFAULT_ENGINES, required: bool = True, report: str | None = None,
              python: str | None = None) -> tuple[list[str], SandboxInfo]:
    """argv variant of ``wrap_command`` for local subprocess calls (no shell involved; absolute launcher path).

    ``info.tool`` is the engine that will be used on this host (local probe), ``"none"`` if none is usable.
    """
    pol = make_policy(hidden=hidden, writable=writable, gpu=gpu, network=network, visible=visible,
                      keep_env=keep_env, set_env=set_env, tmp_dir=tmp_dir, engines=engines, required=required,
                      report=report)
    eng = local_engine(pol["engines"])
    out = [python or sys.executable, LAUNCHER_PATH, "--policy-b64", L.encode_policy(pol), "--", *argv]
    note = "" if eng else "no sandbox engine usable on this host" + (" (the command will refuse to run)"
                                                                      if required else " (runs unsandboxed)")
    info = _info(pol, tool=eng or "none", note=note)
    info.enforced = bool(required) or eng is not None
    return out, info


def launcher_source() -> str:
    return Path(LAUNCHER_PATH).read_text()


def read_report(path: str | os.PathLike) -> dict[str, Any] | None:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def selftest(timeout: float = 30.0) -> dict[str, Any]:
    """Run the launcher's probe in a subprocess (used by diagnostics; does not touch the cache)."""
    r = subprocess.run([sys.executable, LAUNCHER_PATH, "--probe"], capture_output=True, text=True, timeout=timeout)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": r.stderr.strip()[-300:]}
