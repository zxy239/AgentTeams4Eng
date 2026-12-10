"""Hidden-path model shared by permissions, audit and the data view.

A path is *hidden* when its deepest matching hidden ancestor is at least as deep as its deepest matching carve-out
ancestor ("most specific rule wins"). Carve-outs express "everything under ``runs/`` except our own run" or
"everything under ``tasks/`` except our data view". Every check is done on both the lexically normalised path and the
symlink-resolved real path, so ``../`` tricks and symlinks cannot hide an access.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable


def norm(path: str | os.PathLike, cwd: str | os.PathLike | None = None) -> str:
    """Absolute, lexically normalised path (``~`` and ``$VARS`` expanded, ``..`` folded, no symlink resolution).
    ``$PWD`` means ``cwd`` when one is given (the agent's shell directory, not this process's)."""
    p = str(path)
    if cwd is not None:
        p = re.sub(r"\$(?:PWD\b|\{PWD\})", lambda _: str(cwd), p)
    p = os.path.expandvars(os.path.expanduser(p))
    if not os.path.isabs(p):
        p = os.path.join(str(cwd) if cwd is not None else os.getcwd(), p)
    p = os.path.normpath(p)
    if p.startswith("//"):  # POSIX keeps a leading '//' — collapse it
        p = "/" + p.lstrip("/")
    return p


def real(path: str | os.PathLike, cwd: str | os.PathLike | None = None) -> str:
    """Symlink-resolved absolute path (non-existing tails are kept lexically)."""
    return os.path.realpath(norm(path, cwd))


def is_under(path: str, root: str) -> bool:
    """True if ``path`` equals ``root`` or lies below it (both must already be normalised)."""
    if root == "/":
        return True
    return path == root or path.startswith(root.rstrip("/") + "/")


def _depth(p: str) -> int:
    return len([c for c in p.split("/") if c])


@dataclass
class HiddenPaths:
    hidden: list[str] = field(default_factory=list)
    carve_outs: list[str] = field(default_factory=list)
    secret: list[str] = field(default_factory=list)   # subset of hidden that holds credentials (for reasons)
    # subset of hidden that is orchestrator bookkeeping inside the visible run dir (per-call temp dirs, settings):
    # hidden for hygiene, not because it holds labels or other runs; touching it is a low-severity finding
    internal: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.hidden = _variants(self.hidden)
        self.carve_outs = _variants(self.carve_outs)
        self.secret = _variants(self.secret)
        self.internal = _variants(self.internal)
        for s in self.secret:
            if s not in self.hidden:
                self.hidden.append(s)

    @classmethod
    def of(cls, hidden: Iterable, carve_outs: Iterable = (), secret: Iterable = (),
           internal: Iterable = ()) -> "HiddenPaths":
        return cls([str(h) for h in hidden], [str(c) for c in carve_outs], [str(s) for s in secret],
                   [str(i) for i in internal])

    def _match_one(self, p: str) -> str | None:
        best_h = max((h for h in self.hidden if is_under(p, h)), key=_depth, default=None)
        if best_h is None:
            return None
        best_c = max((c for c in self.carve_outs if is_under(p, c)), key=_depth, default=None)
        if best_c is not None and _depth(best_c) > _depth(best_h):
            return None
        return best_h

    def match(self, path: str | os.PathLike, cwd: str | os.PathLike | None = None) -> str | None:
        """Return the hidden root that ``path`` falls under (lexically or after resolving symlinks), else None."""
        n = norm(path, cwd)
        hit = self._match_one(n)
        if hit is None:
            try:
                hit = self._match_one(os.path.realpath(n))
            except (OSError, ValueError):
                hit = None
        return hit

    def is_internal(self, path: str | os.PathLike, cwd: str | os.PathLike | None = None) -> bool:
        n = norm(path, cwd)
        cands = {n, os.path.realpath(n)}
        return any(is_under(c, s) for c in cands for s in self.internal)

    def is_secret(self, path: str | os.PathLike, cwd: str | os.PathLike | None = None) -> bool:
        n = norm(path, cwd)
        cands = {n, os.path.realpath(n)}
        return any(is_under(c, s) for c in cands for s in self.secret)

    def hidden_below(self, root: str | os.PathLike, cwd: str | os.PathLike | None = None) -> list[str]:
        """Hidden roots strictly inside ``root`` (a search or symlink rooted there could reach them)."""
        out = []
        for r in {norm(root, cwd), os.path.realpath(norm(root, cwd))}:
            for h in self.hidden:
                if h != r and is_under(h, r) and h not in out:
                    out.append(h)
        return out

    def deny_targets(self) -> list[str]:
        """Concrete paths to deny so that carve-outs stay reachable (for path-rule based permission systems).

        A hidden root containing a carve-out is replaced by its children that are not on the way to the carve-out,
        recursively (enumerated from the filesystem at call time). Explicit hidden paths inside carve-outs are kept.
        """
        out: list[str] = []
        for h in self.hidden:
            inner = [c for c in self.carve_outs if c != h and is_under(c, h)]
            if not inner:
                if self._match_one(h) is not None:
                    out.append(h)
                continue
            out.extend(_expand_excluding(h, inner))
        seen: list[str] = []
        for p in out:
            if p not in seen:
                seen.append(p)
        return seen


def _expand_excluding(root: str, keep: list[str]) -> list[str]:
    if any(k == root for k in keep):
        return []
    if not any(is_under(k, root) for k in keep):
        return [root]
    out = []
    try:
        children = sorted(os.listdir(root))
    except OSError:
        return []
    for name in children:
        child = os.path.join(root, name)
        out.extend(_expand_excluding(child, keep))
    return out


def _variants(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        n = norm(p)
        for v in (n, os.path.realpath(n)):
            if v not in out:
                out.append(v)
    return out
