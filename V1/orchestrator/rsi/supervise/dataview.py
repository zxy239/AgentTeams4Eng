"""Agent-visible data view: a directory of symlinks built from a declarative spec.

Spec (e.g. from task.yaml ``data_view:``)::

    - {src: /data/dowser/train/images, dest: train/images}      # literal path → one link named dest
    - {src: "/data/dowser/train/*.json", dest: train/ann/}      # glob → dest is a directory of links (by basename)
    - {src: /data/dowser/extra, dest: extra, optional: true}    # missing source tolerated

Guarantees: every source (and every symlink found inside a source directory) is resolved and refused if it lies
under a hidden path or if a source directory contains a hidden path; the whole plan is validated before the
filesystem is touched; rebuilding is idempotent (unchanged links are kept, changed ones replaced atomically, links no
longer in the spec pruned); the result is verified by walking the view and resolving every entry.
"""
from __future__ import annotations

import glob as _glob
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .paths import HiddenPaths, norm


class DataViewError(ValueError):
    pass


@dataclass
class ViewEntry:
    src: str
    dest: str
    optional: bool = False


@dataclass
class ViewReport:
    links: dict[str, str] = field(default_factory=dict)     # dest (relative) → resolved target
    created: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def _entries(spec: Iterable[Any]) -> list[ViewEntry]:
    out = []
    for e in spec:
        if isinstance(e, ViewEntry):
            out.append(e)
        elif isinstance(e, dict):
            unknown = set(e) - {"src", "dest", "optional"}
            if unknown or "src" not in e or "dest" not in e:
                raise DataViewError(f"bad data view entry {e}")
            out.append(ViewEntry(str(e["src"]), str(e["dest"]), bool(e.get("optional", False))))
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            out.append(ViewEntry(str(e[0]), str(e[1])))
        else:
            raise DataViewError(f"bad data view entry {e!r}")
    return out


def _check_dest(dest: str) -> str:
    d = dest.rstrip("/")
    if not d or os.path.isabs(d) or any(part in ("..", ".") for part in d.split("/")) or "\x00" in d:
        raise DataViewError(f"data view destination {dest!r} must be a plain relative path")
    return os.path.normpath(d)


def _check_source(src: str, hidden: HiddenPaths) -> str:
    target = os.path.realpath(src)
    for p in (src, target):
        hit = hidden.match(p)
        if hit:
            raise DataViewError(f"refusing data view source {src}: under hidden path {hit}")
    if os.path.isdir(target):
        below = hidden.hidden_below(target)
        if below:
            raise DataViewError(f"refusing data view source {src}: directory contains hidden path {below[0]}")
        for root, dirs, files in os.walk(target, followlinks=False):
            for name in dirs + files:
                p = os.path.join(root, name)
                if os.path.islink(p):
                    r = os.path.realpath(p)
                    if hidden.match(r) or (os.path.isdir(r) and hidden.hidden_below(r)):
                        raise DataViewError(f"refusing data view source {src}: symlink {p} reaches hidden data")
    return target


def plan_data_view(spec: Iterable[Any], hidden: HiddenPaths, *, base_dir: str | os.PathLike | None = None
                   ) -> dict[str, str]:
    """Validate the spec and return {dest: resolved target} without touching the filesystem."""
    plan: dict[str, str] = {}
    for e in _entries(spec):
        pattern = os.path.expanduser(e.src)
        if not os.path.isabs(pattern):
            if base_dir is None:
                raise DataViewError(f"relative source {e.src} needs base_dir")
            pattern = os.path.join(str(base_dir), pattern)
        pattern = norm(pattern)
        is_glob = bool(set("*?[") & set(pattern))
        matches = sorted(_glob.glob(pattern, recursive=True)) if is_glob else (
            [pattern] if os.path.lexists(pattern) else [])
        if not matches:
            if e.optional:
                continue
            raise DataViewError(f"data view source {e.src} matches nothing")
        dest = _check_dest(e.dest)
        pairs = [(os.path.join(dest, os.path.basename(m)), m) for m in matches] if (
            is_glob or e.dest.endswith("/")) else [(dest, matches[0])]
        for d, m in pairs:
            target = _check_source(m, hidden)
            if d in plan and plan[d] != target:
                raise DataViewError(f"data view destination {d} is mapped twice")
            plan[d] = target
    dests = sorted(plan)
    for a in dests:  # a link may not sit inside another link's path
        for b in dests:
            if a != b and b.startswith(a + "/"):
                raise DataViewError(f"data view destination {b} is inside link {a}")
    return plan


def build_data_view(view_dir: str | os.PathLike, spec: Iterable[Any], hidden: HiddenPaths, *,
                    base_dir: str | os.PathLike | None = None, prune: bool = True) -> ViewReport:
    view = Path(norm(view_dir))
    if hidden.match(view):
        raise DataViewError(f"data view dir {view} itself is hidden")
    plan = plan_data_view(spec, hidden, base_dir=base_dir)
    view.mkdir(parents=True, exist_ok=True)
    rep = ViewReport(links=dict(plan))
    for dest, target in sorted(plan.items()):
        p = view / dest
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink():
            if os.readlink(p) == target:
                rep.unchanged.append(dest)
                continue
            tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
            if tmp.is_symlink():
                tmp.unlink()
            os.symlink(target, tmp)
            os.replace(tmp, p)
            rep.replaced.append(dest)
        elif p.exists():
            raise DataViewError(f"{p} exists and is not a symlink; refusing to overwrite it")
        else:
            os.symlink(target, p)
            rep.created.append(dest)
    if prune:
        keep_dirs = {str(Path(d).parent) for d in plan}
        keep_dirs = {k for d in keep_dirs for k in _ancestors(d)}
        for root, dirs, files in os.walk(view, topdown=False, followlinks=False):
            rel_root = os.path.relpath(root, view)
            for name in dirs + files:
                rel = os.path.normpath(os.path.join(rel_root, name))
                p = Path(root) / name
                if p.is_symlink():
                    if rel not in plan:
                        p.unlink()
                        rep.removed.append(rel)
                elif p.is_dir():
                    if rel not in keep_dirs and not any(os.scandir(p)):
                        p.rmdir()
                else:
                    raise DataViewError(f"unexpected regular file in data view: {p}")
    problems = verify_data_view(view, hidden)
    if problems:
        raise DataViewError("data view exposes hidden data: " + "; ".join(problems[:5]))
    return rep


def _ancestors(rel: str) -> set[str]:
    out, cur = set(), rel
    while cur and cur != ".":
        out.add(cur)
        cur = os.path.dirname(cur)
    return out


def verify_data_view(view_dir: str | os.PathLike, hidden: HiddenPaths, *, deep: bool = True) -> list[str]:
    """Resolve every entry reachable through the view (following symlinks) and report hidden ones."""
    problems: list[str] = []
    visited: set[str] = set()
    view = norm(view_dir)
    for root, dirs, files in os.walk(view, followlinks=deep):
        real_root = os.path.realpath(root)
        if real_root in visited:
            dirs[:] = []
            continue
        visited.add(real_root)
        for name in dirs + files:
            p = os.path.join(root, name)
            r = os.path.realpath(p)
            hit = hidden.match(p) or hidden.match(r)
            if hit:
                problems.append(f"{p} -> {r} (hidden: {hit})")
            elif os.path.isdir(r) and hidden.hidden_below(r):
                problems.append(f"{p} -> {r} contains hidden path {hidden.hidden_below(r)[0]}")
            if os.path.islink(p) and not os.path.exists(p):
                problems.append(f"{p} is a dangling symlink")
    return problems
