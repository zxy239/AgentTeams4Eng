"""Candidate code workspace: one git repository per run, one worktree + branch + commit per candidate node.

Layout::

    runs/<id>/workspace/            main repository; branch ``main`` holds the seed program (one commit)
    runs/<id>/worktrees/<node_id>/  git worktree of branch ``node/<node_id>`` (the developer's working directory,
                                    and the working directory of the node's jobs)

Each implemented candidate is exactly ONE commit on its own branch, whose parent is the base commit (the first
parent node's commit, or the seed commit). Whatever the developer did (edits, its own commits), ``commit_node``
squashes it into that single commit.

Determinism and crash safety: author, committer and dates are fixed by the caller (the date comes from State), so the
same tree on the same base with the same message always yields the same sha. Re-running ``commit_node`` after a crash
therefore reproduces the identical commit, and every method here is idempotent. Git hooks, signing and the user's
system config are disabled for every command.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

MAIN_BRANCH = "main"
SMOKE_DIR = ".smoke"                     # the developer's smoke-test outputs (session $RSI_OUTPUTS); never committed
AUTHOR = ("rsi-orchestrator", "rsi@localhost")
_IGNORE_SEED = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")


NESTED_GIT_DIRS = (".candidate-git", ".git")   # git dirs an agent may create inside its worktree


class GitError(RuntimeError):
    pass


class Workspace:
    def __init__(self, root: str | os.PathLike, worktrees: str | os.PathLike, *, git: str = "git",
                 timeout_s: float = 120.0):
        self.root = Path(root)
        self.worktrees = Path(worktrees)
        self.git_bin = git
        self.timeout_s = timeout_s

    # -- plumbing ----------------------------------------------------------------------------------------------------
    def _env(self, date: float | None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
                    "GIT_AUTHOR_NAME": AUTHOR[0], "GIT_AUTHOR_EMAIL": AUTHOR[1],
                    "GIT_COMMITTER_NAME": AUTHOR[0], "GIT_COMMITTER_EMAIL": AUTHOR[1]})
        if date is not None:
            stamp = f"{int(date)} +0000"
            env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = stamp
        return env

    def git(self, *args: str, cwd: str | os.PathLike | None = None, date: float | None = None,
            check: bool = True) -> subprocess.CompletedProcess:
        cmd = [self.git_bin, "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
               "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false", *args]
        try:
            p = subprocess.run(cmd, cwd=str(cwd or self.root), env=self._env(date), capture_output=True, text=True,
                               timeout=self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise GitError(f"git {' '.join(args[:3])} failed: {e}") from e
        if check and p.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[:500]}")
        return p

    def head(self, cwd: str | os.PathLike | None = None) -> str | None:
        p = self.git("rev-parse", "--verify", "-q", "HEAD", cwd=cwd, check=False)
        return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None

    def has_commit(self, sha: str) -> bool:
        if not sha or not (self.root / ".git").exists():
            return False
        return self.git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0

    def resolve(self, ref: str) -> str:
        return self.git("rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()

    # -- repository --------------------------------------------------------------------------------------------------
    def init(self, seed_dir: str | os.PathLike, *, date: float) -> str:
        """Create the repository with the seed program as the single commit on ``main``. Idempotent; returns the
        seed commit sha."""
        self.root.mkdir(parents=True, exist_ok=True)
        self.worktrees.mkdir(parents=True, exist_ok=True)
        if not (self.root / ".git").exists():
            self.git("init", "-q")
            self.git("symbolic-ref", "HEAD", f"refs/heads/{MAIN_BRANCH}")
        sha = self.head()
        if sha is not None:
            return sha
        seed_dir = Path(seed_dir)
        if not seed_dir.is_dir():
            raise GitError(f"seed program directory {seed_dir} does not exist")
        for item in sorted(seed_dir.iterdir()):
            if item.name in (".git", "__pycache__"):
                continue
            dst = self.root / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True, ignore=_IGNORE_SEED)
            else:
                shutil.copy2(item, dst)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "seed program", date=date)
        sha = self.head()
        if sha is None:
            raise GitError("seed commit missing after commit")
        return sha

    # -- worktrees ---------------------------------------------------------------------------------------------------
    def worktree_path(self, node_id: str) -> Path:
        return self.worktrees / node_id

    @staticmethod
    def branch(node_id: str) -> str:
        return f"node/{node_id}"

    def ensure_worktree(self, node_id: str, ref: str) -> Path:
        """Worktree of ``node/<id>``; created at ``ref`` if missing or broken (an existing healthy worktree is kept
        as is — callers reset it explicitly when they need a clean state)."""
        path = self.worktree_path(node_id)
        if (path / ".git").is_file() and self.head(path) is not None:
            return path
        if path.exists():
            shutil.rmtree(path)
        self.git("worktree", "prune")
        self.git("worktree", "add", "-q", "-f", "-B", self.branch(node_id), str(path), ref)
        return path

    def reset(self, node_id: str, ref: str, files_from: str | None = None) -> Path:
        """Hard-reset the node's worktree (and branch) to ``ref`` and delete every untracked file. With ``files_from``
        the files are then those of that commit, uncommitted on top of ``ref`` (a repair starts from the code it fixes)."""
        path = self.ensure_worktree(node_id, ref)
        self.git("reset", "-q", "--hard", files_from or ref, cwd=path)
        self.git("clean", "-q", "-fdx", cwd=path)
        if files_from:
            self.git("reset", "-q", "--soft", ref, cwd=path)
        return path

    def tree(self, sha: str) -> str:
        return self.git("rev-parse", f"{sha}^{{tree}}").stdout.strip()

    def checkout(self, node_id: str, sha: str) -> Path:
        """Worktree whose HEAD is exactly ``sha`` (used as the working directory of the node's jobs)."""
        path = self.ensure_worktree(node_id, sha)
        if self.head(path) != sha:
            self.git("reset", "-q", "--hard", sha, cwd=path)
        return path

    def commit_node(self, node_id: str, base: str, message: str, *, date: float) -> str:
        """Squash everything in the worktree since ``base`` into one commit. Returns its sha, or ``base`` when the
        worktree has no change. Deterministic (same tree/base/message/date -> same sha), hence safe to re-run."""
        path = self.worktree_path(node_id)
        if not (path / ".git").is_file():
            raise GitError(f"worktree of {node_id} is missing")
        shutil.rmtree(path / SMOKE_DIR, ignore_errors=True)
        self.git("reset", "-q", "--soft", base, cwd=path)
        nested = self._nested_git_dirs(path)
        moved = []
        try:
            for d in nested:            # an embedded repo's .git: renamed for the add, so its files are plain files
                if d.name == ".git":
                    tmp = d.with_name(".git.rsi-nested")
                    d.rename(tmp)
                    moved.append((tmp, d))
            git_dirs = [t for t, _ in moved] + [d for d in nested if d.name != ".git"]
            self.git("add", "-A", "--", ".", *[f":(exclude,literal){d.relative_to(path)}" for d in git_dirs],
                     cwd=path)
        finally:
            for tmp, d in moved:
                tmp.rename(d)
        self._unstage_nested_repos(path)
        if self.git("diff", "--cached", "--quiet", cwd=path, check=False).returncode == 0:
            return base
        self.git("commit", "-q", "-m", message, cwd=path, date=date)
        sha = self.head(path)
        if sha is None:
            raise GitError(f"commit of {node_id} missing after commit")
        return sha

    @staticmethod
    def _nested_git_dirs(path: Path) -> list[Path]:
        """Git directories an agent made inside the worktree: nested ``.git``, ``.candidate-git``, or any dir holding
        HEAD and objects/ (not descended into)."""
        out = []
        for root, dirs, _ in os.walk(path):
            r = Path(root)
            for name in list(dirs):
                d = r / name
                if (r == path and name in (".git", SMOKE_DIR)) or d.is_symlink():
                    dirs.remove(name)
                    continue
                if name in NESTED_GIT_DIRS or ((d / "HEAD").is_file() and (d / "objects").is_dir()):
                    out.append(d)
                    dirs.remove(name)
        return sorted(out)

    def _unstage_nested_repos(self, path: Path) -> None:
        """Keep repositories an agent made inside its worktree out of the node's commit: embedded repos (gitlinks) and
        git directories under another name (``.candidate-git``, any dir holding HEAD and objects/). An agent that could not use the
        workspace's own git made one, and it was committed into every node branch."""
        out = self.git("ls-files", "-s", "-z", cwd=path).stdout
        drop = set()
        for rec in out.split("\0"):
            if not rec:
                continue
            meta, _, name = rec.partition("\t")
            parts = name.split("/")
            if meta.startswith("160000"):
                drop.add(name)
            else:
                for i, part in enumerate(parts[:-1]):
                    d = "/".join(parts[:i + 1])
                    if part in NESTED_GIT_DIRS or ((path / d / "HEAD").is_file() and (path / d / "objects").is_dir()):
                        drop.add(d)
                        break
        for d in sorted(drop):
            self.git("rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", d, cwd=path)

    def diff(self, base: str, commit: str, *, max_chars: int = 30000) -> str:
        text = self.git("diff", "--no-color", "--stat", "--patch", base, commit).stdout
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... (diff truncated at {max_chars} characters)\n"
        return text

    def show_stat(self, sha: str) -> str:
        return self.git("show", "--no-color", "--stat", "--format=%H%n%s", sha).stdout
