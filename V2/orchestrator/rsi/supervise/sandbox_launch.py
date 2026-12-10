#!/usr/bin/env python3
"""RSI sandbox launcher: put a command into an OS-level sandbox, run it, clean up after it.

This file is self-contained (standard library only, Python >= 3.6) because it is also embedded verbatim into job
scripts that run on clusters without the orchestrator (older Python, other CPU architectures).
``rsi.supervise.sandbox`` builds the command lines; this module does the enforcement at run time, on the node that
runs the command::

    python3 sandbox_launch.py --policy-b64 <base64(json)> -- <argv...>
    python3 sandbox_launch.py --probe          # JSON: which engines work on this node

Policy (JSON object; every key optional)::

    {"v": 1, "hidden": [paths], "visible": [paths], "writable": [paths], "gpu": false, "network": true,
     "keep_env": [names], "set_env": {name: value}, "tmp_dir": path|null, "engines": ["bwrap", "landlock"],
     "required": true, "report": path|null}

Paths may contain ``~`` and ``$VAR``; they are expanded here at run time (so ``$RSI_OUTPUTS_DIR`` or ``~/.ssh`` mean
the right thing on every cluster), then symlink-resolved. The environment may add colon-separated paths through
``RSI_SANDBOX_HIDDEN`` / ``RSI_SANDBOX_VISIBLE`` / ``RSI_SANDBOX_WRITABLE`` (set by trusted job-script preambles).

Path model (most specific rule wins; at the same path hidden > writable > visible): everything is readable and
nothing is writable, except that ``hidden`` paths are unreadable, ``visible`` paths re-expose a sub-path of a hidden
one read-only, and ``writable`` paths are readable and writable (also inside hidden ones). ``DEFAULT_HIDDEN``
(credentials, /tmp, /run/user) is always added. Missing hidden/visible paths are skipped; missing writable dirs are
created.

Engines (the first usable one in ``engines`` wins; with ``required`` and none usable the command is NOT run, exit 97):

* ``bwrap`` (bubblewrap, needs unprivileged user namespaces): read-only bind of ``/``, tmpfs over hidden dirs
  (re-mounted read-only), ``/dev/null`` over hidden files, binds for visible/writable paths, private ``/tmp``,
  ``/dev/shm``, ``/proc``, a minimal ``/dev`` (+ ``/dev/nvidia*`` when ``gpu``), new PID/IPC/UTS(/net when
  ``network`` is false) namespaces, ``--die-with-parent``, ``--new-session``.
* ``landlock`` (Linux >= 5.13 Landlock LSM, no namespaces needed): an allowlist of directory trees. Read/execute is
  granted on the complement of the hidden set (directories on the way to a hidden path are expanded into their
  children), full access on writable paths, ``/proc`` and a few device files (+ ``/dev/nvidia*`` when ``gpu``). With
  ``network`` false and Landlock ABI >= 4, TCP bind/connect are denied. Landlock also stops ptrace/procfs access to
  processes outside the sandbox. It does not restrict metadata (stat/chmod/utime) and cannot remap paths.

In both cases the launcher stays outside the sandbox as a small supervisor: it is a child subreaper, forwards
SIGTERM/SIGINT/SIGHUP to the sandboxed process and, once that exits, kills every remaining descendant (daemons
included), so nothing the sandboxed code started survives it. The environment is scrubbed of secret-looking
variables (``secret_env_name``) except ``keep_env``; ``set_env`` is applied last.

Exit status: the sandboxed command's status (128+signal when killed), 97 when no engine could be applied (fail
closed), 96 for an invalid policy.
"""
import base64
import ctypes
import errno
import glob
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

VERSION = 1
EXIT_UNAVAILABLE = 97
EXIT_POLICY = 96
ENGINES = ("bwrap", "landlock")
KIND_RANK = {"ro": 1, "rw": 2, "hidden": 3}   # precedence of rules on the same path
PERM = {"hidden": 0, "ro": 1, "rw": 2}        # how much a kind allows

# Always hidden (expanded at run time on the node). Credentials and agent configuration first.
DEFAULT_HIDDEN = (
    "~/.ssh", "~/.claude", "~/.claude.json", "~/.config/rsi", "~/.config/gh", "~/.config/gcloud", "~/.netrc",
    "~/.aws", "~/.azure", "~/.git-credentials", "~/.gnupg", "~/.docker", "~/.kaggle", "~/.huggingface",
    "~/.cache/huggingface/token", "~/.cache/huggingface/stored_tokens", "~/.config/wandb", "~/.pypirc", "~/.Xauthority",
    "/tmp", "/var/tmp", "/run/user",
)
# Scratch dirs that stay writable (private tmpfs) under bwrap instead of being remounted read-only.
SCRATCH_DIRS = ("/tmp", "/var/tmp")
# Device files every sandboxed process may read and write.
DEV_RW = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/ptmx")
DEV_RW_DIRS = ("/dev/pts", "/dev/shm")
GPU_DEV_GLOBS = ("/dev/nvidia*", "/dev/nvidia-caps", "/dev/dri")

SECRET_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE", "AWS_", "AZURE_", "GOOGLE_", "GCLOUD", "GCP_", "GH_", "GITHUB_",
                       "GITLAB_", "WANDB_", "OPENAI", "KAGGLE_", "SSH_", "GPG_", "KRB5", "DBUS_", "XAUTHORITY",
                       "MLFLOW_TRACKING_", "COMET_", "NEPTUNE_", "HUGGING_FACE_HUB_TOKEN")
SECRET_ENV_RE = re.compile(r"TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|AUTH(?!OR)"
                           r"|COOKIE|_KEY$", re.IGNORECASE)


class PolicyError(ValueError):
    pass


class EngineError(RuntimeError):
    pass


# -- paths -------------------------------------------------------------------------------------------------------------
def secret_env_name(name):
    """True for environment variable names that may hold credentials (removed unless explicitly kept)."""
    return name.upper().startswith(SECRET_ENV_PREFIXES) or bool(SECRET_ENV_RE.search(name))


def expand(path, env=None):
    """``~`` / ``$VAR`` expansion with ``env``, then absolute + normalised. Raises PolicyError if not absolute."""
    env = os.environ if env is None else env
    p = str(path)
    if p.startswith("~"):
        home = env.get("HOME") or os.path.expanduser("~")
        p = home + p[1:] if (len(p) == 1 or p[1] == "/") else os.path.expanduser(p)

    def var(m):
        name = m.group(1) or m.group(2)
        if name not in env:
            raise PolicyError("path {!r} uses unset variable ${}".format(path, name))
        return env[name]
    p = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", var, p)
    if not os.path.isabs(p):
        raise PolicyError("sandbox path {!r} is not absolute".format(path))
    p = os.path.normpath(p)
    if p.startswith("//"):
        p = "/" + p.lstrip("/")
    return p


def is_under(path, root):
    if root == "/":
        return True
    return path == root or path.startswith(root.rstrip("/") + "/")


def depth(p):
    return len([c for c in p.split("/") if c])


def build_rules(policy, env=None, make_dirs=True):
    """Policy -> ({realpath: kind}, notes). kind in hidden / ro / rw; ``/`` is ro unless a rule says otherwise."""
    env = os.environ if env is None else env
    notes = {"missing_hidden": [], "missing_visible": [], "created": []}
    rules = {"/": "ro"}

    def add(p, kind):
        if p == "/" and kind != "ro":
            raise PolicyError("/ cannot be {}".format("hidden" if kind == "hidden" else "writable"))
        cur = rules.get(p)
        if cur is None or KIND_RANK[kind] > KIND_RANK[cur]:
            rules[p] = kind

    def from_env(name):
        return [x for x in env.get(name, "").split(":") if x.strip()]

    hidden = list(DEFAULT_HIDDEN) + list(policy.get("hidden") or []) + from_env("RSI_SANDBOX_HIDDEN")
    visible = list(policy.get("visible") or []) + from_env("RSI_SANDBOX_VISIBLE")
    writable = list(policy.get("writable") or []) + from_env("RSI_SANDBOX_WRITABLE")
    if policy.get("tmp_dir"):
        writable.append(policy["tmp_dir"])
    for w in writable:
        p = expand(w, env)
        if not os.path.lexists(p):
            if not make_dirs:
                raise PolicyError("writable path {} does not exist".format(p))
            try:
                os.makedirs(p, exist_ok=True)
                notes["created"].append(p)
            except OSError as e:
                raise PolicyError("cannot create writable dir {}: {}".format(p, e.strerror))
        add(os.path.realpath(p), "rw")
    for v in visible:
        p = expand(v, env)
        if not os.path.lexists(p):
            notes["missing_visible"].append(p)
            continue
        add(os.path.realpath(p), "ro")
    for h in hidden:
        p = expand(h, env)
        if not os.path.lexists(p):
            notes["missing_hidden"].append(p)
            continue
        add(os.path.realpath(p), "hidden")
    return rules, notes


def inherited_kind(rules, path):
    """Kind of the deepest rule strictly above ``path``."""
    best, best_d = "ro", -1
    for r, k in rules.items():
        if r != path and is_under(path, r) and depth(r) > best_d:
            best, best_d = k, depth(r)
    return best


def effective_kind(rules, path):
    return rules[path] if path in rules else inherited_kind(rules, path)


# -- bwrap -------------------------------------------------------------------------------------------------------------
def find_bwrap():
    for p in (os.environ.get("RSI_BWRAP"), shutil.which("bwrap"), "/usr/bin/bwrap"):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def bwrap_args(rules, gpu=False, network=True, cwd="/", isdir=os.path.isdir, gpu_devices=None):
    """bwrap option list (without the bwrap binary and the command) for a rule set."""
    args = ["--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--unshare-cgroup-try"]
    if not network:
        args.append("--unshare-net")
    args += ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm"]
    if gpu:
        for d in (gpu_devices if gpu_devices is not None else gpu_device_paths()):
            args += ["--dev-bind", d, d]
    remount = []
    for p in sorted((r for r in rules if r != "/"), key=lambda r: (depth(r), r)):
        kind, parent = rules[p], inherited_kind(rules, p)
        if kind == parent:
            continue  # same treatment as the enclosing rule
        if p == "/proc" or p == "/dev" or is_under(p, "/proc") or is_under(p, "/dev"):
            continue  # replaced by fresh instances above
        if kind == "hidden":
            if isdir(p):
                args += ["--tmpfs", p]
                if p not in SCRATCH_DIRS:
                    remount.append(p)
            else:
                args += ["--ro-bind", "/dev/null", p]
        elif kind == "ro":
            args += ["--ro-bind", p, p]
        else:
            args += ["--bind", p, p]
    for p in remount:  # after all binds below them were made
        args += ["--remount-ro", p]
    args += ["--chdir", cwd]
    return args


def gpu_device_paths():
    out = []
    for g in GPU_DEV_GLOBS:
        for p in sorted(glob.glob(g)):
            if p not in out and os.path.exists(p):
                out.append(p)
    return out


def bwrap_usable(bwrap):
    try:
        r = subprocess.run([bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid",
                            "--die-with-parent", "true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, timeout=30)
        return r.returncode == 0, r.stderr.decode("utf-8", "replace").strip()[-300:]
    except (OSError, subprocess.SubprocessError) as e:
        return False, "{}: {}".format(type(e).__name__, e)


# -- landlock ----------------------------------------------------------------------------------------------------------
SYS_LANDLOCK_CREATE_RULESET, SYS_LANDLOCK_ADD_RULE, SYS_LANDLOCK_RESTRICT_SELF = 444, 445, 446  # all arches
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
PR_SET_PDEATHSIG, PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS = 1, 36, 38
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
FS_REFER, FS_TRUNCATE = 1 << 13, 1 << 14
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1
FS_RO = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR


def fs_rights(abi):
    """All filesystem rights we handle for a Landlock ABI (IOCTL_DEV, ABI 5, is deliberately not handled)."""
    r = (1 << 13) - 1
    if abi >= 2:
        r |= FS_REFER
    if abi >= 3:
        r |= FS_TRUNCATE
    return r


def file_rights(abi):
    r = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE
    if abi >= 3:
        r |= FS_TRUNCATE
    return r


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return libc


def landlock_abi():
    try:
        libc = _libc()
        r = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0),
                         ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION))
        return int(r) if r > 0 else 0
    except (OSError, AttributeError):
        return 0


def landlock_grants(rules, listdir=os.listdir, lstat=os.lstat):
    """Rules -> [(path, 'ro'|'rw', is_dir)]: the allowlist that realises the rules with additive Landlock grants.

    A directory is granted whole when no hidden rule lies below it; otherwise it is expanded into its children
    (plus the next component of every rule below it, so unlistable directories still reach their rules). Symlinks
    are never granted: Landlock checks the resolved target, which is judged on its own path.
    """
    grants = []

    def walk(d, kind):
        below = [r for r in rules if r != d and is_under(r, d)]
        if kind != "hidden" and all(PERM[rules[r]] >= PERM[kind] for r in below):
            grants.append((d, kind, True))  # nothing below is more restricted: grant whole, add the wider ones
            for r in below:
                if PERM[rules[r]] > PERM[kind] and inherited_kind(rules, r) == kind:  # topmost wider rules
                    st = _lstat(lstat, r)
                    if st is None or stat.S_ISLNK(st.st_mode):
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        walk(r, rules[r])
                    else:
                        grants.append((r, rules[r], False))
            return
        if kind == "hidden" and not any(PERM[rules[r]] > 0 for r in below):
            return
        names = set()
        try:
            names.update(listdir(d))
        except OSError:
            pass
        base = d.rstrip("/")
        for r in below:
            names.add(r[len(base) + 1:].split("/")[0])
        for n in sorted(names):
            c = base + "/" + n
            ck = rules.get(c, kind)
            st = _lstat(lstat, c)
            if st is None or stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                walk(c, ck)
            elif ck != "hidden":
                grants.append((c, ck, False))

    walk("/", rules.get("/", "ro"))
    return grants


def _lstat(lstat, p):
    try:
        return lstat(p)
    except OSError:
        return None


def landlock_apply(rules, abi, gpu=False, network=True):
    """Restrict the calling process (irreversible). Returns a summary dict. Raises EngineError."""
    libc = _libc()
    handled = fs_rights(abi)
    frights = file_rights(abi)
    grants = landlock_grants(rules)
    for p in DEV_RW:
        if os.path.exists(p):
            grants.append((p, "rw", False))
    for p in DEV_RW_DIRS:
        if os.path.isdir(p):
            grants.append((p, "rw", True))
    # procfs writes are needed by ordinary programs (CUDA names its threads via /proc/self/task/*/comm and fails
    # with error 304 otherwise); other processes' entries stay protected by Landlock's ptrace restrictions.
    if os.path.isdir("/proc"):
        grants.append(("/proc", "rw", True))
    if gpu:
        for p in gpu_device_paths():
            grants.append((p, "rw", os.path.isdir(p)))
    attr = _RulesetAttr(handled, 0)
    size = 8
    net_isolated = False
    if not network and abi >= 4:
        attr.handled_access_net = NET_BIND_TCP | NET_CONNECT_TCP
        size = 16
        net_isolated = True
    rfd = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if rfd < 0:
        raise EngineError("landlock_create_ruleset: " + os.strerror(ctypes.get_errno()))
    n = 0
    try:
        for path, kind, is_dir in grants:
            access = (FS_RO if kind == "ro" else handled) & handled
            if not is_dir:
                access &= frights
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC | (os.O_NOFOLLOW if not is_dir else 0))
            except OSError:
                continue  # vanished or not accessible: simply not granted
            try:
                pb = _PathBeneathAttr(access, fd)
                if libc.syscall(SYS_LANDLOCK_ADD_RULE, ctypes.c_int(rfd), ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                                ctypes.byref(pb), ctypes.c_uint32(0)) < 0:
                    err = ctypes.get_errno()
                    raise EngineError("landlock_add_rule({}): {}".format(path, os.strerror(err)))
                n += 1
            finally:
                os.close(fd)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise EngineError("prctl(NO_NEW_PRIVS): " + os.strerror(ctypes.get_errno()))
        if libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:
            raise EngineError("landlock_restrict_self: " + os.strerror(ctypes.get_errno()))
    finally:
        os.close(rfd)
    return {"rules": n, "abi": abi, "network_isolated": net_isolated}


def landlock_nest():
    """Add one more (permissive) Landlock layer: the caller can no longer ptrace or read /proc of its parent."""
    libc = _libc()
    attr = _RulesetAttr(1 << 11, 0)  # handles only MAKE_BLOCK (never needed) => a new, nested domain
    rfd = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(8), ctypes.c_uint32(0))
    if rfd < 0:
        raise EngineError("landlock_create_ruleset: " + os.strerror(ctypes.get_errno()))
    try:
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 or \
                libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:
            raise EngineError("landlock nest: " + os.strerror(ctypes.get_errno()))
    finally:
        os.close(rfd)


# -- environment -------------------------------------------------------------------------------------------------------
def sandbox_env(env, keep=(), set_env=None):
    keep = set(keep or ())
    out = {k: v for k, v in env.items() if k in keep or not secret_env_name(k)}
    for k, v in (set_env or {}).items():
        out[str(k)] = str(v)
    return out


# -- probe -------------------------------------------------------------------------------------------------------------
def probe():
    out = {"bwrap": False, "bwrap_path": None, "landlock_abi": landlock_abi(), "bwrap_error": ""}
    b = find_bwrap()
    if b:
        ok, err = bwrap_usable(b)
        out.update(bwrap=ok, bwrap_path=b, bwrap_error=err if not ok else "")
    return out


# -- supervisor --------------------------------------------------------------------------------------------------------
def _children_map():
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/{}/stat".format(d), "rb") as f:
                data = f.read().decode("ascii", "replace")
            ppid = int(data[data.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    return kids


def _descendants(root):
    kids, out, todo = _children_map(), [], [root]
    while todo:
        p = todo.pop()
        for c in kids.get(p, []):
            if c not in out:
                out.append(c)
                todo.append(c)
    return out


def _reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def kill_descendants(rounds=50):
    """SIGKILL everything below us (as a subreaper, orphaned daemons are our children). Returns how many."""
    me, n = os.getpid(), 0
    for _ in range(rounds):
        ds = _descendants(me)
        if not ds:
            break
        for p in ds:
            try:
                os.kill(p, signal.SIGKILL)
                n += 1
            except OSError:
                pass
        time.sleep(0.05)
        _reap()
    return n


def _write_report(path, report):
    if not path:
        return
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = "{}.tmp{}".format(path, os.getpid())
        with open(tmp, "w") as f:
            json.dump(report, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError as e:
        sys.stderr.write("rsi-sandbox: cannot write report {}: {}\n".format(path, e))


def _say(msg):
    sys.stderr.write("rsi-sandbox: {}\n".format(msg))
    sys.stderr.flush()


def run(policy, argv, env=None):
    """Apply the policy and run argv under it. Returns the exit status (never raises for engine problems)."""
    env = dict(os.environ if env is None else env)
    report = {"v": VERSION, "engine": None, "enforced": False, "gpu": bool(policy.get("gpu")),
              "network": bool(policy.get("network", True)), "started": time.time()}
    report_path = None
    try:
        report_path = expand(policy["report"], env) if policy.get("report") else None
        rules, notes = build_rules(policy, env)
        tmp_dir = expand(policy["tmp_dir"], env) if policy.get("tmp_dir") else None
    except PolicyError as e:
        _say("invalid policy: {}".format(e))
        report["error"] = str(e)
        _write_report(report_path, report)
        return EXIT_POLICY
    report.update(missing_hidden=notes["missing_hidden"], created=notes["created"],
                  hidden=sorted(p for p, k in rules.items() if k == "hidden"),
                  writable=sorted(p for p, k in rules.items() if k == "rw"))
    gpu, network = bool(policy.get("gpu")), bool(policy.get("network", True))
    child_env = sandbox_env(env, policy.get("keep_env"), policy.get("set_env"))
    cwd = os.getcwd()
    if effective_kind(rules, os.path.realpath(cwd)) == "hidden":
        report["cwd_hidden"] = cwd
        cwd = "/"  # the sandboxed command must not see its (hidden) start directory: start in / instead
    disabled = set(x.strip() for x in env.get("RSI_SANDBOX_DISABLE", "").split(",") if x.strip())
    engines = [e for e in (policy.get("engines") or ENGINES) if e in ENGINES and e not in disabled]
    errors = ["{}: disabled by RSI_SANDBOX_DISABLE".format(e) for e in sorted(disabled) if e in ENGINES]
    required = bool(policy.get("required", True))
    plan = None
    for eng in engines:
        if eng == "bwrap":
            b = find_bwrap()
            if not b:
                errors.append("bwrap: not installed")
                continue
            ok, err = bwrap_usable(b)
            if not ok:
                errors.append("bwrap: unusable ({})".format(err or "user namespaces disabled?"))
                continue
            args = bwrap_args(rules, gpu=gpu, network=network, cwd=cwd)
            pre = subprocess.run([b] + args + ["true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, env=child_env)
            if pre.returncode != 0:
                errors.append("bwrap: setup failed: " + pre.stderr.decode("utf-8", "replace").strip()[-300:])
                continue
            child_env["TMPDIR"] = tmp_dir if tmp_dir is not None else "/tmp"  # /tmp: private tmpfs
            plan = ("bwrap", [b] + args + list(argv), {"network_isolated": not network})
            break
        if eng == "landlock":
            abi = landlock_abi()
            if abi < 1:
                errors.append("landlock: not supported by this kernel")
                continue
            if tmp_dir is None:
                tmp_dir = tempfile.mkdtemp(prefix="rsi-sbx-")
                rules[os.path.realpath(tmp_dir)] = "rw"
                report["tmp_dir_created"] = tmp_dir
            child_env["TMPDIR"] = tmp_dir
            plan = ("landlock", list(argv), {"abi": abi})
            break
    if plan is None:
        report["errors"] = errors
        if required:
            _say("no sandbox engine usable, refusing to run: " + "; ".join(errors))
            _write_report(report_path, report)
            return EXIT_UNAVAILABLE
        _say("WARNING: running UNSANDBOXED: " + "; ".join(errors))
        plan = ("none", list(argv), {})
    engine, cmd, extra = plan
    report.update(engine=engine, enforced=engine != "none", **extra)
    if errors:
        report["skipped_engines"] = errors

    libc = _libc()
    libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    r, w = os.pipe()  # child -> parent: landlock setup result
    pid = os.fork()
    if pid == 0:  # ---- child
        try:
            os.close(r)
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(s, signal.SIG_DFL)
            if any(os.isatty(fd) for fd in (0, 1, 2)) and engine != "bwrap":
                os.setsid()  # no controlling terminal for the sandboxed code (TIOCSTI)
            msg = {}
            if engine != "bwrap" and cwd == "/":
                os.chdir("/")
            if engine == "landlock":
                msg = landlock_apply(rules, extra["abi"], gpu=gpu, network=network)
            os.write(w, (json.dumps(msg) + "\n").encode())
            os.close(w)
            os.execvpe(cmd[0], cmd, child_env)
        except BaseException as e:  # noqa: B902 - the child must never return into the caller
            try:
                os.write(w, (json.dumps({"error": "{}: {}".format(type(e).__name__, e)}) + "\n").encode())
            except OSError:
                pass
            _say("sandbox setup failed: {}: {}".format(type(e).__name__, e))
            os._exit(EXIT_UNAVAILABLE)
    # ---- parent (supervisor, outside the sandbox)
    os.close(w)
    forwarded = []

    def forward(sig, _frame):
        forwarded.append(sig)
        try:
            os.kill(pid, sig)
        except OSError:
            pass
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, forward)
    data = b""
    while True:
        try:
            chunk = os.read(r, 65536)
        except InterruptedError:
            continue
        if not chunk:
            break
        data += chunk
    os.close(r)
    try:
        setup = json.loads(data.decode().splitlines()[0]) if data.strip() else {}
    except (ValueError, IndexError):
        setup = {}
    if "error" in setup:
        report.update(enforced=False, error=setup["error"])
    else:
        report.update(setup)
    _say("engine={} gpu={} network={}{}".format(engine, gpu, "off" if not network else "on",
                                                 "" if "error" not in setup else " SETUP FAILED"))
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            break
        except InterruptedError:
            continue
        except ChildProcessError:
            status = 0
            break
    if os.WIFSIGNALED(status):
        rc = 128 + os.WTERMSIG(status)
    else:
        rc = os.WEXITSTATUS(status)
    report["killed_leftovers"] = kill_descendants()
    report["exit_code"] = rc
    report["ended"] = time.time()
    if forwarded:
        report["signals"] = sorted(set(forwarded))
    if report.get("tmp_dir_created"):
        shutil.rmtree(report["tmp_dir_created"], ignore_errors=True)
    _write_report(report_path, report)
    return rc


def decode_policy(b64):
    try:
        pol = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise PolicyError("cannot decode policy: {}".format(e))
    if not isinstance(pol, dict) or int(pol.get("v", VERSION)) != VERSION:
        raise PolicyError("unsupported policy")
    return pol


def encode_policy(policy):
    return base64.urlsafe_b64encode(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).decode()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--probe"]:
        print(json.dumps(probe(), sort_keys=True))
        return 0
    if argv[:1] == ["--nest"]:  # extra Landlock layer for a process tree started by an already sandboxed process
        cmd = argv[2:] if argv[1:2] == ["--"] else argv[1:]
        if not cmd:
            return EXIT_POLICY
        if landlock_abi() >= 1:
            try:
                landlock_nest()
            except EngineError as e:
                _say(str(e))
                return EXIT_UNAVAILABLE
        os.execvp(cmd[0], cmd)
    if len(argv) < 3 or argv[0] != "--policy-b64" or "--" not in argv:
        sys.stderr.write("usage: sandbox_launch.py --policy-b64 B64 -- CMD [ARGS...] | --probe\n")
        return EXIT_POLICY
    i = argv.index("--")
    cmd = argv[i + 1:]
    if not cmd:
        sys.stderr.write("sandbox_launch.py: no command\n")
        return EXIT_POLICY
    try:
        policy = decode_policy(argv[1])
    except PolicyError as e:
        _say(str(e))
        return EXIT_POLICY
    return run(policy, cmd)


if __name__ == "__main__":
    sys.exit(main())
