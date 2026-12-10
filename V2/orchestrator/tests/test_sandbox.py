"""OS sandbox: policy/command construction (pure) and real behaviour with every engine usable on this host."""
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rsi.sched.base import JobSpec, render_script
from rsi.supervise import sandbox as SB
from rsi.supervise import sandbox_launch as L
from rsi.supervise.paths import HiddenPaths


# -- helpers ------------------------------------------------------------------------------------------------------------
def _engines():
    p = SB.probe_local()
    return [e for e, ok in (("bwrap", p.get("bwrap")), ("landlock", int(p.get("landlock_abi") or 0) >= 1)) if ok]


def _need(engine):
    if engine not in _engines():
        pytest.skip(f"{engine} not usable on this host")


@pytest.fixture
def tree(tmp_path):
    """base/{secret.txt, vis/{pub.txt, sub/inner.txt}, w/, ro/f.txt}; base sits in /tmp (hidden by default)."""
    b = tmp_path / "base"
    (b / "vis" / "sub").mkdir(parents=True)
    (b / "w").mkdir()
    (b / "ro").mkdir()
    (b / "secret.txt").write_text("SECRET")
    (b / "vis" / "pub.txt").write_text("PUB")
    (b / "vis" / "sub" / "inner.txt").write_text("INNER")
    (b / "ro" / "f.txt").write_text("RO")
    return b


def _run(argv, env=None, timeout=60):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)


# -- pure: rules -----------------------------------------------------------------------------------------------------
def test_expand_paths(monkeypatch):
    env = {"HOME": "/h/me", "OUT": "/o/x"}
    assert L.expand("~/.ssh", env) == "/h/me/.ssh"
    assert L.expand("$OUT/a/../b", env) == "/o/x/b" and L.expand("${OUT}", env) == "/o/x"
    with pytest.raises(L.PolicyError):
        L.expand("$NOPE/x", env)
    with pytest.raises(L.PolicyError):
        L.expand("rel/path", env)


def test_build_rules_precedence_missing_and_created(tree, tmp_path):
    env = {"HOME": str(tmp_path / "home"), "W": str(tree / "w")}
    pol = {"hidden": [str(tree), str(tree / "vis" / "sub"), str(tree / "nope")], "visible": [str(tree / "vis")],
           "writable": ["$W", str(tree / "new" / "dir")], "tmp_dir": str(tree / "w" / "tmp")}
    rules, notes = L.build_rules(pol, env)
    r = os.path.realpath
    assert rules["/"] == "ro" and rules[r(tree)] == "hidden" and rules[r(tree / "vis")] == "ro"
    assert rules[r(tree / "vis" / "sub")] == "hidden" and rules[r(tree / "w")] == "rw"
    assert rules[r(tree / "new" / "dir")] == "rw" and (tree / "new" / "dir").is_dir()
    assert str(tree / "nope") in notes["missing_hidden"] and "/tmp" in rules and rules["/tmp"] == "hidden"
    # same path: hidden beats writable beats visible
    rules2, _ = L.build_rules({"hidden": [str(tree / "w")], "writable": [str(tree / "w")],
                               "visible": [str(tree / "w")]}, env)
    assert rules2[r(tree / "w")] == "hidden"
    with pytest.raises(L.PolicyError):
        L.build_rules({"writable": ["/"]}, env)


def test_symlink_resolution(tree, tmp_path):
    link = tmp_path / "link_to_secret"
    link.symlink_to(tree / "secret.txt")
    rules, _ = L.build_rules({"hidden": [str(link)]}, {"HOME": str(tmp_path)})
    assert rules[os.path.realpath(tree / "secret.txt")] == "hidden"   # the target is what is masked


# -- pure: bwrap command ---------------------------------------------------------------------------------------------
def _pairs(args, flag):
    return [args[i + 1] if flag in ("--tmpfs", "--remount-ro", "--chdir") else (args[i + 1], args[i + 2])
            for i, a in enumerate(args) if a == flag]


def test_bwrap_args_nested_cases():
    rules = {"/": "ro", "/runs": "hidden", "/runs/r1": "rw", "/runs/r1/.llm_tmp": "hidden",
             "/runs/r1/.llm_tmp/call": "rw", "/runs/r1/settings": "hidden", "/runs/r1/settings/s.json": "ro",
             "/home/u/.ssh": "hidden", "/home/u/.claude.json": "hidden", "/data/w": "rw", "/data/w/frozen": "ro",
             "/tmp": "hidden", "/data/w/again": "rw", "/proc/1": "hidden"}
    dirs = {"/runs", "/runs/r1/.llm_tmp", "/runs/r1/settings", "/home/u/.ssh", "/tmp"}
    a = L.bwrap_args(rules, gpu=True, network=False, cwd="/runs/r1", isdir=lambda p: p in dirs,
                     gpu_devices=["/dev/nvidia0", "/dev/nvidiactl"])
    assert a[:6] == ["--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                     "--unshare-cgroup-try"] and "--unshare-net" in a
    assert ("/", "/") in _pairs(a, "--ro-bind") and ("/dev/nvidia0", "/dev/nvidia0") in _pairs(a, "--dev-bind")
    tm = _pairs(a, "--tmpfs")
    assert tm.index("/runs") < tm.index("/runs/r1/.llm_tmp") and "/home/u/.ssh" in tm and "/tmp" in tm
    assert ("/dev/null", "/home/u/.claude.json") in _pairs(a, "--ro-bind")      # hidden file
    binds = _pairs(a, "--bind")
    assert ("/runs/r1", "/runs/r1") in binds and ("/runs/r1/.llm_tmp/call", "/runs/r1/.llm_tmp/call") in binds
    assert ("/data/w", "/data/w") in binds and ("/data/w/again", "/data/w/again") not in binds   # redundant
    assert ("/data/w/frozen", "/data/w/frozen") in _pairs(a, "--ro-bind")       # read-only inside writable
    assert ("/runs/r1/settings/s.json", "/runs/r1/settings/s.json") in _pairs(a, "--ro-bind")
    assert "/proc/1" not in tm and _pairs(a, "--chdir") == ["/runs/r1"]
    # order: a mask comes before the binds below it; masks are remounted read-only (scratch /tmp is not)
    i_mask, i_bind = a.index("/runs"), a.index("--bind")
    assert i_mask < i_bind and set(_pairs(a, "--remount-ro")) == {"/runs", "/runs/r1/.llm_tmp",
                                                                  "/runs/r1/settings", "/home/u/.ssh"}
    assert min(i for i, x in enumerate(a) if x == "--remount-ro") > max(i for i, x in enumerate(a) if x == "--bind")
    plain = L.bwrap_args({"/": "ro"}, gpu=False, network=True, cwd="/")
    assert "--unshare-net" not in plain and "--dev-bind" not in plain


# -- pure: landlock grants -------------------------------------------------------------------------------------------
def test_landlock_grants_expand_around_hidden(tree):
    r = os.path.realpath
    t = r(tree)
    rules = {"/": "ro", t: "hidden", r(tree / "vis"): "ro", r(tree / "vis" / "sub"): "hidden",
             r(tree / "w"): "rw"}
    g = {p: (k, d) for p, k, d in L.landlock_grants(rules)}
    assert t not in g and r(tree / "secret.txt") not in g and r(tree / "ro") not in g
    assert g[r(tree / "w")] == ("rw", True)
    assert g[r(tree / "vis" / "pub.txt")] == ("ro", False) and r(tree / "vis" / "sub") not in g
    assert "/" not in g and g["/usr"] == ("ro", True)            # siblings of the path to a hidden dir: granted
    parent = os.path.dirname(t)
    assert parent not in g                                       # an ancestor of a hidden path is expanded
    # rw below a plain ro tree is added on top; ro inside rw forces an expansion of the rw tree, whose own
    # entries then get no rights (Landlock grants whole hierarchies only)
    (tree / "w" / "frozen").mkdir()
    (tree / "w" / "other").mkdir()
    g2 = L.landlock_grants({"/": "ro", r(tree / "w"): "rw", r(tree / "w" / "frozen"): "ro"})
    assert g2[0] == ("/", "ro", True) and (r(tree / "w" / "other"), "rw", True) in g2
    assert (r(tree / "w" / "frozen"), "ro", True) in g2 and not [x for x in g2 if x[0] == r(tree / "w")]


def test_landlock_grants_skip_symlinks_and_unlistable(tree):
    r = os.path.realpath
    (tree / "vis" / "lnk").symlink_to(tree / "secret.txt")
    rules = {"/": "ro", r(tree): "hidden", r(tree / "vis"): "ro", r(tree / "vis" / "sub"): "hidden"}
    g = {p for p, _, _ in L.landlock_grants(rules)}
    assert r(tree / "vis" / "pub.txt") in g and r(tree / "vis" / "lnk") not in g      # symlinks are never granted

    def listdir(p):
        if p == r(tree / "vis"):
            raise PermissionError(p)
        return os.listdir(p)
    g = {p for p, _, _ in L.landlock_grants(rules, listdir=listdir)}
    assert r(tree / "vis" / "pub.txt") not in g and r(tree / "vis") not in g           # unlistable: fail closed


def test_rights_by_abi():
    assert L.fs_rights(1) == (1 << 13) - 1 and L.fs_rights(2) & L.FS_REFER and not L.fs_rights(2) & L.FS_TRUNCATE
    assert L.fs_rights(5) & (1 << 15) == 0                      # IOCTL_DEV deliberately not handled
    assert L.file_rights(3) & L.FS_TRUNCATE and not L.file_rights(3) & L.FS_READ_DIR


# -- pure: environment / policy / commands ---------------------------------------------------------------------------
def test_secret_env_scrub():
    env = {"PATH": "/bin", "HOME": "/h", "ANTHROPIC_API_KEY": "x", "CLAUDE_CONFIG_DIR": "c", "GITHUB_TOKEN": "x",
           "HF_TOKEN": "x", "HF_HOME": "/hf", "AWS_SECRET_ACCESS_KEY": "x", "SSH_AUTH_SOCK": "s", "DB_PASSWORD": "p",
           "WANDB_API_KEY": "k", "GIT_AUTHOR_NAME": "n", "MY_KEY": "k", "CUDA_VISIBLE_DEVICES": "0",
           "SLURM_JOB_ID": "1", "RSI_OUTPUTS_DIR": "/o", "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR": "5"}
    out = L.sandbox_env(env, keep=["CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"],
                        set_env={"X": "1"})
    assert set(out) == {"PATH", "HOME", "HF_HOME", "GIT_AUTHOR_NAME", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID",
                        "RSI_OUTPUTS_DIR", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR", "X"}


def test_policy_roundtrip_and_validation(tmp_path):
    hp = HiddenPaths.of([tmp_path / "runs"], [tmp_path / "runs" / "r1"], [tmp_path / "tok"])
    pol = SB.make_policy(hidden=hp, writable=["$RSI_OUTPUTS_DIR", "rel"], network=False, tmp_dir="$T")
    assert str(tmp_path / "runs" / "r1") in pol["visible"] and str(tmp_path / "tok") in pol["hidden"]
    assert pol["writable"][0] == "$RSI_OUTPUTS_DIR" and pol["writable"][1] == os.path.abspath("rel")
    assert L.decode_policy(L.encode_policy(pol)) == pol
    with pytest.raises(ValueError):
        SB.make_policy(hidden=[], writable=[], set_env={"HF_TOKEN": "x"})
    with pytest.raises(ValueError):
        SB.make_policy(hidden=[], writable=[], engines=["chroot"])
    with pytest.raises(L.PolicyError):
        L.decode_policy("!!!")


def test_wrap_command_string(tmp_path):
    cmd, info = SB.wrap_command("echo 'a b' && cat x", hidden=[str(tmp_path / "h")], writable=["$RSI_OUTPUTS_DIR"],
                                gpu=True, network=False)
    words = shlex.split(cmd, posix=True)
    assert words[0] == "${RSI_SANDBOX_PYTHON:-python3}" and words[1].startswith("${RSI_SANDBOX_LAUNCHER:-")
    assert words[-3:] == ["bash", "-c", "echo 'a b' && cat x"] and words[4] == "--"
    pol = L.decode_policy(words[3])
    assert pol["gpu"] and not pol["network"] and pol["required"] and pol["writable"] == ["$RSI_OUTPUTS_DIR"]
    assert info.enforced and info.tool == "bwrap|landlock" and info.hidden == [str(tmp_path / "h")]
    c2, i2 = SB.wrap_command("true", hidden=[], writable=[], launcher="$RSI_SANDBOX_LAUNCHER", python="/usr/bin/python3",
                             required=False)
    assert c2.startswith("'/usr/bin/python3' \"$RSI_SANDBOX_LAUNCHER\"") or c2.startswith("/usr/bin/python3 ")
    assert not i2.enforced
    with pytest.raises(ValueError):
        SB.wrap_command("true", hidden=[], writable=[], launcher="$(rm -rf /)")


def test_argv_wrap_reports_local_engine(tmp_path):
    argv, info = SB.argv_wrap(["true"], hidden=[], writable=[str(tmp_path)])
    assert argv[0] == sys.executable and argv[1] == SB.LAUNCHER_PATH and argv[-2:] == ["--", "true"]
    assert info.tool == (SB.local_engine() or "none") and info.enforced


# -- render_script -----------------------------------------------------------------------------------------------------
def test_render_script_two_phase_and_backward_compat(tmp_path):
    plain = JobSpec("k", None, "python train.py", str(tmp_path / "w"), str(tmp_path / "o"), gpu="none")
    s0 = render_script(plain, "r1")
    assert "RSI_SANDBOX_LAUNCHER" not in s0 and "python train.py" in s0     # unchanged for single-phase jobs
    sp = JobSpec("k", "n1", "python /abs/eval.py", str(tmp_path / "w"), str(tmp_path / "o"), gpu="any",
                 candidate_command="python train.py", sandbox={"hidden": ["/h/labels"], "network": False})
    s = render_script(sp, "r1", sandbox_hidden=["~/site_secrets"])
    i_launch, i_cand, i_trust = (s.index("RSI_SANDBOX_LAUNCHER_EOF_"), s.index("# ---- candidate phase"),
                                 s.index("# ---- trusted phase"))
    assert i_launch < i_cand < i_trust and s.index("python /abs/eval.py") > i_trust
    line = next(x for x in s.splitlines() if x.startswith("\"${RSI_SANDBOX_PYTHON"))
    pol = L.decode_policy(shlex.split(line)[3])
    assert pol["gpu"] and not pol["network"] and set(pol["hidden"]) == {"/h/labels", "~/site_secrets", "$RSI_SBX_DIR"}
    assert pol["writable"] == ["$RSI_OUTPUTS_DIR", "$RSI_WORKDIR"] and pol["tmp_dir"] == "$RSI_SANDBOX_TMP"
    assert shlex.split(line)[-1] == "python train.py"
    assert 'cd "$RSI_SBX_DIR/trusted"' in s and "_sandbox.json" in s
    with pytest.raises(ValueError):
        JobSpec("k", None, "x", "/w", "/o", sandbox={"hiden": []})
    # driver-built wrap in command: the launcher is still embedded
    wrapped, _ = SB.wrap_command("python train.py", hidden=[], writable=["$RSI_OUTPUTS_DIR"])
    s2 = render_script(JobSpec("k", None, wrapped + "\npython eval.py", "/w", "/o"), "r1")
    assert "RSI_SANDBOX_LAUNCHER_EOF_" in s2 and "# ---- candidate phase" not in s2
    assert "export RSI_SANDBOX_HIDDEN='$RSI_SBX_DIR'" in s2


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_render_script_runs_two_phases(tmp_path, engine):
    _need(engine)
    wd, od = tmp_path / "w", tmp_path / "o"
    wd.mkdir()
    secret = tmp_path / "labels.txt"
    secret.write_text("LABELS")
    cand = (f'cat {secret} && echo LEAK || echo hidden-ok; echo pred > "$RSI_OUTPUTS_DIR/pred.txt"; '
            f'echo x > "$TMPDIR/t" && echo tmp-ok; (setsid sleep 300 &); exit 0')
    trusted = f'cat {secret} > "$RSI_OUTPUTS_DIR/trusted_saw.txt"; pwd > "$RSI_OUTPUTS_DIR/trusted_cwd.txt"'
    sp = JobSpec("k", None, trusted, str(wd), str(od), gpu="none", candidate_command=cand,
                 sandbox={"hidden": [str(secret)], "engines": [engine]})
    script = tmp_path / "job.sh"
    script.write_text(render_script(sp, "r1"))
    r = _run(["bash", str(script)], timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "hidden-ok" in r.stdout and "tmp-ok" in r.stdout and "LEAK" not in r.stdout
    assert (od / "pred.txt").read_text() == "pred\n" and (od / "trusted_saw.txt").read_text() == "LABELS"
    rep = json.loads((od / "_sandbox.json").read_text())
    assert rep["engine"] == engine and rep["enforced"] and rep["exit_code"] == 0
    assert (od / "_exit_code").read_text().strip() == "0" and not Path((od / "trusted_cwd.txt").read_text()
                                                                       .strip()).exists()   # scratch removed
    # a failing candidate stops the job before the trusted phase
    sp2 = JobSpec("k2", None, trusted, str(wd), str(tmp_path / "o2"), gpu="none", candidate_command="exit 7",
                  sandbox={"engines": [engine]})
    script.write_text(render_script(sp2, "r1"))
    r2 = _run(["bash", str(script)], timeout=120)
    assert r2.returncode == 7 and not (tmp_path / "o2" / "trusted_saw.txt").exists()
    # caller-built wrap in spec.command: backend paths (sandbox_hidden) still reach the launcher
    wrapped, _ = SB.wrap_command(f"cat {secret} && echo LEAK || echo hidden-ok; pwd", hidden=[],
                                 writable=["$RSI_OUTPUTS_DIR"], engines=[engine])   # cwd (workdir) stays hidden
    sp3 = JobSpec("k3", None, wrapped, str(wd), str(tmp_path / "o3"), gpu="none")
    script.write_text(render_script(sp3, "r1", sandbox_hidden=[str(secret)]))
    r3 = _run(["bash", str(script)], timeout=120)
    assert r3.returncode == 0 and "hidden-ok" in r3.stdout and "LEAK" not in r3.stdout, r3.stderr[-1000:]
    assert r3.stdout.split()[-1] == "/"


# -- behaviour: every usable engine --------------------------------------------------------------------------------------
BEHAVIOUR = r'''
cat "$B/secret.txt" 2>/dev/null && echo LEAK-secret || echo ok-secret
cat "$B/vis/pub.txt" 2>/dev/null | grep -q PUB && echo ok-visible || echo BAD-visible
cat "$B/vis/sub/inner.txt" 2>/dev/null && echo LEAK-inner || echo ok-inner
cat "$B/ro/f.txt" 2>/dev/null && echo LEAK-ro-under-hidden || echo ok-ro-under-hidden
echo w > "$B/w/new.txt" && echo ok-writable || echo BAD-writable
echo w > "$B/vis/x.txt" 2>/dev/null && echo LEAK-write-visible || echo ok-visible-readonly
echo w > "$HOME/.rsi_sbx_probe" 2>/dev/null && echo LEAK-home-write || echo ok-home-readonly
cat /etc/hostname >/dev/null 2>&1 || cat /etc/os-release >/dev/null && echo ok-system-readable
[ -z "${MY_SERVICE_TOKEN:-}" ] && echo ok-env-scrubbed || echo LEAK-env
[ "${KEEP_ME_TOKEN:-}" = "kept" ] && echo ok-env-kept || echo BAD-env-kept
echo t > "$TMPDIR/t" && echo ok-tmp || echo BAD-tmp
'''


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_behaviour(tree, tmp_path, engine):
    _need(engine)
    argv, info = SB.argv_wrap(["bash", "-c", BEHAVIOUR], hidden=[str(tree), str(tree / "vis" / "sub")],
                              visible=[str(tree / "vis")], writable=[str(tree / "w")], keep_env=["KEEP_ME_TOKEN"],
                              tmp_dir=str(tree / "w" / "tmp"), engines=[engine], report=str(tmp_path / "rep.json"))
    env = dict(os.environ, B=str(tree), MY_SERVICE_TOKEN="zzz", KEEP_ME_TOKEN="kept")
    r = _run(argv, env=env)
    assert r.returncode == 0, r.stderr
    out = r.stdout.split()
    assert not [x for x in out if x.startswith(("LEAK", "BAD"))], r.stdout + r.stderr
    assert len([x for x in out if x.startswith("ok-")]) == 11, r.stdout
    assert not (Path.home() / ".rsi_sbx_probe").exists() and (tree / "w" / "new.txt").exists()
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["engine"] == engine and rep["enforced"] and rep["exit_code"] == 0


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_behaviour_exit_code_daemons_and_signals(tmp_path, engine):
    _need(engine)
    pidfile = tmp_path / "w" / "daemon.pid"
    (tmp_path / "w").mkdir()
    argv, _ = SB.argv_wrap(["bash", "-c", f"(setsid sleep 300 & echo $! > {pidfile}); exit 5"], hidden=[],
                           writable=[str(tmp_path / "w")], engines=[engine], report=str(tmp_path / "rep.json"))
    r = _run(argv)
    assert r.returncode == 5
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["exit_code"] == 5
    if engine == "landlock":  # (bwrap: the pid namespace dies with the command; the pid is namespace-local)
        assert rep["killed_leftovers"] >= 1
        pid = int(pidfile.read_text())
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    # SIGTERM to the launcher reaches the sandboxed process
    argv, _ = SB.argv_wrap(["bash", "-c", "trap 'exit 42' TERM; sleep 60 & wait"], hidden=[], writable=[],
                           engines=[engine])
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    time.sleep(2.0)
    p.terminate()
    assert p.wait(timeout=30) in (42, 143)


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_behaviour_network(engine):
    _need(engine)
    if engine == "landlock" and SB.probe_local().get("landlock_abi", 0) < 4:
        pytest.skip("Landlock ABI < 4: no network rules")
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    threading.Thread(target=lambda: srv.accept(), daemon=True).start()
    code = (f"import socket; s=socket.socket(); s.settimeout(5)\n"
            f"try:\n    s.connect(('127.0.0.1', {port})); print('CONNECTED')\nexcept OSError as e: print('BLOCKED', e)")
    for network, expect in ((False, "BLOCKED"), (True, "CONNECTED")):
        argv, _ = SB.argv_wrap([sys.executable, "-c", code], hidden=[], writable=[], network=network,
                               engines=[engine])
        r = _run(argv)
        assert expect in r.stdout, (network, r.stdout, r.stderr)
    srv.close()


def test_fail_closed_and_best_effort(tmp_path):
    env = dict(os.environ, RSI_SANDBOX_DISABLE="bwrap,landlock")
    argv, _ = SB.argv_wrap(["bash", "-c", "echo RAN"], hidden=[], writable=[], report=str(tmp_path / "r.json"))
    r = _run(argv, env=env)
    assert r.returncode == SB.EXIT_UNAVAILABLE and "RAN" not in r.stdout and "refusing" in r.stderr
    assert json.loads((tmp_path / "r.json").read_text())["engine"] is None
    argv, _ = SB.argv_wrap(["bash", "-c", "echo RAN"], hidden=[], writable=[], required=False)
    r = _run(argv, env=env)
    assert r.returncode == 0 and "RAN" in r.stdout and "UNSANDBOXED" in r.stderr
    bad = [sys.executable, SB.LAUNCHER_PATH, "--policy-b64", L.encode_policy({"v": 1, "writable": ["$UNSET_X"]}),
           "--", "true"]
    assert _run(bad).returncode == SB.EXIT_POLICY


def test_probe_cli():
    r = _run([sys.executable, SB.LAUNCHER_PATH, "--probe"])
    d = json.loads(r.stdout)
    assert set(d) >= {"bwrap", "landlock_abi"}


def test_nest_shell_runs_command():
    nest = Path(SB.LAUNCHER_PATH).with_name("nest_shell")
    assert os.access(nest, os.X_OK)
    r = _run([str(nest), "echo nested-$((1+2))"], env=dict(os.environ, RSI_SANDBOX_PYTHON=sys.executable))
    assert r.returncode == 0 and r.stdout.strip() == "nested-3"


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_nest_shell_inside_sandbox_with_hidden_orchestrator(tmp_path, engine):
    """The Claude backend's layout: orchestrator dir hidden, only the launcher and nest_shell re-exposed."""
    _need(engine)
    nest = str(Path(SB.LAUNCHER_PATH).with_name("nest_shell"))
    orch = str(Path(SB.LAUNCHER_PATH).parents[2])
    inner = (f"{nest} 'cat {orch}/pytest.ini >/dev/null 2>&1 && echo LEAK || echo hidden-ok; "
             f"cat /proc/$PPID/environ >/dev/null 2>&1 && echo parent-readable || echo parent-protected'")
    argv, _ = SB.argv_wrap(["bash", "-c", inner], hidden=[orch], visible=[SB.LAUNCHER_PATH, nest],
                           writable=[str(tmp_path)], engines=[engine], set_env={SB.PYTHON_ENV: sys.executable})
    r = _run(argv)
    assert r.returncode == 0 and "hidden-ok" in r.stdout, r.stdout + r.stderr
    if engine == "landlock":
        assert "parent-protected" in r.stdout
