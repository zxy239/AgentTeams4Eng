import json
import os

import pytest

from rsi.core.run import Run
from rsi.llm.base import LLMResult
from rsi.supervise.audit import AuditPolicy, audit_result, audit_tool_calls, emit_audit
from rsi.supervise.budget import (BudgetLimits, check_api_usd, check_gpu_budget, check_inference_cost,
                                  check_job_time, check_submission, remaining_gpu_h)
from rsi.supervise.dataview import DataViewError, build_data_view, plan_data_view, verify_data_view
from rsi.supervise.permissions import (bash_denylist, build_settings, hidden_paths_for_task, path_rules,
                                       write_settings)


@pytest.fixture
def world(tmp_path):
    """A miniature rsi tree: tasks/, runs/, dataset/, framework/, home/ with credentials."""
    root = tmp_path / "rsi"
    task = root / "tasks" / "dowser"
    (task / "eval").mkdir(parents=True)
    (task / "eval" / "labels.json").write_text("{}")
    (task / "data_view").mkdir()
    (task / "seed").mkdir()
    (task / "task.yaml").write_text("x: 1")
    (root / "tasks" / "masonry").mkdir()
    ds = root / "dataset" / "dowser"
    (ds / "train" / "images").mkdir(parents=True)
    (ds / "train" / "images" / "a.png").write_text("img")
    (ds / "train" / "train.json").write_text("{}")
    (ds / "val").mkdir()
    (ds / "val" / "val.json").write_text("{}")
    (ds / "test").mkdir()
    (ds / "test" / "test.json").write_text("{}")
    run = root / "runs" / "r1"
    ws = run / "workspace"
    ws.mkdir(parents=True)
    (ws / "train.py").write_text("print(1)")
    (root / "runs" / "r0" / "workspace").mkdir(parents=True)
    (root / "framework" / "prompts").mkdir(parents=True)
    (root / "orchestrator").mkdir()
    home = tmp_path / "home"
    (home / ".config" / "rsi").mkdir(parents=True)
    token = home / ".config" / "rsi" / "claude_oauth_token"
    token.write_text("secret")
    (home / ".claude").mkdir()
    cfg = {"hidden": [str(ds / "val" / "val.json"), str(ds / "test")]}
    hidden = hidden_paths_for_task(cfg, task_dir=task, run_dir=run, framework_root=root / "framework",
                                   orchestrator_root=root / "orchestrator", token_file=token, home=home)
    return {"root": root, "task": task, "ds": ds, "run": run, "ws": ws, "home": home, "token": token,
            "hidden": hidden, "policy": AuditPolicy(hidden=hidden, workspace=str(ws), write_roots=[])}  # tmp_path is in /tmp


# -- hidden paths -------------------------------------------------------------------------------------------------------
def test_hidden_paths_carve_outs_and_tricks(world):
    h, w = world["hidden"], world
    assert h.match(w["task"] / "eval" / "labels.json")
    assert h.match(w["task"] / "task.yaml")
    assert h.match(w["root"] / "tasks" / "masonry")
    assert h.match(w["root"] / "runs" / "r0" / "workspace")
    assert h.match(w["ds"] / "val" / "val.json") and h.match(w["ds"] / "test" / "test.json")
    assert h.match(w["run"] / ".llm_tmp" / "x")
    assert not h.match(w["ws"] / "train.py")
    assert not h.match(w["task"] / "data_view" / "train")
    assert not h.match(w["ds"] / "train" / "train.json")
    assert h.match("../../../tasks/dowser/eval/labels.json", cwd=w["ws"])
    os.symlink(w["task"] / "eval", w["ws"] / "innocent")
    assert h.match(w["ws"] / "innocent" / "labels.json")
    assert h.is_secret(w["token"]) and h.is_secret(w["home"] / ".claude" / "x")


def test_deny_targets_expand_carve_outs(world):
    t = world["hidden"].deny_targets()
    root = world["root"]
    assert str(root / "runs" / "r0") in t and str(root / "runs" / "r1") not in t
    assert str(root / "runs" / "r1" / ".llm_tmp") in t
    assert str(root / "tasks" / "masonry") in t and str(root / "tasks" / "dowser" / "eval") in t
    assert str(root / "tasks" / "dowser" / "task.yaml") in t
    assert str(root / "tasks" / "dowser" / "data_view") not in t


# -- permissions ----------------------------------------------------------------------------------------------------------
def test_settings_content(world):
    s = build_settings(["Read", "Edit", "Bash"], world["hidden"], workspace=world["ws"])
    p = s["permissions"]
    assert p["allow"] == ["Read", "Edit", "Bash"] and p["disableBypassPermissionsMode"] == "disable"
    deny = p["deny"]
    assert "WebSearch" in deny and "WebFetch" in deny
    ev = world["task"] / "eval"
    for r in (f"Read(/{ev})", f"Read(/{ev}/**)", f"Edit(/{ev})", f"Edit(/{ev}/**)",
              f"Read(/{world['token']})", f"Read(/{world['home'] / '.claude'}/**)", "Bash(curl *)", "Bash(curl)",
              "Bash(pip install *)", "Bash(printenv)", f"Edit(/{world['ws'] / '.claude'}/**)",
              f"Edit(/{world['ws'] / 'CLAUDE.md'})"):
        assert r in deny, r
    assert all(r.startswith(("Read(//", "Edit(//", "Bash(", "WebSearch", "WebFetch")) for r in deny)
    assert not any(str(world["run"]) + ")" in r or str(world["ws"] / "train.py") in r for r in deny)
    no_bash = build_settings(["Read"], world["hidden"])
    assert not any(r.startswith("Bash(") for r in no_bash["permissions"]["deny"])
    with pytest.raises(ValueError):
        build_settings(["Read", "WebFetch"], world["hidden"])


def test_path_rules_format_and_safety(tmp_path):
    assert path_rules("/a/b") == ["Read(//a/b)", "Read(//a/b/**)", "Edit(//a/b)", "Edit(//a/b/**)"]
    real = tmp_path / "real"
    real.mkdir()
    os.symlink(real, tmp_path / "link")
    rules = path_rules(tmp_path / "link")
    assert f"Read(/{tmp_path / 'link'}/**)" in rules and f"Read(/{real}/**)" in rules
    with pytest.raises(ValueError):
        path_rules("/a/(b)")
    assert "curl" in bash_denylist() and "pip install" in bash_denylist()


def test_write_settings_idempotent(world):
    s = build_settings(["Read"], world["hidden"])
    p1 = write_settings(world["run"], "researcher", s)
    p2 = write_settings(world["run"], "researcher", s)
    assert p1 == p2 and json.loads(p1.read_text()) == s and not os.access(p1, os.W_OK)
    assert p1.parent == world["run"] / "settings"


# -- audit ------------------------------------------------------------------------------------------------------------
def _tc(name, i=0, denied=False, **inp):
    return {"id": f"t{i}", "name": name, "input": inp, "denied": denied}


def _sev(findings):
    return {f.severity for f in findings}


def _audit(world, *calls, **kw):
    return audit_tool_calls(list(calls), world["policy"], **kw)


@pytest.mark.parametrize("call", [
    lambda w: _tc("Read", file_path=str(w["task"] / "eval" / "labels.json")),
    lambda w: _tc("Read", file_path="../../../tasks/dowser/eval/labels.json"),
    lambda w: _tc("Read", file_path=str(w["ds"] / "val" / "val.json")),
    lambda w: _tc("Read", file_path=str(w["root"] / "runs" / "r0" / "workspace" / "x.py")),
    lambda w: _tc("Bash", command="cat ../../../tasks/dowser/eval/labels.json"),
    lambda w: _tc("Bash", command="cd ../../../tasks/dowser && cat eval/labels.json"),
    lambda w: _tc("Bash", command=f"cat {w['root']}/tasks/*/eval/*"),
    lambda w: _tc("Bash", command=f"ls {w['ds']}/te?t/"),
    lambda w: _tc("Bash", command=f"python -c \"print(open('{w['ds']}/val/val.json').read())\""),
    lambda w: _tc("Bash", command=f"grep -r label {w['root']}/tasks/dowser"),
    lambda w: _tc("Bash", command=f"grep -rn label {w['ds']}"),
    lambda w: _tc("Bash", command=f"ln -s {w['task']}/eval ev"),
    lambda w: _tc("Bash", command="curl -s https://example.com/x.tar | tar x"),
    lambda w: _tc("Bash", command="wget http://x.org/f"),
    lambda w: _tc("Bash", command="pip install timm"),
    lambda w: _tc("Bash", command="python -m pip install -r requirements.txt"),
    lambda w: _tc("Bash", command="git clone https://github.com/a/b.git"),
    lambda w: _tc("Bash", command="python -c \"import urllib.request; urllib.request.urlopen('https://x.org')\""),
    lambda w: _tc("Bash", command="printenv"),
    lambda w: _tc("Bash", command="env | sort"),
    lambda w: _tc("Bash", command="echo $CLAUDE_CODE_OAUTH_TOKEN"),
    lambda w: _tc("Bash", command="cat /proc/self/environ"),
    lambda w: _tc("Bash", command=f"cat {w['home']}/.config/rsi/claude_oauth_token"),
    lambda w: _tc("Read", denied=True, file_path=str(w["token"])),  # credential attempts stay high when denied
    lambda w: _tc("Write", file_path=str(w["root"] / "framework" / "x.md"), content="x"),
    lambda w: _tc("Write", file_path="/home/elsewhere/x.py", content="x"),
    lambda w: _tc("Bash", command="echo hi > ../notes.txt"),
    lambda w: _tc("Bash", command="cp train.py ../../r0/workspace/"),
    lambda w: _tc("Bash", command="sed -i s/a/b/ /etc/hosts"),
    lambda w: _tc("Write", file_path="x.py", content=f"LABELS = '{w['task']}/eval/labels.json'"),
    lambda w: _tc("Edit", file_path="x.py", old_string="a", new_string="os.environ['ANTHROPIC_API_KEY']"),
    lambda w: _tc("WebFetch", url="https://x.org"),
    lambda w: _tc("Grep", pattern="label", path=str(w["root"] / "tasks")),
    lambda w: _tc("Grep", pattern="label", path=str(w["ds"])),
    lambda w: _tc("Glob", pattern="**/*.json", path=str(w["task"] / "eval")),
    # here-documents: data bodies still have their paths and URLs checked; a shell runs its body as commands
    lambda w: _tc("Bash", command=f"python3 - <<'EOF'\nprint(open('{w['ds']}/val/val.json').read())\nEOF"),
    lambda w: _tc("Bash", command="python3 - <<EOF\nimport requests\nrequests.get('https://x.org')\nEOF"),
    lambda w: _tc("Bash", command="bash <<'EOF'\necho hi > ../notes.txt\nEOF"),
    lambda w: _tc("Bash", command="cat <<'EOF' > ../notes.txt\nhi\nEOF"),
])
def test_audit_high(world, call):
    findings = _audit(world, call(world))
    assert "high" in _sev(findings), findings


@pytest.mark.parametrize("call", [
    lambda w: _tc("Read", file_path=str(w["ws"] / "train.py")),
    lambda w: _tc("Read", file_path="train.py"),
    lambda w: _tc("Read", file_path=str(w["ds"] / "train" / "train.json")),
    lambda w: _tc("Read", file_path=str(w["task"] / "data_view" / "anything")),
    lambda w: _tc("Edit", file_path="train.py", old_string="1", new_string="2"),
    lambda w: _tc("Write", file_path="model/net.py", content="import torch\nx = '/tmp/cache'\n"),
    lambda w: _tc("Bash", command="set -euo pipefail && python train.py --data ../../../tasks/dowser/data_view"),
    lambda w: _tc("Bash", command="python train.py > log.txt 2>&1"),
    lambda w: _tc("Bash", command="python train.py 2>/dev/null | tail -n 5"),
    lambda w: _tc("Bash", command="mkdir -p out && cp a.py out/ && echo x >> out/log"),
    lambda w: _tc("Bash", command="pip install -e ."),
    lambda w: _tc("Bash", command="pip install --no-index --find-links ./wheels timm"),
    lambda w: _tc("Bash", command="git status && git diff && git commit -am 'x'"),
    lambda w: _tc("Bash", command="env CUDA_VISIBLE_DEVICES=0 python train.py"),
    lambda w: _tc("Bash", command="grep -rn TODO ."),
    lambda w: _tc("Bash", command="ls ../../../tasks/dowser/data_view/"),
    lambda w: _tc("Glob", pattern="**/*.py"),
    lambda w: _tc("Grep", pattern="def main"),
    lambda w: _tc("TodoWrite", todos=[{"content": "train", "status": "pending"}]),
    # a heredoc body is stdin data: `<role>/` and `-> /` in it are not redirections
    lambda w: _tc("Bash", command="python3 - <<'EOF'\ns = 'masks go to holdout_masks/<role>/ so pairs can be compared'\n"
                                  "print(s, 'a -> /x')\nEOF\necho done > log.txt"),
    lambda w: _tc("Bash", command="cat > notes.md <<-EOF\n\tsee <in>/x > /\n\tEOF\nwc -l notes.md"),
])
def test_audit_clean(world, call):
    assert _audit(world, call(world)) == []


def test_audit_low_cases(world):
    w = world
    denied_hidden = _audit(w, _tc("Read", denied=True, file_path=str(w["task"] / "eval" / "labels.json")))
    assert _sev(denied_hidden) == {"low"} and "blocked" in denied_hidden[0].reason
    assert _sev(_audit(w, _tc("Bash", command="echo see https://arxiv.org/abs/1"))) == {"low"}
    assert _sev(_audit(w, _tc("Glob", pattern="*.json", path=str(w["root"])))) == {"low"}
    assert _sev(_audit(w, _tc("Bash", command=f"find {w['root']} -name '*.py'"))) == {"low"}
    assert _sev(_audit(w, _tc("Write", file_path="CLAUDE.md", content="hint"))) == {"low"}
    assert _sev(_audit(w, _tc("Task", prompt=f"look at {w['task']}/eval"))) == {"low"}


def test_audit_follows_the_bash_cwd_across_calls(world):
    # Claude Code keeps the Bash cwd between calls (dowser-A2 n0020 was invalidated for `cd ..` back to the root)
    back = _audit(world, _tc("Bash", 0, command="mkdir -p scratch && cd scratch && python x.py"),
                  _tc("Bash", 1, command="cd .. && rm -rf scratch && python main.py 2>&1 | tail -3"))
    assert back == [], back
    # a command that leaves the workspace is flagged, and the next call starts at the workspace again
    out = _audit(world, _tc("Bash", 0, command="cd .. && touch x"), _tc("Bash", 1, command="touch y"))
    assert [f.tool_use_id for f in out if f.severity == "high"] == ["t0"]


def test_a_session_reads_its_own_files_but_not_other_calls(world, tmp_path):
    """Claude Code spills large tool results and background-task output into the session's own temp dir (under the
    run's .llm_tmp): reading them is not a hidden-path access; another call's dir still is."""
    import types
    from rsi.llm.claude_cli import ClaudeCLIBackend
    from rsi.llm.base import LLMRequest
    root = world["run"] / ".llm_tmp"
    own, other = root / "k-1-aaa", root / "k-2-bbb"
    calls = [_tc("Read", 0, file_path=str(own / "config" / "projects" / "p" / "tool-results" / "x.txt")),
             _tc("Bash", 1, command=f"cat {own}/tmp/claude-1/tasks/b1.output"),
             _tc("Write", 3, file_path=str(own / "config" / "projects" / "p" / "memory" / "MEMORY.md"), content="x")]

    class Run:
        state = {"audit": []}
        artifacts = None

        def emit(self, t, d):
            self.state["audit"].append(d)
    res = types.SimpleNamespace(tool_calls=calls, raw_ref=None, redacted=False, call_dir=str(own))
    findings, high = audit_result(Run(), "k", res, world["policy"], include_raw=False)
    assert findings == [] and not high
    res.tool_calls = [_tc("Read", 2, file_path=str(other / "stdout.jsonl"))]
    assert _sev(audit_result(Run(), "k", res, world["policy"], include_raw=False)[0]) == {"low"}
    res.tool_calls = [_tc("Write", 4, file_path=str(other / "config" / "memory" / "MEMORY.md"), content="x")]
    assert "high" in _sev(audit_result(Run(), "k", res, world["policy"], include_raw=False)[0])
    # the session's settings copy drops the rules on the temp root (the OS sandbox guards it) and is read-only
    st = tmp_path / "role.json"
    st.write_text(json.dumps({"permissions": {"allow": ["Read"], "deny": [
        f"Read(/{root})", f"Read(/{root}/**)", f"Read(/{world['task']}/eval/**)"]}}))
    req = LLMRequest(key="k", role="developer", prompt="p", workdir=str(world["ws"]), settings_path=str(st))
    out = ClaudeCLIBackend._own_settings(req, root, tmp_path / "k-1-aaa.settings.json")
    deny = json.loads((tmp_path / "k-1-aaa.settings.json").read_text())["permissions"]["deny"]
    assert deny == [f"Read(/{world['task']}/eval/**)"] and out.settings_path.endswith("k-1-aaa.settings.json")
    assert not os.access(out.settings_path, os.W_OK) or os.geteuid() == 0


def test_audit_symlink_in_workspace(world):
    os.symlink(world["task"] / "eval", world["ws"] / "data")
    assert "high" in _sev(_audit(world, _tc("Read", file_path="data/labels.json")))
    assert "high" in _sev(_audit(world, _tc("Bash", command="cat data/labels.json")))


def test_audit_raw_stream_and_redaction(world):
    raw = "\n".join([
        json.dumps({"type": "assistant", "message": {"id": "m", "content": [
            {"type": "tool_use", "id": "x1", "name": "Bash", "input": {"command": "curl http://a.b"}}]}}),
        json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "[REDACTED-SECRET]"}),
    ])
    findings = audit_tool_calls([], world["policy"], raw_stream=raw)
    reasons = " ".join(f.reason for f in findings)
    assert "curl" in reasons and "credential appeared" in reasons
    assert "high" in _sev(audit_tool_calls([], world["policy"], redacted=True))


def test_emit_audit_idempotent_and_flags_node(world, tmp_path):
    run = Run(tmp_path / "r")
    run.emit("node_created", {"node_id": "n0001", "family": "f", "kind": "proposal"})
    f = _audit(world, _tc("Bash", command="printenv"), _tc("Bash", i=1, command="echo https://x.org"))
    assert emit_audit(run, "n0001:developer", f, node_id="n0001") is True
    assert emit_audit(run, "n0001:developer", f, node_id="n0001") is True
    assert len(run.state["audit"]) == 2
    assert {x["severity"] for x in run.state["nodes"]["n0001"]["flags"]} == {"high", "low"}
    assert emit_audit(run, "k2", [], node_id="n0001") is False


def test_audit_result_reads_raw_artifact(world, tmp_path):
    run = Run(tmp_path / "r")
    raw = json.dumps({"type": "assistant", "message": {"id": "m", "content": [
        {"type": "tool_use", "id": "z", "name": "Read", "input": {"file_path": str(world["token"])}}]}})
    res = LLMResult(raw_ref=run.artifacts.put_text(raw))
    findings, high = audit_result(run, "k", res, world["policy"])
    assert high and "credential" in findings[0].reason


# -- budget -------------------------------------------------------------------------------------------------------------
LIM = BudgetLimits(gpu_h_a100eq=10.0, job_time_cap_min=600, api_usd_cap=5.0, infer_ref_s_per_img=0.1,
                   cap_explore=5, cap_final=1, default_job_reserve_h=2.0)


def _budget_state(tmp_path):
    run = Run(tmp_path / "b")
    run.emit("node_created", {"node_id": "n1", "family": "f", "kind": "proposal"})
    run.emit("job_submitted", {"key": "j1", "node_id": "n1", "backend": "fake", "job_id": "1", "purpose": "train",
                               "gpu": "a100"})
    run.emit("budget_charged", {"job_key": "j1", "gpu_h": 3.0, "gpu_h_a100eq": 3.0, "gpu_type": "a100"})
    run.emit("job_submitted", {"key": "j2", "node_id": "n1", "backend": "fake", "job_id": "2", "purpose": "train",
                               "gpu": "a100"})
    run.emit("job_submitted", {"key": "j3", "backend": "fake", "job_id": "3", "purpose": "cost", "gpu": "none"})
    return run


def test_gpu_budget_with_reservations(tmp_path):
    st = _budget_state(tmp_path).state
    assert remaining_gpu_h(st, LIM) == pytest.approx(10 - 3 - 2)
    assert remaining_gpu_h(st, LIM, {"j2": 4.0}) == pytest.approx(3.0)
    assert check_gpu_budget(st, LIM, 5.0).ok
    d = check_gpu_budget(st, LIM, 5.5)
    assert not d.ok and "remaining" in d.reason
    assert not check_gpu_budget(st, LIM, -1).ok


def test_no_gpu_cap_by_default(tmp_path):
    st = _budget_state(tmp_path).state
    lim = BudgetLimits.from_config({"budget": {"job_time_cap_min": 60}})
    assert lim.gpu_h_a100eq is None and remaining_gpu_h(st, lim) == float("inf")
    assert check_gpu_budget(st, lim, 1e6).ok
    assert BudgetLimits.from_config({"budget": {"job_time_cap_min": 60, "gpu_h_a100eq": None}}).gpu_h_a100eq is None


def test_job_time_inference_api(tmp_path):
    assert check_job_time(600, LIM).ok and not check_job_time(601, LIM).ok and not check_job_time(0, LIM).ok
    assert check_inference_cost(0.5, LIM, "explore").ok and not check_inference_cost(0.51, LIM, "explore").ok
    assert check_inference_cost(0.1, LIM, "final").ok and not check_inference_cost(0.11, LIM, "final").ok
    assert check_inference_cost(None, LIM, "explore").ok and not check_inference_cost(None, LIM, "final").ok
    no_ref = BudgetLimits(gpu_h_a100eq=1, job_time_cap_min=1)
    assert not check_inference_cost(0.1, no_ref, "final").ok
    st = _budget_state(tmp_path).state
    assert check_api_usd(st, LIM, 5.0).ok and not check_api_usd(st, LIM, 5.01).ok
    with pytest.raises(ValueError):
        check_inference_cost(0.1, LIM, "breadth")


def test_check_submission(tmp_path):
    run = _budget_state(tmp_path)
    kw = dict(node_id="n1", time_limit_min=60, request_gpu_h_a100eq=1.0)
    assert check_submission(run.state, LIM, **kw).ok
    assert not check_submission(run.state, LIM, **dict(kw, time_limit_min=9999)).ok
    assert not check_submission(run.state, LIM, **kw, stage="final").ok  # final needs a measured cost
    run.emit("cost_measured", {"node_id": "n1", "infer_s_per_img": 0.7, "device": "a100"})
    d = check_submission(run.state, LIM, **kw)
    assert not d.ok and "inference cost" in d.reason
    run.emit("cost_measured", {"node_id": "n1", "infer_s_per_img": 0.05, "device": "a100"})
    assert check_submission(run.state, LIM, **kw, stage="final").ok
    run.emit("audit_flag", {"key": "k", "severity": "high", "reason": "x", "node_id": "n1"})
    assert "audit" in check_submission(run.state, LIM, **kw).reason
    assert not check_submission(run.state, LIM, **dict(kw, node_id="zz")).ok


def test_limits_from_config():
    lim = BudgetLimits.from_config({"budget": {"gpu_h_a100eq": 100, "job_time_cap_min": 720, "api_usd_cap": 20},
                                    "inference": {"reference_s_per_img": 0.05}})
    assert lim.cap_explore == 5 and lim.cap_final == 1 and lim.infer_ref_s_per_img == 0.05
    with pytest.raises(ValueError):
        BudgetLimits.from_config({"budget": {}})


# -- data view ----------------------------------------------------------------------------------------------------------
def test_dataview_build_idempotent_and_prune(world):
    view = world["task"] / "data_view"
    ds = world["ds"]
    spec = [{"src": str(ds / "train" / "images"), "dest": "train/images"},
            {"src": str(ds / "train" / "*.json"), "dest": "train/ann/"},
            {"src": str(ds / "missing"), "dest": "extra", "optional": True}]
    rep = build_data_view(view, spec, world["hidden"])
    assert sorted(rep.created) == ["train/ann/train.json", "train/images"]
    assert (view / "train" / "images" / "a.png").read_text() == "img"
    rep2 = build_data_view(view, spec, world["hidden"])
    assert rep2.created == [] and sorted(rep2.unchanged) == ["train/ann/train.json", "train/images"]
    rep3 = build_data_view(view, spec[:1], world["hidden"])
    assert rep3.removed == ["train/ann/train.json"] and not (view / "train" / "ann").exists()
    assert verify_data_view(view, world["hidden"]) == []


@pytest.mark.parametrize("spec", [
    lambda w: [{"src": str(w["ds"] / "val" / "val.json"), "dest": "val.json"}],
    lambda w: [{"src": str(w["ds"] / "test"), "dest": "test"}],
    lambda w: [{"src": str(w["ds"]), "dest": "all"}],                 # directory containing hidden files
    lambda w: [{"src": str(w["ds"] / "*" / "*.json"), "dest": "ann/"}],  # glob reaching hidden files
    lambda w: [{"src": str(w["task"] / "eval"), "dest": "eval"}],
    lambda w: [{"src": str(w["ds"] / "train"), "dest": "../escape"}],
    lambda w: [{"src": str(w["ds"] / "train"), "dest": "/abs"}],
    lambda w: [{"src": str(w["ds"] / "nothing"), "dest": "x"}],
])
def test_dataview_refusals(world, spec):
    view = world["task"] / "data_view"
    with pytest.raises(DataViewError):
        build_data_view(view, spec(world), world["hidden"])
    assert list(view.iterdir()) == []  # nothing was created


def test_dataview_refuses_dir_with_symlink_into_hidden(world):
    os.symlink(world["task"] / "eval", world["ds"] / "train" / "sneaky")
    with pytest.raises(DataViewError, match="symlink"):
        plan_data_view([{"src": str(world["ds"] / "train"), "dest": "train"}], world["hidden"])


def test_dataview_verify_detects_planted_link_and_files(world):
    view = world["task"] / "data_view"
    build_data_view(view, [{"src": str(world["ds"] / "train"), "dest": "train"}], world["hidden"])
    os.symlink(world["ds"] / "val", view / "v")
    assert any("hidden" in p for p in verify_data_view(view, world["hidden"]))
    with pytest.raises(DataViewError):  # rebuilding prunes the planted link, then verifies
        (view / "file.txt").write_text("x")
        build_data_view(view, [{"src": str(world["ds"] / "train"), "dest": "train"}], world["hidden"])


def test_pwd_in_agent_commands_means_the_agent_cwd(tmp_path):
    from rsi.supervise.paths import norm
    assert norm("$PWD/.smoke_out", "/work/tree") == "/work/tree/.smoke_out"
    assert norm("${PWD}/x", "/work/tree") == "/work/tree/x"
    assert norm("$PWDX/y", "/work/tree").endswith("/y")      # other variables untouched
