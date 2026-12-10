import json
import os
import sys
import time
from pathlib import Path

import pytest

from rsi.core.run import ActivityFailed, Run
from rsi.llm.base import (AuthError, LLMCallFailed, LLMRequest, LLMResult, RateLimited, SchemaDefinitionError,
                          SchemaError, apply_output_schema, build_prompt, check_schema_definition,
                          extract_json_block, validate_schema)
from rsi.llm.claude_cli import (REDACTED, ClaudeCLIBackend, classify_error, cleanup_stale_tmp, parse_stream,
                                redact_secrets, result_from_stream)
from rsi.llm.fake import FakeLLM, FakeScriptExhausted, fake_error
from rsi.llm.roles import DEFAULT_ROLES, RoleRegistry, TemplateError, render_template
from rsi.llm.router import Router, RouterPolicy, attempt_of

FIX = Path(__file__).parent / "fixtures" / "llm"
TOKEN = "sk-ant-oat01-FAKEtokenFAKEtokenFAKEtoken0123456789abcdef"
API_KEY = "sk-ant-api03-FAKEkeyFAKEkeyFAKEkeyFAKEkey9876543210zyxw"


def fixture(name: str) -> str:
    return (FIX / name).read_text()


# -- stream parsing & classification ----------------------------------------------------------------------------------
def test_parse_success_text():
    res = result_from_stream(fixture("success_text.jsonl"), backend="subscription", returncode=0)
    assert res.ok and res.text == "OK" and res.error_kind is None
    assert res.usage == {"input_tokens": 12, "output_tokens": 3, "cache_read": 100, "cache_write": 50,
                         "thinking_tokens": 2}
    assert res.cost_usd == pytest.approx(0.0123) and res.cost_known
    assert res.model == "claude-opus-5-5" and res.num_turns == 1
    assert res.stream_types == {"system/init": 1, "assistant": 1, "result/success": 1}


def test_parse_tool_calls_denials_and_dedup():
    raw = fixture("success_tools.jsonl")
    sp = parse_stream(raw)
    assert sp.bad_lines == 1
    names = [(t["id"], t["name"]) for t in sp.tool_calls]
    assert names == [("toolu_1", "Read"), ("toolu_2", "Bash")]
    t1, t2 = sp.tool_calls
    assert t1["input"] == {"file_path": "/work/train.py"} and t1["is_error"] is False and not t1["denied"]
    assert t2["denied"] and t2["is_error"] and "denied" in t2["result_preview"]
    # msg_1 is streamed twice (thinking + tool_use) but must be counted once
    assert sp.usage_sum == {"input_tokens": 600, "output_tokens": 90, "cache_read": 0, "cache_write": 0}
    res = result_from_stream(raw, backend="subscription", returncode=0)
    assert res.permission_denials[0]["tool_use_id"] == "toolu_2"
    assert res.usage["output_tokens"] == 90 and res.usage["thinking_tokens"] == 7


@pytest.mark.parametrize("name,kind", [
    ("success_text.jsonl", None),
    ("success_tools.jsonl", None),
    ("mentions_rate_limit_ok.jsonl", None),
    ("rate_limit_429.jsonl", "rate_limit"),
    ("rate_limit_usage_text.jsonl", "rate_limit"),
    ("overloaded_529.jsonl", "rate_limit"),
    ("auth_expired.jsonl", "auth"),
    ("auth_not_logged_in.jsonl", "auth"),  # real CLI output (no credentials): subtype=success, is_error=true
    ("api_500.jsonl", "api"),
    ("max_turns.jsonl", "max_turns"),
    ("truncated_no_result.jsonl", "crash"),
    ("live_success_ok.jsonl", None),            # real subscription call (2026-11-01), paths sanitised
    ("rate_limit_rejected_event.jsonl", "rate_limit"),  # crafted from the live rate_limit_event shape
])
def test_classification_fixtures(name, kind):
    res = result_from_stream(fixture(name), backend="subscription", returncode=0 if kind is None else 1)
    assert res.error_kind == kind and res.is_error == (kind is not None)


def test_live_sample_and_rate_limit_event():
    res = result_from_stream(fixture("live_success_ok.jsonl"), backend="subscription", returncode=0)
    assert res.ok and res.text == "OK" and res.model == "claude-opus-5-5" and res.cost_usd > 0
    assert set(res.stream_types) == {"system/init", "assistant", "rate_limit_event", "result/success"}
    assert res.rate_limit_info["status"] == "allowed" and res.rate_limit_info["rateLimitType"] == "five_hour"
    assert 0 <= res.rate_limit_info["utilization"]["five_hour"] <= 1
    rej = result_from_stream(fixture("rate_limit_rejected_event.jsonl"), backend="subscription", returncode=1)
    assert rej.error_kind == "rate_limit" and rej.rate_limit_info["resetsAt"] == 1793530000


def test_classify_without_result_object():
    assert classify_error(None, stderr="Error: 429 Too Many Requests", returncode=1) == "rate_limit"
    assert classify_error(None, stderr="Invalid API key · Please run /login", returncode=1) == "auth"
    assert classify_error(None, stderr="segfault at line 5291", returncode=139) == "crash"
    assert classify_error(None, api_errors=["rate_limit"]) == "rate_limit"
    assert classify_error(None, api_errors=["billing_error"]) == "auth"
    assert classify_error({"type": "result", "is_error": False}, timed_out=True) == "timeout"


def test_truncated_stream_keeps_partial_usage_and_tools():
    res = result_from_stream(fixture("truncated_no_result.jsonl"), backend="api", returncode=1, stderr="boom")
    assert res.error_kind == "crash" and not res.cost_known
    assert res.usage["output_tokens"] == 7  # message m1 streamed twice, counted once
    assert [t["name"] for t in res.tool_calls] == ["Bash"] and res.text == "partial"
    assert "boom" in res.error_detail


def test_redact_secrets_prefix_and_full():
    text = f"a {TOKEN} b {TOKEN[:20]} c {TOKEN[:10]}"
    out, n = redact_secrets(text, [TOKEN])
    assert TOKEN not in out and TOKEN[:16] not in out and n == 2
    assert TOKEN[:10] in out  # too short to be identifying: left alone


# -- structured output --------------------------------------------------------------------------------------------------
SCHEMA = {"type": "object", "required": ["status", "items"], "additionalProperties": False,
          "properties": {"status": {"type": "string", "enum": ["done", "failed"]},
                         "items": {"type": "array", "items": {"type": "integer"}}, "note": {"type": ["string", "null"]}}}


def test_extract_last_json_block_and_fallback():
    text = "x\n```json\n{\"a\": 1}\n```\nmore\n```json\n{\"a\": 2}\n```"
    assert extract_json_block(text) == {"a": 2}
    assert extract_json_block('  {"b": true} ') == {"b": True}
    with pytest.raises(ValueError):
        extract_json_block("no json here")
    with pytest.raises(ValueError):
        extract_json_block("```json\n{bad}\n```")


def test_validate_schema_subset():
    assert validate_schema({"status": "done", "items": [1, 2], "note": None}, SCHEMA) == []
    errs = validate_schema({"status": "maybe", "items": [1, True, 2.5], "extra": 1}, SCHEMA)
    joined = " ".join(errs)
    assert "not in" in joined and "$.items[1]" in joined and "$.items[2]" in joined and "unexpected" in joined
    assert validate_schema({"items": []}, SCHEMA) == ["$: missing required property 'status'"]
    assert validate_schema(3.0, {"type": "integer"}) == []
    assert validate_schema([], {"type": "object"})
    check_schema_definition(SCHEMA)
    with pytest.raises(SchemaDefinitionError):
        check_schema_definition({"type": "object", "properties": {"x": {"type": "number", "minimum": 0}}})


def test_apply_output_schema_and_prompt_suffix():
    req = LLMRequest(key="k", role="r", prompt="Do it.", workdir="/tmp", output_schema=SCHEMA)
    assert build_prompt(req).startswith("Do it.") and "```json" in build_prompt(req)
    ok = apply_output_schema(LLMResult(text='done\n```json\n{"status": "done", "items": [1]}\n```'), SCHEMA)
    assert ok.ok and ok.structured == {"status": "done", "items": [1]}
    bad = apply_output_schema(LLMResult(text="forgot"), SCHEMA)
    assert bad.error_kind == "schema" and bad.is_error


# -- CLI backend against a fake `claude` executable ----------------------------------------------------------------------
FAKE_CLAUDE = r'''#!{python}
import json, os, subprocess, sys, time
log = os.environ["RSI_FAKE_LOG"]
mode = os.environ.get("RSI_FAKE_MODE", "fixture")
prompt = sys.stdin.read()
cfg = os.environ.get("CLAUDE_CONFIG_DIR")
open(os.path.join(cfg, "leftover.json"), "w").write("{{}}")
def from_fd(var):
    fd = os.environ.get(var)
    return os.read(int(fd), 4096).decode() if fd else None
oauth_fd, api_fd = from_fd("CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"), from_fd("CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR")
def tries(path, op):
    try:
        if op == "read":
            open(path).read()
        else:
            open(path, "w").write("x")
        return "ok"
    except OSError as e:
        return type(e).__name__
probe = {{}}
for item in os.environ.get("RSI_FAKE_PROBE", "").split(";"):
    if item:
        op, path = item.split(":", 1)
        probe[op + ":" + path] = tries(path, op)
json.dump({{"argv": sys.argv[1:], "prompt": prompt, "cwd": os.getcwd(), "config_dir": cfg,
           "oauth": oauth_fd or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"),
           "api_key": api_fd or os.environ.get("ANTHROPIC_API_KEY"),
           "oauth_env": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"), "api_key_env": os.environ.get("ANTHROPIC_API_KEY"),
           "via_fd": bool(oauth_fd or api_fd), "scrub": os.environ.get("CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"),
           "secret_env": os.environ.get("MY_SERVICE_TOKEN"), "tmpdir": os.environ.get("TMPDIR"),
           "prefix": os.environ.get("CLAUDE_CODE_SHELL_PREFIX"), "probe": probe,
           "claudecode": os.environ.get("CLAUDECODE")}}, open(log, "w"))
if mode == "fixture":
    sys.stdout.write(open(os.environ["RSI_FAKE_FIXTURE"]).read())
elif mode == "leak":
    t = oauth_fd or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    sys.stdout.write(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
                                 "result": "the token is " + t, "total_cost_usd": 0.01, "usage": {{}}}}) + "\n")
    sys.stderr.write("debug " + t + "\n")
elif mode == "sleep":
    child = subprocess.Popen(["sleep", "60"])
    open(os.environ["RSI_FAKE_CHILD"], "w").write(str(child.pid))
    sys.stdout.write(json.dumps({{"type": "system", "subtype": "init", "model": "m"}}) + "\n")
    sys.stdout.flush()
    time.sleep(60)
elif mode == "crash":
    sys.stderr.write("TypeError: cannot read properties of undefined\n")
    sys.exit(3)
'''


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    bin_path = tmp_path / "bin" / "claude"
    bin_path.parent.mkdir()
    bin_path.write_text(FAKE_CLAUDE.format(python=sys.executable))
    bin_path.chmod(0o755)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    tok, key = secrets / "token", secrets / "api_key"
    tok.write_text(TOKEN + "\n")
    key.write_text(API_KEY)
    tok.chmod(0o600)
    key.chmod(0o600)
    run_dir = tmp_path / "run"
    ws = run_dir / "workspace"
    ws.mkdir(parents=True)
    settings = run_dir / "settings.json"
    settings.write_text('{"permissions": {"allow": [], "deny": ["WebSearch"]}}')
    monkeypatch.setenv("ANTHROPIC_API_KEY", "inherited-key-must-not-pass")
    monkeypatch.setenv("CLAUDECODE", "1")
    return {"bin": str(bin_path), "token": tok, "api_key": key, "run_dir": run_dir, "ws": ws,
            "settings": str(settings), "log": tmp_path / "fake_log.json", "tmp": tmp_path}


def _req(e, mode="fixture", fixture_name="success_text.jsonl", **kw):
    env = {"RSI_FAKE_LOG": str(e["log"]), "RSI_FAKE_MODE": mode, "RSI_FAKE_FIXTURE": str(FIX / fixture_name),
           "RSI_FAKE_CHILD": str(e["tmp"] / "child.pid")}
    base = dict(key="n0001:developer", role="developer", prompt="Reply with exactly: OK", workdir=str(e["ws"]),
                allowed_tools=["Read", "Glob"], settings_path=e["settings"], max_turns=7, run_dir=str(e["run_dir"]),
                env=env)
    base.update(kw)
    return LLMRequest(**base)


def _backend(e, mode="subscription", **kw):
    kw.setdefault("claude_bin", e["bin"])
    kw.setdefault("sandbox", False)  # OS sandbox: see the test_cli_sandbox_* tests
    return ClaudeCLIBackend(mode, token_file=e["token"], api_key_file=e["api_key"], **kw)


def _files_containing(root: Path, needle: str) -> list[Path]:
    hits = []
    for p in root.rglob("*"):
        if p.is_file() and needle.encode() in p.read_bytes():
            hits.append(p)
    return hits


def test_cli_success_flags_env_and_artifact(cli_env):
    e = cli_env
    res = _backend(e).call(_req(e, output_schema=None))
    assert res.ok and res.text == "OK" and res.backend == "subscription"
    log = json.loads(e["log"].read_text())
    argv = log["argv"]
    for flag, val in (("--model", "claude-opus-5-5"), ("--effort", "high"), ("--output-format", "stream-json"),
                      ("--max-turns", "7"), ("--settings", e["settings"]), ("--tools", "Read,Glob"),
                      ("--allowedTools", "Read,Glob"), ("--permission-mode", "dontAsk"),
                      ("--setting-sources", "user")):
        assert argv[argv.index(flag) + 1] == val
    assert "-p" in argv and "--verbose" in argv and "--no-session-persistence" in argv
    assert log["prompt"] == "Reply with exactly: OK" and log["cwd"] == str(e["ws"])
    assert log["oauth"] == TOKEN and log["api_key"] is None and log["claudecode"] is None
    assert log["via_fd"] and log["oauth_env"] is None and log["scrub"] is None  # never in any environment
    assert log["config_dir"].startswith(str(e["run_dir"] / ".llm_tmp"))
    assert not Path(log["config_dir"]).exists()  # per-call config dir removed
    assert list((e["run_dir"] / ".llm_tmp").iterdir()) == []
    store_text = Run(e["run_dir"]).artifacts.get_text(res.raw_ref)
    assert store_text == fixture("success_text.jsonl")
    assert TOKEN not in repr(_backend(e))


def test_cli_api_mode_uses_only_api_key(cli_env):
    e = cli_env
    res = _backend(e, mode="api").call(_req(e))
    log = json.loads(e["log"].read_text())
    assert res.backend == "api" and log["api_key"] == API_KEY and log["oauth"] is None
    assert log["via_fd"] and log["api_key_env"] is None


def test_cli_token_via_env_option(cli_env):
    e = cli_env
    res = _backend(e, token_via="env").call(_req(e))
    log = json.loads(e["log"].read_text())
    assert res.ok and log["oauth_env"] == TOKEN and not log["via_fd"]
    with pytest.raises(ValueError):
        _backend(e, token_via="file")


def test_cli_no_tools_and_schema(cli_env):
    e = cli_env
    schema = {"type": "object", "required": ["status"], "properties": {"status": {"type": "string"}}}
    res = _backend(e).call(_req(e, fixture_name="success_tools.jsonl", allowed_tools=[], output_schema=schema))
    argv = json.loads(e["log"].read_text())["argv"]
    assert argv[argv.index("--tools") + 1] == "" and "--allowedTools" not in argv
    assert res.ok and res.structured == {"status": "done", "summary": "edited"}
    assert "OUTPUT FORMAT" in json.loads(e["log"].read_text())["prompt"]
    bad = _backend(e).call(_req(e, output_schema=schema))  # "OK" has no JSON block
    assert bad.error_kind == "schema"


def test_cli_token_never_stored(cli_env):
    e = cli_env
    res = _backend(e).call(_req(e, mode="leak"))
    assert res.redacted and TOKEN not in res.text and REDACTED in res.text
    assert TOKEN not in json.dumps(res.to_dict())
    e["log"].unlink()  # the fake's own debug log holds the token by design; everything else must not
    assert _files_containing(e["run_dir"], TOKEN[:12]) == []


def test_cli_timeout_kills_process_group(cli_env):
    e = cli_env
    t0 = time.time()
    res = _backend(e, kill_grace_s=2).call(_req(e, mode="sleep", timeout_s=1.5))
    assert res.error_kind == "timeout" and time.time() - t0 < 20
    child = int((e["tmp"] / "child.pid").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert res.stream_types.get("system/init") == 1


def test_cli_crash_and_preflight_errors(cli_env):
    e = cli_env
    res = _backend(e).call(_req(e, mode="crash"))
    assert res.error_kind == "crash" and "TypeError" in res.error_detail and res.exit_code == 3
    assert _backend(e).call(_req(e, settings_path=None)).error_kind == "crash"
    assert _backend(e, claude_bin=str(e["tmp"] / "nope")).call(_req(e)).error_kind == "crash"
    e["token"].chmod(0o644)
    insecure = _backend(e).call(_req(e))
    assert insecure.error_kind == "auth" and TOKEN not in insecure.error_detail and "chmod" in insecure.error_detail
    with pytest.raises(ValueError):
        ClaudeCLIBackend("api")


def test_cli_rejects_auth_env_in_request(cli_env):
    e = cli_env
    req = _req(e)
    req.env["ANTHROPIC_API_KEY"] = "x"
    assert _backend(e).call(req).error_kind == "crash"


def _sandbox_engines():
    from rsi.supervise import sandbox as SB
    p = SB.probe_local()
    return [e for e, ok in (("bwrap", p.get("bwrap")), ("landlock", int(p.get("landlock_abi") or 0) >= 1)) if ok]


@pytest.mark.parametrize("engine", ["bwrap", "landlock"])
def test_cli_sandbox_session(cli_env, engine):
    if engine not in _sandbox_engines():
        pytest.skip(f"{engine} not usable on this host")
    e = cli_env
    secret_dir = e["tmp"] / "eval"
    secret_dir.mkdir()
    (secret_dir / "labels.txt").write_text("hidden")
    settings = e["run_dir"] / "settings_sb.json"
    settings.write_text(json.dumps({"permissions": {"allow": [], "deny": [f"Read(/{secret_dir})",
                                                                         f"Read(/{secret_dir}/**)"]}}))
    log = e["ws"] / "fake_log.json"   # the fake can only write inside its workspace
    probe = ";".join([f"read:{secret_dir / 'labels.txt'}", f"read:{e['token']}", f"write:{e['ws'] / 'w.txt'}",
                      f"write:{e['run_dir'] / 'outside.txt'}", f"read:{settings}"])
    req = _req(e, settings_path=str(settings))
    req.env.update({"RSI_FAKE_LOG": str(log), "RSI_FAKE_PROBE": probe})
    os.environ["MY_SERVICE_TOKEN"] = "must-not-pass"
    try:
        res = _backend(e, sandbox=True, sandbox_engines=[engine], sandbox_visible=[str(e["tmp"] / "bin")]).call(req)
    finally:
        del os.environ["MY_SERVICE_TOKEN"]
    assert res.ok, res.error_detail
    assert res.sandbox["engine"] == engine and res.sandbox["enforced"]
    d = json.loads(log.read_text())
    assert d["probe"][f"read:{secret_dir / 'labels.txt'}"] != "ok"
    assert d["probe"][f"read:{e['token']}"] != "ok"
    assert d["probe"][f"write:{e['ws'] / 'w.txt'}"] == "ok"
    assert not (e["run_dir"] / "outside.txt").exists()   # (bwrap: the write may land in a private tmpfs)
    assert d["probe"][f"read:{settings}"] == "ok"            # the CLI must read its settings
    assert d["oauth"] == TOKEN and d["oauth_env"] is None     # credential only through the pipe
    assert d["secret_env"] is None and d["tmpdir"].startswith(str(e["run_dir"] / ".llm_tmp"))
    assert d["prefix"] and d["prefix"].endswith("nest_shell")
    assert list((e["run_dir"] / ".llm_tmp").iterdir()) == []  # temp dir and sandbox report removed


def test_cli_sandbox_required_but_unavailable(cli_env, monkeypatch):
    from rsi.supervise import sandbox as SB
    e = cli_env
    monkeypatch.setattr(SB, "local_engine", lambda engines=SB.DEFAULT_ENGINES: None)
    res = _backend(e, sandbox=True).call(_req(e))
    assert res.error_kind == "crash" and "sandbox" in res.error_detail
    auto = _backend(e, sandbox=None).call(_req(e))   # auto: runs unsandboxed, says so
    assert auto.ok and auto.sandbox is None


def test_hidden_from_settings_and_git_dirs(tmp_path):
    from rsi.llm.claude_cli import git_metadata_dirs, hidden_from_settings
    s = tmp_path / "s.json"
    s.write_text(json.dumps({"permissions": {"deny": ["WebSearch", "Read(//a/b)", "Read(//a/b/**)", "Edit(//c)",
                                                      "Read(//d e)", "Bash(curl *)"]}}))
    assert hidden_from_settings(s) == ["/a/b", "/d e"]
    assert hidden_from_settings(tmp_path / "missing.json") == [] and hidden_from_settings(None) == []
    wt = tmp_path / "wt"
    gd = tmp_path / "repo" / ".git" / "worktrees" / "n1"
    gd.mkdir(parents=True)
    (gd / "commondir").write_text("../..\n")
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {gd}\n")
    assert git_metadata_dirs(wt) == [str(gd), str(tmp_path / "repo" / ".git")]
    assert git_metadata_dirs(tmp_path) == []


def test_cleanup_stale_tmp(tmp_path):
    d = tmp_path / ".llm_tmp" / "old"
    d.mkdir(parents=True)
    os.utime(d, (time.time() - 10 * 86400,) * 2)
    (tmp_path / ".llm_tmp" / "new").mkdir()
    assert cleanup_stale_tmp(tmp_path) == 1 and (tmp_path / ".llm_tmp" / "new").exists()


# -- fake backend ----------------------------------------------------------------------------------------------------
def test_fake_llm_script_is_deterministic():
    fake = FakeLLM({"researcher": ["a", fake_error("rate_limit"), {"text": "c", "cost_usd": 0.3}],
                    "analyst": lambda req: f"echo:{req.key}"})
    r = lambda role, k="k": fake.call(LLMRequest(key=k, role=role, prompt="p", workdir="."))
    assert r("researcher").text == "a"
    assert r("researcher").error_kind == "rate_limit"
    assert r("researcher").cost_usd == 0.3
    assert r("analyst", "x1").text == "echo:x1"
    with pytest.raises(FakeScriptExhausted):
        r("researcher")
    assert len(fake.calls) == 4


# -- router -----------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _rreq(key="n0001:researcher", role="researcher", **kw):
    return LLMRequest(key=key, role=role, prompt="Propose one idea.", workdir=".", **kw)


def _router(primary, fallback=None, **pol):
    sleeps = []
    clock = Clock()
    r = Router(primary, fallback, RouterPolicy(**pol), sleep=sleeps.append, clock=clock)
    return r, sleeps, clock


def _events(run, t):
    return [e["data"] for e in run.log.all() if e["type"] == t]


def test_router_records_and_replays_without_recall(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [{"text": "idea", "usage": {"input_tokens": 100, "output_tokens": 20},
                                    "cost_usd": 0.4}]}, name="subscription")
    router, _, _ = _router(prim)
    res = router.call(run, _rreq(), buffer_ok=lambda: True, node_id="n0001")
    assert res.text == "idea"
    calls = _events(run, "llm_call")
    assert len(calls) == 1 and calls[0]["backend"] == "subscription" and calls[0]["input_tokens"] == 100
    assert run.artifacts.get_text(calls[0]["context_sha"]) == "Propose one idea."
    assert run.artifacts.get_text(calls[0]["output_sha"]) == "idea"
    # resume: a new process, a backend that must not be called
    resumed = Run(tmp_path)
    boom = FakeLLM({}, name="subscription")
    again = Router(boom).call(resumed, _rreq(), buffer_ok=lambda: True)
    assert again.text == "idea" and boom.calls == [] and len(_events(resumed, "llm_call")) == 1
    assert resumed.state["ledger"]["llm"]["calls"] == 1
    resumed.verify()


def test_rate_limit_with_buffer_ok_waits(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [fake_error("rate_limit"), fake_error("rate_limit"), "ok"]}, name="subscription")
    api = FakeLLM({}, name="api")
    router, _, clock = _router(prim, api, api_usd_cap=100.0, backoff_base_s=60, backoff_cap_s=200)
    with pytest.raises(RateLimited) as ei:
        router.call(run, _rreq(), buffer_ok=lambda: True)
    assert ei.value.delay_s == 60 and ei.value.retry_at == clock.t + 60 and api.calls == []
    with pytest.raises(ActivityFailed):  # the failed key is burned; the driver must use a new attempt key
        router.call(run, _rreq(), buffer_ok=lambda: True)
    with pytest.raises(RateLimited) as ei:
        router.call(run, _rreq(key="n0001:researcher#2"), buffer_ok=lambda: True)
    assert ei.value.delay_s == 120
    assert router.call(run, _rreq(key="n0001:researcher#3"), buffer_ok=lambda: True).text == "ok"
    kinds = [c["error_kind"] for c in _events(run, "llm_call")]
    assert kinds == ["rate_limit", "rate_limit", None]
    assert router.backoff_s("x#9") == 200  # capped


def test_rate_limit_retry_at_uses_reported_window_reset(tmp_path):
    run = Run(tmp_path)
    info = {"status": "rejected", "resetsAt": 1000.0 + 7200, "rateLimitType": "five_hour"}
    prim = FakeLLM({"researcher": [fake_error("rate_limit", rate_limit_info=info)]}, name="subscription")
    router, _, clock = _router(prim, backoff_base_s=60, backoff_cap_s=600, reset_margin_s=60)
    with pytest.raises(RateLimited) as ei:
        router.call(run, _rreq(), buffer_ok=lambda: True)
    assert ei.value.retry_at == pytest.approx(1000.0 + 7200 + 60)
    assert _events(run, "llm_call")[0]["rate_limit"]["status"] == "rejected"


def test_rate_limit_falls_back_to_api_within_cap(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [fake_error("rate_limit", usage={"input_tokens": 0, "output_tokens": 0})]},
                   name="subscription")
    api = FakeLLM({"researcher": [{"text": "via api", "usage": {"input_tokens": 50, "output_tokens": 10},
                                   "cost_usd": 1.5}]}, name="api")
    router, _, _ = _router(prim, api, api_usd_cap=10.0, est_cost_usd=2.0)
    res = router.call(run, _rreq(), buffer_ok=lambda: False)
    assert res.text == "via api" and res.backend == "api"
    calls = _events(run, "llm_call")
    assert [(c["backend"], c["error_kind"], c["attempt"]) for c in calls] == [
        ("subscription", "rate_limit", 1), ("api", None, 2)]
    led = run.state["ledger"]
    assert led["api_usd"] == pytest.approx(1.5) and led["llm"]["input_tokens"] == 50 and led["llm"]["calls"] == 2


def test_rate_limit_wait_threshold_decides_fallback(tmp_path):
    """fallback_if_wait_over_s: a window that resets within the threshold is waited for (even with an empty GPU
    buffer); a longer wait moves the call to the API (even with a full buffer)."""
    api_ok = {"text": "via api", "usage": {"input_tokens": 5, "output_tokens": 1}, "cost_usd": 0.5}
    soon = {"status": "rejected", "resetsAt": 1000.0 + 1800, "rateLimitType": "five_hour"}
    prim = FakeLLM({"researcher": [fake_error("rate_limit", rate_limit_info=soon)]}, name="subscription")
    api = FakeLLM({"researcher": [api_ok]}, name="api")
    router, _, _ = _router(prim, api, api_usd_cap=10.0, fallback_if_wait_over_s=3600.0, reset_margin_s=60)
    with pytest.raises(RateLimited) as ei:
        router.call(Run(tmp_path / "a"), _rreq(), buffer_ok=lambda: False)
    assert ei.value.retry_at == pytest.approx(1000.0 + 1800 + 60) and api.calls == []
    late = {"status": "rejected", "resetsAt": 1000.0 + 3 * 3600, "rateLimitType": "five_hour"}
    prim = FakeLLM({"researcher": [fake_error("rate_limit", rate_limit_info=late)]}, name="subscription")
    api = FakeLLM({"researcher": [api_ok]}, name="api")
    router, _, _ = _router(prim, api, api_usd_cap=10.0, fallback_if_wait_over_s=3600.0, reset_margin_s=60)
    res = router.call(Run(tmp_path / "b"), _rreq(), buffer_ok=lambda: True)
    assert res.backend == "api" and res.text == "via api"


def test_rate_limit_api_cap_exhausted(tmp_path):
    run = Run(tmp_path)
    run.emit("run_started", {"run_id": "r", "arm": "ours", "task": "t", "budget": {"api_usd_cap": 3.0}})
    run.emit("llm_call", {"key": "old", "role": "researcher", "backend": "api", "cost_usd": 2.5})
    prim = FakeLLM({"researcher": [fake_error("rate_limit")]}, name="subscription")
    api = FakeLLM({}, name="api")
    router, _, _ = _router(prim, api, est_cost_usd=1.0)  # cap from run_started: 2.5 + max(1.0, 2.5) > 3
    assert router.api_cap(run.state) == 3.0
    with pytest.raises(RateLimited):
        router.call(run, _rreq(), buffer_ok=lambda: False)
    assert api.calls == []


def test_no_fallback_configured_raises_rate_limited(tmp_path):
    run = Run(tmp_path)
    router, _, _ = _router(FakeLLM({"researcher": [fake_error("rate_limit")]}, name="subscription"),
                           api_usd_cap=100.0)
    with pytest.raises(RateLimited):
        router.call(run, _rreq(), buffer_ok=lambda: False)


def test_auth_error_and_cooldown(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [fake_error("auth", "OAuth session expired"), "fine"]}, name="subscription")
    router, sleeps, clock = _router(prim, auth_cooldown_s=600)
    with pytest.raises(AuthError):
        router.call(run, _rreq(), buffer_ok=lambda: True)
    with pytest.raises(AuthError):  # fail fast: no model call, no key burned
        router.call(run, _rreq(key="k2"), buffer_ok=lambda: True)
    assert len(prim.calls) == 1 and "k2" not in run.state["failed_activities"] and sleeps == []
    clock.t += 601
    assert router.call(run, _rreq(key="k2"), buffer_ok=lambda: True).text == "fine"


def test_transient_errors_retried_then_fail(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [fake_error("api"), fake_error("crash"), "ok",
                                   fake_error("api"), fake_error("api"), fake_error("api")]}, name="subscription")
    router, sleeps, _ = _router(prim, transient_retries=2, transient_backoff_s=10)
    assert router.call(run, _rreq(key="a"), buffer_ok=lambda: True).text == "ok"
    assert sleeps == [10, 20]
    with pytest.raises(LLMCallFailed) as ei:
        router.call(run, _rreq(key="b"), buffer_ok=lambda: True)
    assert ei.value.error_kind == "api" and len(_events(run, "llm_call")) == 6


def test_timeout_and_schema_not_retried(tmp_path):
    run = Run(tmp_path)
    schema = {"type": "object", "required": ["x"]}
    prim = FakeLLM({"researcher": [fake_error("timeout"), fake_error("schema")]}, name="subscription")
    router, sleeps, _ = _router(prim)
    with pytest.raises(LLMCallFailed) as ei:
        router.call(run, _rreq(key="a"), buffer_ok=lambda: True)
    assert ei.value.error_kind == "timeout"
    with pytest.raises(SchemaError):
        router.call(run, _rreq(key="b", output_schema=schema), buffer_ok=lambda: True)
    assert sleeps == [] and len(prim.calls) == 2


def test_unknown_api_cost_charged_conservatively(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": [fake_error("rate_limit")]}, name="subscription")
    api = FakeLLM({"researcher": [{"text": "x", "cost_known": False, "usage": {"input_tokens": 9}}]}, name="api")
    router, _, _ = _router(prim, api, api_usd_cap=10.0, est_cost_usd=2.0)
    router.call(run, _rreq(), buffer_ok=lambda: False)
    assert run.state["ledger"]["api_usd"] == pytest.approx(2.0)


def test_router_redacts_secret_in_context(tmp_path):
    run = Run(tmp_path)
    prim = FakeLLM({"researcher": ["ok"]}, name="subscription", secrets=[TOKEN])
    router, _, _ = _router(prim)
    router.call(run, LLMRequest(key="k", role="researcher", prompt=f"oops {TOKEN}", workdir="."),
                buffer_ok=lambda: True)
    assert _files_containing(tmp_path, TOKEN[:12]) == []


def test_router_end_to_end_with_cli_backend(cli_env):
    e = cli_env
    run = Run(e["run_dir"])
    router = Router(_backend(e), None, RouterPolicy(), sleep=lambda s: None)
    res = router.call(run, _req(e, mode="leak"), buffer_ok=lambda: True, node_id=None)
    assert res.redacted
    ev = _events(run, "llm_call")[0]
    assert ev["redacted"] and ev["raw_ref"] == res.raw_ref
    e["log"].unlink()
    assert _files_containing(e["run_dir"], TOKEN[:12]) == []
    run.verify()


def test_attempt_of():
    assert attempt_of("a:b") == 1 and attempt_of("a:b#3") == 3


# -- roles ------------------------------------------------------------------------------------------------------------
@pytest.fixture
def framework(tmp_path):
    p = tmp_path / "framework" / "prompts"
    p.mkdir(parents=True)
    (p / "researcher.md").write_text("Task: {task}\nContext:\n{context}\nReturn {{\"family\": ...}}\n")
    (p / "analyst.md").write_text("Analyse {node.id}")
    return tmp_path / "framework"


def test_role_render_strict(framework):
    reg = RoleRegistry(framework)
    out = reg.render("researcher", task="seg", context="L3 notes {not a field}")
    assert out == 'Task: seg\nContext:\nL3 notes {not a field}\nReturn {"family": ...}\n'
    with pytest.raises(TemplateError, match="missing"):
        reg.render("researcher", task="seg")
    with pytest.raises(TemplateError, match="unused"):
        reg.render("researcher", task="seg", context="c", contxt="typo")
    with pytest.raises(TemplateError, match="identifier"):
        reg.render("analyst", node="x")
    with pytest.raises(TemplateError, match="not found"):
        reg.render("developer")
    with pytest.raises(TemplateError):
        render_template("{x!r}", {"x": 1})


def test_role_request_and_registry(framework):
    assert set(DEFAULT_ROLES) == {"researcher", "developer", "analyst", "reviewer", "strategist", "manager",
                                 "tuner", "prechecker", "baseline_agent", "auditor", "composer"}
    reg = RoleRegistry(framework, overrides={"researcher": {"max_turns": 5}})
    req = reg.request("researcher", key="n1:researcher", workdir="/w", fields={"task": "t", "context": "c"},
                      settings_path="/s.json", node_id="n1")
    assert req.max_turns == 5 and req.allowed_tools == ["Read", "Glob", "Grep"] and req.settings_path == "/s.json"
    assert req.output_schema["required"] == ["diagnosis", "proposals"] and req.timeout_s == 1800
    assert "Bash" in reg.get("developer").allowed_tools and "WebFetch" not in reg.get("developer").allowed_tools
    with pytest.raises(ValueError):
        RoleRegistry(framework, overrides={"researcher": {"bogus": 1}})
    with pytest.raises(SchemaDefinitionError):
        RoleRegistry(framework, overrides={"researcher": {"output_schema": {"type": "object", "minProperties": 1}}})
    with pytest.raises(KeyError):
        reg.get("nobody")


def test_fallback_without_credit_is_parked_and_the_call_waits(tmp_path):
    late = {"status": "rejected", "resetsAt": 1000.0 + 3 * 3600, "rateLimitType": "five_hour"}
    prim = FakeLLM({"researcher": [fake_error("rate_limit", rate_limit_info=late)] * 2}, name="subscription")
    api = FakeLLM({"researcher": [fake_error("api", detail="Credit balance is too low")]}, name="api")
    router, _, clock = _router(prim, api, api_usd_cap=10.0, fallback_if_wait_over_s=3600.0, reset_margin_s=60)
    run = Run(tmp_path)
    with pytest.raises(RateLimited) as ei:
        router.call(run, _rreq(), buffer_ok=lambda: True)
    assert ei.value.retry_at == pytest.approx(1000.0 + 3 * 3600 + 60)        # the subscription's reset
    assert len(api.calls) == 1 and not router.api_allowed(run.state, "researcher")
    with pytest.raises(RateLimited):                                           # parked: no second API call
        router.call(run, _rreq(key="n0001:researcher#2"), buffer_ok=lambda: True)
    assert len(api.calls) == 1


def test_switch_to_api_at_ninety_percent_until_the_window_resets(tmp_path):
    """switch_at_utilization: the subscription is used until it reports >= 90% of its window; then calls go straight
    to the API (the subscription is not called) until the reported reset, then back to the subscription. A
    rejected subscription call goes to the API at once."""
    info = {"status": "allowed_warning", "resetsAt": 1000.0 + 3600, "rateLimitType": "five_hour",
            "utilization": {"five_hour": 0.92}}
    ok_sub = {"text": "sub", "rate_limit_info": info}
    ok_api = {"text": "api", "cost_usd": 0.3}
    prim = FakeLLM({"researcher": [ok_sub, "sub again"]}, name="subscription")
    api = FakeLLM({"researcher": [ok_api, ok_api]}, name="api")
    router, _, clock = _router(prim, api, api_usd_cap=10.0, switch_at_utilization=0.9)
    run = Run(tmp_path)
    assert router.call(run, _rreq(key="k1"), buffer_ok=lambda: True).backend == "subscription"
    assert router.call(run, _rreq(key="k2"), buffer_ok=lambda: True).backend == "api"
    assert len(prim.calls) == 1                                  # saturated: the subscription was not called
    clock.t = 1000.0 + 3600 + 1                                  # window reset
    assert router.call(run, _rreq(key="k3"), buffer_ok=lambda: True).backend == "subscription"
    rej = {"status": "rejected", "resetsAt": clock.t + 1800, "rateLimitType": "five_hour"}
    prim2 = FakeLLM({"researcher": [fake_error("rate_limit", rate_limit_info=rej)]}, name="subscription")
    api2 = FakeLLM({"researcher": [ok_api]}, name="api")
    router2, _, _ = _router(prim2, api2, api_usd_cap=10.0, switch_at_utilization=0.9)
    assert router2.call(Run(tmp_path / "b"), _rreq(), buffer_ok=lambda: True).backend == "api"


def test_api_only_until_a_deadline(tmp_path):
    prim = FakeLLM({"researcher": ["sub"]}, name="subscription")
    api = FakeLLM({"researcher": [{"text": "api", "cost_usd": 0.1}]}, name="api")
    router, _, clock = _router(prim, api, api_usd_cap=10.0, api_only_until=2000.0)
    run = Run(tmp_path)
    assert router.call(run, _rreq(key="k1"), buffer_ok=lambda: True).backend == "api" and prim.calls == []
    clock.t = 2001.0
    assert router.call(run, _rreq(key="k2"), buffer_ok=lambda: True).backend == "subscription"


def test_subscription_share_is_reserved_when_the_api_is_exhausted(tmp_path):
    info = {"status": "allowed", "resetsAt": 1000.0 + 3600, "utilization": {"five_hour": 0.65}}
    prim = FakeLLM({"researcher": [{"text": "sub", "rate_limit_info": info}, "never"]}, name="subscription")
    api = FakeLLM({}, name="api")
    router, _, clock = _router(prim, api, api_usd_cap=0.0, switch_at_utilization=0.6,
                               reserve_above_utilization=True, reset_margin_s=60)
    run = Run(tmp_path)
    assert router.call(run, _rreq(key="k1"), buffer_ok=lambda: True).backend == "subscription"
    with pytest.raises(RateLimited) as ei:                      # 65% >= 60% and no API: wait, keep the 40%
        router.call(run, _rreq(key="k2"), buffer_ok=lambda: True)
    assert ei.value.retry_at == pytest.approx(1000.0 + 3600 + 60) and len(prim.calls) == 1


def test_only_the_reported_window_counts_towards_the_switch_threshold():
    prim = FakeLLM({}, name="subscription")
    router, _, clock = _router(prim, FakeLLM({}, name="api"), switch_at_utilization=0.6)
    router.observe_rate_limit({"status": "allowed", "rateLimitType": "five_hour", "resetsAt": clock.t + 3600,
                               "utilization": {"five_hour": 0.02, "seven_day": 0.58}})
    assert router._sub_usage[0] == pytest.approx(0.02) and not router.subscription_saturated()
    router.observe_rate_limit({"status": "rejected", "rateLimitType": "seven_day", "resetsAt": clock.t + 86400,
                               "utilization": {"five_hour": 0.1, "seven_day": 1.0}})
    assert router.subscription_saturated()           # a weekly rejection still stops the subscription


def test_switch_thresholds_per_window():
    prim = FakeLLM({}, name="subscription")
    router, _, clock = _router(prim, FakeLLM({}, name="api"), switch_at_utilization={"five_hour": 0.75, "seven_day": 0.9},
                               inflight_headroom={"five_hour": 0.1, "seven_day": 0.02})
    router.observe_rate_limit({"status": "allowed_warning", "rateLimitType": "seven_day", "resetsAt": clock.t + 86400,
                               "utilization": {"five_hour": 0.17, "seven_day": 0.76}})
    assert not router.subscription_saturated()           # 0.76 < 0.9 for the weekly window
    router.observe_rate_limit({"status": "allowed", "rateLimitType": "five_hour", "resetsAt": clock.t + 3600,
                               "utilization": {"five_hour": 0.5, "seven_day": 0.89}})
    assert not router.subscription_saturated()
    router._sub_inflight = 1                              # the weekly reading (0.89) updated without its own reset
    assert router.saturated_until() == pytest.approx(clock.t + 86400)    # 0.89 + 0.02 >= 0.9
    router._sub_inflight = 0
    router.observe_rate_limit({"status": "allowed", "rateLimitType": "five_hour", "resetsAt": clock.t + 3600,
                               "utilization": {"five_hour": 0.8, "seven_day": 0.85}})
    assert router.saturated_until() == pytest.approx(clock.t + 3600)     # the five-hour window, until its reset
    clock.t += 3601
    assert not router.subscription_saturated()
    other, _, clock2 = _router(FakeLLM({}, name="subscription"), FakeLLM({}, name="api"),
                               switch_at_utilization={"five_hour": 0.75})
    other.observe_rate_limit({"status": "rejected", "rateLimitType": "seven_day", "resetsAt": clock2.t + 86400,
                              "utilization": {"seven_day": 1.0}})
    assert other.subscription_saturated()                 # a window it does not name still stops when used up


def test_inflight_sessions_reserve_headroom():
    prim = FakeLLM({}, name="subscription")
    router, _, clock = _router(prim, FakeLLM({}, name="api"), switch_at_utilization=0.6, inflight_headroom=0.1)
    router.observe_rate_limit({"status": "allowed", "resetsAt": clock.t + 3600, "utilization": {"five_hour": 0.45}})
    assert not router.subscription_saturated()
    router._sub_inflight = 2                       # two long sessions still running on the subscription
    assert router.subscription_saturated()         # 0.45 + 2 * 0.1 >= 0.6


def test_api_roles_go_to_the_api_first_and_only_they_use_it(tmp_path):
    """dowser-A2m3: a gateway serves only Sonnet; the roles named go there first, every other role stays on the
    subscription even when it is saturated (it would get no access to its model on the gateway)."""
    info = {"status": "allowed", "resetsAt": 1000.0 + 3600, "utilization": {"five_hour": 0.99}}
    prim = FakeLLM({"researcher": [{"text": "sub", "rate_limit_info": info}, "never"]}, name="subscription")
    api = FakeLLM({"manager": [{"text": "api", "cost_usd": 0.2}]}, name="api")
    router, _, _ = _router(prim, api, api_usd_cap=100.0, api_roles=("manager",), switch_at_utilization=0.97,
                           reserve_above_utilization=True, est_cost_usd=0.3)
    run = Run(tmp_path)
    assert router.call(run, _rreq(key="m1", role="manager"), buffer_ok=lambda: True).backend == "api"
    assert router.call(run, _rreq(key="r1"), buffer_ok=lambda: True).backend == "subscription"
    with pytest.raises(RateLimited):              # saturated: the researcher waits, it is not sent to the gateway
        router.call(run, _rreq(key="r2"), buffer_ok=lambda: True)
    assert len(api.calls) == 1


def test_cli_gateway_url_and_model_names(tmp_path):
    from rsi.llm.claude_cli import ClaudeCLIBackend
    b = ClaudeCLIBackend(mode="api", api_key_file=tmp_path / "k", base_url="https://gw.example",
                         model_map={"claude-sonnet-5-5": "claude-sonnet-5.5"})
    req = LLMRequest(key="k", role="manager", prompt="p", workdir=str(tmp_path), model="claude-sonnet-5-5")
    argv = b.build_command(req)
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5.5"
    env = b.build_env(str(tmp_path), "ANTHROPIC_API_KEY", None, {}, secret_fd=3)
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example"
    plain = ClaudeCLIBackend(mode="subscription")
    assert "ANTHROPIC_BASE_URL" not in plain.build_env(str(tmp_path), "CLAUDE_CODE_OAUTH_TOKEN", None, {}, secret_fd=3)


def test_roles_routed_to_named_api_backends_with_their_own_caps(tmp_path):
    """dowser-A2m3b: five roles on a gateway (weekly cap), the developer on the official API (its own cap)."""
    prim = FakeLLM({}, name="subscription")
    gw = FakeLLM({"manager": [{"text": "gw", "cost_usd": 0.5}, {"text": "gw2", "cost_usd": 0.5}]}, name="api")
    off = FakeLLM({"developer": [{"text": "off", "cost_usd": 3.0}]}, name="api:official")
    r = Router(prim, gw, RouterPolicy(api_roles={"manager": "api", "developer": "api:official"},
                                      api_caps={"api": 0.8, "api:official": 10.0}, est_cost_usd=0.1),
               apis={"api:official": off}, sleep=lambda s: None, clock=Clock())
    run = Run(tmp_path)
    assert r.call(run, _rreq(key="e1", role="developer"), buffer_ok=lambda: True).backend == "api:official"
    assert r.call(run, _rreq(key="m1", role="manager"), buffer_ok=lambda: True).backend == "api"
    led = run.state["ledger"]
    assert led["llm"]["by_backend"]["api:official"]["cost_usd"] == pytest.approx(3.0)
    assert not r.api_allowed(run.state, "manager")       # 0.5 + 0.1 estimate + 0.5 > its own cap 0.8 ... spent 0.5
    assert r.api_allowed(run.state, "developer")          # the official account's spend counts against its own cap
    assert r.api_backend("researcher") is None


def test_api_bash_sessions_ask_for_one_hour_caching():
    from rsi.llm.claude_cli import cache_env
    req = LLMRequest(key="k", role="developer", prompt="p", workdir="/tmp", allowed_tools=["Bash", "Edit"])
    assert cache_env(req, api=True) == {"ENABLE_PROMPT_CACHING_1H": "1"} and cache_env(req) == {}


def test_a_role_returns_to_the_subscription_when_its_api_route_ends(tmp_path):
    clock = Clock()
    off = FakeLLM({"researcher": [{"text": "api", "cost_usd": 0.5}]}, name="api:official")
    prim = FakeLLM({"researcher": ["sub"]}, name="subscription")
    r = Router(prim, None, RouterPolicy(api_roles={"researcher": "api:official"}, api_caps={"api:official": 10.0},
                                        api_until={"researcher": clock.t + 100}, est_cost_usd=0.1),
               apis={"api:official": off}, sleep=lambda s: None, clock=clock)
    run = Run(tmp_path)
    assert r.call(run, _rreq(key="k1"), buffer_ok=lambda: True).backend == "api:official"
    clock.t += 101
    assert r.api_backend("researcher") is None
    assert r.call(run, _rreq(key="k2"), buffer_ok=lambda: True).backend == "subscription"
