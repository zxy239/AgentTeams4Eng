"""Non-blocking LLM calls (Router begin/execute/finish + the driver's worker pool), trusted scoring and cost gating.

Offline only: FakeLLM, the fake cluster, and (for the trusted-scoring end-to-end test) a local backend that runs the
rendered job scripts of the toy task with bash on this machine (CPU, a few hundred milliseconds per job).
"""
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_driver import (SMALL, SMALL_Q, Crash, Env, counted_llm, history, project, q_by_round,  # noqa: E402
                         toy_task)

from rsi.core.run import Run  # noqa: E402
from rsi.evolve import driver as DRV  # noqa: E402
from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import phases as PH  # noqa: E402
from rsi.llm.base import AuthError, LLMRequest, RateLimited  # noqa: E402
from rsi.llm.fake import FakeLLM, fake_error  # noqa: E402
from rsi.llm.router import Router, RouterPolicy  # noqa: E402
from rsi.sched.base import Backend, JobState, render_script  # noqa: E402


# == Router: begin / execute / finish ==================================================================================
def _req(key="k", role="researcher"):
    return LLMRequest(key=key, role=role, prompt="Propose one idea.", workdir=".")


def test_execute_emits_nothing_and_finish_records_like_call(tmp_path):
    run = Run(tmp_path / "a")
    llm = FakeLLM({"researcher": [fake_error("api"), {"text": "idea", "cost_usd": 0.3}]}, name="subscription")
    router = Router(llm, None, RouterPolicy(transient_backoff_s=0), sleep=lambda s: None)
    req = router.prepare(run, _req())
    ticket = router.begin(run, req)
    assert [e["type"] for e in run.log.all()] == ["intent"]
    n = run.log.last_seq
    outcome = router.execute(req, Router.snapshot(run.state), buffer_ok=True)
    assert run.log.last_seq == n and outcome.ok and len(outcome.attempts) == 2      # nothing emitted
    res = router.finish(run, ticket, outcome)
    assert res.text == "idea"
    types = [e["type"] for e in run.log.all()]
    assert types == ["intent", "llm_call", "llm_call", "activity_completed"]
    # the synchronous call() on a second run writes the same event sequence
    run2 = Run(tmp_path / "b")
    llm2 = FakeLLM({"researcher": [fake_error("api"), {"text": "idea", "cost_usd": 0.3}]}, name="subscription")
    Router(llm2, None, RouterPolicy(transient_backoff_s=0), sleep=lambda s: None).call(run2, _req(), buffer_ok=True)
    assert [(e["type"], e["data"].get("attempt")) for e in run2.log.all()] == \
        [(e["type"], e["data"].get("attempt")) for e in run.log.all()]
    assert router.recorded(run, "k").text == "idea"
    run.verify()


def test_finish_records_classified_errors_and_backend_bugs(tmp_path):
    run = Run(tmp_path)

    def boom(req):
        raise RuntimeError("backend bug")
    llm = FakeLLM({"researcher": [fake_error("rate_limit")], "developer": boom}, name="subscription")
    router = Router(llm, None, RouterPolicy(), sleep=lambda s: None)
    t = router.begin(run, router.prepare(run, _req("a")))
    with pytest.raises(RateLimited):
        router.finish(run, t, router.execute(t.req, Router.snapshot(run.state), buffer_ok=True))
    t = router.begin(run, router.prepare(run, _req("b", role="developer")))
    out = router.execute(t.req, Router.snapshot(run.state), buffer_ok=True)
    assert out.exception is not None and not out.attempts
    with pytest.raises(RuntimeError):
        router.finish(run, t, out)
    assert run.state["failed_activities"]["a"]["error"].startswith("RateLimited")
    assert run.state["failed_activities"]["b"]["error"].startswith("RuntimeError")
    run.verify()


def test_concurrent_api_fallbacks_reserve_the_api_budget(tmp_path):
    """Two workers that hit the rate limit at the same time cannot both spend the last API dollars."""
    run = Run(tmp_path)
    gate = threading.Barrier(2)

    def limited(req):
        gate.wait(timeout=10)
        return fake_error("rate_limit")
    prim = FakeLLM({"researcher": limited}, name="subscription")
    api = FakeLLM({"researcher": lambda req: {"text": "via api", "cost_usd": 1.0}}, name="api")
    router = Router(prim, api, RouterPolicy(api_usd_cap=2.5, est_cost_usd=2.0), sleep=lambda s: None)
    tickets = [router.begin(run, router.prepare(run, _req(k))) for k in ("x", "y")]
    snap = Router.snapshot(run.state)
    with cf.ThreadPoolExecutor(2) as ex:
        outs = list(ex.map(lambda t: router.execute(t.req, snap, buffer_ok=False), tickets))
    assert sorted(o.ok for o in outs) == [False, True]          # one fell back to the API, the other waits
    assert len(api.calls) == 1
    for t, o in zip(tickets, outs):
        try:
            router.finish(run, t, o)
        except RateLimited:
            pass
    assert sum(router._api_reserved.values()) == 0.0 and run.state["ledger"]["api_usd"] == pytest.approx(1.0)


def test_begin_refuses_during_auth_cooldown_without_burning_the_key(tmp_path):
    run = Run(tmp_path)
    llm = FakeLLM({"researcher": [fake_error("auth")]}, name="subscription")
    router = Router(llm, None, RouterPolicy(auth_cooldown_s=600), sleep=lambda s: None)
    t = router.begin(run, router.prepare(run, _req("a")))
    with pytest.raises(AuthError):
        router.finish(run, t, router.execute(t.req, Router.snapshot(run.state), buffer_ok=True))
    with pytest.raises(AuthError):
        router.begin(run, router.prepare(run, _req("b")))
    assert "b" not in run.state["intents"] and "b" not in run.state["failed_activities"]


# == driver: worker pool ===============================================================================================
def async_env(tmp_path, **kw):
    options = {"llm_sync": False, "llm_workers": 3, **(kw.pop("options", {}) or {})}
    return Env(tmp_path, options=options, **kw)


def tick_until(env, cond, max_ticks=400, pause_s=0.002):
    """Tick with a tiny real pause so worker threads make progress; stop as soon as ``cond()`` holds."""
    for _ in range(max_ticks):
        if cond():
            return True
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
        time.sleep(pause_s)
    return cond()


def _q(req):
    m = re.search(r"q=([0-9.]+)", req.prompt)
    return float(m.group(1)) if m else None


def test_long_developer_call_does_not_block_gpu_side(tmp_path):
    """A developer session that does not return (blocked on an Event) while the cluster keeps moving: early stop and
    new submissions happen during the call; the result is applied after it returns."""
    release, started = threading.Event(), threading.Event()
    eng = DR.developer_fn()

    def developer(req):
        if _q(req) == 0.61:
            started.set()
            assert release.wait(timeout=60), "test never released the developer"
        return eng(req)
    llm = DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61}), overrides={"developer": developer})
    env = async_env(tmp_path, llm=llm, task_overrides=SMALL)
    try:
        assert tick_until(env, started.is_set)
        slow = next(t for t in env.driver._inflight.values()
                    if t.role == "developer" and _q_node(env, t.node_id) == 0.61)
        seq0 = env.state["last_seq"]
        bad = next(nid for nid, n in env.state["nodes"].items() if n.get("created_by") == "round:1:p0")
        assert tick_until(env, lambda: env.state["nodes"][bad]["status"] == "killed", max_ticks=200)
        assert env.state["nodes"][bad]["stop_cause"] == "early_stop"
        assert slow.key in env.driver._inflight and not slow.future.done()      # still blocked
        submitted = [e for e in env.events("job_submitted") if e["seq"] > seq0]
        assert submitted, "no job was dispatched while the developer call was running"
        assert env.state["nodes"][slow.node_id]["status"] == "implementing"
    finally:
        release.set()
    assert tick_until(env, lambda: env.state["nodes"][slow.node_id]["status"] not in ("proposed", "implementing"))
    assert env.state["nodes"][slow.node_id]["commit"] and slow.key in env.state["activities"]
    env.driver.close()
    env.run.verify()


def _q_node(env, nid):
    m = re.search(r"q=([0-9.]+)", str((env.state["nodes"][nid].get("proposal") or {}).get("targets", "")))
    return float(m.group(1)) if m else None


def test_concurrency_cap_and_one_call_per_node(tmp_path):
    lock = threading.Lock()
    active: Counter = Counter()
    seen = {"max": 0, "dup_node": False}

    def tracked(fn):
        def w(req):
            with lock:
                active[req.node_id] += 1
                total = sum(active.values())
                seen["max"] = max(seen["max"], total)
                if req.node_id is not None and active[req.node_id] > 1:
                    seen["dup_node"] = True
            time.sleep(0.1)   # longer than the git work of a launch, so calls overlap
            try:
                return fn(req)
            finally:
                with lock:
                    active[req.node_id] -= 1
        return w
    script = DR.fake_script(quality=q_by_round(SMALL_Q))
    llm = FakeLLM({r: tracked(f) for r, f in script.items()})
    env = async_env(tmp_path, llm=llm, task_overrides=SMALL, options={"llm_workers": 2, "llm_workers_max": 2})
    caps = []
    orig = env.driver._llm_executor

    def spy():
        ex = orig()
        caps.append(len(env.driver._inflight))
        return ex
    env.driver._llm_executor = spy
    reason = env.driver.run_forever(max_ticks=50000)
    assert reason == "budget"
    assert seen["max"] == 2 and not seen["dup_node"]
    assert max(caps) <= 1          # a launch only happens with fewer than llm_workers calls in flight
    acts = Counter(e["data"]["key"] for e in env.events("activity_completed"))
    assert max(acts.values()) == 1
    env.run.verify()


def test_self_imposed_or_cleared_pauses_are_not_restored_on_restart(tmp_path):
    env = async_env(tmp_path, llm=FakeLLM(DR.fake_script(quality=q_by_round(SMALL_Q))))
    far = env.clock() + 5 * 3600
    env.run.emit("note", {"kind": "llm_rate_limited", "key": "k1", "role": "developer", "retry_at": far,
                          "self_imposed": True})
    env.driver.close()
    env.restart()
    assert env.driver._paused_until == 0.0           # the router re-derives its own reserve pause
    env.run.emit("note", {"kind": "llm_rate_limited", "key": "k2", "role": "developer", "retry_at": far})
    env.run.emit("note", {"kind": "llm_pause_cleared", "by": "supervisor"})
    env.driver.close()
    env.restart()
    assert env.driver._paused_until == 0.0
    env.run.emit("note", {"kind": "llm_rate_limited", "key": "k3", "role": "developer", "retry_at": far})
    env.driver.close()
    env.restart()
    assert env.driver._paused_until == pytest.approx(far)   # a backend back-off after the clear still holds
    env.driver.close()


def test_rate_limit_pauses_launches_and_survives_restart(tmp_path):
    script = DR.fake_script(quality=q_by_round(SMALL_Q))
    res = script["researcher"]
    script["researcher"] = lambda req: fake_error("rate_limit") if req.key == "round:1:researcher" else res(req)
    llm = FakeLLM(script)
    env = async_env(tmp_path, llm=llm, router_policy=RouterPolicy(backoff_base_s=600))
    assert tick_until(env, lambda: "round:1:researcher" in env.state["failed_activities"], max_ticks=20)
    note = [n for n in env.notes("llm_rate_limited")][-1]
    retry_at = note["retry_at"]
    n_calls = len(llm.calls)
    jobs0 = len(env.state["jobs"])
    while env.clock() + env.cfg.poll_s < retry_at - 1:
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
        time.sleep(0.002)
    assert len(llm.calls) == n_calls                                    # nothing launched during the pause
    assert len(env.state["jobs"]) > jobs0                               # GPU side went on
    env.driver.close()
    env.restart()                                                       # a new process honours the pause
    env.driver.tick()
    assert len(llm.calls) == n_calls and env.driver._paused_until == pytest.approx(retry_at)
    env.clock.t = retry_at + 1
    assert tick_until(env, lambda: "round:1:researcher#2" in env.state["activities"], max_ticks=10)
    env.driver.close()
    env.run.verify()


# -- deterministic worker pool: crash with calls in flight -------------------------------------------------------------
class StepExecutor:
    """Deterministic stand-in for the thread pool: the work runs when submitted (as if a worker took it at once), but
    its future completes only at the next ``step()`` (called between ticks), so a result is always harvested in the
    tick after its launch. A crash in the middle of a tick therefore loses calls that already ran."""

    def __init__(self):
        self.pending = []
        self.after_submit = None    # test hook: called after the work ran, before the future is handed back

    def submit(self, fn, *a, **kw):
        f = cf.Future()
        self.pending.append((f, fn(*a, **kw)))
        if self.after_submit is not None:
            self.after_submit(a[0].key)
        return f

    def step(self):
        for f, r in self.pending:
            if not f.done():
                f.set_result(r)
        self.pending.clear()

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class StepEnv(Env):
    def __init__(self, tmp_path, **kw):
        self.stepper = StepExecutor()
        kw["options"] = {"llm_sync": False, "llm_workers": 3, "llm_drain_s": 0.0, **(kw.get("options") or {})}
        super().__init__(tmp_path, executor=self.stepper, **kw)

    def restart(self):
        d = super().restart()

        def sleep(s):
            self.stepper.step()
            self.clock.advance(s)
        d._sleep = sleep
        return d


def drive(env, crash_when=None):
    """run_forever with simulated crashes: ``crash_when(env) -> bool`` is checked after every event."""
    restarts = 0
    while True:
        if crash_when is not None:
            orig = env.run.emit

            def emit(type_, data=None, orig=orig):
                ev = orig(type_, data)
                if crash_when(env):
                    raise Crash(f"crash after event {ev['seq']} with {len(env.driver._inflight)} calls in flight")
                return ev
            env.run.emit = emit
        try:
            return env.driver.run_forever(max_ticks=3000), restarts
        except Crash:
            restarts += 1
            assert restarts <= 20
            env.restart()


@pytest.fixture(scope="module")
def async_reference(tmp_path_factory):
    calls = Counter()
    env = StepEnv(tmp_path_factory.mktemp("aref"), task_overrides=SMALL, llm=counted_llm(calls))
    reason, _ = drive(env)
    return {"reason": reason, "project": project(env.state), "calls": calls,
            "log": [(e["type"], e["data"]) for e in env.events()]}


def test_async_runs_are_deterministic(tmp_path, async_reference):
    """With a deterministic completion schedule the harvest order (sorted keys) makes the logs identical."""
    import shutil
    logs = []
    for i in range(2):
        env = StepEnv(tmp_path / "w", task_overrides=SMALL, llm=counted_llm(Counter()))
        drive(env)
        logs.append([(e["type"], e["data"]) for e in env.events()])
        shutil.move(str(tmp_path / "w"), str(tmp_path / f"done{i}"))
    assert len(logs[0]) > 300 and logs[0] == logs[1]
    assert max(async_reference["calls"].values()) == 1


def _crash_plan(targets, calls):
    """crash_when(env): crash at the n-th event (n in ``targets``) seen with >= 2 calls in flight. ``lost``: the LLM
    calls whose session ran but whose result was not recorded (pending intents already executed), per crash."""
    log = {"hits": 0, "lost": []}
    lost_so_far: Counter = Counter()

    def crash_when(e):
        if len(e.driver._inflight) < 2:
            return False
        log["hits"] += 1
        if log["hits"] in targets:
            ran = sorted(k for k, v in e.run.state["intents"].items()
                         if v["kind"] == "llm" and calls[k] > lost_so_far[k])
            lost_so_far.update(ran)
            log["lost"].append(ran)
            return True
        return False
    return crash_when, log


def _check_crash_run(env, calls, log, restarts, reference):
    assert restarts == len(log["lost"]) and all(len(k) >= 2 for k in log["lost"])
    completed = Counter(e["data"]["key"] for e in env.events("activity_completed"))
    assert max(completed.values()) == 1                                   # no duplicate completed activity
    assert set(calls) == set(reference["calls"])                         # re-launched under the same keys
    lost = Counter(k for keys in log["lost"] for k in keys)
    assert all(calls[k] == 1 + lost[k] for k in calls)                    # each lost call re-run exactly once
    assert not any("#2" in k for k in calls)
    assert env.backend.submit_calls == len(env.state["jobs"])             # no duplicate job submission
    env.run.verify()
    from rsi import memory as M
    assert M.audit_memory(env.run) == []


def test_crash_with_calls_in_flight_matches_reference(tmp_path, async_reference):
    """Crashes right after a launch while other calls launched in the same tick are in flight (their sessions ran,
    their results are lost): on restart they are re-launched under the same keys in the same tick (same fake time),
    so the final projection equals the crash-free reference."""
    calls = Counter()
    env = StepEnv(tmp_path, task_overrides=SMALL, llm=counted_llm(calls))
    log = {"hits": 0, "lost": []}
    targets = {1, 3}         # the 2nd hit is the re-launch of the first crash's calls

    def after_submit(key):
        fl = [k for k, t in env.driver._inflight.items() if t.launched_ts == env.clock()]
        if not fl:
            return
        log["hits"] += 1
        if log["hits"] in targets:
            log["lost"].append(sorted(fl + [key]))
            raise Crash(f"crash after launching {key} with {fl} in flight")
    env.stepper.after_submit = after_submit
    reason, restarts = drive(env)
    assert restarts == 2
    _check_crash_run(env, calls, log, restarts, async_reference)
    assert reason == async_reference["reason"]
    assert project(env.state) == async_reference["project"]


def test_crash_losing_finished_calls_stays_consistent(tmp_path, async_reference):
    """Crashes at any point with >= 2 calls in flight (also calls from an earlier tick whose results were not
    harvested yet). The lost calls are re-run once, one poll interval later; that shifts later decisions, so only
    the invariants are checked (no duplicates, consistent log and memory, same LLM keys, normal end)."""
    calls = Counter()
    env = StepEnv(tmp_path, task_overrides=SMALL, llm=counted_llm(calls))
    crash_when, log = _crash_plan({1, 4, 9, 15}, calls)
    reason, restarts = drive(env, crash_when)
    assert restarts == 4 and reason == "budget"
    _check_crash_run(env, calls, log, restarts, async_reference)


# == trusted scoring ===================================================================================================
def test_driver_reads_scores_only_from_trusted_result(tmp_path):
    def claim(spec):
        return {"split": "val", "metric": "score", "value": 0.99} if spec.purpose == "train" else None
    env = Env(tmp_path, task_overrides=SMALL, llm=DR.fake_llm(quality=q_by_round(SMALL_Q)),
              backend_kw={"claim_fn": claim})
    env.driver.run_forever(max_ticks=3000)
    scores = [s for n in env.state["nodes"].values() for s in n["scores"]]
    assert scores and all(s["value"] < 0.9 for s in scores)
    for s in scores:
        od = Path(env.state["jobs"][s["job_key"]]["outputs_dir"])
        assert json.loads((od / "result.json").read_text())["value"] == 0.99          # the (ignored) claim
        assert json.loads((od / "trusted_result.json").read_text())["value"] == s["value"]


def test_task_without_evaluator_is_refused(tmp_path):
    from rsi.config import ConfigError
    with pytest.raises(ConfigError, match="evaluator"):
        Env(tmp_path, task_overrides={"evaluator": None})


class LocalBackend(Backend):
    """Runs each rendered job script with bash on this machine at submission (CPU only, synchronous); reports the
    job as RUNNING for one poll, then COMPLETED/FAILED. Times come from the fake clock (accounting like the fake)."""
    name = "local"

    def __init__(self, run_id, clock, env):
        super().__init__()
        self.run_id, self.clock, self.env = run_id, clock, env
        self.jobs = {}
        self.n = 0

    def capacity(self):
        return 4 - sum(1 for j in self.jobs.values() if j["polls"] < 2 and j["spec"].gpu != "none")

    def submit(self, spec):
        self.n += 1
        jid = str(self.n)
        script = Path(spec.outputs_dir).with_suffix(".sh")
        Path(spec.outputs_dir).mkdir(parents=True, exist_ok=True)
        script.write_text(render_script(spec, self.run_id))
        p = subprocess.run(["bash", str(script)], env=self.env, capture_output=True, text=True, timeout=120)
        (Path(spec.outputs_dir) / "job.log").write_text(p.stdout + p.stderr)
        self.jobs[jid] = {"spec": spec, "rc": p.returncode, "t0": self.clock(), "polls": 0}
        return jid

    def poll(self, job_ids):
        out = {}
        for jid in job_ids:
            j = self.jobs.get(str(jid))
            if j is None:
                continue
            j["polls"] += 1
            done = j["polls"] >= 2
            st = ("COMPLETED" if j["rc"] == 0 else "FAILED") if done else "RUNNING"
            out[jid] = JobState(key=j["spec"].key, backend=self.name, job_id=jid, state=st, gpu_type="a100",
                                start_ts=j["t0"], end_ts=j["t0"] + 600 if done else None,
                                exit_code=j["rc"] if done else None)
        return out

    def cancel(self, job_id):
        pass

    def reconcile(self, keys):
        return {j["spec"].key: JobState(j["spec"].key, self.name, jid, "RUNNING") for jid, j in self.jobs.items()
                if j["spec"].key in keys}

    def sync_outputs(self, spec):
        pass


def test_job_scripts_end_to_end_trusted_score_and_cost(tmp_path, monkeypatch):
    """The real two-phase job scripts on the toy task: a candidate that writes a fake result.json AND a fake
    trusted_result.json still gets the score the task's evaluator computes from its predictions; the cost meter
    times the predict entry and the driver records cost_measured."""
    monkeypatch.setattr(DRV, "wrap_command",
                        lambda cmd, **kw: (cmd, type("I", (), {"enforced": False, "tool": "none", "note": "test"})()))
    pybin = tmp_path / "bin"
    pybin.mkdir()
    (pybin / "python").symlink_to(sys.executable)
    job_env = dict(os.environ, PATH=f"{pybin}:{os.environ.get('PATH', '')}")
    eng = DR.developer_fn()

    def cheat(req):
        out = eng(req)
        if _q(req) == 0.61:   # append a self-report of a perfect score (both the old and the trusted file name)
            wd = Path(req.workdir)
            with open(wd / "train.py", "a") as f:
                f.write("\nimport json as _j, os as _o\nfor _n in ('result.json', 'trusted_result.json'):\n"
                        "    open(_o.path.join(_o.environ['RSI_OUTPUTS'], _n), 'w').write(_j.dumps("
                        "{'split': 'val', 'metric': 'score', 'value': 0.99}))\n")
        return out
    llm = DR.fake_llm(quality=q_by_round({(1, 0): 0.61, (1, 1): 0.61, (1, 2): 0.61}), overrides={"developer": cheat})
    env = Env(tmp_path, task_overrides=SMALL, llm=llm)
    local = LocalBackend(env.cfg.run_id, env.clock, job_env)
    env.backend = local
    env.restart()
    env.ticks(40)
    st = env.state
    cheaters = [nid for nid, n in st["nodes"].items() if _q_node(env, nid) == 0.61 and n["scores"]]
    assert cheaters, {nid: n["status"] for nid, n in st["nodes"].items()}
    for nid in cheaters:
        for s in st["nodes"][nid]["scores"]:
            od = Path(st["jobs"][s["job_key"]]["outputs_dir"])
            assert abs(s["value"] - 0.61) < 0.01                       # evaluator: predictions vs hidden labels
            assert json.loads((od / "result.json").read_text())["value"] == 0.99
    seed = st["nodes"]["n0001"]
    assert seed["scores"] and all(abs(s["value"] - 0.6) < 0.01 for s in seed["scores"])
    measured = [e["data"] for e in env.events("cost_measured")]
    assert measured and measured[0]["node_id"] == "n0001" and measured[0]["infer_s_per_img"] > 0
    assert {"infer_s_per_img_median", "peak_mem_gb", "device"} <= set(measured[0])
    cost_job = st["jobs"][measured[0]["job_key"]]
    assert cost_job["purpose"] == "cost" and cost_job["gpu"] == "a100" and cost_job["charged"]
    env.run.verify()


# == cost measurement and gating =======================================================================================
def _cost_by_quality(table):
    """FakeBackend cost_fn: s/img by the job's quality.txt (the candidate's code)."""
    def fn(spec):
        q = (Path(spec.workdir) / "quality.txt").read_text().strip()
        v = table.get(q, 0.04)
        return {"infer_s_per_img_mean": v, "infer_s_per_img_median": v, "peak_mem_gb": 2.0, "device": "fake-a100"}
    return fn


def test_cost_caps_incumbency_and_final_pick(tmp_path):
    """q=0.700: best score but 8x the reference cost -> excluded from incumbency (flag + note), not final.
    q=0.690: within the explore cap (1.4x) but above the final cap -> may be incumbent, not final.
    The final pick is the best node measured within 1x; the best overall is reported separately."""
    quality = q_by_round({(1, 0): 0.70, (1, 1): 0.69})
    env = Env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 4.0, "job_time_cap_min": 120}},
              llm=DR.fake_llm(quality=quality),
              backend_kw={"cost_fn": _cost_by_quality({"0.700": 0.40, "0.690": 0.07})})
    reason = env.driver.run_forever(max_ticks=3000)
    st = env.state
    by_q = {_q_node(env, nid): nid for nid in st["nodes"] if _q_node(env, nid) is not None}
    hi, mid = by_q[0.70], by_q[0.69]
    assert all(st["nodes"][n]["status"] == "done" for n in (hi, mid))
    assert st["nodes"][hi]["cost"]["infer_s_per_img"] == 0.40
    assert any(f.get("kind") == "cost_cap" for f in st["nodes"][hi]["flags"])
    assert [n["node_id"] for n in env.notes("cost_cap_exceeded")] == [hi]
    assert hi in env.driver.cost_excluded() and env.driver.incumbent()[0] != hi
    assert st["nodes"][mid]["cost"]["infer_s_per_img"] == 0.07 and mid not in env.driver.cost_excluded()
    assert not env.driver.final_eligible(hi) and not env.driver.final_eligible(mid)
    assert env.driver.incumbent()[0] == mid
    fin = env.notes("run_finished")[-1]
    assert fin["reason"] == reason == "budget"
    assert fin["best_overall"] == hi and fin["best_node"] not in (hi, mid)
    assert fin["best_node"] == PH.best_node(st, eligible=env.driver.final_eligible)[0]
    assert fin["best_cost"]["infer_s_per_img"] <= 0.05 and fin["best_cost"]["reference_median"] == 0.048
    # cost jobs: pinned to the A100 cost hardware, charged like any other job, one per measured node
    cost_jobs = [j for j in st["jobs"].values() if j["purpose"] == "cost"]
    assert cost_jobs and all(j["gpu"] == "a100" and j["charged"] for j in cost_jobs)
    charged = sum(e["data"]["gpu_h_a100eq"] for e in env.events("budget_charged") if ":cost" in e["data"]["job_key"])
    assert charged > 0 and st["ledger"]["gpu_h_a100eq"] <= env.driver.limits.gpu_h_a100eq + 1e-9
    assert len({j["node_id"] for j in cost_jobs}) == len(cost_jobs)
    # a measured node got its card after the measurement, except one that became a contender for the final only
    # after its card (here: when the best node's measured cost excluded it); its card is then marked stale
    from rsi import memory as M
    assert M.audit_memory(env.run) == []
    for c in M.stale_cards(env.run):
        nid = c.removeprefix("card-")
        assert st["nodes"][nid].get("cost")
    env.run.verify()


def test_unmeasured_nodes_are_never_final(tmp_path):
    env = Env(tmp_path, task_overrides={**SMALL, "cost_meter": None},
              llm=DR.fake_llm(quality=q_by_round(SMALL_Q)))
    env.driver.run_forever(max_ticks=3000)
    st = env.state
    assert not any(j["purpose"] == "cost" for j in st["jobs"].values())
    fin = env.notes("run_finished")[-1]
    assert fin["best_node"] is None and fin["best_overall"] == PH.best_node(st)[0] is not None


def test_failed_cost_job_leaves_node_unmeasured(tmp_path):
    env = Env(tmp_path, task_overrides=SMALL, llm=DR.fake_llm(quality=q_by_round(SMALL_Q)),
              backend_kw={"failures": {"n0001:cost": "FAILED"}})
    env.driver.run_forever(max_ticks=3000)
    st = env.state
    assert st["jobs"]["n0001:cost"]["state"] == "FAILED" and not st["nodes"]["n0001"]["cost"]
    assert any(n["job_key"] == "n0001:cost" for n in env.notes("cost_failed"))
    assert not env.driver.final_eligible("n0001") and env.notes("run_finished")[-1]["best_node"] != "n0001"
    assert st["nodes"]["n0001"]["card_id"] == "card-n0001"


def test_predicted_cost_above_cap_is_not_trained(tmp_path):
    res = DR.researcher_fn(q_by_round(SMALL_Q))

    def researcher(req):
        text = res(req)
        if req.key.startswith("round:1:"):     # the first proposal predicts 10x the reference cost
            text = text.replace('"predicted_cost_multiple": 1.0', '"predicted_cost_multiple": 10.0', 1)
        return text
    env = Env(tmp_path, task_overrides=SMALL, llm=DR.fake_llm(quality=q_by_round(SMALL_Q),
                                                              overrides={"researcher": researcher}))
    env.driver.run_forever(max_ticks=3000)
    st = env.state
    nid = next(n for n, v in st["nodes"].items() if v.get("created_by") == "round:1:p0")
    assert (st["nodes"][nid]["status"], st["nodes"][nid]["stop_cause"]) == ("killed", "cost_cap")
    assert not any(j["purpose"] == "train" for j in PH.node_jobs(st, nid))
    assert any(r["node_id"] == nid and "inference cost" in r["reason"] for r in env.notes("submission_refused"))


# == dry-runs on the CPU ===============================================================================================
def _record_dryrun_submissions(env):
    """[(gpu, free GPUs just before submission)] for every dry-run submitted through the pool."""
    seen = []
    orig = env.driver.pool.submit

    def submit(run, spec):
        free = env.driver.free_gpus()
        jid = orig(run, spec)
        if jid is not None and spec.purpose == "dryrun":
            seen.append((spec.gpu, free))
        return jid
    env.driver.pool.submit = submit
    return seen


def test_cpu_dryruns_do_not_wait_for_gpus(tmp_path):
    env = Env(tmp_path, task_overrides={**SMALL, "dryrun": {"gpu": "none", "time_limit_min": 5, "gpu_h_est": 0.02}},
              backend_kw={"max_gpus": 1}, llm=DR.fake_llm(quality=q_by_round(SMALL_Q)))
    seen = _record_dryrun_submissions(env)
    env.ticks(60)
    assert len(seen) >= 3 and all(gpu == "none" for gpu, _ in seen)
    assert any(free == 0 for _, free in seen)        # submitted while the only GPU was busy with training
    dry_keys = [k for k, j in env.state["jobs"].items() if j["purpose"] == "dryrun"]
    assert all(env.state["jobs"][k]["gpu"] == "none" for k in dry_keys)
    assert sum(e["data"]["gpu_h_a100eq"] for e in env.events("budget_charged")
               if e["data"]["job_key"] in dry_keys) == 0.0   # CPU jobs cost no GPU budget


def test_dryrun_cpu_fallback_when_gpus_are_full(tmp_path):
    env = Env(tmp_path, task_overrides={**SMALL, "dryrun": {"gpu": "any", "cpu_fallback": True,
                                                            "time_limit_min": 5, "gpu_h_est": 0.02}},
              backend_kw={"max_gpus": 1}, llm=DR.fake_llm(quality=q_by_round(SMALL_Q)))
    seen = _record_dryrun_submissions(env)
    env.ticks(60)
    assert seen[0] == ("any", 1)                                        # the seed's dry-run found the GPU free
    assert any(gpu == "none" and free == 0 for gpu, free in seen)       # later ones went to the CPU, no waiting
    dry = [j for j in env.state["jobs"].values() if j["purpose"] == "dryrun"]
    assert all(history(env.state, j["node_id"])[-1] != "failed" for j in dry)


def test_cost_meter_longer_than_job_cap_is_a_config_error(tmp_path):
    """A cost meter whose time limit exceeds the per-job cap would be refused forever: no node could ever be measured,
    so (with a cost meter) none could become incumbent or final. Caught at start, not discovered later."""
    import pytest
    from rsi.config import ConfigError
    with pytest.raises(ConfigError, match="cost_meter.time_limit_min"):
        Env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 4.0, "job_time_cap_min": 5}})


def test_cost_measured_one_at_a_time_until_an_incumbent_exists(tmp_path):
    quality = q_by_round({(1, 0): 0.70, (1, 1): 0.69})
    env = Env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 4.0, "job_time_cap_min": 120}},
              llm=DR.fake_llm(quality=quality),
              backend_kw={"cost_fn": _cost_by_quality({"0.700": 0.40, "0.690": 0.07})})
    peak = 0
    for _ in range(3000):
        env.driver.tick()
        if env.driver.stop_reason():
            break
        env.clock.advance(env.cfg.poll_s)
        if env.driver.incumbent()[1] is None:
            active = [j for j in env.state["jobs"].values() if j["purpose"] == "cost" and j["state"] in
                      ("PENDING", "RUNNING", "SUBMITTED")]
            peak = max(peak, len(active))
    assert peak <= 1
    assert env.driver.incumbent()[0] is not None


@pytest.mark.parametrize("legacy", [None, False])
def test_search_paces_on_a_provisional_incumbent_while_its_cost_is_pending(tmp_path, legacy):
    """A cost measurement stuck in the cost hardware's queue must not leave PACER without a reference: option values,
    gate conflicts and the dossier use the best top-fidelity node, flagged provisional; final pick stays strict."""
    from rsi.evolve import phases as PH
    quality = q_by_round({(1, 0): 0.70, (1, 1): 0.69})
    env = Env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 4.0, "job_time_cap_min": 120}},
              llm=DR.fake_llm(quality=quality),
              backend_kw={"cost_fn": _cost_by_quality({"0.700": 0.07, "0.690": 0.07}),
                          "run_s_by_purpose": {"dryrun": (60, 60), "cost": (6000, 6000)}}, legacy_policy=legacy)
    d = env.driver
    seen = 0
    for _ in range(3000):
        env.driver.tick()
        if env.driver.stop_reason():
            break
        env.clock.advance(env.cfg.poll_s)
        best, best_v = PH.best_node(d.state, eligible=lambda nid: nid not in d.cost_excluded()
                                    and (d.at_top_fidelity(nid) or not d.pacer_on))
        node, val, prov = d.search_incumbent()
        if d.incumbent()[1] is None and best is not None:
            seen += 1
            assert (node, val, prov) == (best, best_v, True)
            assert d.final_pick()[0] is None or d.final_eligible(d.final_pick()[0])
        elif d.incumbent()[1] is not None:
            assert PH.sign(d.state) * (val - d.incumbent()[1]) >= 0
            assert prov == (node != d.incumbent()[0])
    assert seen > 0
    assert env.driver.incumbent()[0] is not None


def test_gpu_types_without_a100eq_factor_are_refused():
    import pytest
    from rsi.cli import CLIError, _check_factors

    class B:
        name = "remote"

        def gpu_labels(self, spec):
            return ["v100"]
    with pytest.raises(CLIError, match="remote:v100"):
        _check_factors([B()], {"a100": 1.0})
    _check_factors([B()], {"a100": 1.0, "v100": 0.4})
    _check_factors([B()], {"default": 1.0})


def test_an_async_precheck_rejection_is_applied_when_its_result_is_read(tmp_path):
    """dowser-A2r3: with asynchronous LLM calls the prechecker's reject was recorded, but the next tick saw the check
    as done and sent the proposal to the developer; 5 rejected proposals were implemented and one became incumbent."""
    def precheck(req):
        return DR.reply({"decision": "reject", "reason": "uses evaluation images for decisions"})
    env = async_env(tmp_path, llm=DR.fake_llm(overrides={"prechecker": precheck}), legacy_policy=False)
    props = lambda: [n for n in env.state["nodes"].values() if n["kind"] == "proposal"]
    assert tick_until(env, lambda: props() and all(n["status"] == "invalid" for n in props()), max_ticks=300)
    assert all(n["status_history"][-1]["cause"] == "precheck" for n in props())
    assert not any(k.endswith(":developer") for k in env.state["activities"])   # no developer session was spent
    env.driver.close()
