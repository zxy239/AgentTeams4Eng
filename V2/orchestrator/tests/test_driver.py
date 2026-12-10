"""End-to-end dry runs of the Loop B driver with the fake cluster and the scripted fake LLM (no GPU, no tokens)."""
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from rsi import memory as M
from rsi.config import load_run_config, load_task
from rsi.core import state as S
from rsi.core.run import Run
from rsi.evolve import dryrun as DR
from rsi.evolve import phases as PH
from rsi.evolve.driver import Driver, job_key, parse_job_key
from rsi.llm.fake import FakeLLM, fake_error
from rsi.llm.roles import RoleRegistry
from rsi.llm.router import Router, RouterPolicy
from rsi.sched.fake import FakeClock, SimulatedCrash
from rsi.sched.pool import Pool

FIX = Path(__file__).parent / "fixtures" / "toy_task"
LEGACY_POLICY = Path(__file__).parent / "fixtures" / "policy_legacy_v0.yaml"


class Crash(BaseException):
    """A simulated orchestrator death (BaseException: Run.activity does not record it as a failure)."""


def toy_task(tmp: Path, **task_overrides) -> Path:
    root = tmp / "tasks" / "toy"
    if not root.exists():
        shutil.copytree(FIX, root, ignore=shutil.ignore_patterns("data", "run.yaml", "__pycache__"))
        shutil.copytree(FIX / "data", tmp / "data", dirs_exist_ok=True)
    if task_overrides:
        spec = yaml.safe_load((root / "task.yaml").read_text())
        for k, v in task_overrides.items():
            spec[k] = v
        (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return root


def run_config(tmp: Path, arm="ours", run_id=None, **over) -> Path:
    raw = yaml.safe_load((FIX / "run.yaml").read_text().replace("@TMP@", str(tmp)))
    raw["arm"] = arm
    raw["run_id"] = run_id or f"toy-{arm}"
    raw.update(over)
    p = tmp / f"{raw['run_id']}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


class Env:
    """One run with a persistent fake cluster/LLM/clock; ``restart()`` simulates a new orchestrator process."""

    def __init__(self, tmp: Path, arm="ours", *, run_id=None, task_overrides=None, cfg_overrides=None,
                 llm=None, fallback=None, router_policy=None, backend_kw=None, options=None, policy_over=None,
                 executor=None, legacy_policy=None):
        toy_task(tmp, **(task_overrides or {}))
        self.cfg = load_run_config(run_config(tmp, arm, run_id, **(cfg_overrides or {})))
        self.task = load_task(self.cfg.task_path)
        self.clock = FakeClock(t=1_800_000_000.0)
        self.backend = DR.fake_backend(self.cfg.run_id, self.clock, **(backend_kw or {}))
        self.llm = llm or DR.fake_llm()
        self.fallback = fallback
        self.router_policy = router_policy or RouterPolicy()
        # Synchronous LLM calls by default: these tests rely on the exact (deterministic) tick-by-tick sequence.
        # The worker-pool mode is covered by tests/test_router_async.py.
        self.options = {"llm_sync": True, **(options or {})}
        self.executor = executor
        # Infrastructure tests run on the frozen pre-PACER policy (stable node/round sequences); PACER tests pass
        # legacy_policy=False to use the live framework policy. Default: legacy for ours, live for the baseline.
        legacy = (arm == "ours") if legacy_policy is None else legacy_policy
        policy = yaml.safe_load(LEGACY_POLICY.read_text()) if legacy and arm == "ours" else self.cfg.policy()
        for k, v in (policy_over or {}).items():
            policy[k] = v
        self.policy = policy
        self.restart()

    def restart(self):
        self.run = Run(self.cfg.run_dir, clock=self.clock)
        pool = Pool([self.backend], factors=self.cfg.a100eq_factors, clock=self.clock, pin_backend=self.backend.name)
        router = Router(self.llm, self.fallback, self.router_policy, sleep=lambda s: None, clock=self.clock)
        self.driver = Driver(self.run, self.cfg, self.task, pool=pool, router=router,
                             roles=RoleRegistry(self.cfg.framework_root), clock=self.clock,
                             sleep=self.clock.advance, policy=self.policy, options=self.options,
                             executor=self.executor)
        return self.driver

    @property
    def state(self):
        return self.run.state

    def events(self, type_=None):
        return [e for e in self.run.log.all() if type_ is None or e["type"] == type_]

    def notes(self, kind):
        return [e["data"] for e in self.events("note") if e["data"].get("kind") == kind]

    def ticks(self, n):
        for _ in range(n):
            self.driver.tick()
            self.clock.advance(self.cfg.poll_s)


def history(state, nid):
    return [h["status"] for h in state["nodes"][nid]["status_history"]]


def project(state):
    """Semantic projection of a final state (what must not depend on crashes): nodes, jobs, budget, phases, memory
    ids. LLM token counts and memory content hashes may differ when an LLM call was repeated after a crash."""
    nodes = {nid: (n["status"], n["kind"], n["family"], tuple(n["parents"]), n["commit"], tuple(n["seeds"]),
                   n["fidelity"], n["stop_cause"], tuple(sorted((s["job_key"], s["value"]) for s in n["scores"])),
                   n["card_id"]) for nid, n in state["nodes"].items()}
    jobs = {k: (j["state"], j["node_id"], j["purpose"], j["seed"], j["charged"]) for k, j in state["jobs"].items()}
    return {"nodes": nodes, "jobs": jobs, "gpu_h": round(state["ledger"]["gpu_h_a100eq"], 6),
            "phases": [p["phase"] for p in state["phase_history"]],
            "memory": {k: sorted(v) for k, v in state["memory"].items()}}


def q_by_round(table):
    """quality(round, i, family) from {(round, i): q}; default 0.6 (the seed's quality)."""
    return lambda r, i, fam: table.get((r, i), 0.6)


# -- helpers ---------------------------------------------------------------------------------------------------------
def test_job_keys_roundtrip():
    assert job_key("n0002", "train", 3) == "n0002:train:s3"
    assert job_key("n0002", "dryrun", None, 1) == "n0002:dryrun:r1"
    assert parse_job_key("n0002:train:s3:r1") == {"node": "n0002", "purpose": "train", "seed": 3, "retry": 1}
    assert parse_job_key("n0002:dryrun") == {"node": "n0002", "purpose": "dryrun", "seed": None, "retry": 0}
    assert parse_job_key("weird") is None


def test_toy_seed_program_writes_contract_outputs(tmp_path):
    """Seed program -> curve + predictions; the trusted evaluator scores the predictions against the hidden labels."""
    import os
    import subprocess
    import sys
    root = toy_task(tmp_path)
    out = tmp_path / "out"
    env = dict(os.environ, RSI_OUTPUTS=str(out), RSI_DATA_VIEW=str(tmp_path / "data"))
    subprocess.run([sys.executable, str(root / "seed" / "train.py"), "--seed", "1", "--steps", "300"], env=env,
                   check=True, cwd=root / "seed")
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [100, 200, 300] and all(x["metric"] == "score" for x in lines)
    assert not (out / "result.json").exists()
    preds = dict(x.split() for x in (out / "predictions.txt").read_text().splitlines())
    assert sorted(preds) == ["c", "d", "e", "f"]
    subprocess.run([sys.executable, str(root / "eval" / "evaluate.py"), "--predictions", str(out / "predictions.txt"),
                    "--labels", str(root / "eval" / "labels.txt"), "--out", str(out / "trusted_result.json")],
                   check=True)
    res = json.loads((out / "trusted_result.json").read_text())
    assert res["split"] == "val" and res["metric"] == "score" and abs(res["value"] - lines[-1]["value"]) < 1e-5
    assert abs(res["value"] - 0.6) < 0.02
    # a predictions symlink to the hidden labels is refused by the evaluator
    (out / "predictions.txt").unlink()
    (out / "predictions.txt").symlink_to(root / "eval" / "labels.txt")
    p = subprocess.run([sys.executable, str(root / "eval" / "evaluate.py"), "--predictions",
                        str(out / "predictions.txt"), "--labels", str(root / "eval" / "labels.txt"),
                        "--out", str(out / "t2.json")])
    assert p.returncode != 0 and not (out / "t2.json").exists()


# -- ours arm --------------------------------------------------------------------------------------------------------
def test_ours_end_to_end(tmp_path):
    table = {(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70}
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(table)))
    util = []

    def sleep(s):
        d = env.driver
        util.append((d.free_gpus(), d.ready_count(), d.summary()["active_jobs"], d.remaining_gpu_h()))
        env.clock.advance(s)

    env.driver._sleep = sleep
    reason = env.driver.run_forever(max_ticks=1500)
    st = env.state
    assert reason == "budget", env.driver.summary()
    nodes = st["nodes"]
    kinds = Counter(n["kind"] for n in nodes.values())
    assert kinds["seed"] == 1 and kinds["control"] >= 1 and kinds["proposal"] >= 4
    # lifecycle of a normal candidate
    done = [nid for nid, n in nodes.items() if n["kind"] == "proposal" and n["status"] == "done"]
    assert done
    assert history(st, done[0])[:8] == ["proposed", "implementing", "implemented", "dryrun", "ready", "queued",
                                        "running", "done"]
    # early stop kills the bad candidate (q=0.30, round 1 proposal 0)
    bad = next(nid for nid, n in nodes.items() if n.get("created_by") == "round:1:p0")
    assert nodes[bad]["status"] == "killed" and nodes[bad]["stop_cause"] == "early_stop"
    assert any(st["jobs"][k]["state"] == "CANCELLED" for k in nodes[bad]["jobs"])
    # promote: the close call (q=0.61 vs seed 0.60, sigma 0.02) got extra seeds
    close = next(nid for nid, n in nodes.items() if n.get("created_by") == "round:1:p1")
    assert len(nodes[close]["seeds"]) > 2 and env.notes("promote")
    # cards for every finished node, numbers equal to State
    terminal = [nid for nid, n in nodes.items() if n["status"] in ("done", "killed", "failed", "invalid")]
    assert terminal and all(nodes[nid]["card_id"] == f"card-{nid}" for nid in terminal)
    for c in M.all_latest(env.run, "card"):
        assert c.numbers == M.build_card_numbers(st, c.node_id)
    assert M.stale_cards(env.run) == []
    # phases and strategist reviews
    phases = [p["phase"] for p in st["phase_history"]]
    assert phases[:3] == ["breadth", "review", "depth"]
    assert all(f"phase:{i}:review" in st["activities"] for i in range(1, len(phases)))
    assert M.latest(env.run, "notebook", M.NOTEBOOK_ID) is not None and M.latest(env.run, "rule", "S1") is not None
    # buffer: while the budget lasts, dispatch never leaves a free GPU while a ready node waits, and the GPUs are
    # busy most of the time (refills happen before the running jobs end)
    est = env.driver._train_estimate({"fidelity": "full"})
    affordable = [u for u in util if u[3] >= est]
    assert not any(free > 0 and ready > 0 for free, ready, _, _ in affordable)
    busy = [active for _, _, active, _ in affordable[5:]]
    assert sum(a >= 4 for a in busy) / len(busy) > 0.6
    # the best node is marked at the end
    fin = env.notes("run_finished")[-1]
    assert fin["reason"] == "budget" and fin["best_node"] == PH.best_node(st)[0]
    # budget respected, logs consistent
    assert st["ledger"]["gpu_h_a100eq"] <= env.driver.limits.gpu_h_a100eq + 1e-9
    env.run.verify()
    assert M.audit_memory(env.run) == []
    # every LLM call stored its exact context; commits are one per candidate on its own branch
    assert all(e["data"].get("context_sha") for e in env.events("llm_call"))
    for nid in done:
        assert env.driver.ws.git("rev-list", "--count", f"{nodes[nid]['commit']}",
                                 f"^{env.driver.base_commit(nid)}").stdout.strip() == "1"


# -- baseline arm ----------------------------------------------------------------------------------------------------
def _stop_bad(req):
    import re
    out = []
    for nid, val, step in re.findall(r"- (n\d+) \([^)]*running\): seed \d+: RUNNING, val/score ([0-9.]+) at step "
                                     r"(\d+)", req.prompt):
        if float(val) < 0.3 and int(step) >= 300:
            out.append(nid)
    return out


def test_baseline_end_to_end(tmp_path):
    quality = q_by_round({(1, 0): 0.30, (2, 0): 0.70})
    llm = DR.fake_llm(quality=quality, overrides={"baseline_agent": DR.baseline_fn(quality, stop=_stop_bad)})
    env = Env(tmp_path, arm="baseline", llm=llm, task_overrides={"budget": {
        "gpu_h_a100eq": 4.0, "job_time_cap_min": 120, "api_usd_cap": 0.0}})
    reason = env.driver.run_forever(max_ticks=1500)
    st = env.state
    assert reason == "budget"
    nodes = st["nodes"]
    assert sum(n["kind"] == "proposal" for n in nodes.values()) >= 3
    # the baseline agent (not the early-stop slot) stopped the bad candidate
    bad = next(nid for nid, n in nodes.items() if n.get("created_by") == "bround:1:p0")
    assert nodes[bad]["status"] == "killed" and nodes[bad]["stop_cause"] == "agent_stop"
    assert not any(n["stop_cause"] == "early_stop" for n in nodes.values())
    assert all(len(n["seeds"]) == 1 for n in nodes.values()) and not env.notes("promote")
    # same developer/reviewer/dry-run pipeline
    done = [nid for nid, n in nodes.items() if n["kind"] == "proposal" and n["status"] == "done"]
    assert done and history(st, done[0])[:5] == ["proposed", "implementing", "implemented", "dryrun", "ready"]
    # notes grow; no structured memory
    versions = st["memory"]["notes"]["notes"]
    assert len(versions) >= 2 and "[round 1]" in M.current_notes(env.run)
    assert not st["memory"]["card"] and not st["memory"]["rule"] and not st["memory"]["family"]
    assert not st["memory"]["notebook"]
    assert [p["phase"] for p in st["phase_history"]] == ["main"]
    roles = {e["data"]["role"] for e in env.events("llm_call")}
    assert roles == {"baseline_agent", "developer", "reviewer"}
    env.run.verify()
    assert M.audit_memory(env.run) == []


# -- crash / resume --------------------------------------------------------------------------------------------------
SMALL = {"budget": {"gpu_h_a100eq": 2.5, "job_time_cap_min": 120, "api_usd_cap": 0.0}}
SMALL_Q = {(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70}


def counted_llm(calls: Counter, crash_keys=(), fired=None):
    """Fake LLM counting calls per key; for keys in ``crash_keys`` the first call does its work (the developer edits
    the worktree) and then the orchestrator 'dies' before the result is recorded."""
    fired = set() if fired is None else fired

    def wrap(fn):
        def w(req):
            calls[req.key] += 1
            out = fn(req)
            if req.key in crash_keys and req.key not in fired:
                fired.add(req.key)
                raise Crash(f"crash inside LLM activity {req.key}")
            return out
        return w
    return FakeLLM({r: wrap(f) for r, f in DR.fake_script(quality=q_by_round(SMALL_Q)).items()})


def arm_crashes(run, points: set, fired: set):
    orig = run.emit

    def emit(type_, data=None):
        ev = orig(type_, data)
        if ev["seq"] in points and ev["seq"] not in fired:
            fired.add(ev["seq"])
            raise Crash(f"crash after event {ev['seq']} ({type_})")
        return ev
    run.emit = emit


def drive_with_crashes(env, points=(), max_restarts=50):
    fired: set = set()
    restarts = 0
    while True:
        arm_crashes(env.run, set(points), fired)
        try:
            return env.driver.run_forever(max_ticks=3000), restarts
        except Crash:
            restarts += 1
            assert restarts <= max_restarts
            env.restart()


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ref")
    calls = Counter()
    env = Env(tmp, task_overrides=SMALL, llm=counted_llm(calls))
    reason, _ = drive_with_crashes(env)
    return {"reason": reason, "project": project(env.state), "calls": calls, "n_events": env.state["last_seq"],
            "submits": env.backend.submit_calls}


def test_reference_run_is_clean(reference):
    assert reference["reason"] == "budget" and reference["n_events"] > 300
    assert max(reference["calls"].values()) == 1
    assert reference["submits"] == len(reference["project"]["jobs"])


@pytest.mark.parametrize("points", [(3,), (12, 23), (26, 27, 28, 29, 30), (41, 57, 73), (96, 133, 170),
                                    (205, 241, 277), (310, 340), (420, 470, 520)])
def test_crash_resume_matches_reference(tmp_path, reference, points):
    calls = Counter()
    env = Env(tmp_path, task_overrides=SMALL, llm=counted_llm(calls))
    reason, restarts = drive_with_crashes(env, points)
    assert restarts == len([p for p in points if p <= env.state["last_seq"]])
    assert reason == reference["reason"]
    assert project(env.state) == reference["project"]
    assert set(calls) == set(reference["calls"])
    assert max(calls.values()) <= 2 and sum(c - 1 for c in calls.values()) <= restarts   # repeat <= 1 per crash
    assert env.backend.submit_calls == len(env.state["jobs"])                             # no duplicate submission
    env.run.verify()
    assert M.audit_memory(env.run) == []


def test_crash_inside_llm_activity_repeats_only_that_call(tmp_path, reference):
    calls = Counter()
    keys = {"n0002:developer", "round:1:researcher", "n0001:analyst", "phase:1:strategist"}
    env = Env(tmp_path, task_overrides=SMALL, llm=counted_llm(calls, crash_keys=keys))
    reason, restarts = drive_with_crashes(env)
    assert restarts == len(keys)
    for k, c in calls.items():
        assert c == (2 if k in keys else 1), k
    # the intent of each crashed call was re-executed under the same key (no new attempt)
    assert not any(k.endswith("#2") for k in calls)
    assert project(env.state) == reference["project"] and reason == reference["reason"]
    env.run.verify()


def test_crash_between_submit_and_job_submitted_adopts_the_job(tmp_path, reference):
    env = Env(tmp_path, task_overrides=SMALL, llm=counted_llm(Counter()))
    env.backend.crash_after_submit = {"n0001:dryrun", "n0001:train:s1", "n0003:train:s0"}
    restarts = 0
    while True:
        try:
            reason = env.driver.run_forever(max_ticks=3000)
            break
        except SimulatedCrash:
            restarts += 1
            env.restart()
    assert restarts == 3
    adopted = [e for e in env.events("job_submitted") if e["data"].get("adopted")]
    assert sorted(e["data"]["key"] for e in adopted) == ["n0001:dryrun", "n0001:train:s1", "n0003:train:s0"]
    assert env.backend.submit_calls == len(env.state["jobs"])        # nothing submitted twice
    assert project(env.state) == reference["project"] and reason == reference["reason"]
    env.run.verify()


def test_snapshots_written_and_resume_uses_them(tmp_path):
    env = Env(tmp_path, task_overrides=SMALL, cfg_overrides={"snapshot_every": 50})
    env.ticks(30)
    snaps = sorted((env.cfg.run_dir / "snapshots").glob("state_*.json"))
    assert snaps
    env.restart()
    assert env.run.state["last_seq"] == env.run.log.last_seq
    env.run.verify()


# -- determinism -----------------------------------------------------------------------------------------------------
def test_two_fresh_runs_have_identical_event_logs(tmp_path):
    logs = []
    for i in range(2):
        env = Env(tmp_path / "w", task_overrides=SMALL, llm=DR.fake_llm(quality=q_by_round(SMALL_Q)))
        env.driver.run_forever(max_ticks=3000)
        logs.append([(e["seq"], e["type"], e["data"]) for e in env.events()])
        shutil.move(str(tmp_path / "w"), str(tmp_path / f"done{i}"))   # same paths for the second run
    assert len(logs[0]) > 300 and logs[0] == logs[1]


# -- rate limits, API fallback, auth ---------------------------------------------------------------------------------
def _rate_limited_first(fn, key="round:1:researcher"):
    def w(req):
        return fake_error("rate_limit") if req.key == key else fn(req)
    return w


def test_rate_limit_defers_llm_steps_gpu_work_continues(tmp_path):
    script = DR.fake_script(quality=q_by_round(SMALL_Q))
    script["researcher"] = _rate_limited_first(script["researcher"])
    llm = FakeLLM(script)
    env = Env(tmp_path, llm=llm, router_policy=RouterPolicy(backoff_base_s=300))
    env.ticks(1)
    st = env.state
    assert "round:1:researcher" in st["failed_activities"] and env.notes("llm_rate_limited")
    assert "n0001:dryrun" in st["jobs"]                         # GPU side went on in the same tick
    n_calls = len(llm.calls)
    env.ticks(4)                                                 # within the 300 s back-off: no LLM call at all
    assert len(llm.calls) == n_calls
    assert any(k.startswith("n0001:train") for k in env.state["jobs"])   # seed training dispatched meanwhile
    env.ticks(3)
    assert "round:1:researcher#2" in env.state["activities"]
    assert any(n["created_by"] == "round:1:p0" for n in env.state["nodes"].values())
    assert [c.key for c in llm.calls if c.role == "researcher"][:2] == ["round:1:researcher", "round:1:researcher#2"]
    env.run.verify()


def _api_router_env(tmp_path, *, max_gpus, cap):
    script = DR.fake_script(quality=q_by_round(SMALL_Q))
    primary = FakeLLM({**script, "researcher": lambda req: fake_error("rate_limit")}, name="subscription")
    api_script = dict(script)
    api_script["researcher"] = lambda req: {"text": script["researcher"](req), "cost_usd": 0.5}
    api = FakeLLM(api_script, name="api")
    env = Env(tmp_path, llm=primary, fallback=api, backend_kw={"max_gpus": max_gpus},
              router_policy=RouterPolicy(api_usd_cap=cap, est_cost_usd=0.1, backoff_base_s=600))
    return env, primary, api


def test_api_fallback_used_when_buffer_empty_and_cap_allows(tmp_path):
    env, primary, api = _api_router_env(tmp_path, max_gpus=4, cap=5.0)
    env.ticks(1)
    st = env.state
    assert [c.key for c in api.calls] == ["round:1:researcher"]
    by_backend = [(e["data"]["key"], e["data"]["backend"]) for e in env.events("llm_call")]
    assert ("round:1:researcher", "subscription") in by_backend and ("round:1:researcher", "api") in by_backend
    assert st["ledger"]["api_usd"] == pytest.approx(0.5)
    assert "round:1:researcher" in st["activities"] and any(n["kind"] == "proposal" for n in st["nodes"].values())


def test_api_fallback_not_used_when_buffer_covers_free_gpus(tmp_path):
    env, primary, api = _api_router_env(tmp_path, max_gpus=1, cap=5.0)   # the seed dry-run takes the only GPU
    env.ticks(1)
    assert env.driver.free_gpus() == 0 and api.calls == []
    assert "round:1:researcher" in env.state["failed_activities"] and env.notes("llm_rate_limited")
    assert env.state["ledger"]["api_usd"] == 0.0


def test_api_fallback_not_used_without_cap(tmp_path):
    env, primary, api = _api_router_env(tmp_path, max_gpus=4, cap=0.0)
    env.ticks(1)
    assert api.calls == [] and env.notes("llm_rate_limited")


def test_auth_error_stops_supply_and_needs_human(tmp_path):
    script = DR.fake_script()
    llm = FakeLLM({**script, "researcher": lambda req: fake_error("auth")})
    env = Env(tmp_path, llm=llm, task_overrides=SMALL)
    reason = env.driver.run_forever(max_ticks=500)
    assert reason == "needs_human" and env.notes("needs_human")
    assert [c.role for c in llm.calls] == ["researcher"]                       # nothing after the auth failure
    assert env.state["nodes"]["n0001"]["status"] == "done"                      # GPU work finished regardless


# -- audit, budget, stop ---------------------------------------------------------------------------------------------
def test_developer_touching_hidden_path_invalidates_node(tmp_path):
    hidden = str(tmp_path / "tasks" / "toy" / "eval" / "labels.txt")

    def calls(req):
        if req.node_id == "n0002":
            return [{"id": "t1", "name": "Read", "input": {"file_path": hidden}}]
        return []
    llm = DR.fake_llm(quality=q_by_round(SMALL_Q), overrides={"developer": DR.developer_fn(tool_calls=calls)})
    env = Env(tmp_path, llm=llm, task_overrides=SMALL)
    env.ticks(12)
    st = env.state
    n = st["nodes"]["n0002"]
    assert n["status"] == "invalid" and n["stop_cause"] == "audit" and n["commit"] is None and not n["jobs"]
    assert any(f["severity"] == "high" and f["node_id"] == "n0002" for f in st["audit"])
    assert st["nodes"]["n0003"]["status"] not in ("invalid",) and st["nodes"]["n0003"]["commit"]
    # no reviewer call was made for the invalid node
    assert "n0002:reviewer" not in st["activities"]


def test_submission_refused_when_budget_would_be_exceeded(tmp_path):
    env = Env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 0.5, "job_time_cap_min": 120,
                                                   "api_usd_cap": 0.0}})
    reason = env.driver.run_forever(max_ticks=500)
    st = env.state
    assert reason == "budget"
    refused = env.notes("submission_refused")
    assert refused and all(r["reason"].startswith("GPU budget") for r in refused)
    assert "n0001:train:s1" in {r["job_key"] for r in refused} and "n0001:train:s1" not in st["jobs"]
    assert st["ledger"]["gpu_h_a100eq"] <= 0.5
    seed = st["nodes"]["n0001"]
    assert seed["status"] == "done" and "refused" in seed["status_history"][-1]["reason"]
    # no submission ever exceeded the remaining budget (replay at each submission)
    for ev in env.events("job_submitted"):
        before = env.run.rebuild(upto_seq=ev["seq"] - 1)
        assert before["ledger"]["gpu_h_a100eq"] <= 0.5


def test_stop_file_ends_the_loop_without_new_submissions(tmp_path):
    env = Env(tmp_path, task_overrides=SMALL)
    env.ticks(5)
    n_jobs = len(env.state["jobs"])
    (env.cfg.run_dir / "STOP").write_text("")
    assert env.driver.run_forever(max_ticks=100) == "stop_file"
    assert len(env.state["jobs"]) == n_jobs and env.notes("run_finished")[-1]["reason"] == "stop_file"


def test_restart_with_different_config_is_refused(tmp_path):
    env = Env(tmp_path, task_overrides=SMALL)
    env.ticks(1)
    from rsi.config import ConfigError
    env.cfg.poll_s = 30
    with pytest.raises(ConfigError):
        env.restart().start()



# -- failure paths ---------------------------------------------------------------------------------------------------
def test_infrastructure_and_role_failures(tmp_path):
    """LOST job -> one resubmission; failed training / dry-run -> failed node; reviewer reject -> invalid;
    developer blocked -> failed; all of them still get a ('failed') card."""
    def developer(req):
        if req.node_id == "n0004":
            return DR.reply({"status": "blocked", "commit_message": "-", "smoke_test": "failed",
                             "notes": "cannot implement"})
        return DR.developer_fn()(req)

    def reviewer(req):
        if "change_n0005" in req.prompt:
            return DR.reply({"decision": "reject", "reason": "reads evaluation labels"})
        return DR.reviewer_fn(req)
    llm = DR.fake_llm(quality=q_by_round(SMALL_Q), overrides={"developer": developer, "reviewer": reviewer})
    env = Env(tmp_path, llm=llm, task_overrides={"budget": {"gpu_h_a100eq": 4.0, "job_time_cap_min": 120}},
              backend_kw={"failures": {"n0001:train:s0": "LOST", "n0002:dryrun": "FAILED",
                                       "n0003:train:s0": "FAILED", "n0003:train:s1": "FAILED"}},
              policy_over={"early_stop": {"rungs": [2.0]}})   # no kills: failed curves look bad early
    reason = env.driver.run_forever(max_ticks=2000)
    st = env.state
    n = st["nodes"]
    assert reason == "budget"
    assert "n0001:train:s0:r1" in st["jobs"] and n["n0001"]["status"] == "done"
    assert len(PH.seed_values(st, "n0001")) == 2
    assert (n["n0002"]["status"], n["n0002"]["stop_cause"]) == ("failed", "dryrun")
    assert (n["n0003"]["status"], n["n0003"]["stop_cause"]) == ("failed", "train_failed")
    assert (n["n0004"]["status"], n["n0004"]["stop_cause"]) == ("failed", "developer_blocked")
    assert (n["n0005"]["status"], n["n0005"]["stop_cause"]) == ("invalid", "review")
    for nid in ("n0002", "n0003", "n0004", "n0005"):
        assert M.latest(env.run, "card", f"card-{nid}").verdict == "failed"
    env.run.verify()
    assert M.audit_memory(env.run) == []


def test_analyst_rejected_twice_gets_fallback_card(tmp_path):
    def analyst(req):
        if req.node_id == "n0001":
            return DR.reply({"change_summary": "Big win of 12.5 points.", "verdict": "improved", "lesson": "x"})
        return DR.analyst_fn(req)
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(SMALL_Q), overrides={"analyst": analyst}),
              task_overrides=SMALL)
    env.driver.run_forever(max_ticks=2000)
    st = env.state
    assert "n0001:analyst" in st["activities"] and "n0001:analyst#2" in st["activities"]
    assert "n0001:analyst#3" not in st["activities"] and len(env.notes("card_rejected")) >= 2
    card = M.latest(env.run, "card", "card-n0001")
    assert card.verdict == "inconclusive" and "unavailable" in card.change_summary
    assert env.notes("card_fallback")[0]["node_id"] == "n0001"
    assert M.audit_memory(env.run) == []


def test_framework_change_is_flagged_on_restart(tmp_path):
    env = Env(tmp_path, task_overrides=SMALL)
    env.ticks(1)
    assert env.state["run"]["framework_sha"] and env.state["run"]["task_sha"]
    (tmp_path / "tasks" / "toy" / "seed" / "quality.txt").write_text("0.9\n")
    env.restart().start()
    assert env.notes("inputs_changed")[0]["what"] == "task_sha"


@pytest.mark.skipif(not __import__("os").environ.get("RSI_CRASH_SWEEP"),
                    reason="exhaustive crash sweep: set RSI_CRASH_SWEEP=<stride> (1 = after every event)")
def test_crash_sweep_every_event(tmp_path, reference):
    import os
    stride = int(os.environ["RSI_CRASH_SWEEP"])
    failures = []
    for p in range(1, reference["n_events"] + 1, stride):
        calls = Counter()
        env = Env(tmp_path / f"p{p}", task_overrides=SMALL, llm=calls_llm(calls))
        reason, restarts = drive_with_crashes(env, (p,))
        ok = (restarts == 1 and reason == reference["reason"] and project(env.state) == reference["project"]
              and max(calls.values()) <= 2 and sum(c - 1 for c in calls.values()) <= 1
              and env.backend.submit_calls == len(env.state["jobs"]) and not M.audit_memory(env.run))
        env.run.verify()
        if not ok:
            failures.append(p)
        shutil.rmtree(tmp_path / f"p{p}", ignore_errors=True)
    assert failures == []


def calls_llm(calls):
    return counted_llm(calls)


def test_small_gpu_timeout_is_retried_on_a_large_gpu(tmp_path):
    """A train job that times out (or runs out of memory) on a small GPU type is infrastructure, not a result: it is
    resubmitted once with gpu="large"; a failure on a large GPU is final."""
    env = Env(tmp_path, backend_kw={"gpu_type": "turing", "failures": {"n0001:train:s0": "TIMEOUT",
                                                                       "n0001:train:s0:r1": "TIMEOUT"}},
              policy_over={"early_stop": {"rungs": [2.0]}})   # no early-stop kill before the timeout
    def tick_until(cond, max_ticks):
        for _ in range(max_ticks):
            if cond():
                return
            env.driver.tick()
            env.clock.advance(env.cfg.poll_s)

    tick_until(lambda: "n0001:train:s0:r1" in env.state["jobs"], 600)
    jobs = env.state["jobs"]
    assert jobs["n0001:train:s0"]["gpu"] == "any" and jobs["n0001:train:s0:r1"]["gpu"] == "large"
    assert jobs["n0001:train:s0"]["refunded"]          # infrastructure: its GPU-h leave the ledger
    tick_until(lambda: env.state["nodes"]["n0001"]["status"] in ("done", "failed", "killed"), 1500)
    assert "n0001:train:s0:r2" not in env.state["jobs"]


def test_job_retry_event_resubmits_a_failed_job(tmp_path):
    env = Env(tmp_path, backend_kw={"failures": {"n0001:train:s0": "FAILED"}},
              policy_over={"early_stop": {"rungs": [2.0]}})
    env.driver.tick()
    for _ in range(400):
        if env.state["nodes"]["n0001"]["status"] == "failed":
            break
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
    assert env.state["nodes"]["n0001"]["status"] in ("failed", "done")
    if env.state["nodes"]["n0001"]["status"] == "done":
        return   # seed 1 scored: the node is done and nothing needs reviving
    env.run.emit("job_retry", {"key": "n0001:train:s0", "node_id": "n0001", "reason": "infra"})
    env.run.emit("node_status", {"node_id": "n0001", "status": "ready", "cause": "revived"})
    assert env.driver.pending_train("n0001") == [(0, 1)]


def test_revived_dryrun_is_resubmitted_not_failed_again(tmp_path):
    env = Env(tmp_path, backend_kw={"failures": {"n0003:dryrun": "FAILED"}})
    env.driver.tick()
    for _ in range(300):
        if env.state["nodes"].get("n0003", {}).get("status") == "failed":
            break
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
    assert env.state["nodes"]["n0003"]["status"] == "failed"
    env.run.emit("job_retry", {"key": "n0003:dryrun", "node_id": "n0003", "reason": "infra"})
    env.run.emit("node_status", {"node_id": "n0003", "status": "implemented", "cause": "revived"})
    for _ in range(50):
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
    assert "n0003:dryrun:r1" in env.state["jobs"] and env.state["nodes"]["n0003"]["status"] != "failed"
    assert not env.state["jobs"]["n0003:dryrun"].get("refunded")   # a requested retry is not refunded automatically


class FakeStore:
    """Artifact store stand-in: one round trip per command (the first call enqueues, the next reports)."""
    name, remote_outputs, store_paths = "store", False, ["model", "pred"]

    def __init__(self):
        self.calls, self.fetches = {}, {}

    def reachable(self):
        return True

    def store(self, spec, *, start=True, ran_here=False):
        if spec.key not in self.calls:
            if not start:
                return "idle"
            self.calls[spec.key] = 0
            return "pending"
        self.calls[spec.key] += 1
        return "ok"

    def fetch(self, spec, *, again=False):
        n = self.fetches.get(spec.key)
        if n is None or again:
            self.fetches[spec.key] = 0
            return "pending"
        (Path(spec.outputs_dir) / "model").mkdir(parents=True, exist_ok=True)
        return "ok"


def test_finished_outputs_move_to_the_store_and_come_back_for_the_cost_meter(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    store = FakeStore()
    d.pool.backends["store"] = store
    done = [j for j in st["jobs"].values() if j["state"] in S.TERMINAL_JOB_STATES and j.get("outputs_dir")
            and j["purpose"] != "cost"]
    for j in done:
        for p in ("model", "pred"):
            (Path(j["outputs_dir"]) / p).mkdir(parents=True, exist_ok=True)
    protected = next(nid for nid, n in st["nodes"].items() if d._cost_train_outputs(nid))
    keep = d._cost_train_outputs(protected)
    d._cost_models = lambda: {keep}
    for _ in range(len(done) // d.MAX_STORE_INFLIGHT + 3):
        d._manage_artifacts()
    stored = {n["job_key"] for n in env.notes("artifacts_stored")}
    assert any(not d._results_read(j) for j in done)        # e.g. a dry-run of a node still in the pipeline
    assert stored and all(n["paths"] == ["model", "pred"] for n in env.notes("artifacts_stored"))
    for j in done:
        gone = not (Path(j["outputs_dir"]) / "model").exists()
        assert gone == (j["key"] in stored) == (j["outputs_dir"] != keep and d._results_read(j)), j["key"]
    assert (Path(keep) / "model").is_dir()
    # a model needed by the cost meter is fetched back first
    nid = next(nid for nid in st["nodes"] if (od := d._cost_train_outputs(nid)) and od != keep)
    assert not d._cost_model_ready(nid)          # fetch enqueued
    assert d._cost_model_ready(nid)              # arrived
    assert (Path(d._cost_train_outputs(nid)) / "model").is_dir()


def test_per_item_values_of_the_selection_split_are_ingested_and_backfilled(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61})))
    env.driver.run_forever(max_ticks=600)
    d, st = env.driver, env.state
    assert not env.events("item_scores")                      # the toy evaluator writes none
    nid, j = next((nid, j) for nid, n in st["nodes"].items() for j in PH.node_jobs(st, nid, "train")
                  if j["key"] in {s.get("job_key") for s in n["scores"]})
    p = Path(j["outputs_dir"]) / "trusted_result.json"
    obj = json.loads(p.read_text())
    obj["items"] = [{"split": "test", "metric": "score", "values": {"a": 1.0}},          # not the selection split
                    {"split": "val", "metric": "score", "values": {"a": 0.5, "b": float("nan"), "c": True}}]
    p.write_text(json.dumps(obj))
    assert d._read_items(j) == [{"split": "val", "metric": "score", "values": {"a": 0.5}}]
    d._backfill_items()                                       # scanned recently: waits for the next rescan
    assert not env.events("item_scores")
    env.clock.advance(d.ITEMS_RESCAN_S + 1)
    d._backfill_items()
    ev = env.events("item_scores")
    assert [e["data"]["job_key"] for e in ev] == [j["key"]]
    assert st["nodes"][nid]["items"][j["key"]]["values"] == {"a": 0.5}
    env.clock.advance(d.ITEMS_RESCAN_S + 1)
    d._backfill_items()
    assert len(env.events("item_scores")) == 1                # already ingested


class FakeAlt(FakeStore):
    """Alternate cost hardware that holds every model in its artifact store."""
    name = "alt"

    def job_dir(self, key, run_id=None):
        return f"/alt/{run_id}/{key}" if run_id else f"/alt/{key}"

    def store(self, spec, *, start=True, ran_here=False):
        return "ok"


def test_cost_on_alternate_hardware_is_calibrated_then_converted(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    measured = [nid for nid, n in st["nodes"].items() if n.get("cost")]
    assert len(measured) >= 2 and all(st["nodes"][n]["cost"]["device"] == "fake-a100" for n in measured)
    assert d._calibration_to_submit() == []                   # no alternate configured: nothing changes
    d.task.spec["cost_meter"].update(reference_device="fake-a100", alternates=["alt"], calibration_pairs=2)
    d.pool.backends["alt"] = FakeAlt()
    todo = [nid for nid, r in d._calibration_to_submit()]
    assert todo == measured[:2]
    spec = d._job_spec(todo[0], "costcal", None, 0, gpu="any")
    pin = d.pool.pin_backend
    # the model is copied into the job's own dir first (other job dirs are hidden from candidate code there)
    assert spec.avoid_backends == (pin,) and spec.purpose == "costcal"
    assert "cp -a /alt/" in spec.command and 'RSI_TRAIN_OUTPUTS="$RSI_OUTPUTS_DIR"' in spec.command
    # ... and predict can read it: the job root is hidden there, the training outputs are re-exposed read-only
    from rsi.supervise import sandbox_launch as L
    pol = L.decode_policy(re.search(r"--policy-b64 '?([A-Za-z0-9+/=]+)", spec.command).group(1))
    assert "$RSI_TRAIN_OUTPUTS" in pol["visible"] and "$RSI_TRAIN_OUTPUTS" not in pol["writable"]
    assert not d._cost_on_alt(measured[0])                     # not calibrated yet: reference hardware only
    # two calibration pairs: the alternate is 2.0x and 2.5x slower than the reference
    for nid, k in zip(todo, (2.0, 2.5)):
        ref = st["nodes"][nid]["cost"]["infer_s_per_img"]
        env.run.emit("cost_calibration", {"node_id": nid, "device": "fake-v100", "infer_s_per_img": k * ref,
                                          "reference_s_per_img": ref, "reference_device": "fake-a100",
                                          "backend": "alt", "job_key": f"{nid}:costcal"})
    conv = d.cost_conversion()["fake-v100"]
    assert conv["calibrated"] and conv["pairs"] == 2 and abs(conv["ratio"] - 2.0) < 1e-9   # the slow-side ratio
    assert d._calibration_to_submit() == []
    d.pool.cost_startable_now = lambda spec: True
    assert not d._cost_on_alt(measured[0])                     # a free reference GPU is always preferred
    d.pool.cost_startable_now = lambda spec: False
    assert d._cost_on_alt(measured[0])
    alt_spec = d._job_spec(measured[0], "cost", None, 0, gpu="any")
    assert alt_spec.avoid_backends == (pin,) and "cp -a /alt/" in alt_spec.command


def test_cost_reference_on_the_artifact_store_measures_there_and_remeasures_stale_costs(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    measured = [nid for nid, n in st["nodes"].items() if n.get("cost")]
    assert measured and all(d._cost_current(nid) for nid in measured)
    # the reference moves to a V100 on the artifact store (no free A100 for a long time)
    d.task.spec["cost_meter"].update(reference_device="fake-v100", gpu="v100")
    d.pool.backends["alt"] = FakeAlt()
    d.pool.pin_backend, d.pool.cost_gpu = "alt", "v100"
    d._cost_wanted_cache = (-1, [])
    m = measured[0]
    assert d._ref_remote() and d._cost_models() == set()          # nothing is kept or fetched back for the meter
    assert not d._cost_current(m) and m in d.cost_wanted()        # the A100 number is stale: measured again
    assert d._cost_status(m) == ("retry", 1)
    # measurements run one at a time, best wanted node first
    assert [nid for nid, p, s, r in d.dispatch_queue() if p == "cost"] == d._cost_to_submit()[:1]
    spec = d._job_spec(m, "cost", None, 1)
    assert spec.gpu == "v100" and spec.avoid_backends == () and "cp -a /alt/" in spec.command
    assert d.pool._candidates(d.pool._normalise(spec))[0].name == "alt"
    env.run.emit("cost_measured", {"node_id": m, "infer_s_per_img": 0.3, "device": "fake-v100",
                                   "job_key": spec.key})
    assert d._cost_current(m) and d._cost_status(m)[0] == "measured" and m not in d.cost_wanted()


def test_checkpoints_of_earlier_nodes_are_staged_where_all_of_them_are(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    srcs = [nid for nid, n in st["nodes"].items() if d._cost_train_outputs(nid) and n["kind"] != "seed"]
    src = srcs[0]
    user = next(nid for nid, n in st["nodes"].items() if n.get("commit") and nid != src)
    # the proposal field is validated: unknown nodes and nodes without a scored training job are dropped
    prop, err = d.validate_proposal({"family": "ens", "title": "t", "hypothesis": "h", "parents": [src],
                                     "checkpoints": [src, "n9999"]})
    assert err is None and prop["checkpoints"] == [src] and "n9999" in prop["dropped_checkpoints"]
    env.run.emit("node_field", {"node_id": user, "field": "checkpoints", "value": [src]})
    jobs = [s["job"] for s in d.checkpoint_sources(user)]
    assert jobs and all(j["node_id"] == src for j in jobs)
    for j in jobs:
        (Path(j["outputs_dir"]) / "model").mkdir(parents=True, exist_ok=True)
        (Path(j["outputs_dir"]) / "model" / "w.pt").write_text(j["key"])
    local = d.pool.backends and next(iter(d.pool.backends))
    spec = d._job_spec(user, "train", st["nodes"][user]["seeds"][0], 9)
    assert "_rsi_ckpt" in spec.command and "manifest.json" in spec.command and local not in spec.avoid_backends
    assert spec.command.count('rm -rf "$RSI_OUTPUTS_DIR/_checkpoints"') == 2   # after success and on failure
    assert "$RSI_CHECKPOINTS" in d._proposal_text(user)
    # tune and verify nodes run their parent's code unchanged, so they reuse the same models
    tune = d._create_tune(user, 0, {}, "random", "r", "tune:ck")
    ver = d.create_node({"family": st["nodes"][user]["family"], "title": "v", "hypothesis": "h", "kind": "verify",
                         "parents": [tune], "tags": ["verify"]}, "verify:ck")
    for nid in (tune, ver):
        assert d.node_checkpoints(nid) == [src] and [s["job"] for s in d.checkpoint_sources(nid)] == jobs
        env.run.emit("node_status", {"node_id": nid, "status": "killed"})
    # the staging lines copy every seed's model and the job removes the copy again
    out = tmp_path / "job_out"
    script = "\n".join(["set -e", f"export RSI_OUTPUTS_DIR={out}",
                        *d._checkpoint_lines(user, d._checkpoint_plan(user)[0]),
                        'cat "$RSI_CHECKPOINTS/manifest.json" > ' + str(tmp_path / "manifest.copy")])
    subprocess.run(["bash", "-c", script], check=True)
    man = json.loads((tmp_path / "manifest.copy").read_text())
    assert [m["node"] for m in man] == [src] * len(jobs)
    for m, j in zip(man, jobs):
        assert (out / "_checkpoints" / m["path"] / "w.pt").read_text() == j["key"]
    # a second backend that holds the models in its store: both qualify; once the local copy is gone, only it
    d.pool.backends["alt"] = FakeAlt()
    assert d._checkpoint_plan(user)[1] == {local, "alt"}
    for j in jobs:
        shutil.rmtree(Path(j["outputs_dir"]) / "model")
    d.pool.capacity = lambda: {local: 0, "alt": 1}    # no free GPU here: no fetch home, run where the models are
    spec = d._job_spec(user, "train", st["nodes"][user]["seeds"][0], 9)
    assert local in spec.avoid_backends and "alt" not in spec.avoid_backends and "/alt/" in spec.command
    # a store that is still moving a model: the job waits instead of starting without it
    del d.pool.backends["alt"]
    store = FakeStore()
    d.pool.backends["store"] = store
    store.store = lambda spec, start=True, ran_here=False: "pending"
    assert d._job_spec(user, "train", st["nodes"][user]["seeds"][0], 9) is None
    assert env.notes("checkpoints_waiting")
    # nothing will arrive (no model was saved): the source is dropped with a note and the job runs without it
    store.store = lambda spec, start=True, ran_here=False: "failed"
    spec = d._job_spec(user, "train", st["nodes"][user]["seeds"][0], 9)
    assert spec is not None and "_rsi_ckpt" not in spec.command and env.notes("checkpoint_missing")
    # local copies of reused models are kept by the artifact mover while the node is unfinished
    assert not d._checkpoint_models() or st["nodes"][user]["status"] not in ("done", "failed", "killed", "invalid")
    env.run.emit("node_status", {"node_id": user, "status": "implemented"})
    assert {j["outputs_dir"] for j in jobs} <= d._checkpoint_models()


def test_gate_quota_hold_freeze_stop_settlement_and_cheap_cards(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    fam = "quota-family"
    env.run.emit("gate", {"family": fam, "decision": "go", "stage": "scout", "by": "manager", "max_nodes": 1,
                          "reason": "one decisive test"})
    prop = {"family": fam, "title": "t", "hypothesis": "h"}
    res = d._apply_proposals("qround", 1, [dict(prop), dict(prop, title="t2")], 5)
    assert len(res["nodes"]) == 1 and res["rejected"] == 1
    assert "quota" in env.notes("proposals_rejected")[-1]["rejected"][0]["reason"]
    nid = res["nodes"][0]
    assert d._apply_proposals("qround", 2, [dict(prop, title="t3")], 5)["rejected"] == 1   # later rounds too
    # hold freezes the pending candidate: no LLM step and no job
    env.run.emit("gate", {"family": fam, "decision": "hold", "stage": "scout", "by": "manager", "reason": "wait"})
    assert d.frozen(nid)
    env.run.emit("node_status", {"node_id": nid, "status": "ready"})
    assert all(q[0] != nid for q in d.dispatch_queue())
    env.run.emit("gate", {"family": fam, "decision": "go", "stage": "scout", "by": "manager", "reason": "again"})
    assert not d.frozen(nid)
    # stop: a candidate without any job gets an explicit outcome; one with jobs keeps going
    with_jobs = next(n for n, x in st["nodes"].items() if d._training_started(n) and x["kind"] not in ("seed", "control"))
    env.run.emit("node_status", {"node_id": with_jobs, "status": "ready"})
    # a candidate that has only passed its dry-run is not trained after the stop (dry-m3c-e2e5: 48 were)
    only_dry = d._apply_proposals("qround", 3, [{"family": "dry-only", "title": "d", "hypothesis": "h"}], 5)["nodes"][0]
    env.run.emit("job_submitted", {"key": f"{only_dry}:dryrun", "node_id": only_dry, "purpose": "dryrun",
                                   "backend": "fake", "job_id": "x1", "gpu": "any", "seed": None,
                                   "outputs_dir": str(tmp_path / "dry")})
    env.run.emit("job_state", {"key": f"{only_dry}:dryrun", "state": "COMPLETED"})
    env.run.emit("node_status", {"node_id": only_dry, "status": "ready"})
    # ... nor one whose training job is still queued (e.g. in a remote queue): the job is cancelled
    queued = d._apply_proposals("qround", 4, [{"family": "queued-only", "title": "q", "hypothesis": "h"}], 5)["nodes"][0]
    env.run.emit("job_submitted", {"key": f"{queued}:train:s0", "node_id": queued, "purpose": "train",
                                   "backend": "fake", "job_id": "x2", "gpu": "any", "seed": 0,
                                   "outputs_dir": str(tmp_path / "q")})
    env.run.emit("node_status", {"node_id": queued, "status": "queued"})
    assert not d._training_started(queued)
    env.run.emit("pace", {"by": "manager", "decision": "stop", "phase": st["phase"], "reason": "done"})
    assert all(q[0] != only_dry for q in d.dispatch_queue())
    d._settle_stop()
    assert st["nodes"][nid]["status"] == "killed" and st["nodes"][nid]["stop_cause"] == "converged"
    assert st["nodes"][only_dry]["status"] == "killed" and st["nodes"][queued]["status"] == "killed"
    assert st["nodes"][with_jobs]["status"] == "ready"
    # the run does not end while a candidate's finished jobs still await their results
    env.run.emit("node_status", {"node_id": with_jobs, "status": "running"})
    assert d.stop_reason() is None
    # a node closed before any job ran gets its card without an LLM call
    calls = len(env.events("llm_call"))
    d._card(nid)
    assert st["nodes"][nid]["card_id"] is not None and len(env.events("llm_call")) == calls
    assert env.notes("card_fallback")[-1]["node_id"] == nid
    # ... and so do one closed after only its dry-run and one finished after the stop (dry-m3c-e2e6: 132 calls)
    d._card(only_dry)
    env.run.emit("node_status", {"node_id": with_jobs, "status": "done"})
    st["nodes"][with_jobs]["card_id"] = None
    d._card(with_jobs)
    assert len(env.events("llm_call")) == calls
    assert {x["node_id"] for x in env.notes("card_fallback")[-2:]} == {only_dry, with_jobs}


def test_router_reserve_pause_lifts_once_the_subscription_is_below_its_switch_point(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30})))
    d = env.driver
    d.start()

    class R:
        saturated = True

        def subscription_saturated(self):
            return self.saturated
    r = R()
    d.router = r
    from rsi.llm.base import RateLimited
    d._llm_error("k1", "developer", 1, RateLimited("reserve", retry_at=d.clock() + 3600, delay_s=3600,
                                                  self_imposed=True))
    d._llm_blocked_tick = False
    assert d._self_paused and not d.llm_ok("reviewer")
    r.saturated = False
    assert d.llm_ok("reviewer") and env.notes("llm_pause_lifted")
    # a backend rate limit is not lifted by the router's own reading
    d._llm_error("k2", "developer", 1, RateLimited("429", retry_at=d.clock() + 3600, delay_s=3600))
    d._llm_blocked_tick = False
    assert not d._self_paused and not d.llm_ok("reviewer")


def test_reused_checkpoints_in_the_store_are_fetched_home_while_a_local_gpu_is_free(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61})))
    env.driver.run_forever(max_ticks=900)
    d, st = env.driver, env.state
    src = next(nid for nid, n in st["nodes"].items() if d._cost_train_outputs(nid) and n["kind"] != "seed")
    user = next(nid for nid, n in st["nodes"].items() if n.get("commit") and nid != src)
    env.run.emit("node_field", {"node_id": user, "field": "checkpoints", "value": [src]})
    for s in d.checkpoint_sources(user):
        shutil.rmtree(Path(s["job"]["outputs_dir"]) / "model", ignore_errors=True)
    alt = FakeAlt()                        # holds every model in its store
    alt.fetches = {}
    d.pool.backends["alt"] = alt
    d.pool.capacity = lambda: {next(iter(d.pool.backends)): 1, "alt": 0}
    srcs, ok = d._checkpoint_plan(user)
    assert ok is None and set(alt.fetches) == {s["job"]["key"] for s in srcs}      # fetch enqueued: the job waits
    d._checkpoint_plan(user)                                                         # the fetch lands
    srcs, ok = d._checkpoint_plan(user)                                              # both qualify now
    assert ok == {"alt", next(iter(d.pool.backends))}
    d.pool.capacity = lambda: {next(iter(d.pool.backends)): 0, "alt": 0}
    for s in d.checkpoint_sources(user):
        shutil.rmtree(Path(s["job"]["outputs_dir"]) / "model")
    alt.fetches = {}
    d._checkpoint_plan(user)
    assert alt.fetches == {}                                                           # no free GPU here: no fetch


def test_a_job_stuck_in_a_queue_is_reposted_while_a_gpu_is_free_elsewhere(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30})))
    env.driver.run_forever(max_ticks=300)
    d, st = env.driver, env.state
    nid = next(n for n, x in st["nodes"].items() if x["kind"] not in ("seed", "control"))
    env.run.emit("node_status", {"node_id": nid, "status": "running"})
    env.run.emit("job_submitted", {"key": f"{nid}:train:s7", "node_id": nid, "backend": "fake", "job_id": "x1",
                                   "purpose": "train", "gpu": "any", "seed": 7, "outputs_dir": str(tmp_path / "o")})
    cancelled = []
    d.pool.cancel = lambda run, key: cancelled.append(key)
    d.pool.startable_now = lambda spec, allowed=None: ["fake"]
    d.clock = lambda: st["jobs"][f"{nid}:train:s7"]["submitted_ts"] + 60     # too early
    d._repost_stuck()
    assert not cancelled
    d.clock = lambda: st["jobs"][f"{nid}:train:s7"]["submitted_ts"] + 3600
    d.pool.startable_now = lambda spec, allowed=None: []                      # nothing free: keep waiting
    d._repost_stuck()
    assert not cancelled
    d.pool.startable_now = lambda spec, allowed=None: ["fake"]
    d._repost_stuck()
    assert cancelled == [f"{nid}:train:s7"]
    assert st["jobs"][f"{nid}:train:s7"]["retry_requested"]["reason"].startswith("repost")
    assert env.notes("job_reposted")[-1]["waited_min"] == 60
    d._repost_stuck()                                                         # marked once
    assert cancelled == [f"{nid}:train:s7"]
    # its resubmission is still pending on the same backend: not reposted there again (each repost reset its queue
    # age; 11-10), but moved when another backend has a free GPU
    env.run.emit("job_submitted", {"key": f"{nid}:train:s7:r1", "node_id": nid, "backend": "fake", "job_id": "x2",
                                   "purpose": "train", "gpu": "any", "seed": 7, "outputs_dir": str(tmp_path / "o2")})
    d.clock = lambda: st["jobs"][f"{nid}:train:s7:r1"]["submitted_ts"] + 3600
    d._repost_stuck()
    assert cancelled == [f"{nid}:train:s7"]
    # a free backend the job must avoid (an environment failure there) is not a place to move it to (dowser-A2m2:
    # n0018 was reposted twice on the main cluster because a remote backend, which it had to avoid, had a free GPU)
    d.pool.startable_now = lambda spec, allowed=None: ["fake", "other"]
    d._avoid_backends = lambda *a, **k: ("other",)
    d._repost_stuck()
    assert cancelled == [f"{nid}:train:s7"]
    del d._avoid_backends
    d.pool.startable_now = lambda spec, allowed=None: ["other"]
    d._repost_stuck()
    assert cancelled == [f"{nid}:train:s7", f"{nid}:train:s7:r1"]


def test_aborted_jobs_identical_seeds_backend_outages_and_once_notes(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30})))
    env.driver.run_forever(max_ticks=300)
    d, st = env.driver, env.state
    j = next(j for j in st["jobs"].values() if j["purpose"] == "train" and j.get("outputs_dir"))
    p = Path(j["outputs_dir"]) / "trusted_result.json"
    split = str(PH.primary(st)).split("/")[0]
    p.write_text(json.dumps({"scores": [{"split": split, "metric": "x", "value": 1.0}],
                             "details": {split: {"n_predicted": 0}}}))
    assert d._aborted(j)
    p.write_text(json.dumps({"scores": [], "details": {split: {"n_predicted": 3}}}))
    assert not d._aborted(j)
    # a remote backend that stops and resumes answering is logged
    class B:
        alive = True

        def reachable(self):
            return self.alive
    b = B()
    d.pool.backends["remote2"] = b
    d._watch_backends()
    b.alive = False
    d._watch_backends()
    b.alive = True
    d._watch_backends()
    assert [n["backend"] for n in env.notes("backend_down")] == ["remote2"] and env.notes("backend_up")
    del d.pool.backends["remote2"]
    # a once-note is not repeated after a restart
    d._note_once(("store_failed", "kx"), "artifacts_store_failed", job_key="kx")
    env.restart()
    env.driver.start()
    env.driver._note_once(("store_failed", "kx"), "artifacts_store_failed", job_key="kx")
    assert len([n for n in env.notes("artifacts_store_failed") if n["job_key"] == "kx"]) == 1


def test_budget_plan_note_and_suspect_result_flag(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61})))
    env.driver.run_forever(max_ticks=900)
    d, st = env.driver, env.state
    plan = env.notes("llm_budget_plan")
    assert plan and "api_usd_spent" in plan[-1]
    nid = next(n for n, x in st["nodes"].items() if x["status"] == "done" and x["kind"] == "proposal"
               and PH.seed_values(st, n))
    env.run.emit("node_status", {"node_id": nid, "status": "running"})
    d.slots["promote"] = lambda view, params: {"action": "reject", "n_extra": 0, "reason": "far below", "gap": -25.0}
    d._maybe_finish(nid)
    assert st["nodes"][nid]["status"] == "done"
    assert any(f.get("kind") == "suspect_result" for f in st["nodes"][nid]["flags"] if isinstance(f, dict))
    assert env.notes("suspect_result")[-1]["node_id"] == nid and "Flag:" in d._node_summary(nid)


def test_smoke_outputs_are_never_committed(tmp_path):
    """The developer session's $RSI_OUTPUTS is <worktree>/.smoke/out: stand-in models and masks stay out of the node."""
    from rsi.evolve.workspace import SMOKE_DIR, Workspace
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "main.py").write_text("print(1)\n")
    ws = Workspace(tmp_path / "ws", tmp_path / "wt")
    base = ws.init(seed, date=1_700_000_000.0)
    wt = ws.ensure_worktree("n1", base)
    (wt / "main.py").write_text("print(2)\n")
    (wt / SMOKE_DIR / "out").mkdir(parents=True)
    (wt / SMOKE_DIR / "out" / "model.pt").write_text("x")
    sha = ws.commit_node("n1", base, "change", date=1_700_000_100.0)
    files = ws.git("ls-tree", "-r", "--name-only", sha).stdout.split()
    assert files == ["main.py"] and not (wt / SMOKE_DIR).exists()


def test_boosters_wait_for_a_stage_only_where_there_is_a_ladder(tmp_path):
    """dowser-A0: the baseline arm's single "main" phase never allowed boosters, so its reviewer rejected every
    TTA / post-processing candidate for the whole run."""
    base = Env(tmp_path / "b", arm="baseline", llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.3})))
    rules = base.driver._review_rules()
    assert "allowed now: yes." in rules and "phase" not in rules and "stage" not in rules
    ours = Env(tmp_path / "o", llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.3})), legacy_policy=False)
    ours.ticks(1)
    assert ours.state["phase"] == "architecture" and "allowed now: no." in ours.driver._review_rules()
