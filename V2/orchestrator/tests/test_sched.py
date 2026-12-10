import dataclasses
import json
import math
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from rsi.core import ids
from rsi.core.run import Run
from rsi.sched import accounting as A
from rsi.sched import slurm as SL
from rsi.sched.base import JobSpec, SubmitError, TransientBackendError, read_marker_files, render_script
from rsi.supervise import sandbox_launch as L
from rsi.sched.fake import FakeBackend, FakeClock, SimulatedCrash
from rsi.sched.slurm_cluster import SlurmBackend
from rsi.sched.pool import Pool, submit_activity_key

FIX = Path(__file__).parent / "fixtures" / "sched"
FACTORS = {"a100": 1.0, "v100": 0.4, "gh200": 1.6}


# -- helpers -------------------------------------------------------------------------------------------------------------
def _run(path, nodes=("n0001", "n0002", "n0003", "n0004")) -> Run:
    run = Run(path)
    if not run.state["run"]:
        run.emit("run_started", {"run_id": "r1", "arm": "ours", "task": "toy", "a100eq_factors": FACTORS})
        run.emit("phase_changed", {"phase": "breadth"})
        for n in nodes:
            run.emit("node_created", {"node_id": n, "family": "f", "kind": "proposal"})
    return run


def _spec(tmp_path, key="j1", node="n0001", **kw) -> JobSpec:
    out = tmp_path / "jobs" / key
    kw.setdefault("time_limit_min", 120)
    return JobSpec(key=key, node_id=node, command="python train.py", workdir=str(tmp_path / "ws"),
                   outputs_dir=str(out), **kw)


def _events(run, type_):
    return [e for e in run.log.all() if e["type"] == type_]


def _fake(clock=None, **kw):
    return FakeBackend("r1", clock=clock or FakeClock(), **kw)


def _drive(pool, run, clock, n=80, dt=60):
    for _ in range(n):
        clock.advance(dt)
        pool.poll(run)
        pool.ingest_metrics(run)
        if all(j["state"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "LOST") for j in run.state["jobs"].values()):
            return


# -- render_script -------------------------------------------------------------------------------------------------------
def test_render_script_markers(tmp_path):
    spec = JobSpec("k", None, "echo hi > out.txt; exit 3", str(tmp_path), str(tmp_path / "o"), gpu="none")
    script = render_script(spec, "r1", preamble="echo $SOME_UNSET_VAR")
    assert "set -euo pipefail" in script and "trap _rsi_exit EXIT" in script
    p = tmp_path / "s.sh"
    p.write_text(script)
    rc = subprocess.run(["bash", str(p)], capture_output=True).returncode
    assert rc == 3
    marks = read_marker_files(str(tmp_path / "o"))
    assert marks["exit_code"] == 3 and marks["started_ts"] > 0
    assert (tmp_path / "out.txt").read_text().strip() == "hi"


def test_jobspec_validation(tmp_path):
    with pytest.raises(ValueError):
        _spec(tmp_path, gpu="h100")
    with pytest.raises(ValueError):
        _spec(tmp_path, purpose="other")


# -- submission protocol -------------------------------------------------------------------------------------------------
def test_submit_idempotent_and_resume(tmp_path):
    clock = FakeClock()
    fake = _fake(clock)
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    spec = _spec(tmp_path)
    jid = pool.submit(run, spec)
    assert jid and pool.submit(run, spec) == jid
    run2 = Run(tmp_path / "run")
    assert Pool([fake]).submit(run2, spec) == jid
    assert fake.submit_calls == 1
    assert len(_events(run2, "job_submitted")) == 1
    assert run2.state["jobs"]["j1"]["job_id"] == jid
    assert run2.state["activities"][submit_activity_key("j1")]["result"]["job_id"] == jid
    run2.verify()


def test_crash_between_intent_and_completion_adopts_job(tmp_path):
    clock = FakeClock()
    fake = _fake(clock, crash_after_submit={"j1"})
    run = _run(tmp_path / "run")
    spec = _spec(tmp_path)
    with pytest.raises(SimulatedCrash):
        Pool([fake]).submit(run, spec)
    assert fake.submit_calls == 1 and len(fake.jobs) == 1
    run2 = Run(tmp_path / "run")  # orchestrator restarts
    assert submit_activity_key("j1") in run2.pending_intents("submit")
    jid = Pool([fake]).submit(run2, spec)
    assert jid == next(iter(fake.jobs))
    assert fake.submit_calls == 1  # no duplicate
    sub = _events(run2, "job_submitted")
    assert len(sub) == 1 and sub[0]["data"]["adopted"] is True
    assert run2.pending_intents("submit") == {}
    run2.verify()


def test_crash_after_activity_completed_emits_job_submitted(tmp_path):
    fake = _fake()
    run = _run(tmp_path / "run")
    spec = _spec(tmp_path)
    jid = fake.submit(spec)
    run.emit("intent", {"key": "submit:j1", "kind": "submit", "info": {"backend": "fake"}})
    run.emit("activity_completed", {"key": "submit:j1", "kind": "submit",
                                    "result": {"backend": "fake", "job_id": jid, "adopted": False}})
    run2 = Run(tmp_path / "run")
    assert Pool([fake]).submit(run2, spec) == jid
    assert fake.submit_calls == 1 and run2.state["jobs"]["j1"]["job_id"] == jid


def test_pending_intent_without_job_submits_fresh(tmp_path):
    fake = _fake()
    run = _run(tmp_path / "run")
    run.emit("intent", {"key": "submit:j1", "kind": "submit", "info": {"backend": "fake"}})
    jid = Pool([fake]).submit(Run(tmp_path / "run"), _spec(tmp_path))
    assert jid and fake.submit_calls == 1


def test_unreachable_backend_defers_submission(tmp_path):
    fake = _fake(crash_after_submit={"j1"})
    run = _run(tmp_path / "run")
    spec = _spec(tmp_path)
    with pytest.raises(SimulatedCrash):
        Pool([fake]).submit(run, spec)
    fake.unavailable = True
    run2 = Run(tmp_path / "run")
    pool = Pool([fake])
    assert pool.submit(run2, spec) is None  # cannot reconcile -> do not resubmit blindly
    assert fake.submit_calls == 1 and "j1" not in run2.state["jobs"]
    fake.unavailable = False
    assert pool.submit(run2, spec) == next(iter(fake.jobs))
    assert fake.submit_calls == 1


def test_submit_failure_retries_then_gives_up(tmp_path):
    fake = _fake(submit_failures=1)
    run = _run(tmp_path / "run")
    pool = Pool([fake], max_submit_attempts=3)
    spec = _spec(tmp_path)
    assert pool.submit(run, spec) is None
    assert "submit:j1" in run.state["failed_activities"]
    jid = pool.submit(run, spec)
    assert jid and run.state["jobs"]["j1"]["job_id"] == jid
    assert "submit:j1#2" in run.state["activities"]

    fake2 = _fake(submit_failures=10)
    run2 = _run(tmp_path / "run2")
    pool2 = Pool([fake2], max_submit_attempts=2)
    spec2 = _spec(tmp_path, key="j2")
    assert pool2.submit(run2, spec2) is None
    with pytest.raises(SubmitError):
        pool2.submit(run2, spec2)
    with pytest.raises(SubmitError):
        pool2.submit(run2, spec2)
    assert fake2.submit_calls == 2


def test_retry_after_failed_attempt_adopts_job_that_went_through(tmp_path):
    fake = _fake()
    run = _run(tmp_path / "run")
    spec = _spec(tmp_path)
    jid = fake.submit(spec)  # side effect happened...
    run.emit("intent", {"key": "submit:j1", "kind": "submit", "info": {"backend": "fake"}})
    run.emit("activity_failed", {"key": "submit:j1", "kind": "submit", "error": "timeout"})  # ...but was recorded failed
    assert Pool([fake]).submit(run, spec) == jid
    assert fake.submit_calls == 1


# -- polling, accounting -------------------------------------------------------------------------------------------------
def test_poll_transitions_and_charge_once(tmp_path):
    clock = FakeClock()
    fake = _fake(clock, pending_s=(120, 120), run_s=(1800, 1800))
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    pool.submit(run, _spec(tmp_path))
    assert pool.poll(run) == []  # still PENDING: no event
    clock.advance(130)
    ev = pool.poll(run)
    assert [e["state"] for e in ev] == ["RUNNING"] and ev[0]["gpu_type"] == "a100"
    assert pool.poll(run) == []  # unchanged
    clock.advance(1800)
    ev = pool.poll(run)
    assert [e["state"] for e in ev] == ["COMPLETED"]
    j = run.state["jobs"]["j1"]
    assert j["charged"] and j["exit_code"] == 0
    assert run.state["ledger"]["gpu_h"] == pytest.approx(0.5)
    assert run.state["ledger"]["gpu_h_a100eq"] == pytest.approx(0.5)
    assert run.state["ledger"]["gpu_h_a100eq_by_node"] == {"n0001": pytest.approx(0.5)}
    pool.poll(run)
    run2 = Run(tmp_path / "run")
    Pool([fake]).poll(run2)
    assert A.charge(run2, "j1", FACTORS) is None
    assert len(_events(run2, "budget_charged")) == 1
    states = [e["data"]["state"] for e in _events(run2, "job_state")]
    assert states == ["RUNNING", "COMPLETED"]
    run2.verify()


def test_charge_crash_between_terminal_and_charge(tmp_path):
    run = _run(tmp_path / "run")
    run.emit("job_submitted", {"key": "j1", "node_id": "n0001", "backend": "fake", "job_id": "1", "purpose": "train",
                               "gpu": "any"})
    run.emit("job_state", {"key": "j1", "state": "COMPLETED", "gpu_type": "v100", "start_ts": 0.0,
                           "end_ts": 7200.0, "exit_code": 0})
    # crash here: no budget_charged yet
    run2 = Run(tmp_path / "run")
    Pool([_fake()]).poll(run2)
    led = run2.state["ledger"]
    assert led["gpu_h"] == pytest.approx(2.0) and led["gpu_h_a100eq"] == pytest.approx(0.8)
    Pool([_fake()]).poll(Run(tmp_path / "run"))
    assert len(_events(Run(tmp_path / "run"), "budget_charged")) == 1


def test_a100eq_conversion(caplog):
    assert A.gpu_hours(0, 5400) == pytest.approx(1.5)
    assert A.gpu_hours(100, 50) == 0.0 and A.gpu_hours(None, 50) == 0.0
    assert A.to_a100eq(2.0, "v100", FACTORS) == pytest.approx(0.8)
    assert A.to_a100eq(2.0, "a100", FACTORS) == pytest.approx(2.0)
    with caplog.at_level("WARNING"):
        assert A.to_a100eq(2.0, "mystery_gpu", FACTORS, default=0.5) == pytest.approx(1.0)
    assert "mystery_gpu" in caplog.text
    assert A.to_a100eq(2.0, "other_gpu", {"a100": 1.0, "default": 0.25}) == pytest.approx(0.5)
    assert A.to_a100eq(2.0, "other_gpu2", {"a100": 1.0}) == pytest.approx(2.0)  # conservative default 1.0
    cpu = A.compute_charge({"key": "c", "gpu": "none", "start_ts": 0, "end_ts": 3600, "state": "COMPLETED"}, FACTORS)
    assert cpu["gpu_h"] == 0 and cpu["gpu_h_a100eq"] == 0 and cpu["gpu_type"] == "none"
    lost = A.compute_charge({"key": "l", "gpu": "any", "start_ts": 0, "end_ts": None, "gpu_type": "a100",
                             "state": "LOST"}, FACTORS, now=1800)
    assert lost["gpu_h"] == pytest.approx(0.5)


@pytest.mark.parametrize("kind,code", [("FAILED", 1), ("TIMEOUT", 143), ("LOST", None)])
def test_injected_failures(tmp_path, kind, code):
    clock = FakeClock()
    fake = _fake(clock, failures={"j1": kind})
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    pool.submit(run, _spec(tmp_path, time_limit_min=60))
    _drive(pool, run, clock, n=200)
    j = run.state["jobs"]["j1"]
    assert j["state"] == kind and j["exit_code"] == code and j["charged"]
    assert run.state["ledger"]["gpu_h"] > 0
    has_result = os.path.exists(os.path.join(j["outputs_dir"], "result.json"))
    assert not has_result
    run.verify()


def test_cancel(tmp_path):
    clock = FakeClock()
    fake = _fake(clock, pending_s=(60, 60), run_s=(3600, 3600))
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    pool.submit(run, _spec(tmp_path))
    clock.advance(600)
    pool.poll(run)
    pool.cancel(run, "j1")
    clock.advance(10)
    pool.poll(run)
    j = run.state["jobs"]["j1"]
    assert j["state"] == "CANCELLED" and j["charged"]
    assert run.state["ledger"]["gpu_h"] == pytest.approx(540 / 3600, abs=1e-3)


def test_fake_is_deterministic(tmp_path):
    def curve(sub):
        clock = FakeClock()
        fake = _fake(clock, seed=7)
        run = _run(tmp_path / sub)
        pool = Pool([fake])
        pool.submit(run, _spec(tmp_path / sub))
        _drive(pool, run, clock)
        return run.state["nodes"]["n0001"]["metrics"], run.state["jobs"]["j1"]["end_ts"]

    assert curve("a") == curve("b")


# -- metrics ingestion ---------------------------------------------------------------------------------------------------
def test_metric_ingestion_idempotent(tmp_path):
    clock = FakeClock()
    fake = _fake(clock)
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    pool.submit(run, _spec(tmp_path))
    _drive(pool, run, clock)
    assert run.state["jobs"]["j1"]["state"] == "COMPLETED"
    pool.ingest_metrics(run)
    path = Path(run.state["jobs"]["j1"]["outputs_dir"]) / "metrics.jsonl"
    n_lines = len(path.read_text().splitlines())
    assert len(_events(run, "metric")) == n_lines > 0
    assert run.state["metric_offsets"]["j1"] == path.stat().st_size
    assert pool.ingest_metrics(run) == 0
    run2 = Run(tmp_path / "run")
    assert Pool([fake]).ingest_metrics(run2) == 0
    series = run2.state["nodes"]["n0001"]["metrics"]["j1"]
    assert set(series) == {"train/loss", "val/miou"}
    assert len(series["val/miou"]) == n_lines // 2
    run2.verify()


def test_metric_partial_line_malformed_and_nonfinite(tmp_path):
    run = _run(tmp_path / "run")
    out = tmp_path / "jobs" / "j1"
    out.mkdir(parents=True)
    run.emit("job_submitted", {"key": "j1", "node_id": "n0001", "backend": "fake", "job_id": "1", "purpose": "train",
                               "outputs_dir": str(out)})
    p = out / "metrics.jsonl"
    l1 = json.dumps({"step": 1, "split": "val", "metric": "miou", "value": 0.1}) + "\n"
    with open(p, "w") as f:
        f.write(l1 + "not json\n" + '{"step": 2, "split": "val", "metric": "miou", "va')
    pool = Pool([_fake()])
    assert pool.ingest_metrics(run) == 1
    assert run.state["metric_offsets"]["j1"] == len(l1)
    assert pool.ingest_metrics(run) == 0
    with open(p, "a") as f:
        f.write('lue": 0.2}\n' + '{"step": 3, "split": "val", "metric": "miou", "value": NaN}\n')
    assert pool.ingest_metrics(run) == 2
    assert run.state["metric_offsets"]["j1"] == p.stat().st_size
    assert run.state["nodes"]["n0001"]["metrics"]["j1"]["val/miou"] == [[1, 0.1], [2, 0.2], [3, None]]
    nan_ev = _events(run, "metric")[-1]["data"]
    assert nan_ev["nonfinite"] == "nan"
    # crash/restart: nothing re-ingested
    assert Pool([_fake()]).ingest_metrics(Run(tmp_path / "run")) == 0
    # a job without a node is skipped (metric events require a node)
    run.emit("job_submitted", {"key": "c1", "backend": "fake", "job_id": "2", "purpose": "cost",
                               "outputs_dir": str(out)})
    assert pool.ingest_metrics(run) == 0
    run.verify()


# -- pool choice ---------------------------------------------------------------------------------------------------------
def test_pool_preference_and_capacity(tmp_path):
    clock = FakeClock()
    a = FakeBackend("r1", name="a", clock=clock, max_gpus=1)
    b = FakeBackend("r1", name="b", clock=clock, max_gpus=2)
    run = _run(tmp_path / "run")
    pool = Pool([a, b])
    placed = []
    for i in range(4):
        jid = pool.submit(run, _spec(tmp_path, key=f"j{i}", node="n0001"))
        placed.append(run.state["jobs"][f"j{i}"]["backend"] if jid else None)
    assert placed == ["a", "b", "b", None]
    assert pool.capacity() == {"a": 0, "b": 0}


def test_cost_jobs_pinned_to_the_reference_gpu(tmp_path):
    clock = FakeClock()
    other = FakeBackend("r1", name="remote", clock=clock, max_gpus=4)
    main = FakeBackend("r1", name="slurm", clock=clock, max_gpus=1)
    run = _run(tmp_path / "run")
    pool = Pool([other, main])
    pool.submit(run, _spec(tmp_path, key="c1", purpose="cost", gpu="any"))
    j = run.state["jobs"]["c1"]
    assert j["backend"] == "slurm" and j["gpu"] == "a100"
    assert pool.submit(run, _spec(tmp_path, key="c2", purpose="cost")) is None  # the pinned backend full: never falls back
    assert pool.submit(run, _spec(tmp_path, key="t1")) is not None
    assert run.state["jobs"]["t1"]["backend"] == "remote"


def test_alternate_cost_jobs_avoid_the_pinned_backend(tmp_path):
    clock = FakeClock()
    other = FakeBackend("r1", name="remote", clock=clock, max_gpus=4)
    main = FakeBackend("r1", name="slurm", clock=clock, max_gpus=1)
    run = _run(tmp_path / "run")
    pool = Pool([other, main])
    alt = _spec(tmp_path, key="c1", purpose="cost", gpu="any", avoid_backends=("slurm",))
    cal = _spec(tmp_path, key="k1", purpose="costcal", gpu="any")
    assert pool.is_alt_cost(alt) and pool.is_alt_cost(cal)
    assert not pool.is_alt_cost(_spec(tmp_path, key="c0", purpose="cost", gpu="any"))
    assert pool.cost_startable_now(_spec(tmp_path, key="c0", purpose="cost"))
    pool.submit(run, alt)
    pool.submit(run, cal)
    assert [(run.state["jobs"][k]["backend"], run.state["jobs"][k]["gpu"]) for k in ("c1", "k1")] == \
        [("remote", "any"), ("remote", "any")]
    pool.submit(run, _spec(tmp_path, key="c2", purpose="cost"))       # takes the only reference GPU
    assert run.state["jobs"]["c2"]["backend"] == "slurm"
    assert not pool.cost_startable_now(_spec(tmp_path, key="c3", purpose="cost"))


def test_pool_respects_accepts(tmp_path):
    clock = FakeClock()
    anyonly = FakeBackend("r1", name="remote", clock=clock, accept_gpus=("any",))
    main = FakeBackend("r1", name="slurm", clock=clock)
    run = _run(tmp_path / "run")
    pool = Pool([anyonly, main])
    pool.submit(run, _spec(tmp_path, key="x", gpu="a100"))
    pool.submit(run, _spec(tmp_path, key="y", gpu="none"))
    pool.submit(run, _spec(tmp_path, key="z", gpu="any"))
    assert [run.state["jobs"][k]["backend"] for k in "xyz"] == ["slurm", "slurm", "remote"]


def test_lost_job_is_charged_and_not_repolled(tmp_path):
    clock = FakeClock()
    fake = _fake(clock, failures={"j1": "LOST"})
    run = _run(tmp_path / "run")
    pool = Pool([fake])
    pool.submit(run, _spec(tmp_path))
    _drive(pool, run, clock, n=200)
    assert run.state["jobs"]["j1"]["state"] == "LOST"
    n = len(run.log.all())
    clock.advance(600)
    pool.poll(run)
    assert len(run.log.all()) == n


# -- Slurm (mocked subprocess)------------------------------------------------------------------------------------------
class MockSlurm:
    """Records commands; answers from per-command handlers."""

    def __init__(self, squeue="", sacct="", sbatch="1160001\n"):
        self.calls = []
        self.squeue, self.sacct, self.sbatch = squeue, sacct, sbatch

    def __call__(self, cmd, timeout):
        self.calls.append(list(cmd))
        h = getattr(self, cmd[0])
        if callable(h):
            return h(cmd)
        if isinstance(h, tuple):
            return h
        return 0, h, ""

    def count(self, prog):
        return sum(1 for c in self.calls if c[0] == prog)


# a site configuration like the one these tests were written against (partitions, QOS by time limit, typed gres)
SITE = dict(gpu_partition="gpu", cpu_partition="cpu", gpu_qos=[[120, "debug"], [2880, "short"]],
            cpu_qos=[[120, "debug"], [2880, "short"], [20160, "long-cpu"]], a100_gres="gpu:ampere:1",
            any_gres=("gpu:ampere:1", "gpu:hopper:1"),
            gres_type_map={"ampere": "a100", "1g.10gb": "a100_1g.10gb", "hopper": "h100", "pascal": "pascal",
                           "turing": "turing", "AA_A6000_0": "a6000"},
            node_map={"gpu10": "a100", "gpu11": "a100", "gpu12": "a100", "gpu13": "h100", "gpu4": "turing"},
            small_types=("turing", "pascal", "a100_1g.10gb"))


def _slurm(mock, clock=None, **kw):
    return SlurmBackend("smoke", runner=mock, sleep=lambda s: None, user="alice",
                        clock=clock or FakeClock(), **{**SITE, **kw})


def test_slurm_partition_qos_and_args(tmp_path):
    b = _slurm(MockSlurm())
    s = lambda **kw: _spec(tmp_path, **kw)  # noqa: E731
    assert b.partition_qos(s(gpu="a100", time_limit_min=120)) == ("gpu", "debug", ["--gres=gpu:ampere:1"])
    # "any" maps to the first any_gres option; an untyped single GPU is accepted, a multi-GPU request is not
    assert b.partition_qos(s(gpu="any", time_limit_min=121)) == ("gpu", "short", ["--gres=gpu:ampere:1"])
    assert _slurm(MockSlurm(), any_gres="gpu:turing:1").partition_qos(s(gpu="any")) [2] == ["--gres=gpu:turing:1"]
    assert _slurm(MockSlurm(), any_gres="gpu:1").partition_qos(s(gpu="any"))[2] == ["--gres=gpu:1"]
    with pytest.raises(ValueError):
        _slurm(MockSlurm(), any_gres="gpu:2")
    # without QOS levels no --qos is passed and any time limit is accepted
    plain = SlurmBackend("smoke", runner=MockSlurm(), sleep=lambda s: None, user="alice", clock=FakeClock())
    assert plain.partition_qos(s(gpu="any", time_limit_min=9000)) == ("gpu", None, ["--gres=gpu:1"])
    assert not any(a.startswith("--qos") for a in plain.sbatch_args(s(gpu="any"), "/x/job.sh"))
    assert b.partition_qos(s(gpu="none", time_limit_min=60)) == ("cpu", "debug", [])
    assert b.partition_qos(s(gpu="none", time_limit_min=3000)) == ("cpu", "long-cpu", [])
    assert not b.accepts(s(gpu="any", time_limit_min=2881))
    assert b.accepts(s(gpu="none", time_limit_min=14 * 1440))
    args = b.sbatch_args(s(gpu="a100", cpus=8, mem_gb=40, time_limit_min=90), "/x/job.sh")
    assert f"--job-name={ids.job_name('smoke', 'j1')}" in args
    assert "--time=0-01:30:00" in args and "--cpus-per-task=8" in args and "--mem=40G" in args
    assert any(a.startswith("--output=") and a.endswith("slurm-%j.out") for a in args)


def test_slurm_submit_writes_script_and_parses_id(tmp_path):
    m = MockSlurm(sbatch="1160001;cluster\n")
    b = _slurm(m)
    spec = _spec(tmp_path, gpu="none")
    assert b.submit(spec) == "1160001"
    script = Path(spec.outputs_dir) / "job.sh"
    assert "set -euo pipefail" in script.read_text() and m.count("sbatch") == 1
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


def test_slurm_submit_timeout_then_found_by_name_no_duplicate(tmp_path):
    name = ids.job_name("smoke", "j1")
    m = MockSlurm(sbatch=(-1, "", "timeout after 60s"))
    m.squeue = (0, f"1160002|{name}|PENDING|gres/gpu:1|1||N/A|gpu\n", "")
    b = _slurm(m)
    assert b.submit(_spec(tmp_path)) == "1160002"
    assert m.count("sbatch") == 1


def test_slurm_submit_failure_raises_after_retries(tmp_path):
    m = MockSlurm(sbatch=(1, "", "sbatch: error: Invalid qos specification"))
    b = _slurm(m, retries=3)
    with pytest.raises(SubmitError):
        b.submit(_spec(tmp_path))
    assert m.count("sbatch") == 3


def test_slurm_poll_parses_squeue_and_sacct(tmp_path):
    m = MockSlurm(squeue=(FIX / "squeue_u.txt").read_text(), sacct=(FIX / "sacct_j.txt").read_text())
    b = _slurm(m)
    b.remember("1148326", "cpujob", None, "none")
    got = b.poll(["1148326", "1148349", "1148356", "1151845", "1150001", "1150002", "1151900"])
    assert got["1148326"].state == "COMPLETED" and got["1148326"].gpu_type == "none"
    assert got["1148326"].exit_code == 0
    assert got["1148326"].end_ts - got["1148326"].start_ts == pytest.approx(1954)
    assert got["1148349"].state == "CANCELLED" and got["1148349"].gpu_type == "a100_1g.10gb"
    assert got["1148356"].state == "FAILED" and got["1148356"].exit_code == 1
    assert got["1151845"].state == "RUNNING" and got["1151845"].gpu_type == "a100"
    assert got["1151845"].end_ts is None and got["1151845"].start_ts is not None
    assert got["1150001"].state == "TIMEOUT" and got["1150001"].exit_code == 143
    assert got["1150002"].state == "FAILED" and got["1150002"].gpu_type == "turing"
    assert got["1151900"].state == "PENDING" and got["1151900"].gpu_type is None  # only in squeue


def test_slurm_capacity_counts_user_gpus(tmp_path):
    m = MockSlurm(squeue=(FIX / "squeue_u.txt").read_text())
    clock = FakeClock()
    assert _slurm(m, clock, max_gpus=4).capacity() == 1
    assert _slurm(m, clock, max_gpus=2).capacity() == 0
    assert _slurm(m, clock, max_cpu_jobs=4).cpu_capacity() == 3
    bad = MockSlurm(squeue=(1, "", "slurm_load_jobs error: Socket timed out"))
    assert _slurm(bad, clock).capacity() == 0


def test_slurm_lost_only_after_repeated_absence(tmp_path):
    clock = FakeClock()
    m = MockSlurm(squeue="", sacct="")
    b = _slurm(m, clock, lost_after=3, lost_grace_s=600)
    b.remember("1170000", "j1", str(tmp_path / "o"), "any")
    seen = []
    for _ in range(6):
        clock.advance(300)
        seen.append(b.poll(["1170000"]).get("1170000"))
    assert seen[:2] == [None, None]
    lost = next(s for s in seen if s is not None)
    assert lost.state == "LOST"
    # transient errors never count as misses
    m2 = MockSlurm(squeue="", sacct=(1, "", "sacct: error: Problem talking to the database"))
    b2 = _slurm(m2, clock)
    for _ in range(10):
        clock.advance(300)
        assert b2.poll(["1170001"]) == {}


def test_slurm_absent_job_with_exit_marker_completes(tmp_path):
    clock = FakeClock()
    out = tmp_path / "o"
    out.mkdir()
    (out / "_started").write_text("1800000000 cpu7 1170002\n")
    (out / "_exit_code").write_text("0\n")
    b = _slurm(MockSlurm(), clock, lost_after=2, lost_grace_s=0)
    b.remember("1170002", "j1", str(out), "none")
    res = [b.poll(["1170002"]).get("1170002") for _ in range(3)]
    final = [r for r in res if r is not None][0]
    assert final.state == "COMPLETED" and final.exit_code == 0 and final.start_ts == 1800000000


def test_slurm_reconcile_by_name(tmp_path):
    name = ids.job_name("smoke", "j1")
    sacct = (f"1160010|{name}|FAILED|1:0|2026-10-29T03:03:09|2026-10-29T03:03:13|4|cpu7|cpu=2|cpu\n"
             f"1160011|{name}|RUNNING|0:0|2026-10-29T03:04:09|Unknown|4|gpu10|gres/gpu:ampere=1,gres/gpu=1|"
             f"gpu\n"
             f"1160012|other|RUNNING|0:0|2026-10-29T03:04:09|Unknown|4|gpu10|gres/gpu=1|gpu\n")
    m = MockSlurm(squeue="", sacct=sacct)
    found = _slurm(m).reconcile(["j1", "j2"])
    assert set(found) == {"j1"}
    assert found["j1"].job_id == "1160011" and found["j1"].info["duplicates"] == ["1160010"]
    sacct_call = [c for c in m.calls if c[0] == "sacct"][0]
    assert f"--name={ids.job_name('smoke', 'j1')},{ids.job_name('smoke', 'j2')}" in sacct_call
    with pytest.raises(TransientBackendError):
        _slurm(MockSlurm(squeue=(-1, "", "timeout"))).reconcile(["j1"])


def test_slurm_parsers():
    assert SL.map_state("CANCELLED by 5174") == "CANCELLED"
    assert SL.map_state("NODE_FAIL") == "FAILED" and SL.map_state("COMPLETING") == "RUNNING"
    assert SL.map_state("weird") is None
    assert SL.parse_exit_code("0:15") == 143 and SL.parse_exit_code("2:0") == 2
    assert SL.parse_submitted_id("Submitted batch job 1112722\n") == "1112722"
    assert SL.parse_submitted_id("sbatch: error: x\n") is None
    assert SL.gpu_count_from_tres("gres/gpu:ampere:2", nodes=2) == 4
    assert SL.gpu_count_from_tres("billing=14,cpu=4,mem=48G,node=1") == 0
    assert SL.fmt_time_limit(2880) == "2-00:00:00"


# -- pool with two backends -----------------------------------------------------------------------------------
NOW0 = 1_800_000_000.0


def test_end_to_end_dry_run_many_jobs(tmp_path):
    """Several jobs, two fake backends, random failures, crash/resume mid-way: state stays consistent."""
    clock = FakeClock()
    a = FakeBackend("r1", name="slurm", clock=clock, max_gpus=2, seed=3, fail_rates={"FAILED": 0.2, "LOST": 0.1})
    b = FakeBackend("r1", name="remote", clock=clock, max_gpus=2, seed=4, accept_gpus=("any",))
    run = _run(tmp_path / "run")
    specs = [_spec(tmp_path, key=f"j{i}", node=f"n000{1 + i % 4}") for i in range(8)]
    pending = list(specs)
    for step in range(400):
        pool = Pool([b, a])
        if step % 50 == 25:
            run = Run(tmp_path / "run")  # simulated restart
        pending = [s for s in pending if pool.submit(run, s) is None]
        clock.advance(60)
        pool.poll(run)
        pool.ingest_metrics(run)
        if not pending and all(j["state"] in ("COMPLETED", "FAILED", "LOST") for j in run.state["jobs"].values()):
            break
    jobs = run.state["jobs"]
    assert len(jobs) == 8 and all(j["charged"] for j in jobs.values())
    assert a.submit_calls + b.submit_calls == 8
    assert len(_events(run, "budget_charged")) == 8
    total = sum(e["data"]["gpu_h"] for e in _events(run, "budget_charged"))
    assert run.state["ledger"]["gpu_h"] == pytest.approx(total)
    assert not math.isnan(total)
    run.verify()


def test_fake_backend_optional_hooks(tmp_path):
    clock = FakeClock()
    plain = _fake(clock)
    hooked = _fake(clock, run_s_by_purpose={"dryrun": (60, 60)},
                   curve_fn=lambda spec: {"final": 0.3, "tau": 0.2, "noise": 0.0})
    dry = _spec(tmp_path, key="d1", purpose="dryrun")
    tr = _spec(tmp_path, key="t1")
    for b in (plain, hooked):
        b.submit(dry)
        b.submit(tr)
    pj, hj = {j.key: j for j in plain.jobs.values()}, {j.key: j for j in hooked.jobs.values()}
    assert hj["d1"].planned_end_ts - hj["d1"].start_ts == 60          # per-purpose duration
    assert hj["t1"].planned_end_ts == pj["t1"].planned_end_ts         # other purposes: unchanged draws
    assert hj["t1"].curve["final"] == 0.3 and hj["t1"].curve["loss0"] == pj["t1"].curve["loss0"]
    assert pj["t1"].curve["final"] != 0.3                             # default behaviour unchanged


def test_cost_jobs_pin_to_the_reference_gpu_of_the_cost_backend(tmp_path):
    clock = FakeClock()
    remote = FakeBackend("r1", name="remote", clock=clock, max_gpus=4, accept_gpus=("any", "v100"))
    main = FakeBackend("r1", name="slurm", clock=clock, max_gpus=4)
    run = _run(tmp_path / "run")
    pool = Pool([main, remote], pin_backend="remote", cost_gpu="v100")
    pool.submit(run, _spec(tmp_path, key="c1", purpose="cost", gpu="any"))
    assert (run.state["jobs"]["c1"]["backend"], run.state["jobs"]["c1"]["gpu"]) == ("remote", "v100")

