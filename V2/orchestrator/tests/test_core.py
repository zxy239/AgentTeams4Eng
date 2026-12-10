import json
import multiprocessing as mp

import pytest

from rsi.core import state as S
from rsi.core.events import EventLog
from rsi.core.run import ActivityFailed, Run


def _seed(run: Run) -> None:
    run.emit("run_started", {"run_id": "r1", "arm": "ours", "task": "toy"})
    run.emit("phase_changed", {"phase": "breadth"})
    run.emit("node_created", {"node_id": "n0001", "family": "proto", "kind": "proposal", "hypothesis": "h"})
    run.emit("job_submitted", {"key": "j1", "node_id": "n0001", "backend": "fake", "job_id": "1", "purpose": "train"})
    run.emit("job_state", {"key": "j1", "state": "COMPLETED", "gpu_type": "a100"})
    run.emit("budget_charged", {"job_key": "j1", "gpu_h": 0.5, "gpu_h_a100eq": 0.5, "gpu_type": "a100"})


def test_emit_matches_replay(tmp_path):
    run = Run(tmp_path)
    _seed(run)
    run.verify()
    assert run.state["ledger"]["gpu_h_a100eq_by_node"] == {"n0001": 0.5}
    assert run.state["ledger"]["gpu_h_a100eq_by_phase"] == {"breadth": 0.5}


def test_double_charge_rejected(tmp_path):
    run = Run(tmp_path)
    _seed(run)
    with pytest.raises(ValueError):
        run.emit("budget_charged", {"job_key": "j1", "gpu_h": 0.5, "gpu_h_a100eq": 0.5, "gpu_type": "a100"})


def test_an_infrastructure_loss_is_refunded_once(tmp_path):
    from rsi.sched import accounting as ACC
    run = Run(tmp_path)
    _seed(run)
    run.emit("phase_changed", {"phase": "depth"})
    d = ACC.refund(run, "j1", "view race", by="human")
    assert (d["gpu_h_a100eq"], d["phase"]) == (0.5, "breadth")
    led = run.state["ledger"]
    assert (led["gpu_h_a100eq"], led["gpu_h_a100eq_refunded"]) == (0.0, 0.5)
    assert led["gpu_h_a100eq_by_phase"]["breadth"] == 0.0 and led["gpu_h_a100eq_by_node"]["n0001"] == 0.0
    assert ACC.refund(run, "j1", "again") is None
    run.verify()
    with pytest.raises(ValueError):
        run.emit("budget_refunded", d)


def test_torn_tail_is_repaired(tmp_path):
    run = Run(tmp_path)
    _seed(run)
    with open(tmp_path / "events.jsonl", "ab") as f:
        f.write(b'{"seq": 7, "ts": 1, "type": "no')  # crash mid-write
    run2 = Run(tmp_path)
    assert run2.state["nodes"]["n0001"]["family"] == "proto"
    assert run2.log.all()[-1]["type"] == "log_repaired"
    run2.verify()


def test_snapshot_resume_equals_full_replay(tmp_path):
    run = Run(tmp_path)
    _seed(run)
    run.snapshot()
    run.emit("node_status", {"node_id": "n0001", "status": "done"})
    resumed = Run(tmp_path)  # loads snapshot + tail
    assert json.dumps(resumed.state, sort_keys=True) == json.dumps(resumed.rebuild(), sort_keys=True)
    assert resumed.state["nodes"]["n0001"]["status"] == "done"


def test_rollback_view(tmp_path):
    run = Run(tmp_path)
    _seed(run)
    past = run.rebuild(upto_seq=3)
    assert "n0001" in past["nodes"] and past["jobs"] == {}


def test_activity_runs_once_and_replays(tmp_path):
    calls = []
    run = Run(tmp_path)
    out = run.activity("llm:n1:researcher", "llm", lambda: calls.append(1) or {"text": "idea"}, store="artifact")
    assert out == {"text": "idea"}
    resumed = Run(tmp_path)
    again = resumed.activity("llm:n1:researcher", "llm", lambda: calls.append(1) or {"text": "other"})
    assert again == {"text": "idea"} and calls == [1]


def test_activity_failure_recorded(tmp_path):
    run = Run(tmp_path)

    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        run.activity("k", "llm", boom)
    with pytest.raises(ActivityFailed):
        run.activity("k", "llm", lambda: 1)
    assert run.activity("k#2", "llm", lambda: 1) == 1


def test_crash_between_intent_and_completion_leaves_pending_intent(tmp_path):
    run = Run(tmp_path)
    run.emit("intent", {"key": "submit:j9", "kind": "submit"})
    resumed = Run(tmp_path)
    assert "submit:j9" in resumed.pending_intents("submit")


def _writer(path, n):
    log = EventLog(path)
    for i in range(n):
        log.append("note", {"i": i})


def test_concurrent_appends_keep_seq_contiguous(tmp_path):
    procs = [mp.Process(target=_writer, args=(tmp_path, 50)) for _ in range(4)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    seqs = [e["seq"] for e in EventLog(tmp_path).all()]
    assert seqs == list(range(1, 201))


def test_unknown_event_counted_not_crashing(tmp_path):
    run = Run(tmp_path)
    run.emit("future_type", {"x": 1})
    assert run.state["unknown_events"] == {"future_type": 1}
    run.verify()


def test_bad_known_event_raises():
    st = S.empty()
    with pytest.raises(ValueError):
        S.reduce(st, {"seq": 1, "ts": 0, "type": "node_status", "data": {"node_id": "x"}})


def test_the_brief_states_the_enforced_job_time_limits():
    """dowser-A2r3: the 45-min limit was enforced but never shown to the roles, so heavier candidates timed out."""
    from pathlib import Path
    from rsi.config import Task
    t = Task("t", Path("."), {"brief": "Segment seepage.", "fidelity": {"low": {"time_limit_min": 30},
                                                                       "full": {"time_limit_min": 45}},
                              "dryrun": {"time_limit_min": 15}})
    assert t.brief.startswith("Segment seepage.")
    assert "low 30 min, full 45 min" in t.brief and "dry-run 15 min" in t.brief
