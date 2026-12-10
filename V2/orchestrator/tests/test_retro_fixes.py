"""Fixes from the DOWSER dev-run process retrospective (reports/DOWSER_process_retrospective_zh.md §6): supply that
follows idle GPUs, manager triggers and deep dives, diminishing returns and stage skipping, tighter extra seeds,
researcher feedback, backend probing, and the manager taking over the supervisor's actions."""
import sys

import pytest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import pacer as PC  # noqa: E402
from rsi.evolve import potential as POT  # noqa: E402
from rsi.evolve.slots.promote import promote  # noqa: E402
from test_driver import Env, q_by_round  # noqa: E402

TABLE = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}


# the V1 tuning rule (no settle): these tests are about how trials are supplied, not about when tuning settles
NO_SETTLE = {"loop_a": {"trials_per_composition": 4, "idle_fill_trials": 1, "random_every": 4}}

def finished_env(tmp_path, ticks=1500):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    env.driver.run_forever(max_ticks=ticks)
    return env


def done_candidates(st):
    return [nid for nid, n in st["nodes"].items() if n["kind"] == "proposal" and n["status"] == "done"]


def fail_latest_train(env, nid):
    """Give ``nid`` a failed training attempt and mark the node failed (as an environment failure would)."""
    key = f"{nid}:train:s0:r9"
    env.run.emit("job_submitted", {"key": key, "node_id": nid, "backend": env.backend.name, "job_id": "x9",
                                   "purpose": "train", "seed": 0, "outputs_dir": str(env.run.dir / "jobs" / "x9"),
                                   "gpu": "any"})
    env.run.emit("job_state", {"key": key, "state": "FAILED"})
    env.run.emit("node_status", {"node_id": nid, "status": "failed", "cause": "train_failed", "reason": "no scored seed"})
    return key


# -- extra seeds ---------------------------------------------------------------------------------------------------------
def test_extra_seeds_only_at_top_fidelity_and_under_a_share_cap():
    view = {"values": [80.2, 80.4], "incumbent": 80.1, "sigma": 0.6, "extra_seeds_used": 0}
    params = {"close_call_sigma": 1.0, "max_extra_seeds": 2}
    assert promote(view, params)["action"] == "extra_seed"
    assert promote(dict(view, top_fidelity=False), dict(params, top_fidelity_only=True))["action"] != "extra_seed"
    assert promote(dict(view, top_fidelity=False), params)["action"] == "extra_seed"   # opt-in
    capped = promote(dict(view, extra_share=0.25), dict(params, max_extra_share=0.2))
    assert capped["action"] == "accept" and "no extra seed" in capped["reason"]
    assert promote(dict(view, values=[79.9, 80.0], extra_share=0.25),
                   dict(params, max_extra_share=0.2))["action"] == "reject"


# -- manager triggers, diminishing returns, seed agreement --------------------------------------------------------------
def test_manager_triggers_on_strong_signal_failure_burst_and_quiet(tmp_path, monkeypatch):
    env = finished_env(tmp_path)
    st, d = env.state, env.driver
    params = {"strong_signal_sigma": 3.0, "failure_burst": 3, "max_quiet_h": 2.0}
    t0 = st["run"]["started_ts"]
    quiet = PC.manager_triggers(st, params, 0, t0, t0 + 3 * 3600, d.sigma())
    assert any("no management decision" in r for r in quiet["reasons"])
    assert not PC.manager_triggers(st, params, st["last_seq"], t0, t0 + 3 * 3600, d.sigma())["reasons"]
    monkeypatch.setattr(POT, "gain_over_parent", lambda *a, **k: 5.0)
    strong = PC.manager_triggers(st, params, 0, t0, t0 + 60, d.sigma())
    assert any(r.startswith("strong signal") for r in strong["reasons"]) and strong["families"]
    monkeypatch.undo()
    last = st["last_seq"]
    for nid in done_candidates(st)[:3]:
        env.run.emit("node_status", {"node_id": nid, "status": "failed", "cause": "train_failed", "reason": "x"})
    burst = PC.manager_triggers(st, params, last, t0, t0 + 60, d.sigma())
    assert any("failed or were invalidated" in r for r in burst["reasons"])


def test_child_hit_rate(tmp_path, monkeypatch):
    env = finished_env(tmp_path)
    st, sig = env.state, env.driver.sigma()
    n = len([x for x in done_candidates(st) if POT.gain_over_parent(st, x, sig) is not None])
    assert n >= 3
    monkeypatch.setattr(POT, "gain_over_parent", lambda *a, **k: 0.3)
    h = PC.child_hit_rate(st, sig, window=3)
    assert h["n"] == 3 and h["hits"] == 0
    monkeypatch.setattr(POT, "gain_over_parent", lambda *a, **k: 2.0)
    assert PC.child_hit_rate(st, sig, window=3)["hits"] == 3


def test_seed_agreement_from_per_item_scores(tmp_path):
    env = finished_env(tmp_path, ticks=600)
    st = env.state
    nid = done_candidates(st)[0]
    keys = [j["key"] for j in PC.PH.node_jobs(st, nid, "train")]
    base = {f"i{k}": 0.4 + 0.01 * k for k in range(30)}
    sp, mt = PC.PH.primary(st).split("/", 1)     # the driver records items of the primary metric only
    env.run.emit("item_scores", {"node_id": nid, "job_key": keys[0], "seed": 0, "split": sp, "metric": mt,
                                 "values": base})
    env.run.emit("item_scores", {"node_id": nid, "job_key": keys[0] + "x", "seed": 1, "split": sp, "metric": mt,
                                 "values": {k: v + 0.001 for k, v in base.items()}})
    a = PC.seed_agreement(st, nid)
    assert a["seeds"] == 2 and a["items"] == 30 and a["r"] > 0.99 and a["within_sd"] < a["between_sd"] / 50
    assert PC.seed_agreement(st, None) is None


def test_stall_count_needs_the_gain_to_hold_item_by_item(tmp_path):
    env = finished_env(tmp_path)
    st, spec, sig = env.state, env.task.spec, env.driver.sigma()
    top = POT.top_fidelity(spec)
    # the top-fidelity improvements the count saw (same walk as stall_count, without the paired check)
    best, best_nid, imp = None, None, []
    for _, nid, v in PC._progress(st, spec, sig):
        if st["nodes"][nid].get("fidelity") != top or v is None:
            continue
        ctl = st["nodes"][nid]["kind"] in PC.PH.CONTROL_KINDS
        if best is None or v - best > (0.0 if ctl else sig):
            if not ctl and best_nid is not None:
                imp.append((best_nid, nid))
            best, best_nid = v, nid
    if not imp:
        return
    prev, last = imp[-1]
    before = PC.stall_count(st, spec, sig)
    items = {f"i{k}": 0.5 + 0.01 * k for k in range(40)}
    sp, mt = PC.PH.primary(st).split("/", 1)     # the driver records items of the primary metric only
    for nid in (prev, last):          # the same score on every item: the mean gain does not hold up
        jk = PC.PH.node_jobs(st, nid, "train")[0]["key"]
        env.run.emit("item_scores", {"node_id": nid, "job_key": jk, "seed": 0, "split": sp, "metric": mt,
                                     "values": items})
    assert PC.stall_count(st, spec, sig) > before


# -- supply ---------------------------------------------------------------------------------------------------------------
def test_llm_cap_grows_with_idle_gpus(tmp_path, monkeypatch):
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False,
              options={"llm_sync": False, "llm_workers": 2, "llm_workers_max": 5})
    d = env.driver
    monkeypatch.setattr(d, "free_gpus", lambda: 10)
    monkeypatch.setattr(d, "ready_count", lambda: 0)
    d._llm_cap_tick = None
    assert d.llm_cap() == 5
    monkeypatch.setattr(d, "free_gpus", lambda: 1)
    d._llm_cap_tick = None
    assert d.llm_cap() == 3
    monkeypatch.setattr(d, "ready_count", lambda: 4)
    d._llm_cap_tick = None
    assert d.llm_cap() == 2
    d.opts["llm_workers_max"] = 2
    assert d.llm_cap() == 2


def test_unproven_backend_takes_one_probe_job(tmp_path):
    env = finished_env(tmp_path, ticks=400)
    d, st = env.driver, env.state
    d.pool = SimpleNamespace(backends={env.backend.name: None, "other": None}, capacity=lambda: {})
    assert d._probe_avoid() == set()                    # no job of ours waits there yet
    st["jobs"]["probe:train:s0"] = {"key": "probe:train:s0", "backend": "other", "state": "RUNNING", "purpose": "train"}
    assert d._probe_avoid() == {"other"}
    nid = done_candidates(st)[0]
    st["nodes"][nid]["scores"].append({"job_key": "probe:train:s0", "value": 1.0, "seed": 0, "split": "sel"})
    assert d._probe_avoid() == set()                    # a scored job proves the backend
    st["nodes"][nid]["scores"].pop()
    st["jobs"]["probe:dryrun"] = {"key": "probe:dryrun", "backend": "other", "state": "FAILED", "exit_code": 1,
                                  "purpose": "dryrun"}
    assert d._probe_avoid() == {"other"}                # a failed dry-run proves nothing
    st["jobs"]["probe:dryrun"].update(state="COMPLETED", exit_code=0)
    assert d._probe_avoid() == set()                    # a passed dry-run proves it (dowser-A0 smoke)
    del st["jobs"]["probe:dryrun"]
    d.opts["probe_new_backends"] = False
    del st["jobs"]["probe:train:s0"]


def test_researcher_sees_its_calibration_and_recent_rejections(tmp_path):
    env = finished_env(tmp_path)
    d = env.driver
    nid = d.create_node({"family": "x-fam", "title": "t", "hypothesis": "h", "parents": [], "kind": "proposal",
                         "tags": []}, "test:1")
    d._set_status(nid, "invalid", cause="precheck", reason="its gate computes statistics on the sel images")
    fb = d._researcher_feedback()
    assert "statistics on the sel images" in fb and "do not repeat" in fb


# -- deep dive, stage skipping, stop evidence ----------------------------------------------------------------------------
def test_min_parallel_keeps_a_family_in_flight_within_its_quota(tmp_path):
    env = finished_env(tmp_path, ticks=600)
    d, st = env.driver, env.state
    fam = st["nodes"][done_candidates(st)[0]]["family"]
    d._apply_manager(90, {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "deep dive",
                                     "min_parallel": 9, "max_nodes": 12}]}, gave_up=False)   # managed: admit them
    g = st["gates"][fam]
    assert g["min_parallel"] == PC.FROZEN["max_parallel"]
    active = sum(1 for n in st["nodes"].values() if n["family"] == fam and n["status"] in
                 ("proposed", "implementing", "implemented", "dryrun", "ready", "queued", "running"))
    assert d._parallel_deficits().get(fam, 0) == max(0, PC.FROZEN["max_parallel"] - active)
    d._apply_manager(91, {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "one test",
                                     "min_parallel": 3, "max_nodes": 1}]}, gave_up=False)
    assert d._parallel_deficits().get(fam, 0) <= 1


def test_manager_skips_stages_and_stops_early_only_with_a_reason(tmp_path, monkeypatch):
    env = finished_env(tmp_path, ticks=400)
    d, st = env.driver, env.state
    names = [p["name"] for p in d.phases]
    env.run.emit("phase_changed", {"phase": names[0], "reason": "test"})
    d._pace_question = None
    d._apply_manager(92, {"pace": {"decision": "advance", "reason": "nothing to gain in between",
                                   "next_phase": names[-1]}}, gave_up=False)
    assert st["phase"] == names[-1] and st["pace"][-1]["skipped"] == names[1:-1]
    env.run.emit("phase_changed", {"phase": names[0], "reason": "test"})
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: any_stage)
    d._apply_manager(93, {"pace": {"decision": "stop", "reason": "converged"}}, gave_up=False)
    assert st["pace"][-1]["decision"] == "stay"                     # no skip_reason: not before the last stage
    d._apply_manager(94, {"pace": {"decision": "stop", "reason": "converged", "evidence": ["n0001"],
                                   "skip_reason": "seeds agree item by item (r 0.99): no ensemble gain"}},
                     gave_up=False)
    p = st["pace"][-1]
    assert p["decision"] == "stop" and p["skipped"] == names[1:] and p["evidence"] == ["n0001"]


def test_stop_with_failed_evidence_is_asked_again_and_can_be_withdrawn(tmp_path):
    env = finished_env(tmp_path, ticks=600)
    d, st = env.driver, env.state
    nid = done_candidates(st)[0]
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "x", "by": "manager",
                          "evidence": [nid]})
    assert d.converged() and d._stop_check() is None
    env.run.emit("node_status", {"node_id": nid, "status": "failed", "cause": "train_failed", "reason": "x"})
    q = d._stop_check()
    assert q["retract"] and nid in q["reason"]
    assert d.stop_reason() != "converged"
    assert "Stop check" in PC.dossier(state=st, task_spec=env.task.spec, policy=d.policy, sigma=d.sigma(),
                                      sigma_src="x", incumbent=d.search_incumbent(), budget_gpu_h=None,
                                      phases=d.phases, table=d.family_table(), calib={},
                                      plateau=PC.plateau_stats(st, d.sigma(), env.task.spec), gate_families=[],
                                      pace=q, stop_allowed=False)
    d._pace_question = q
    d._apply_manager(95, {"pace": {"decision": "stay", "reason": "the decisive test never ran"},
                          "report": "Stop withdrawn; rerunning the test."}, gave_up=False)
    assert st["pace"][-1]["decision"] == "stay" and st["pace"][-1]["retracts_stop"] == q["stop_seq"]
    assert not d.converged() and d._stop_check() is None
    assert env.notes("manager_report")[-1]["report"].startswith("Stop withdrawn")


# -- the manager as supervisor ------------------------------------------------------------------------------------------
def test_manager_revives_environment_failures_and_kills_out_of_scope_nodes(tmp_path):
    env = finished_env(tmp_path, ticks=600)
    d, st = env.driver, env.state
    nid = done_candidates(st)[0]
    key = fail_latest_train(env, nid)
    rows = d._failure_rows(0)
    assert any(r["node"] == nid for r in rows)
    res = d._apply_manager(96, {"revive": [{"node": nid, "reason": "evaluator path missing on the backend"}]},
                           gave_up=False)
    assert res.get("revived") == [nid] and st["nodes"][nid]["status"] in ("implemented", "ready")
    assert st["jobs"][key].get("retry_requested") and st["nodes"][nid]["status_history"][-1]["cause"] == "revived"
    for k in (97, 98):                       # at most FROZEN max_revives revives per node
        fail_latest_train(env, nid) if st["nodes"][nid]["status"] != "failed" else None
        d._apply_manager(k, {"revive": [{"node": nid, "reason": "again"}]}, gave_up=False)
    assert d._revives(nid) == PC.FROZEN["max_revives"]
    other = d.create_node({"family": "scope-fam", "title": "extra variant", "hypothesis": "h", "parents": [],
                           "kind": "proposal", "tags": []}, "test:2")
    res = d._apply_manager(99, {"node_actions": [{"node": other, "action": "kill", "reason": "beyond one test"}],
                                "revive": [{"node": other, "reason": "not failed"}]}, gave_up=False)
    assert st["nodes"][other]["status"] == "killed" and st["nodes"][other]["stop_cause"] == "manager"
    assert any(r.get("revive") == other for r in env.notes("manager_rejected")[-1]["rejected"])
    env.run.verify()


def test_idle_gpus_get_random_trials_of_the_incumbent_without_the_llm(tmp_path, monkeypatch):
    import yaml
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False, policy_over=NO_SETTLE,
              task_overrides={"budget": {"gpu_h_a100eq": 24.0, "job_time_cap_min": 120}})
    seed = env.driver.seed_dir()
    (seed / "config.yaml").write_text("train:\n  lr: 0.1\n  epochs: 10\n")
    (seed / "hp_space.yaml").write_text(yaml.safe_dump({
        "train.lr": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
        "train.epochs": {"type": "int", "low": 5, "high": 50}}))
    env.driver.run_forever(max_ticks=3000)
    d, st = env.driver, env.state
    inc = d.incumbent()[0]
    assert inc is not None
    root = d.tune_root(inc)
    trials = d.tune_trials(root)
    for nid in [n for n, x in st["nodes"].items() if x["status"] in ("dryrun", "implemented")]:
        d._set_status(nid, "killed", cause="test", reason="clear the pipeline")
    monkeypatch.setattr(d, "converged", lambda: False)
    monkeypatch.setattr(d, "free_gpus", lambda: 2)
    monkeypatch.setattr(d, "ready_count", lambda: 0)
    monkeypatch.setattr(d, "llm_supply_blocked", lambda: True)
    d._idle_fill([root], len(trials), 4)
    assert d.tune_trials(root) == trials                 # manager-planned supply: idle GPUs start nothing
    d.policy.setdefault("allocate", {})["managed"] = False   # legacy supply: the old fill rule
    env.run.emit("gate", {"family": st["nodes"][inc]["family"], "decision": "go", "stage": "develop",
                          "by": "manager", "reason": "no quota"})   # the family admits (its earlier quota may be used)
    monkeypatch.setattr(d, "llm_supply_blocked", lambda: False)
    d._idle_fill([root], len(trials), 4)
    assert d.tune_trials(root) == trials                 # the LLM pipeline can deliver: nothing added
    monkeypatch.setattr(d, "llm_supply_blocked", lambda: True)
    d._idle_fill([root], len(trials), 4)
    new = [t for t in d.tune_trials(root) if t not in trials]
    assert len(new) == 1 and st["nodes"][new[0]]["proposal"]["source"] == "random"
    d._idle_fill([root], len(trials), 4)
    assert len(d.tune_trials(root)) == len(trials) + 1   # one fill trial at a time


def test_a_conflicted_gate_is_not_executed_shown_next_time_and_executed_when_repeated(tmp_path, monkeypatch):
    """dowser-A2r3: a conflicted go was silently turned into hold (6 times); the manager never learned why and one
    family's decisive test sat frozen for 3 h."""
    env = finished_env(tmp_path, ticks=400)
    d, st = env.driver, env.state
    fam = st["nodes"][done_candidates(st)[0]]["family"]
    before = dict(st["gates"].get(fam) or {})
    monkeypatch.setattr(d, "_gate_conflict", lambda *a, **k: "develop, but the potential is below the incumbent")
    gate = {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "deep dive"}]}
    k = d._round_no("c")
    res = d._step(f"c:{k}:apply", "manager_apply", lambda: d._apply_manager(k, gate, gave_up=False))
    assert res["conflicts"][0]["family"] == fam and (st["gates"].get(fam) or {}) == before   # not executed, not held
    refused = d._last_refused()
    assert refused and fam in refused[0] and "Repeat it" in refused[0]
    res = d._apply_manager(k + 1, gate, gave_up=False)             # the manager repeats it: its considered choice
    assert not res.get("conflicts") and st["gates"][fam]["decision"] == "go"


def test_gates_bind_tuning_trials_and_the_allocator(tmp_path, monkeypatch):
    """dowser-A2r3: one-test gates (max_nodes 1) got 2-3 tuning trials each and held families kept getting trials;
    20 of 89 researcher rounds asked only for families whose quota was used and created nothing."""
    env = finished_env(tmp_path, ticks=400)
    d, st = env.driver, env.state
    fam = st["nodes"][done_candidates(st)[0]]["family"]
    d._apply_manager(95, {"gates": [{"family": fam, "decision": "hold", "reason": "x"}]}, gave_up=False)
    assert not d._family_admits(fam)
    d._apply_manager(96, {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "one test",
                                     "max_nodes": 1}]}, gave_up=False)
    assert d._family_admits(fam)
    env.run.emit("node_created", {"node_id": "nX", "parents": [], "family": fam, "kind": "tune", "fidelity": "full"})
    assert not d._family_admits(fam)                               # the trial used the quota
    # a full family's slots go nowhere: with manager-planned supply they are not re-routed to unadmitted new
    # families, and an empty round is not recorded
    monkeypatch.setattr(d, "_parallel_deficits", lambda: {})
    monkeypatch.setattr(d, "slots_needed", lambda: 3)
    d.slots["allocate"] = lambda view, params: {"requests": [{"family": fam, "count": 3}], "reason": "exploit"}
    r = d._round_no("round")
    monkeypatch.setattr(d, "_llm", lambda *a, **k: DRV_OUTCOME_WAITING)
    monkeypatch.setattr(d, "_researcher_waits", lambda r: False)
    d._round_ours()
    assert d._recorded_inline(f"round:{r}:allocate") is None


class _Waiting:
    waiting = True


DRV_OUTCOME_WAITING = _Waiting()


def test_agent_commands_get_thread_caps(tmp_path):
    """dowser-A2m2: developers' CPU smoke tests ran torch with one thread per core of the whole node (load 84 on the
    job's 4 CPUs); sessions that run commands now get OMP/MKL/OpenBLAS caps from this process's CPUs."""
    import os
    envs = []
    eng = DR.developer_fn()

    def developer(req):
        envs.append(dict(req.env))
        return eng(req)
    env = Env(tmp_path, llm=DR.fake_llm(overrides={"developer": developer}))
    env.ticks(60)
    assert envs
    want = str(max(1, len(os.sched_getaffinity(0)) // max(1, env.driver._llm_workers_max())))
    assert all(e.get("OMP_NUM_THREADS") == want == e.get("MKL_NUM_THREADS") == e.get("OPENBLAS_NUM_THREADS")
               for e in envs)


def test_incumbent_in_a_held_family_is_still_tuned_so_a_stop_can_pass(tmp_path, monkeypatch):
    """dowser-A2m2: the manager held the incumbent's family; held families get no tuning trials, a stop needs the
    incumbent tuned, so both of the manager's stops were refused (and with a misleading reason)."""
    import yaml
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False, policy_over=NO_SETTLE)
    seed = env.driver.seed_dir()
    (seed / "config.yaml").write_text("train:\n  lr: 0.1\n")
    (seed / "hp_space.yaml").write_text(yaml.safe_dump({"train.lr": {"type": "float", "low": 0.001, "high": 1.0}}))
    env.driver.run_forever(max_ticks=600)
    d, st = env.driver, env.state
    lead = d._leader_root()
    assert lead is not None and d._tune_space(st["nodes"][lead]["commit"])
    fam = st["nodes"][lead]["family"]
    done = d.tune_trials(lead)                    # one more trial wanted: the incumbent is not tuned yet
    d.policy.setdefault("loop_a", {})["trials_per_composition"] = len(done) + 1
    d._apply_manager(97, {"gates": [{"family": fam, "decision": "hold", "reason": "incumbent line"}]}, gave_up=False)
    assert not d._family_admits(fam) and not d.leader_tuned()
    assert "tuning the leading candidate" in (d.stop_blocker(any_stage=True) or "")
    monkeypatch.setattr(d, "slots_needed", lambda: 3)
    d._tune_supply()
    new = [t for t in d.tune_trials(lead) if t not in done]
    assert new and not any(d.frozen(t) for t in new)


def test_views_dossier_composition_invalid_evidence_and_runtime_notes(tmp_path):
    """dowser-A2m2 retrospective: memory/ views existed only after the run (the agents were told to read them); the
    plateau counts did not say how many candidates came from the current stage; no-op tuning trials and identical
    seeds were read as ties; the developer did not know that jobs also run on an older torch."""
    prompts = []
    eng = DR.developer_fn()

    def developer(req):
        prompts.append(req.prompt)
        return eng(req)
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"developer": developer}),
              legacy_policy=False, task_overrides={"runtime_notes": "Runtime: backend B runs torch 2.1."})
    env.driver.run_forever(max_ticks=400)
    d, st = env.driver, env.state
    assert (env.run.dir / "memory" / "tree.md").exists()                 # written while the run goes
    assert prompts and all("Runtime: backend B runs torch 2.1." in p for p in prompts)
    root = done_candidates(st)[0]
    recs = list(st["nodes"][root]["scores"])
    env.run.emit("node_created", {"node_id": "nT", "parents": [root], "family": st["nodes"][root]["family"],
                                  "kind": "tune", "fidelity": st["nodes"][root].get("fidelity")})
    env.run.emit("node_field", {"node_id": "nT", "field": "proposal", "value": {"root": root}})
    for r in recs:
        env.run.emit("score", {"node_id": "nT", "split": r["split"], "metric": r["metric"], "value": r["value"],
                               "seed": r["seed"]})
    flags = PC.evidence_flags(st)
    assert any(f.startswith("nT:") and "no effect" in f for f in flags)
    comp = PC.stage_composition(st, env.task.spec, d.sigma() or 1.0)
    assert comp and comp["since"] >= comp["since_here"] and comp["created"] >= comp["scored"]


def test_a_bug_found_by_the_audit_gets_a_repair_and_its_family_cannot_be_closed_before_it(tmp_path):
    """dowser-A2m2: the first LoRA test changed the resolution and left the adapter inert; it was read as evidence
    against LoRA and the direction was held, then killed. A negative first result is audited first; a bug gets one
    repair, and the family cannot be killed or recycled while the audit or the repair is open."""
    verdicts = {}

    def auditor(req):
        nid = req.node_id
        verdicts[nid] = "bug" if len(verdicts) == 0 else "idea"
        return DR.reply({"verdict": verdicts[nid], "finding": "main.py:10 drops a step", "repair": "restore it"})
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"auditor": auditor}),
              legacy_policy=False)
    env.driver.run_forever(max_ticks=500)
    d, st = env.driver, env.state
    audited = {nid: n["impl_audit"] for nid, n in st["nodes"].items() if n.get("impl_audit")}
    assert audited, "no result was audited"
    bug = next(nid for nid, a in audited.items() if a["verdict"] == "bug")
    rep = [nid for nid, n in st["nodes"].items() if n.get("repair_of") == bug]
    assert len(rep) == 1 and "Repair of " + bug in st["nodes"][rep[0]]["hypothesis"]
    assert any(f.startswith(f"{bug}: implementation bug") for f in PC.evidence_flags(st))
    fam = st["nodes"][bug]["family"]
    if st["nodes"][rep[0]]["status"] in ("done", "failed", "killed", "invalid"):   # make the repair open again
        env.run.emit("node_status", {"node_id": rep[0], "status": "implemented"})
    if True:
        d._apply_manager(98, {"gates": [{"family": fam, "decision": "hold", "reason": "x"}]}, gave_up=False)
        assert not d.frozen(rep[0])                                   # a hold does not freeze the repair
        r = d._apply_manager(99, {"gates": [{"family": fam, "decision": "kill", "reason": "x"}]}, gave_up=False)
        assert r.get("conflicts") and "implementation evidence pending" in r["conflicts"][0]["conflict"]
        r = d._apply_manager(100, {"gates": [{"family": fam, "decision": "kill", "reason": "x"}]}, gave_up=False)
        assert r.get("conflicts")                                     # repeating does not override it
    assert d._impl_pending("no-such-family") is None


def test_review_concerns_go_back_to_the_developer_and_never_end_a_test(tmp_path):
    """Only a data-rule breach stops a candidate. dowser-A2m3b: a strict review sent a LoRA candidate back for an abort
    rule that needed a result that did not exist yet; with one repair the test was lost. Now a review "repair" goes
    back to the developer on the same node with the code in place, at most REVIEW_ROUNDS times; then the candidate runs
    with the concern recorded, flagged in the dossier and audited if its result is not a clear gain."""
    seen, eng = [], []

    def reviewer(req):
        seen.append(req.node_id)
        if req.node_id == seen[0]:
            return DR.reply({"decision": "repair", "reason": "main.py:40 abort rule (c) needs n0001's curve value"})
        if len(set(seen)) == 2 and req.node_id == seen[-1] and seen.count(req.node_id) == 1:
            return DR.reply({"decision": "reject", "reason": "fits on val images"})
        return DR.reply({"decision": "approve", "reason": "ok"})
    base_eng = DR.developer_fn()

    def developer(req):
        eng.append((req.node_id, "Code review of your implementation" in req.prompt))
        return base_eng(req)
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"reviewer": reviewer,
                                                                             "developer": developer}),
              legacy_policy=False)
    env.driver.run_forever(max_ticks=400)
    st, d = env.state, env.driver
    first = seen[0]
    n = st["nodes"][first]
    # each round goes back to the developer with the review; a round that leaves the code unchanged ends the rounds
    rounds = len(n["review_notes"])
    assert 1 <= rounds <= d.REVIEW_ROUNDS and seen.count(first) in (rounds, rounds + 1)
    assert [fb for nid, fb in eng if nid == first] == [False] + [True] * rounds
    assert n.get("review_concern") and n["status"] not in ("invalid", "failed")      # it runs with the concern
    assert any(j.get("node_id") == first for j in st["jobs"].values())
    assert not any(x.get("repair_of") == first for x in st["nodes"].values())
    assert any(f.startswith(f"{first}: ran with an unresolved code-review concern") for f in PC.evidence_flags(st)) \
        or (n.get("impl_audit") or {}).get("verdict") == "idea"
    second = next(x for x in dict.fromkeys(seen) if x != first)
    assert st["nodes"][second]["status_history"][-1].get("cause") == "review"     # a data rule stays a reject
    # combinations: a hold does not freeze it, and while it is open neither a kill nor a stop can end its test
    env.run.emit("node_status", {"node_id": first, "status": "ready"})
    fam = n["family"]
    d._apply_manager(97, {"gates": [{"family": fam, "decision": "hold", "reason": "x"}]}, gave_up=False)
    assert not d.frozen(first)
    r = d._apply_manager(98, {"gates": [{"family": fam, "decision": "kill", "reason": "x"}]}, gave_up=False)
    assert r.get("conflicts") and "implementation evidence pending" in r["conflicts"][0]["conflict"]
    assert d._impl_pending(fam)                     # the same text is a stop blocker (stop_blocker's last check)


def test_an_audit_repair_starts_from_the_code_it_fixes(tmp_path):
    env = finished_env(tmp_path, ticks=120)
    d, st = env.driver, env.state
    src = next(nid for nid in done_candidates(st) if not st["nodes"][nid].get("repair_of")
               and not any(x.get("repair_of") == nid for x in st["nodes"].values()))
    assert d._repair(src, "an implementation audit", "main.py:10 drops a step", "restore it")
    rid = next(nid for nid, x in st["nodes"].items() if x.get("repair_of") == src)
    assert d._repair(rid, "an implementation audit", "again") is False          # a repair is not repaired again
    assert "starts with " + src + "'s code" in st["nodes"][rid]["hypothesis"]
    for _ in range(60):
        d.tick()
        if st["nodes"][rid].get("commit"):
            break
    assert st["nodes"][rid].get("commit"), (st["nodes"][rid]["status_history"], d.converged())
    files = d.ws.git("show", "--name-only", "--format=", st["nodes"][rid]["commit"]).stdout.split()
    assert f"change_{src}.py" in files and f"change_{rid}.py" in files

def test_card_count_per_role(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d = env.driver
    d.policy.setdefault("context", {})["k_cards"] = {"default": 12, "developer": 4}
    assert (d._k_cards("developer"), d._k_cards("researcher")) == (4, 12)
    d.policy["context"]["k_cards"] = 7
    assert d._k_cards("developer") == 7


def test_sessions_without_bash_use_5_minute_caching():
    from rsi.llm.base import LLMRequest
    from rsi.llm.claude_cli import cache_env
    mk = lambda tools, env=None: LLMRequest(key="k", role="r", prompt="p", workdir="/tmp", allowed_tools=tools,
                                            env=env or {})
    assert cache_env(mk(["Read", "Grep"])) == {"FORCE_PROMPT_CACHING_5M": "1"}
    assert cache_env(mk([])) == {"FORCE_PROMPT_CACHING_5M": "1"}
    assert cache_env(mk(["Bash", "Edit"], {"OMP_NUM_THREADS": "2"})) == {"OMP_NUM_THREADS": "2"}


# -- combination review (2026-11-12): each mechanism was fine alone; these are the places where two of them met -------
def test_combination_fixes(tmp_path):
    from rsi.llm.fake import FakeLLM
    env = finished_env(tmp_path, ticks=250)
    d, st = env.driver, env.state
    # 1. a subscription pause does not hold back a role served by the API, and an API pause only those roles
    d.router.fallback = FakeLLM({}, name="api")
    d.router.policy.api_roles, d.router.policy.api_usd_cap, d.router.policy.est_cost_usd = ("manager",), 100.0, 0.1
    d._paused_until, d._self_paused = d.clock() + 3600, False
    assert d.llm_ok("manager") and not d.llm_ok("researcher")
    d._paused_until, d._api_paused_until = 0.0, {"api": d.clock() + 3600}
    assert not d.llm_ok("manager") and d.llm_ok("researcher")
    d._api_paused_until = {}
    # 5. a result the audit found to be a bug does not count towards the plateau a stop needs
    walk = PC.improvement_walk(st, env.task.spec, d.sigma(), paired=True)
    plain = [r["node"] for r in walk if not r["improved"] and not r["control"]]
    assert plain
    if plain:
        before = d.stall_count()
        env.run.emit("node_field", {"node_id": plain[-1], "field": "impl_audit",
                                    "value": {"verdict": "bug", "finding": "x", "repair": ""}})
        assert d.stall_count() <= before and not PC.valid_evidence(st["nodes"][plain[-1]])
    # 11. whether a result is audited was decided when it finished
    fin = [nid for nid, n in st["nodes"].items() if n["kind"] in ("proposal", "composition") and n["status"] == "done"
           and not n.get("repair_of")]
    assert fin and all(st["nodes"][x].get("audit_due") is not None for x in fin)
    # 9. a pace question the manager leaves unanswered is a stay (not a new call every tick)
    n_pace = len(st.get("pace") or [])
    d._pace_question = {"question": "plateau"}
    d._apply_manager(901, {}, gave_up=False)
    assert len(st["pace"]) == n_pace + 1 and st["pace"][-1]["decision"] == "stay"
    # 8. the stop-evidence question: a failed call keeps the stop (an unusable answer must not restart the search;
    #    second stop-path review); only an explicit stay withdraws it
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "t", "by": "manager"})
    stop_seq = st["pace"][-1]["seq"]
    d._pace_question = {"retract": True, "stop_seq": stop_seq}
    d._apply_manager(902, {}, gave_up=True)
    assert st["pace"][-1]["decision"] == "stop" and st["pace"][-1].get("confirms_stop")
    d._apply_manager(903, {"pace": {"decision": "stay", "reason": "withdraw"}}, gave_up=False)
    assert st["pace"][-1]["decision"] == "stay" and st["pace"][-1].get("retracts_stop") == stop_seq
    d._pace_question = None


def test_combination_fixes_nodes(tmp_path):
    env = finished_env(tmp_path, ticks=120)
    d, st = env.driver, env.state
    open_ = [nid for nid, n in st["nodes"].items() if n["kind"] == "proposal" and n["status"] not in
             ("done", "failed", "killed", "invalid")]
    done = done_candidates(st)
    # 3. a candidate frozen by a hold takes no supply slot
    assert open_ and len(done) >= 2
    if open_:
        fam = st["nodes"][open_[0]]["family"]
        before = d.slots_needed()
        d._apply_manager(903, {"gates": [{"family": fam, "decision": "hold", "reason": "x"}]}, gave_up=False)
        frozen = sum(1 for nid in open_ if d.frozen(nid) and st["nodes"][nid]["status"] in ("proposed", "implementing",
                                                                                            "implemented", "dryrun",
                                                                                            "ready"))
        assert d.slots_needed() == before + frozen
    # 7. a node kill cannot end a candidate that settles an implementation question
    src = done[0]
    assert d._repair(src, "an implementation audit", "main.py:1 x", "y")
    rid = next(nid for nid, n in st["nodes"].items() if n.get("repair_of") == src)
    res = {"rejected": []}
    d._apply_node_actions({"node_actions": [{"node": rid, "action": "kill", "reason": "x"}]}, res)
    assert res["rejected"] and st["nodes"][rid]["status"] not in ("killed",)
    # 6. a repair that finds nothing to change makes its source's result evidence again
    env.run.emit("node_field", {"node_id": src, "field": "impl_audit", "value": {"verdict": "bug", "finding": "f"}})
    assert d._settle_source(rid, "idea", "nothing to change") and st["nodes"][src]["impl_audit"]["verdict"] == "idea"
    # 13. a reused model of a candidate still running is waited for; if it ends without one, not evidence
    dep = open_[-1] if open_ else None
    if dep:
        prop, err = d.validate_proposal({"family": st["nodes"][src]["family"], "title": "t", "hypothesis": "h",
                                         "parents": [src], "checkpoints": [dep]})
        assert err is None and prop.get("wait_checkpoints") == [dep]
        nid = d.create_node(prop, "test:ckwait")
        assert d._checkpoint_wait(nid)
        env.run.emit("node_status", {"node_id": dep, "status": "failed", "cause": "train_failed"})
        assert d._checkpoint_wait(nid) and st["nodes"][nid]["status_history"][-1]["cause"] == "dependency"
    # 4. a failure of the environment before any job ran can be revived, with fresh attempts at that step
    victim = done[-1]
    env.run.emit("node_status", {"node_id": victim, "status": "failed", "cause": "review_error"})
    old_key = d._round_key(victim, "reviewer")
    res = {"rejected": []}
    d._apply_node_actions({"revive": [{"node": victim, "reason": "gateway down"}]}, res)
    assert res.get("revived") == [victim] and st["nodes"][victim]["status"] == "implemented"
    assert d._round_key(victim, "reviewer") != old_key


def test_a_first_result_far_below_the_search_level_is_audited_even_above_its_parent(tmp_path):
    """dowser-A2m3b n0011: a family's first result built on the seed was +13 sigma over its parent and -6 sigma under
    the incumbent; judged only against its parent it was never audited."""
    env = finished_env(tmp_path, ticks=250)
    d, st = env.driver, env.state
    sig = d.sigma() or 1.0
    done = done_candidates(st)
    gains = {x: POT.gain_sigma(st, x, sig) for x in done}
    top = max((x for x in done if gains[x] is not None), key=lambda x: gains[x])
    later = [x for x in done if PC.finish_seq(st["nodes"][x]) > PC.finish_seq(st["nodes"][top])
             and gains[x] is not None and gains[x] < gains[top] - 1.0]
    assert later
    assert d._gain_over_best_then(later[0], sig) <= gains[later[0]] - gains[top] + 1e-9


def test_self_imposed_waits_do_not_use_up_the_total_attempt_cap(tmp_path):
    """dowser-A2m3b: waiting 100 minutes for the 5-hour reset, a step re-tried every ~2 minutes under the router's
    own reserve rule and was heading for the 50-attempt cap (it would then give up although no model was called)."""
    from rsi.llm.base import RateLimited
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d = env.driver
    d.opts["llm_max_total_attempts"] = 3
    calls = {"n": 0}
    real = d.router.execute

    def execute(req, snap, *, buffer_ok):
        if req.role == "researcher" and calls["n"] < 6:
            calls["n"] += 1
            from rsi.llm.router import AttemptOutcome
            out = AttemptOutcome(key=req.key)
            out.error = RateLimited("subscription past its reserved share and the API is not available; waiting for "
                                    "the window reset", retry_at=d.clock() + 1, delay_s=1, self_imposed=True)
            return out
        return real(req, snap, buffer_ok=buffer_ok)
    d.router.execute = execute
    d.opts["llm_sync"] = True
    for _ in range(40):
        d._paused_until = 0.0
        d.tick()
    assert calls["n"] == 6
    done = [k for k in env.state["activities"] if k.endswith(":researcher#7")]
    assert done, "the step gave up at the total cap although no model was called"


def test_a_hidden_spend_limit_stops_the_run_with_its_best_result(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d = env.driver
    assert d.run_forever(max_ticks=60) == "max_ticks"
    jobs_before = sum(1 for j in env.state["jobs"].values())
    d.opts["llm_usd_stop"] = 0.0      # the fake calls cost nothing: the limit is the spend so far
    reason = d.run_forever(max_ticks=400)
    assert sum(1 for j in env.state["jobs"].values()) == jobs_before     # nothing new started
    assert reason == "llm_budget"
    fin = [e["data"] for e in env.run.log.all() if e["type"] == "note" and e["data"].get("kind") == "run_finished"]
    assert fin and fin[-1]["reason"] == "llm_budget"
    assert not any("llm_usd_stop" in str(e["data"]) for e in env.run.log.all() if e["type"] == "llm_call")


def test_an_own_abort_is_a_result_not_a_crash(tmp_path):
    """Exit code 3 with "ABORT: ..." is the candidate's pre-registered abort: a result about the idea (cause aborted),
    not a crash to be repaired; another failure stays train_failed."""
    env = finished_env(tmp_path, ticks=200)
    d, st = env.driver, env.state
    src = done_candidates(st)[0]
    prop = dict(st["nodes"][src]["proposal"] or {})
    for tag, code, cause, line in (("a", 3, "aborted", "ABORT: main 93.39 more than 1.0 below control 94.39"),
                                   ("b", 1, "train_failed", "Traceback: CUDA out of memory"),
                                   ("c", 3, "train_failed", "rsi: prediction file x is missing")):
        nid = d.create_node({**prop, "title": f"abort test {tag}"}, f"test:abort:{tag}")
        env.run.emit("node_status", {"node_id": nid, "status": "running"})
        key = f"{nid}:train:s0"
        out = env.run.dir / "jobs" / f"t{tag}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "slurm-1.out").write_text(f"iter 500\n{line}\n")
        env.run.emit("job_submitted", {"key": key, "node_id": nid, "backend": env.backend.name, "job_id": f"t{tag}",
                                       "purpose": "train", "seed": 0, "outputs_dir": str(out), "gpu": "any"})
        env.run.emit("job_state", {"key": key, "state": "FAILED", "exit_code": code})
        d._maybe_finish(nid)
        last = st["nodes"][nid]["status_history"][-1]
        assert st["nodes"][nid]["status"] == "failed" and last.get("cause") == cause, last


def test_error_profile_reaches_the_card_numbers_and_the_researcher_evidence(tmp_path):
    env = finished_env(tmp_path, ticks=150)
    d, st = env.driver, env.state
    done = done_candidates(st)
    child = next(x for x in done if st["nodes"][x]["parents"] and st["nodes"][x]["parents"][0] in st["nodes"])
    par = st["nodes"][child]["parents"][0]
    for nid, band in ((par, 50.0), (child, 57.5)):
        env.run.emit("node_field", {"node_id": nid, "field": "diagnostics", "value": {
            "profile": {"band_iou_fg": band, "fp_rate": 2.4}, "worst_images": ["t1_13"],
            "files": {"error_maps": f"/x/{nid}/diagnostics/errmap/<image>.jpg"}}})
    from rsi import memory as M
    nums = M.build_card_numbers(st, child)
    assert nums["error_profile"]["band_iou_fg"] == 57.5
    if st["nodes"][par].get("fidelity") == st["nodes"][child].get("fidelity"):
        assert nums["error_profile_vs_parent"]["band_iou_fg"] == 7.5
    inc = d.search_incumbent()[0]
    env.run.emit("node_field", {"node_id": inc, "field": "diagnostics", "value": {
        "profile": {"band_iou_fg": 60.0}, "worst_images": ["t3_5"], "files": {"error_maps": "/x/errmap/<image>.jpg"}}})
    text = d._evidence_digest()
    assert "Evidence since your last proposals" in text and f"Incumbent {inc} error profile" in text


def test_managed_supply_admits_only_what_the_manager_admitted_and_stage_entry_is_not_a_pace_question(tmp_path):
    env = finished_env(tmp_path, ticks=200)
    d, st = env.driver, env.state
    assert d._managed()
    fam = st["nodes"][done_candidates(st)[0]]["family"]
    d._apply_manager(201, {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "x"}]},
                     gave_up=False)
    assert d._gate_quota_left(fam) == 0 and not d._family_admits(fam)          # a go without max_nodes admits none
    d._apply_manager(202, {"gates": [{"family": fam, "decision": "go", "stage": "develop", "reason": "x",
                                      "max_nodes": 2}]}, gave_up=False)
    assert d._gate_quota_left(fam) == 2
    assert "Admitted work" in d._admitted_text() and fam in d._admitted_text()
    # entering a stage: the advance's own count is the baseline, so no pace question at the entry
    names = [p["name"] for p in d.phases]
    cur = st["phase"]
    if cur in names and names.index(cur) < len(names) - 1:
        nxt = names[names.index(cur) + 1]
        env.run.emit("pace", {"decision": "advance", "phase": cur, "next_phase": nxt, "reason": "x",
                              "stall": d.stall_count(), "by": "manager"})
        env.run.emit("phase_changed", {"phase": nxt, "reason": "x"})
        assert d._diminishing_question(None) is None or d._diminishing_question(None)["reason"].startswith(
            "diminishing returns: none of the last")


def test_a_broken_cost_meter_blocks_neither_the_stop_nor_the_finish(tmp_path, monkeypatch):
    """dry-m3c-e2e3: no cost could be measured (no conversion to the reference device), so there was no strict
    incumbent and the stop was refused 71 times ("no candidate has a top-fidelity score yet"); a slow remote queue does
    the same for hours. The stop rests on the leading candidate; after it, contenders are measured best first, and
    when none can be, the run still ends with the leader reported as unmeasured (never as the final)."""
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.task.spec["cost_meter"]["reference_device"] = "no-such-gpu"   # every measurement is unconverted
    for _ in range(40):
        d.run_forever(max_ticks=20)
        if d.search_incumbent()[0] in d.finalists(measured=False):
            break
    assert not any(n.get("cost") for n in st["nodes"].values())
    assert d.incumbent()[0] is None and d.search_incumbent()[0] is not None
    monkeypatch.setattr(d, "stall_count", lambda: 99)
    monkeypatch.setattr(d, "leader_tuned", lambda: True)
    why = d.stop_blocker(any_stage=True)
    assert why is None or "top-fidelity score" not in why
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: True)
    lead = d.search_incumbent()[0]
    d._apply_manager(90, {"pace": {"decision": "stop", "reason": "converged", "final": lead,
                                   "final_reason": "best"}}, gave_up=False)
    assert d.converged() and st["pace"][-1].get("final") == lead
    assert d.cost_wanted()[0] == lead                     # the chosen final is measured first
    assert d.remaining_gpu_h() > d._min_estimate() and d.run_forever(max_ticks=900) == "converged"
    fin = env.notes("run_finished")[-1]
    assert fin["best_node"] is None and fin["unmeasured_leader"] == lead


def test_after_the_stop_measuring_ends_at_the_first_contender_within_the_final_cap(tmp_path, monkeypatch):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.task.spec["cost_meter"]["reference_device"] = "no-such-gpu"
    d.run_forever(max_ticks=900)
    monkeypatch.setattr(d, "final_eligible", lambda nid: (st["nodes"][nid].get("cost") or {}).get(
        "infer_s_per_img", 9.0) < 1.0)
    monkeypatch.setattr(d, "_cost_current", lambda nid: bool(st["nodes"][nid].get("cost")))
    cont = [f"x{i}" for i in range(3)]
    monkeypatch.setattr(d, "finalists", lambda measured=True: list(cont))
    for i, nid in enumerate(cont):
        st["nodes"][nid] = {"status": "done", "cost": None}
    monkeypatch.setattr(d, "converged", lambda: True)
    monkeypatch.setattr(d, "_cost_status", lambda nid: ("none", 0))
    monkeypatch.setattr(PH_mod(), "node_mean", lambda s, nid: {"x0": 0.9, "x1": 0.8, "x2": 0.7}.get(nid))
    assert d._final_cost_queue() == cont                   # nothing measured yet: best first
    st["nodes"]["x0"]["cost"] = {"infer_s_per_img": 5.0}   # over the final cap: the next one is wanted
    assert d._final_cost_queue() == ["x1", "x2"]
    st["nodes"]["x1"]["cost"] = {"infer_s_per_img": 0.5}   # within the cap: the final is settled
    assert d._final_cost_queue() == []
    # a meter that never measured anything and failed twice is broken: measuring ends (without the rule: ["x0"])
    st["nodes"]["x0"]["cost"] = st["nodes"]["x1"]["cost"] = None
    monkeypatch.setattr(d, "_cost_status", lambda nid: ("failed", 0) if nid in ("x1", "x2") else ("none", 0))
    monkeypatch.setattr(d, "latest_jobs", lambda nid, purpose: {None: {"key": f"{nid}:cost", "state": "FAILED"}})
    assert d._final_cost_queue() == []
    # ... but a measurement already running (or syncing back) is not withdrawn
    monkeypatch.setattr(d, "_cost_status", lambda nid: ("failed", 0) if nid in ("x1", "x2") else ("running", 0))
    assert d._final_cost_queue() == ["x0"]


def PH_mod():
    from rsi.evolve import phases as PH
    return PH


def test_the_leaders_tuning_trials_need_no_free_slot(tmp_path, monkeypatch):
    """dry-m3c-e2e4: the manager kept the pipeline full in the last stage, so the leader's tuning trials (which a stop
    needs) were never created and the stop was refused 97 times. Other roots still wait for a free slot."""
    import yaml
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False, policy_over=NO_SETTLE)
    seed = env.driver.seed_dir()
    (seed / "config.yaml").write_text("train:\n  lr: 0.1\n")
    (seed / "hp_space.yaml").write_text(yaml.safe_dump({"train.lr": {"type": "float", "low": 0.001, "high": 1.0}}))
    env.driver.run_forever(max_ticks=600)
    d, st = env.driver, env.state
    lead = d._leader_root()
    assert lead is not None and d._tune_space(st["nodes"][lead]["commit"])
    done = d.tune_trials(lead)
    d.policy.setdefault("loop_a", {})["trials_per_composition"] = len(done) + 1
    if (len(done)) % max(1, int(d.policy["loop_a"].get("random_every", 4))) != 0:
        d.policy["loop_a"]["random_every"] = 1          # the next trial is a random draw (no tuner call needed)
    others = {r: len(d.tune_trials(r)) for r in d.tune_roots() if r != lead}
    monkeypatch.setattr(d, "slots_needed", lambda: 0)
    d._tune_supply()
    assert [t for t in d.tune_trials(lead) if t not in done]
    assert all(len(d.tune_trials(r)) == k for r, k in others.items())


def test_stop_evidence_confirmation_withdrawal_and_an_unpaid_cost_job(tmp_path, monkeypatch):
    """Review of 0caf689: (a) a stop resting on a test that is not in training would kill it, so it is refused;
    (b) confirming a stop whose evidence failed keeps the final and re-checks no blocker (nothing clears them after the
    stop); (c) a withdrawn stop's final is not used; (d) a cost job the budget cannot pay does not hold the finish."""
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.run_forever(max_ticks=600)
    fin = d.finalists(measured=False)
    assert fin
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: True)
    d._pace_question = None
    fresh = d._apply_proposals("ev", 1, [{"family": "evidence-fam", "title": "e", "hypothesis": "h"}], 5)["nodes"][0]
    r = d._apply_manager(91, {"pace": {"decision": "stop", "reason": "r", "evidence": [fresh]}}, gave_up=False)
    assert not d.converged() and any("not scored or in training" in x.get("error", "") for x in r["rejected"])
    r = d._apply_manager(92, {"pace": {"decision": "stop", "reason": "r", "final": fin[0], "evidence": [fin[0]]}},
                         gave_up=False)
    assert d.converged() and d._stop_pace()["final"] == fin[0]
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: False)    # e.g. a result after the stop
    d._pace_question = {"retract": True, "stop_seq": st["pace"][-1]["seq"] if "seq" in st["pace"][-1] else 0}
    d._apply_manager(93, {"pace": {"decision": "stop", "reason": "stands"}}, gave_up=False)
    assert d.converged() and st["pace"][-1].get("confirms_stop") and d._stop_pace()["final"] == fin[0]
    d._apply_manager(94, {"pace": {"decision": "stay", "reason": "withdrawn"}}, gave_up=False)
    assert not d.converged() and d._stop_pace() == {} and st["pace"][-1].get("retracts_stop") is not None


def test_second_stop_review_cost_wait_idle_stall_retract_retry_and_started(tmp_path, monkeypatch):
    """Second stop-path review: (1) the finish waits for a cost result still syncing back; (2) with nothing admitted
    or running the plateau count no longer blocks a stop; (3, 8) the stop-evidence answer: a failed or unusable call
    keeps the stop, a confirmation keeps the remaining evidence and the final, gates in it are not applied, only an
    explicit stay withdraws; (5) a cost retry that cannot be submitted is a failure; (6) a revived node's old started
    job does not count as started training; (7) a stop is reported before the budget check."""
    from rsi.evolve.driver import job_key
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.run_forever(max_ticks=600)
    fin = d.finalists(measured=False)
    assert len(fin) >= 1
    # (2)
    monkeypatch.setattr(d, "stall_count", lambda: 0)
    monkeypatch.setattr(d, "_search_idle", lambda: False)
    assert "without an improvement" in (d.stop_blocker(any_stage=True) or "")
    monkeypatch.setattr(d, "_search_idle", lambda: True)
    assert "without an improvement" not in (d.stop_blocker(any_stage=True) or "")
    # (3, 8) a stop on two evidence nodes; one fails; the question is answered in several ways
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: True)
    d._pace_question = None
    a, b = fin[0], (fin[1] if len(fin) > 1 else fin[0])
    d._apply_manager(101, {"pace": {"decision": "stop", "reason": "r", "final": a, "evidence": [a, b]}}, gave_up=False)
    assert d.converged() and d._stop_pace()["final"] == a
    monkeypatch.setattr(d, "_failed_evidence", lambda ev: [b] if b in ev else [])
    d._pace_question = d._stop_check()
    assert d._pace_question and d._pace_question.get("retract")
    gates_before = len(st["gates"])
    d._apply_manager(102, {}, gave_up=True)                                 # failed call: the stop stands
    assert d.converged() and st["pace"][-1].get("confirms_stop") and d._stop_pace()["final"] == a
    assert (a == b) or d._stop_pace()["evidence"] == [a]                    # the failed test is dropped, a kept
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "again", "by": "manager", "final": a,
                          "evidence": [a, b]})
    d._pace_question = d._stop_check()
    fam = st["nodes"][a]["family"]
    d._apply_manager(103, {"gates": [{"family": fam, "decision": "go", "max_nodes": 4, "reason": "gate-in-answer"}],
                           "pace": {"decision": "stop", "reason": "stands", "evidence": []}}, gave_up=False)
    assert d.converged() and st["pace"][-1].get("confirms_stop")
    assert len(st["gates"]) == gates_before and (st["gates"].get(fam) or {}).get("reason") != "gate-in-answer"
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "again", "by": "manager",
                          "final": a, "evidence": [a, b]})
    d._pace_question = d._stop_check()
    d._apply_manager(104, {"pace": {"decision": "stay", "reason": "withdraw"}}, gave_up=False)
    assert not d.converged() and st["pace"][-1].get("retracts_stop") is not None
    # (1) converged, a wanted measurement whose job ended but whose result is not read yet: the run waits
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "end", "by": "manager"})
    d._pace_question = None
    monkeypatch.setattr(d, "cost_wanted", lambda: [a])
    monkeypatch.setattr(d, "_cost_status", lambda nid: ("running", 0))
    monkeypatch.setattr(d, "_llm_work_pending", lambda: False)
    for j in st["jobs"].values():
        j["state"] = "COMPLETED"
    d._inflight.clear()
    for nid, n in st["nodes"].items():
        if n["status"] not in TERMINAL_STATES:
            n["status"] = "killed"
    assert d.stop_reason() is None
    # (7) once the result is read, the manager's stop is reported even with the budget spent
    monkeypatch.setattr(d, "_cost_status", lambda nid: ("measured", 0))
    monkeypatch.setattr(d, "remaining_gpu_h", lambda: 0.0)
    assert d.stop_reason() == "converged"
    monkeypatch.undo()
    # (5) a retry whose submission failed for good is a failure
    nid = a
    monkeypatch.setattr(d, "latest_jobs", lambda n, purpose: {None: {"key": job_key(n, "cost"), "state": "CANCELLED"}}
                        if purpose == "cost" else {})
    st["nodes"][nid]["cost"] = None
    assert d._cost_status(nid)[0] == "retry"
    d._cost_submit_failed.add(job_key(nid, "cost", None, 1))
    assert d._cost_status(nid)[0] == "failed"
    monkeypatch.undo()
    # (6) only the latest job of each seed counts
    monkeypatch.setattr(d, "latest_jobs", lambda n, purpose: {0: {"key": "k", "state": "FAILED", "start_ts": 1.0}})
    assert not d._training_started(nid)
    monkeypatch.setattr(d, "latest_jobs", lambda n, purpose: {0: {"key": "k", "state": "RUNNING", "start_ts": 1.0}})
    assert d._training_started(nid)


TERMINAL_STATES = ("done", "killed", "failed", "invalid")


def test_third_stop_review_real_state_evidence_idle_and_one_answer_rules(tmp_path, monkeypatch):
    """Third stop-path review: real state, no mocks of the logic under test. A ready (e.g. just revived) node is not
    evidence; an early-stopped node mid-training is valid evidence, one killed before training is not; a finished
    training counts as started; the search is idle only with nothing in the pipeline and no admitted work; emptying the
    search and stopping in the same answer does not bypass the plateau count; an explicit stay to the stop-evidence
    question applies the rest of the answer as a normal call."""
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.run_forever(max_ticks=600)
    done = [n for n, x in st["nodes"].items() if x["status"] == "done" and x["kind"] in ("proposal", "composition")]
    assert done and d._training_started(done[0])
    # evidence validity on real nodes
    env.run.emit("node_status", {"node_id": done[0], "status": "killed", "cause": "early_stop", "reason": "curve"})
    fresh = d._apply_proposals("t3", 1, [{"family": "t3-fam", "title": "t", "hypothesis": "h"}], 5)["nodes"][0]
    assert not d._training_started(fresh)
    env.run.emit("node_status", {"node_id": fresh, "status": "killed", "cause": "manager", "reason": "x"})
    assert d._failed_evidence([done[0], fresh]) == [done[0], fresh]   # an early stop is not a finished test
    # idle: a candidate in the pipeline is work; with none and no admitted quota the search is idle
    ready = d._apply_proposals("t3", 2, [{"family": "t3-fam2", "title": "r", "hypothesis": "h"}], 5)["nodes"][0]
    env.run.emit("node_status", {"node_id": ready, "status": "ready"})
    assert not d._search_idle()
    # a ready node (e.g. revived in the same answer) is not evidence for a stop
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: True)
    d._pace_question = None
    r = d._apply_manager(201, {"pace": {"decision": "stop", "reason": "r", "evidence": [ready]}}, gave_up=False)
    assert not d.converged() and any("not scored or in training" in x.get("error", "") for x in r["rejected"])
    monkeypatch.undo()
    # emptying the search and stopping in one answer: the plateau count still blocks (idle is taken before the answer)
    monkeypatch.setattr(d, "stall_count", lambda: 0)
    monkeypatch.setattr(d, "leader_tuned", lambda: True)
    monkeypatch.setattr(d, "_impl_pending", lambda fam: None)
    monkeypatch.setattr(PC, "unverified_leader", lambda *a, **k: None)
    if st["phase"] != d.phases[-1]["name"]:
        env.run.emit("phase_changed", {"phase": d.phases[-1]["name"], "reason": "test"})
    busy = [n for n, x in st["nodes"].items() if x["status"] in ("proposed", "implementing", "implemented", "dryrun",
                                                                   "ready", "queued", "running")]
    quota = [f for f, x in d._supply_families().items() if x.get("gate") == "go" and x.get("quota")]
    assert busy or quota                                   # the search is not idle before the answer
    r = d._apply_manager(202, {"node_actions": [{"node": n, "action": "kill", "reason": "end"} for n in busy],
                               "gates": [{"family": f, "decision": "go", "stage": st["gates"][f]["stage"],
                                          "reason": "no more"} for f in quota],    # a go without max_nodes: none open
                               "pace": {"decision": "stop", "reason": "r"}}, gave_up=False)
    assert not d.converged() and any("without an improvement" in str(x.get("error", "")) for x in r["rejected"])
    assert d._search_idle() and d._idle_at_call is None   # idle after the kills: only the snapshot refused the stop
    # control: already idle before the answer, the same stop passes
    r = d._apply_manager(204, {"pace": {"decision": "stop", "reason": "r"}}, gave_up=False)
    assert d.converged(), r["rejected"]
    env.run.emit("pace", {"decision": "stay", "phase": st["phase"], "reason": "test", "by": "manager"})
    # #2 of the last review: evidence that already ended without a valid result is refused at once
    r = d._apply_manager(205, {"pace": {"decision": "stop", "reason": "r", "evidence": [fresh]}}, gave_up=False)
    assert not d.converged() and any("without a valid result" in str(x.get("error", "")) for x in r["rejected"])
    # an explicit stay to the stop-evidence question: the rest of the answer is applied (here a gate)
    env.run.emit("pace", {"decision": "stop", "phase": st["phase"], "reason": "t", "by": "manager",
                          "evidence": [fresh]})
    d._pace_question = d._stop_check()
    assert d._pace_question and d._pace_question.get("retract")
    fam = st["nodes"][done[0]]["family"]
    r = d._apply_manager(203, {"pace": {"decision": "stay", "reason": "run the test"},
                           "gates": [{"family": fam, "decision": "go", "stage": "confirm", "max_nodes": 1,
                                      "reason": "the test again"}]}, gave_up=False)
    assert not d.converged() and st["pace"][-1].get("retracts_stop") is not None
    assert (st["gates"].get(fam) or {}).get("reason") == "the test again"
