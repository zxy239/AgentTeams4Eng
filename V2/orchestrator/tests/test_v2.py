"""V2 fixes: seeds and reused checkpoints, parallel confirmation seeds,
tuning that stops paying, a stop that shows what it waits for, and a first program proposed by the researcher and
written by the developer."""
from pathlib import Path
import yaml

from rsi.evolve import dryrun as DR
from rsi.evolve import methods as MT
from rsi.evolve import phases as PH
from rsi.evolve.slots import SLOTS

from test_driver import Env, q_by_round, toy_task


def test_close_call_gets_its_extra_seeds_at_once_and_a_negligible_gap_none():
    p = {"close_call_sigma": 1.0, "max_extra_seeds": 2, "confirm_at_once": True}
    d = SLOTS["promote"]({"values": [.60], "incumbent": .605, "sigma": .01}, p)
    assert d["action"] == "extra_seed" and d["n_extra"] == 2
    d = SLOTS["promote"]({"values": [.60], "incumbent": .605, "sigma": .01, "extra_seeds_used": 1}, p)
    assert d["n_extra"] == 1
    # without the option: one at a time (V1 behaviour)
    assert SLOTS["promote"]({"values": [.60], "incumbent": .605, "sigma": .01},
                            {"close_call_sigma": 1.0, "max_extra_seeds": 2})["n_extra"] == 1
    # a gap below negligible_sigma is decided on the seeds already scored
    p["negligible_sigma"] = 0.25
    d = SLOTS["promote"]({"values": [.6020], "incumbent": .6000, "sigma": .01}, p)
    assert d["action"] == "accept" and d["n_extra"] == 0 and "decided on the scored seeds" in d["reason"]
    d = SLOTS["promote"]({"values": [.5980], "incumbent": .6000, "sigma": .01}, p)
    assert d["action"] == "reject" and d["n_extra"] == 0
    # on a plateau a candidate below the incumbent gets no extra seed; one above it still does
    p["plateau_below_no_seed"] = True
    d = SLOTS["promote"]({"values": [.596], "incumbent": .600, "sigma": .01, "plateau": True}, p)
    assert d["action"] == "reject" and d["n_extra"] == 0 and "plateau" in d["reason"]
    assert SLOTS["promote"]({"values": [.604], "incumbent": .600, "sigma": .01, "plateau": True},
                            p)["action"] == "extra_seed"
    assert SLOTS["promote"]({"values": [.596], "incumbent": .600, "sigma": .01}, p)["action"] == "extra_seed"


def test_extra_seeds_only_where_the_reused_checkpoints_have_them(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})))
    env.driver.run_forever(max_ticks=1500)
    d, st = env.driver, env.state
    src = next(nid for nid, n in st["nodes"].items() if n["kind"] != "seed" and PH.seed_values(st, nid))
    user = next(nid for nid, n in st["nodes"].items() if n.get("commit") and nid != src and n["kind"] != "seed")
    env.run.emit("node_field", {"node_id": user, "field": "checkpoints", "value": [src]})
    have = {int(c["seed"]) for c in d.checkpoint_sources(user)}
    assert have
    used = {int(s) for s in st["nodes"][user]["seeds"]}
    assert d._reusable_seeds(user) == have
    assert set(d._extra_seeds(st["nodes"][user], 5, user)) == have - used
    # a seed the reused node never trained is missing; without checkpoints nothing is restricted
    assert d._seed_inputs(user, 99) == "missing" and d._seed_inputs(user, min(have)) == "ok"
    env.run.emit("node_field", {"node_id": user, "field": "checkpoints", "value": []})
    assert d._reusable_seeds(user) is None and len(d._extra_seeds(st["nodes"][user], 2, user)) == 2


def test_tuning_that_stops_paying_no_longer_holds_a_stop(tmp_path, monkeypatch):
    env = Env(tmp_path, policy_over={"loop_a": {"trials_per_composition": 4, "settle_after": 2,
                                                "settle_gain_sigma": 0.5}})
    d = env.driver
    d.start()
    root = next(iter(env.state["nodes"]))
    trials = ["t1", "t2"]
    means = {root: 0.600, "t1": 0.601, "t2": 0.604}
    status = {"t1": "done", "t2": "done"}
    monkeypatch.setattr(d, "tune_trials", lambda r: trials)
    monkeypatch.setattr(d, "sigma", lambda: 0.01)
    monkeypatch.setattr(PH, "node_mean", lambda st, nid: means[nid])
    real = env.state["nodes"]
    monkeypatch.setitem(real, "t1", {**real[root], "status": status["t1"]})
    monkeypatch.setitem(real, "t2", {**real[root], "status": status["t2"]})
    assert d.tuning_settled(root)                    # +0.4 sigma at most after two trials
    means["t2"] = 0.607
    assert not d.tuning_settled(root)                # +0.7 sigma: tuning still pays
    means["t2"] = 0.604
    real["t2"] = {**real[root], "status": "running"}
    assert not d.tuning_settled(root)                # only one finished trial
    # a trial that ended without a score (aborted at its own gate) counts as one without a gain
    means["t2"] = None
    real["t2"] = {**real[root], "status": "failed"}
    assert d.tuning_settled(root)
    means["t2"] = 0.604
    monkeypatch.setitem(d.policy, "loop_a", {"trials_per_composition": 4})
    real["t2"] = {**real[root], "status": "done"}
    assert not d.tuning_settled(root)                # off without settle_after (V1 behaviour)


def test_without_a_seed_program_the_researcher_proposes_and_the_developer_writes_the_first_program(tmp_path):
    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    del spec["seed_program"]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})))
    d, st = env.driver, env.state
    assert d.genesis
    env.ticks(3)
    seed = next(nid for nid, n in st["nodes"].items() if n["kind"] == "seed")
    n = st["nodes"][seed]
    # the method is the researcher's proposal (no method fixed by the framework); nothing else is proposed meanwhile
    assert n["proposal"]["attempt"] == 0 and n["proposal"].get("title") and "genesis:0:researcher" in st["activities"]
    firsts = [x for x in st["nodes"].values() if (x.get("proposal") or {}).get("first_program")]
    assert len(firsts) == 2       # several first programs in parallel from the first attempt
    assert not any(x["kind"] in PH.PROPOSAL_KINDS and x not in firsts for x in st["nodes"].values()) \
        or d._seed_settled(seed)
    env.driver.run_forever(max_ticks=600)
    n = st["nodes"][seed]
    assert n.get("commit") and n["commit"] != d.ws.resolve("main")
    assert d._review_approved(seed) and any(k.startswith(f"{seed}:reviewer") for k in st["activities"])
    assert (d.ws.root / "README.md").exists()
    ctl = [x for x in st["nodes"].values() if x["kind"] in PH.CONTROL_KINDS]
    assert all(x.get("commit") == n["commit"] for x in ctl if x.get("commit"))
    assert PH.seed_values(st, seed)                  # the control trained and was scored
    assert any(x["kind"] == "proposal" and x.get("commit") for x in st["nodes"].values())


def test_a_refused_stop_records_what_it_waits_for():
    from rsi.cli import _status_dict
    st = {"nodes": {}, "jobs": {}, "run": {}, "phase": "x", "last_seq": 1, "audit": [], "interventions": [],
          "ledger": {"gpu_h_a100eq": 0.0, "gpu_h_a100eq_by_phase": {}, "gpu_h_a100eq_by_node": {},
                     "llm": {"calls": 0, "cost_usd": 0.0}, "api_usd": 0.0},
          "pace": [{"decision": "stay", "phase": "x", "stop_blocked": "Loop A has not finished tuning n0072"}]}
    assert _status_dict(st)["stop_blocked"] == "Loop A has not finished tuning n0072"
    st["pace"].append({"decision": "stop", "phase": "x"})
    assert _status_dict(st)["stop_blocked"] is None


def test_spearman_and_the_ranking_check_of_a_new_forecaster(monkeypatch):
    assert MT.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert MT.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    assert MT.spearman([1, 1, 1], [1, 2, 3]) is None and MT.spearman([1, 2], [1, 2]) is None
    ys = [0.1, 0.5, 0.2, 0.9, 0.4, 0.7, 0.3, 0.8, 0.6, 1.0, 0.05, 0.95]
    cases = [{"i": i} for i in range(len(ys))]
    monkeypatch.setattr(MT, "child_gain_cases", lambda st, sg: (cases, ys, [], list(range(len(ys)))))
    # old: right order, wide spread; new: smaller CRPS on average but the order reversed
    outs = {"old": [{"mu": y, "sd": 1.0} for y in ys],
            "new": [{"mu": 0.55 - (y - 0.55) * 0.1, "sd": 0.25} for y in ys]}
    run = lambda code, params, inputs: outs[code]
    res = MT.compare("child_gain", {"code": "new", "params": {}}, {"code": "old", "params": {}}, {}, {}, 1.0, run)
    assert res["diff"] < 0 and res["rank_new"] < res["rank_old"] - MT.RANK_TOL
    assert res["better"] is False and "ranks the cases worse" in res["error"]
    # the same accuracy with the order kept is adopted
    outs["new"] = [{"mu": 0.55 + (y - 0.55) * 0.1, "sd": 0.25} for y in ys]
    res = MT.compare("child_gain", {"code": "new", "params": {}}, {"code": "old", "params": {}}, {}, {}, 1.0, run)
    assert res["better"] is True and "error" not in res


def test_a_failed_first_program_starts_over_with_a_new_proposal(tmp_path):
    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    del spec["seed_program"]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})))
    d, st = env.driver, env.state
    env.ticks(3)
    seed = next(nid for nid, n in st["nodes"].items() if n["kind"] == "seed")
    d._set_status(seed, "invalid", cause="review", reason="reads the reference labels")
    d._genesis_step(seed)
    n = st["nodes"][seed]
    assert n["status"] == "proposed" and n["infra_revives"] == 1 and n.get("commit") is None
    assert n["proposal"] == {"failed_attempt": "reads the reference labels"}
    env.ticks(2)
    n = st["nodes"][seed]
    assert "genesis:1:researcher" in st["activities"] and n["proposal"]["attempt"] == 1
    # after GENESIS_TRIES attempts the run gives up (no control, no supply)
    d.run.emit("node_field", {"node_id": seed, "field": "infra_revives", "value": d.GENESIS_TRIES - 1})
    d._set_status(seed, "failed", cause="developer_blocked", reason="x")
    d._genesis_step(seed)
    assert st["nodes"][seed]["status"] == "failed"


# -- training sufficiency (user 2026-11-30) and the optional metric composer -----------------------------------------
def test_a_clock_truncated_training_is_not_evidence_but_a_clear_failure_is(tmp_path):
    import json
    from rsi.evolve import pacer as PC
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})))
    env.driver.run_forever(max_ticks=600)
    d, st = env.driver, env.state
    nid = next(k for k, n in st["nodes"].items() if n["kind"] == "proposal" and n["status"] == "done")
    j = next(iter(d.latest_jobs(nid, "train").values()))
    assert st["nodes"][nid]["training"][str(j["seed"])]["stopped_by"] == "no report"   # unknown, still evidence
    assert PC.valid_evidence(st["nodes"][nid])
    with open(f"{j['outputs_dir']}/train_report.json", "w") as f:
        json.dump({"converged": False, "criterion": "residual < 0.02", "achieved": "0.08",
                   "stopped_by": "time_limit", "iterations": 900}, f)
    d._emit_training(nid, j)
    n = st["nodes"][nid]
    assert n["training"][str(j["seed"])]["converged"] is False and not PC.valid_evidence(n)
    assert any(nid in x and "cut short before convergence" in x for x in PC.evidence_flags(st))
    assert "cut short before convergence on 1" in d._node_summary(nid)
    # a clear failure (its own pre-registered abort) is evidence against the idea, not a reason to ignore it
    with open(f"{j['outputs_dir']}/train_report.json", "w") as f:
        json.dump({"converged": False, "stopped_by": "abort", "detail": "residual diverged"}, f)
    d._emit_training(nid, j)
    assert PC.valid_evidence(st["nodes"][nid]) and not any(nid in x for x in PC.evidence_flags(st))
    assert "clear failure on 1" in d._node_summary(nid)
    # V2 (2026-12-01): a run that ended on its own without meeting its own criterion is a finished result
    with open(f"{j['outputs_dir']}/train_report.json", "w") as f:
        json.dump({"converged": False, "stopped_by": "error", "criterion": "residual < 0.01", "achieved": "1.95"}, f)
    d._emit_training(nid, j)
    assert PC.valid_evidence(st["nodes"][nid]) and PC.training_state(st["nodes"][nid])[3] == 1
    assert "without meeting its own criterion on 1" in d._node_summary(nid)
    assert any("no finished candidate has met its own convergence criterion" in x and nid in x
               for x in PC.evidence_flags(st))
    with open(f"{j['outputs_dir']}/train_report.json", "w") as f:
        json.dump({"converged": True, "stopped_by": "converged"}, f)
    d._emit_training(nid, j)
    assert PC.valid_evidence(st["nodes"][nid])
    assert "train_report.json" in d.task.brief and "safety caps" in d.task.brief


def test_a_non_finite_training_curve_is_killed_by_the_framework(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})))
    d, st = env.driver, env.state
    for _ in range(400):
        env.ticks(1)
        run = [(k, j) for k, n in st["nodes"].items() if n["kind"] == "proposal" and n["status"] == "running"
               for j in d.latest_jobs(k, "train").values() if j["state"] == "RUNNING"]
        if run:
            break
    nid, j = run[0]
    from rsi.evolve import pacer as PC
    emit = lambda step, metric, v: d.run.emit("metric", {"job_key": j["key"], "node_id": nid, "step": step,
                                                         "split": "train", "metric": metric, "value": v})
    emit(1, "grad_norm", None)       # an inf grad norm (AMP skip) or a placeholder is not a failure
    emit(1, "best_loss", None)       # never finite: a placeholder
    assert not d._health_check(nid)
    emit(5, "loss", 0.3)
    emit(7, "loss", None)            # the loss turned non-finite
    assert d._health_check(nid)
    n = st["nodes"][nid]
    assert n["status"] == "killed" and n["stop_cause"] == "health"
    assert not PC._evidence(st, n)   # a first non-finite loss is most likely a bug: repaired, not evidence


def test_composer_rule_validation_and_value():
    from rsi.evolve import composer as CP
    comps = CP.components({"components": [{"split": "phys", "metric": "S", "higher_is_better": False},
                                          {"split": "phys", "metric": "acc", "higher_is_better": True}]})
    rule, err = CP.validate({"combine": "worst_of", "terms": [
        {"key": "phys/S", "transform": "log10", "offset": 0.0, "scale": 1.0},
        {"key": "phys/acc", "offset": 0.9, "scale": 0.05}]}, comps)
    assert err is None
    assert abs(CP.value(rule, {"phys/S": 0.01, "phys/acc": 0.95}) - 1.0) < 1e-12      # min(+2, +1)
    assert CP.value(rule, {"phys/S": 0.01}) is None                                    # a component missing
    assert CP.validate({"combine": "worst_of", "terms": [{"key": "phys/S"}]}, comps)[1]   # not every component
    assert CP.validate({"combine": "max", "terms": []}, comps)[1]
    ws, _ = CP.validate({"combine": "weighted_sum", "terms": [{"key": "phys/S", "transform": "log10", "weight": 3},
                                                              {"key": "phys/acc", "weight": 1}]}, comps)
    assert abs(CP.value(ws, {"phys/S": 0.1, "phys/acc": 0.5}) - (3 * 1 + 0.5) / 4) < 1e-12


def test_the_composer_sets_the_decision_score_and_rescoring_keeps_it_comparable(tmp_path):
    from rsi.evolve import composer as CP
    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    spec["metric"]["components"] = [{"split": "val", "metric": "score", "higher_is_better": True}]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})),
              policy_over={"composer": {"enabled": True}})
    d, st = env.driver, env.state
    assert d.composer_on and not st["run"].get("composer")
    env.ticks(2)
    comp = st["run"]["composer"]
    assert comp["version"] == 1 and st["run"]["primary_metric"] == f"val/{CP.METRIC_PREFIX}1"
    assert "Decision score composite_v1" in d._brief()
    env.driver.run_forever(max_ticks=600)
    for n in st["nodes"].values():
        raw = {r["job_key"]: r["value"] for r in n["scores"] if r["metric"] == "score"}
        comp_v = {r["job_key"]: r["value"] for r in n["scores"] if r["metric"] == f"{CP.METRIC_PREFIX}1"}
        assert raw.keys() == comp_v.keys() and all(abs(raw[k] - comp_v[k]) < 1e-12 for k in raw)
    assert "composer:control" in st["activities"] and st["run"]["composer"]["version"] == 1   # asked, kept
    assert any(PH.node_mean(st, k) is not None for k in st["nodes"])


def _genesis_env(tmp_path, failures):
    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    del spec["seed_program"]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65})), backend_kw={"failures": failures})


def _events(env):
    import json
    return [json.loads(x) for x in (env.cfg.run_dir / "events.jsonl").read_text().splitlines()]


def test_a_first_program_that_fails_in_training_is_replaced_by_a_parallel_one_and_the_search_waits(tmp_path):
    env = _genesis_env(tmp_path, {"n0001:train:s0": "TIMEOUT", "n0001:train:s1": "TIMEOUT"})
    st = env.state
    env.driver.run_forever(max_ticks=900)
    seed = next(nid for nid, n in st["nodes"].items() if n["kind"] == "seed")
    assert seed != "n0001" and st["nodes"][seed]["scores"]
    assert any(e["data"].get("kind") == "genesis_promoted" for e in env.events("note"))
    ev = _events(env)
    scored = min(e["seq"] for e in ev if e["type"] == "score")
    first_prop = min((e["seq"] for e in ev if e["type"] == "node_created" and e["data"]["kind"] == "proposal"
                      and not e["data"]["created_by"].startswith("driver:genesis")), default=None)
    assert first_prop is not None and scored < first_prop


def test_a_first_program_that_fails_in_training_starts_over_and_the_search_waits_for_its_score(tmp_path):
    env = _genesis_env(tmp_path, {"n0001:train:s0": "TIMEOUT", "n0001:train:s1": "TIMEOUT"})
    d, st = env.driver, env.state
    d.GENESIS_PARALLEL = 1        # one first program at a time: the seed's own restart path
    env.driver.run_forever(max_ticks=900)
    n = st["nodes"]["n0001"]
    assert n["kind"] == "seed" and n["infra_revives"] == 1 and n["status"] == "done" and n["scores"]
    assert "genesis:1:researcher" in st["activities"] and n["proposal"]["attempt"] == 1
    ev = _events(env)
    seq = lambda pred: min((e["seq"] for e in ev if pred(e)), default=None)
    reviewed = seq(lambda e: e["type"] == "activity_completed" and e["data"].get("key") == "n0001:reviewer-v1")
    rerun = seq(lambda e: e["type"] == "job_submitted" and e["data"]["key"] == "n0001:train:s0:r1")
    scored = seq(lambda e: e["type"] == "score" and e["data"]["node_id"] == "n0001")
    first_prop = seq(lambda e: e["type"] == "node_created" and e["data"]["kind"] == "proposal"
                     and not e["data"]["created_by"].startswith("driver:genesis"))   # not the further first programs
    assert reviewed is not None and rerun is not None and reviewed < rerun    # the new program is reviewed first
    assert first_prop is not None and scored < first_prop                    # the search waits for its score


def test_a_run_whose_first_program_never_trains_ends_instead_of_idling(tmp_path):
    # every first program fails in training, the further ones tried in parallel too
    fails = {f"n{i:04d}:train:s{s}" + (f":r{r}" if r else ""): "TIMEOUT"
             for i in range(1, 40) for s in (0, 1) for r in range(4)}
    env = _genesis_env(tmp_path, fails)
    reason = env.driver.run_forever(max_ticks=3000)
    # it ends: the first programs run out, or (several in parallel from the start) their failed jobs use up the budget
    assert reason == "budget" or (reason == "genesis_failed" and env.driver.genesis_gave_up())
    assert not any(n.get("scores") for n in env.state["nodes"].values())
    assert all((n.get("proposal") or {}).get("first_program")
               for n in env.state["nodes"].values() if n["kind"] == "proposal")   # nothing else was proposed


def test_evidence_rules_after_the_review_cut_runs_neither_improve_nor_stall_and_items_follow_the_metric(tmp_path):
    from rsi.evolve import composer as CP
    from rsi.evolve import pacer as PC
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65, (1, 1): 0.70, (2, 0): 0.75})))
    env.driver.run_forever(max_ticks=900)
    d, st = env.driver, env.state
    done = sorted((PC._finish_seq(n), k) for k, n in st["nodes"].items() if n["kind"] == "proposal"
                  and n["status"] == "done")
    assert len(done) >= 3
    for _, k in done[-3:]:
        d.run.emit("node_field", {"node_id": k, "field": "training",
                                  "value": {"0": {"converged": False, "stopped_by": "time_limit"}}})
    rows = {r["node"]: r for r in PC.improvement_walk(st, d.task.spec, d.sigma())}
    assert all(not rows[k]["improved"] and not rows[k]["valid"] for _, k in done[-3:])
    flags = PC.evidence_flags(st)
    assert any("were all cut short" in x for x in flags) and flags[-1].startswith("the last 3")
    # an early-stopped or manager-killed run is a decision, not evidence
    k = done[-1][1]
    assert not PC._evidence(st, {**st["nodes"][k], "status": "killed", "stop_cause": "early_stop"})
    assert PC._evidence(st, {**st["nodes"][k], "status": "failed",
                             "status_history": [{"cause": "aborted"}]})       # its own clear-failure abort counts
    # per-item values of another metric are not compared under a composite decision score
    fake = {"run": {"primary_metric": "val/composite_v1"},
            "nodes": {"a": {"items": {"j": {"split": "val", "metric": "score", "values": {"x": 1.0}}}}}}
    assert PC.item_means(fake, "a") == {}
    rule, _ = CP.validate({"combine": "worst_of", "terms": [{"key": "val/S", "transform": "log10"}]},
                          [{"key": "val/S", "higher_is_better": False}])
    assert CP.value(rule, {"val/S": 0.0}) == 12.0                        # an exact zero is the best value, not missing


def test_a_composer_call_that_gives_up_is_asked_once_and_the_search_waits_for_the_control_check(tmp_path):
    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    spec["metric"]["components"] = [{"split": "val", "metric": "score", "higher_is_better": True}]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))

    def composer(req):
        if "none yet" in req.prompt:
            return DR.composer_fn(req)
        raise RuntimeError("composer unavailable")

    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65}), overrides={"composer": composer}),
              policy_over={"composer": {"enabled": True}})
    env.driver.run_forever(max_ticks=900)
    ev = _events(env)
    kept = [e for e in ev if e["type"] == "note" and e["data"].get("kind") == "composer_kept"]
    assert len(kept) <= 1 and env.state["run"]["composer"]["version"] == 1
    asked = min(e["seq"] for e in ev if e["type"] == "intent" and str(e["data"].get("key", "")).startswith(
        "composer:control"))
    first_prop = min(e["seq"] for e in ev if e["type"] == "node_created" and e["data"]["kind"] == "proposal")
    assert asked < first_prop


# -- V2 correction (2026-11-30): parallel first programs, dry runs that converge --------
def test_after_a_failed_first_program_several_run_in_parallel_and_the_first_scored_becomes_the_seed(tmp_path):
    fails = {f"n0001:train:s{s}" + (f":r{r}" if r else ""): "TIMEOUT" for s in (0, 1) for r in range(4)}
    env = _genesis_env(tmp_path, fails)
    d, st = env.driver, env.state
    d.run_forever(max_ticks=1500)
    alts = [k for k, n in st["nodes"].items() if (n.get("proposal") or {}).get("first_program")]
    assert len(alts) == d.GENESIS_PARALLEL - 1                        # attempt 2: the seed's program and two more
    assert all(st["nodes"][k]["parents"] == [] for k in alts)
    seed = next(k for k, n in st["nodes"].items() if n["kind"] == "seed")
    assert seed in alts and st["nodes"][seed]["scores"] and d._seed_settled(seed)   # a further one won
    old = st["nodes"]["n0001"]
    assert old["kind"] == "proposal" and old["status"] in ("killed", "failed")
    assert not PH.CONTROL_KINDS or all(n.get("commit") == st["nodes"][seed]["commit"]
                                       for n in st["nodes"].values() if n["kind"] == "control" and n.get("commit"))
    ev = _events(env)
    assert any(e["type"] == "note" and e["data"].get("kind") == "genesis_promoted" for e in ev)
    # the search opened only after the promotion, with the new seed as the control
    promoted = min(e["seq"] for e in ev if e["type"] == "note" and e["data"].get("kind") == "genesis_promoted")
    first_prop = min((e["seq"] for e in ev if e["type"] == "node_created" and e["data"]["kind"] == "proposal"
                      and not e["data"]["created_by"].startswith("driver:genesis")), default=None)
    assert first_prop is not None and promoted < first_prop
    assert not d.genesis_gave_up()


def test_a_dry_run_checks_the_code_path_not_convergence(tmp_path):
    import json
    import os
    env = _genesis_env(tmp_path, {})
    d, st = env.driver, env.state
    for _ in range(400):
        env.ticks(1)
        dr = d.latest_jobs("n0001", "dryrun").get(None)
        if dr and dr["state"] == "COMPLETED" and st["nodes"]["n0001"]["status"] not in ("dryrun", "implemented"):
            break
    assert st["nodes"]["n0001"]["status"] in ("ready", "queued", "running", "done")
    d._set_status("n0001", "dryrun", reason="test")       # its reduced job did not reach its own criterion: passes
    with open(f"{dr['outputs_dir']}/train_report.json", "w") as f:
        json.dump({"converged": False, "stopped_by": "converged", "criterion": "weak residual <= 0.03",
                   "achieved": "0.047"}, f)
    d._check_dryrun("n0001")
    n = st["nodes"]["n0001"]
    assert n["status"] == "ready" and "did not converge" in n["status_history"][-1]["reason"]
    d._set_status("n0001", "dryrun", reason="test")       # no report: the code path is broken
    os.remove(f"{dr['outputs_dir']}/train_report.json")
    d._check_dryrun("n0001")
    assert n["status"] == "failed" and n["status_history"][-1]["cause"] == "dryrun"
    assert "it checks that the program works, not that it converges" in d.task.brief
    assert "never enforced" in d.task.brief


def test_a_stalled_cli_session_is_cut_early(tmp_path):
    import subprocess
    import sys
    from rsi.llm import claude_cli as CC
    with open(tmp_path / "out", "wb") as out:
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdout=out)
        rc, idle = CC._wait_or_idle(p, out, timeout_s=60, idle_s=1.0, poll_s=0.2)
        p.kill()
    assert rc is None and idle is not None and idle >= 1.0
    with open(tmp_path / "out2", "wb") as out:
        code = "import time,sys\nfor i in range(6):\n    print(i, flush=True); time.sleep(0.3)\n"
        p = subprocess.Popen([sys.executable, "-c", code], stdout=out)
        rc, idle = CC._wait_or_idle(p, out, timeout_s=60, idle_s=1.0, poll_s=0.2)
    assert rc == 0 and idle is None


# -- V2 correction (2026-11-30): smoke tests are jobs, a cut-off session keeps its work --
def test_a_smoke_test_runs_as_a_job_and_the_session_only_requests_and_reads_it(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from rsi.evolve import smoke_client as SC
    from rsi.llm import claude_cli as CC
    env = _genesis_env(tmp_path, {})
    d, st = env.driver, env.state
    env.ticks(1)
    wt = d.ws.ensure_worktree("n0001", d.ws.resolve("main"))
    (wt / "main.py").write_text("print('hi')\n")
    senv = d._install_smoke_client(wt)
    assert senv["PATH"].startswith(str(wt / ".smoke" / "bin")) and (wt / ".smoke/bin/rsi-smoke").stat().st_mode & 0o100
    monkeypatch.chdir(wt)
    monkeypatch.setenv("RSI_SMOKE_JOBS", senv["RSI_SMOKE_JOBS"])
    monkeypatch.setattr(SC, "WAIT_S", 0.0)
    status = lambda i: json.loads((wt / f".smoke/jobs/{i}/status.json").read_text())
    assert SC.main([]) == 2                                   # requested, not served yet
    req = wt / ".smoke/jobs/1"
    assert (req / "src/main.py").exists() and not (req / "src/.smoke").exists()
    d._inflight["x"] = SimpleNamespace(role="developer", node_id="n0001")
    d._serve_smoke()
    j = st["jobs"]["n0001:smoke"]
    assert j["purpose"] == "smoke" and j["outputs_dir"] == str(req / "out") and status(1)["state"] == "PENDING"
    spec = next(x.spec for x in d.pool.backends[env.backend.name].jobs.values() if x.spec.key == "n0001:smoke")
    assert spec.workdir == str(req / "src") and "--dry-run" in spec.command and "evaluate" not in spec.command
    for _ in range(60):
        env.clock.advance(30)
        d._ingest()
        d._serve_smoke()
        if status(1)["terminal"]:
            break
    assert status(1)["state"] == "COMPLETED" and SC.main(["wait"]) == 0
    assert st["jobs"]["n0001:smoke"]["charged"]               # charged like every job
    assert SC.main([]) == 2 and SC.main([]) == 2              # requests 2 and 3: the newest one is served
    d._serve_smoke()
    assert status(2)["state"] == "REFUSED" and "superseded" in status(2)["reason"]
    assert st["jobs"]["n0001:smoke:r1"]["outputs_dir"] == str(wt / ".smoke/jobs/3/out")
    del d._inflight["x"]                                      # the session ended: its smoke job is cancelled
    d._serve_smoke()
    assert "n0001:smoke:r1" in d._cancelled
    assert CC.BASH_TIMEOUT_MS <= 120_000


def test_an_developer_session_that_is_cut_off_leaves_its_files_to_the_next_attempt(tmp_path):
    from rsi.llm.base import LLMCallFailed
    seen = []
    base = DR.developer_fn()

    def developer(req):
        wd = Path(req.workdir)
        if req.node_id == "n0001" and not seen:
            seen.append("cut")
            (wd / "partial.py").write_text("# an hour of work\n")
            import subprocess    # a developer may commit before it answers: the commit counts as its work too
            subprocess.run(["git", "add", "-A"], cwd=wd, check=True, capture_output=True)
            subprocess.run(["git", "-c", "user.email=e@x", "-c", "user.name=e", "commit", "-qm", "wip"], cwd=wd,
                           check=True, capture_output=True)
            raise LLMCallFailed("wall-clock timeout after 3603s", error_kind="timeout")
        if req.node_id == "n0001" and len(seen) == 1:
            seen.append(((wd / "partial.py").exists(), "ended before it answered" in req.prompt,
                         "RSI_SMOKE_JOBS" in req.env))
        return base(req)

    root = toy_task(tmp_path)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    del spec["seed_program"]
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.65}), overrides={"developer": developer}))
    env.ticks(40)
    assert seen[:2] == ["cut", (True, True, True)]


def test_session_commands_cannot_burn_cpu(tmp_path):
    import os
    import subprocess
    import sys
    from rsi.llm import claude_cli as CC
    env = {**os.environ, "RSI_SANDBOX_PYTHON": sys.executable, "RSI_SESSION_CPU_S": "7"}
    out = subprocess.run([CC.NEST_SHELL, "ulimit -t"], capture_output=True, text=True, env=env, timeout=60)
    assert out.stdout.strip() == "7", out.stderr


# -- V2 correction (2026-12-01): an empty evaluator verdict is final, a scorable dry run -
def test_an_empty_evaluator_verdict_is_final_at_once_and_a_task_may_require_a_scorable_dry_run(tmp_path):
    import json
    env = _genesis_env(tmp_path, {})
    d, st = env.driver, env.state
    for _ in range(400):
        env.ticks(1)
        if PH.node_jobs(st, "n0001", "train") and all(j["state"] == "COMPLETED"
                                                     for j in PH.node_jobs(st, "n0001", "train")):
            break
    dr = d.latest_jobs("n0001", "dryrun").get(None)
    empty = {"scores": [], "details": {"val": {"reason": "no states"}}}
    with open(f"{dr['outputs_dir']}/trusted_result.json", "w") as f:
        json.dump(empty, f)
    d._set_status("n0001", "dryrun", reason="test")       # by default the dry run checks the code path only
    d._check_dryrun("n0001")
    assert st["nodes"]["n0001"]["status"] == "ready"
    d.task.spec.setdefault("dryrun", {})["require_score"] = True
    d._set_status("n0001", "dryrun", reason="test")
    d._check_dryrun("n0001")
    n = st["nodes"]["n0001"]
    assert n["status"] == "failed" and "nothing to score" in n["status_history"][-1]["reason"]
    # a training job whose evaluator says there is nothing to score is not waited for
    env2 = _genesis_env(tmp_path / "b", {})
    d2, st2 = env2.driver, env2.state
    for _ in range(400):
        env2.ticks(1)
        tj = [j for j in PH.node_jobs(st2, "n0001", "train") if j["state"] == "COMPLETED"]
        if tj:
            break
    j = tj[0]
    d2._result_missing.discard(j["key"])
    st2["nodes"]["n0001"]["scores"] = [s for s in st2["nodes"]["n0001"]["scores"] if s.get("job_key") != j["key"]]
    with open(f"{j['outputs_dir']}/trusted_result.json", "w") as f:
        json.dump(empty, f)
    d2._score_completed("n0001")
    assert j["key"] in d2._result_missing


def test_a_smoke_job_does_not_wait_behind_training_and_stays_on_the_local_cluster():
    from rsi.sched.base import JobSpec
    from rsi.sched.fake import FakeBackend, FakeClock
    clock = FakeClock(t=1_800_000_000.0)
    b = FakeBackend("r", clock=clock, max_gpus=1, pending_s=(0, 0), run_s=(3600, 3600))
    spec = lambda key, purpose: JobSpec(key=key, node_id="n1", command="true", workdir="/tmp", outputs_dir=f"/tmp/{key}",
                                        gpu="any", purpose=purpose)
    b.submit(spec("n1:train:s0", "train"))
    assert not b.can_run(spec("n2:train:s0", "train"))          # training stays within max_gpus
    assert b.can_run(spec("n2:smoke", "smoke"))                 # one smoke job may use the extra GPU
    b.submit(spec("n2:smoke", "smoke"))
    assert not b.can_run(spec("n3:smoke", "smoke"))


# -- corrections from runs on another LLM runtime: changes 11-18 ---------------------------------------------------
def test_only_the_managers_gates_admit_and_the_round_and_idle_checks_read_one_plan(tmp_path, monkeypatch):
    fams = {"a": {"status": "closed", "stage": "develop", "gate": "go", "quota": 2, "n": 3},
            "b": {"status": "open", "stage": "develop", "gate": "kill", "quota": 1, "n": 2}}
    dec = SLOTS["allocate"]({"slots_needed": 4, "families": fams, "managed": True, "new_ok": 0}, {"managed": True})
    assert dec["requests"] == [{"family": "a", "count": 2}]      # the strategist's "closed" no longer blocks a go
    # without a manager the strategist's closure still applies
    assert all(q["family"] != "a" for q in SLOTS["allocate"]({"slots_needed": 4, "families": fams}, {})["requests"])
    env = Env(tmp_path, legacy_policy=False)
    d = env.driver
    monkeypatch.setattr(d, "_managed", lambda: True)
    monkeypatch.setattr(d, "_planned_requests", lambda: ([{"family": "a", "count": 2}], "plan"))
    assert not d._search_idle()
    monkeypatch.setattr(d, "_planned_requests", lambda: ([], "no slots"))
    assert d._search_idle()
    # the strategist sees the gates and the places left
    rep = d._phase_report(None, header="review")
    assert "Only the manager's gates admit or close a family" in rep


def test_a_mid_round_manager_decision_and_a_first_control_score_end_the_researchers_wait(tmp_path, monkeypatch):
    env = Env(tmp_path, legacy_policy=False)
    d, st = env.driver, env.state
    st["activities"].update({"round:1:allocate": {"seq": 10}, "round:1:researcher": {"seq": 15},
                             "round:1:apply": {"seq": 20}})
    rec = {"round:1:allocate": {"requests": [{"family": "x", "count": 2}]}, "round:1:apply": {"nodes": []}}
    monkeypatch.setattr(d, "_recorded_inline", lambda k: rec.get(k))
    monkeypatch.setattr(d, "_last_manager_seq", lambda: 5)
    monkeypatch.setattr(d, "_last_result_seq", lambda: 3)
    assert d._researcher_waits(2)
    monkeypatch.setattr(d, "_last_manager_seq", lambda: 12)   # decided after the allocation, before the apply
    assert not d._researcher_waits(2)
    monkeypatch.setattr(d, "_last_manager_seq", lambda: 5)
    monkeypatch.setattr(d, "_last_result_seq", lambda: 25)    # a result after the researcher answered
    assert not d._researcher_waits(2)
    # the first score of a seed or control node is a result; later control scores are not new results
    monkeypatch.undo()
    st["nodes"] = {"n0001": {"kind": "seed", "status": "done", "created_seq": 1,
                             "status_history": [{"seq": 9, "status": "done"}], "scores": [{"seq": 30}, {"seq": 70}]},
                   "n0002": {"kind": "proposal", "status": "failed", "created_seq": 2,
                             "status_history": [{"seq": 40, "status": "failed"}], "scores": []}}
    assert d._last_result_seq() == 40
    st["nodes"]["n0002"]["status_history"] = [{"seq": 25, "status": "failed"}]
    assert d._last_result_seq() == 30


def test_only_empty_plan_manager_calls_lengthen_the_wait_and_a_new_result_asks_at_once(tmp_path, monkeypatch):
    env = Env(tmp_path, legacy_policy=False)
    d, st = env.driver, env.state
    monkeypatch.setattr(d, "_manager_apply_seqs", lambda: [10, 30, 50])
    st["nodes"] = {"n0002": {"kind": "proposal", "created_seq": 35, "status": "done"}}
    assert d._empty_manager_calls() == 1          # 50 created nothing; 30 led to n0002
    st["nodes"] = {}
    assert d._empty_manager_calls() == 3 and d._empty_manager_calls(after=20) == 2
    # _nothing_planned: a new result with nothing to dispatch asks the manager on the next tick
    assert d.manager_on and d.params("allocate").get("managed")
    monkeypatch.setattr(d, "converged", lambda: False)
    monkeypatch.setattr(d, "_researcher_waits", lambda r: True)
    monkeypatch.setattr(d, "_planned_requests", lambda: ([], ""))
    monkeypatch.setattr(d, "_last_manager_seq", lambda: 50)
    monkeypatch.setattr(d, "_last_result_seq", lambda: 60)
    monkeypatch.setattr(d, "_last_manager_ts", lambda: env.clock() - 60)
    assert d._nothing_planned()
    # no new result: the timer, 20 min doubled once per empty-plan call
    monkeypatch.setattr(d, "_last_result_seq", lambda: 20)
    monkeypatch.setattr(d, "_last_manager_ts", lambda: env.clock() - 1300)
    assert not d._nothing_planned()               # 2 empty calls after the result: 80 min
    st["nodes"] = {"n0002": {"kind": "proposal", "created_seq": 55, "status": "done"}}
    assert d._nothing_planned()                    # the last call led to a candidate: 20 min


def test_repeated_decisions_without_candidates_are_flagged_in_the_dossier(tmp_path, monkeypatch):
    env = Env(tmp_path, legacy_policy=False)
    d = env.driver
    monkeypatch.setattr(d, "_managed", lambda: True)
    monkeypatch.setattr(d, "_supply_families", lambda: {})
    monkeypatch.setattr(d, "_new_families_left", lambda: 0)
    monkeypatch.setattr(d, "_empty_manager_calls", lambda after=0: 1)
    assert "WARNING" not in d._admitted_text()
    monkeypatch.setattr(d, "_empty_manager_calls", lambda after=0: 2)
    assert "decisions created no candidate" in d._admitted_text()
    for p in ("prompts/manager.md", "prompts/researcher.md", "plain/prompts/manager.md"):
        assert "never scored" in (Path(env.cfg.framework_root) / p).read_text()


def test_training_jobs_record_the_saved_model_format_and_the_developer_sees_it(tmp_path, monkeypatch):
    import importlib.util
    import json
    import struct
    from rsi.evolve import model_manifest as MM
    m = tmp_path / "out" / "model"
    (m / "sub").mkdir(parents=True)
    head = json.dumps({"w": {"dtype": "F32", "shape": [3, 2], "data_offsets": [0, 24]}}).encode()
    (m / "fixtures.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0" * 24)
    (m / "sub" / "net.pt").write_bytes(b"not a torch file")
    (m / "notes.txt").write_text("x")
    if importlib.util.find_spec("numpy"):    # the task's Python has numpy; the orchestrator's need not
        import numpy as np
        np.savez(m / "arrays.npz", b=np.zeros(4))
    assert MM.main(["x", str(m), str(tmp_path / "out" / "model_manifest.json")]) == 0
    man = json.loads((tmp_path / "out" / "model_manifest.json").read_text())
    assert man["files"]["fixtures.safetensors"]["keys"]["w"] == [[3, 2], "F32"]
    assert "unreadable" in man["files"]["sub/net.pt"] and "keys" not in man["files"]["notes.txt"]
    if importlib.util.find_spec("numpy"):
        assert man["files"]["arrays.npz"]["keys"]["b"] == [[4], "float64"]
    env = Env(tmp_path / "e", legacy_policy=False)
    env.ticks(5)
    d, st = env.driver, env.state
    seed = next(nid for nid, n in st["nodes"].items() if n.get("kind") == "seed")
    st["nodes"]["n0009"] = {"commit": "abcdef0123456789"}
    monkeypatch.setattr(d, "checkpoint_sources", lambda nid: [
        {"node": "n0009", "seed": 0, "fidelity": "full", "job": {"outputs_dir": str(tmp_path / "out")}},
        {"node": "n0009", "seed": 1, "fidelity": "full", "job": {"outputs_dir": str(tmp_path / "none")}}])
    txt = d._checkpoint_text("n0010")
    assert "branch node/n0009, commit abcdef012345" in txt and "git show node/<src>:<file>" in txt
    assert "w [3, 2] F32" in txt and txt.count("model/fixtures.safetensors") == 1   # one inventory per source node
    # the trusted phase of a training job writes the inventory; a dry run does not
    del st["nodes"]["n0009"]
    assert "model_manifest.py" in d._two_phase_command(seed, "train", 0, "true", gpu="any")
    assert "model_manifest.py" not in d._two_phase_command(seed, "dryrun", None, "true", gpu="any")
    eng = (Path(env.cfg.framework_root) / "prompts" / "developer.md").read_text()
    assert "git show node/<src>:<file>" in eng


def test_promotion_rules_belong_to_the_orchestrator_not_to_the_code(tmp_path):
    env = Env(tmp_path, legacy_policy=False)
    fw = Path(env.cfg.framework_root) / "prompts"
    rev, res = (fw / "reviewer.md").read_text(), (fw / "researcher.md").read_text()
    assert "decided by the orchestrator after scoring" in rev and "do not send code back for leaving them" in rev
    assert "Promotion" in res and "leave them out of `abort_rule`" in res


def test_nested_git_dirs_stay_out_of_node_commits_and_the_git_preflight(tmp_path):
    import subprocess
    from rsi.evolve.workspace import Workspace
    from rsi.llm.base import check_git_access, run_dir_readable
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "main.py").write_text("print(1)\n")
    ws = Workspace(tmp_path / "ws", tmp_path / "wt")
    base = ws.init(seed, date=1_700_000_000.0)
    wt = ws.ensure_worktree("n1", base)
    (wt / "main.py").write_text("print(2)\n")
    (wt / ".candidate-git" / "objects").mkdir(parents=True)
    (wt / ".candidate-git" / "HEAD").write_text("ref: refs/heads/main\n")
    (wt / "vendor" / "lib").mkdir(parents=True)
    (wt / "vendor" / "lib" / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "init", "-q", str(wt / "vendor" / "lib")], check=True)
    (wt / "data.git" / "objects").mkdir(parents=True)
    (wt / "data.git" / "HEAD").write_text("ref: refs/heads/main\n")
    (wt / "notes.git").mkdir()
    (wt / "notes.git" / "readme").write_text("a dir that only looks like one\n")
    sha = ws.commit_node("n1", base, "change", date=1_700_000_100.0)
    files = ws.git("ls-tree", "-r", "--name-only", sha).stdout.split()
    assert files == ["main.py", "notes.git/readme", "vendor/lib/a.py"]   # an embedded repo's files, not its .git
    assert (wt / "vendor" / "lib" / ".git").is_dir()                      # left in place
    assert check_git_access(wt, ws.branch("n1")) is None
    assert "git log node/n404 failed" in check_git_access(wt, ws.branch("n404"))
    run = tmp_path / "run"
    for name in ("jobs", "memory", "worktrees", ".llm_tmp", "settings"):
        (run / name).mkdir(parents=True)
    (run / "run.yaml").write_text("x")
    assert [Path(p).name for p in run_dir_readable(run)] == ["jobs", "memory", "worktrees"]


def test_the_claude_adapter_preflight_rejects_hidden_git_metadata(tmp_path):
    import json
    from rsi.evolve.workspace import Workspace
    from rsi.llm.base import LLMRequest
    from rsi.llm.claude_cli import ClaudeCLIBackend
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "main.py").write_text("print(1)\n")
    ws = Workspace(tmp_path / "ws", tmp_path / "wt")
    wt = ws.ensure_worktree("n1", ws.init(seed, date=1_700_000_000.0))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"permissions": {"deny": [f"Read(/{tmp_path / 'ws'})"]}}))
    b = ClaudeCLIBackend()
    req = LLMRequest(role="developer", prompt="x", key="k", workdir=str(wt), settings_path=str(settings))
    assert "is hidden from the session" in b.preflight(req, parent_branch=ws.branch("n1"))
    settings.write_text(json.dumps({"permissions": {"deny": []}}))
    assert b.preflight(req, parent_branch=ws.branch("n1")) is None


def test_a_fork_reads_its_inherited_diagnostics_but_not_the_rest_of_the_source_run(tmp_path):
    from rsi import fork as FK
    from rsi.config import load_run_config
    from test_driver import run_config
    a = Env(tmp_path, run_id="toy-src", llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.6})), legacy_policy=False)
    a.ticks(150)
    done = [j for j in a.state["jobs"].values() if j["state"] == "COMPLETED" and j.get("outputs_dir")]
    assert done
    od = Path(done[0]["outputs_dir"])
    (od / "diagnostics").mkdir(exist_ok=True)
    (od / "slurm-1.out").write_text("log")
    cfg_b = load_run_config(run_config(tmp_path, "ours", "toy-branch"))
    FK.fork(a.cfg.run_dir, cfg_b, a.state["last_seq"])
    b = Env(tmp_path, run_id="toy-branch", llm=DR.fake_llm(), legacy_policy=False)
    h = b.driver.hidden
    assert h.match(str(od / "diagnostics" / "per_image.json")) is None
    assert h.match(str(od / "slurm-1.out")) is None
    assert h.match(str(od / "model" / "w.pt")) is not None            # the rest of the source run stays hidden
    assert a.driver.hidden.match(str(od / "diagnostics" / "x")) is None   # its own run: visible anyway
