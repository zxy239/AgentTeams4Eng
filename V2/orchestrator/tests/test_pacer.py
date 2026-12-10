"""PACER (Loop C): potential estimator, review checks, card-gated parameter edits, and an end-to-end run on the live
framework policy (move ladder, scouting at low fidelity, manager gates and pacing, audit lottery)."""
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import pacer as PC  # noqa: E402
from rsi.evolve import potential as POT  # noqa: E402
from test_driver import Env, q_by_round  # noqa: E402

CARDS = {"review_pdca": {"may_change": ["early_stop", "pacer"]},
         "curve_pacing_s_curve": {"may_change": ["phase_switch"]}}
POLICY = {"early_stop": {"audit_p": 0.2, "kill_margin_sigma": 1.0}, "phase_switch": {"stall_rounds": 3}}


def test_option_value_is_expected_improvement():
    assert POT.option_value(1.0, 0.0, 0.5) == 0.5
    assert POT.option_value(0.0, 0.0, 0.5) == 0.0
    # at the incumbent: sd * phi(0)
    assert abs(POT.option_value(0.5, 0.2, 0.5) - 0.2 / math.sqrt(2 * math.pi)) < 1e-12
    # lower is better: symmetric
    assert abs(POT.option_value(0.4, 0.1, 0.5, higher_is_better=False)
               - POT.option_value(0.6, 0.1, 0.5)) < 1e-12
    assert POT.option_value(0.3, 0.1, None) == 0.1      # no incumbent: the uncertainty itself


def test_param_change_needs_editable_path_bounds_and_card():
    ok, err = PC.check_param_change({"path": "early_stop.audit_p", "value": 0.3, "card": "review_pdca",
                                     "reason": "wrong kills"}, CARDS, POLICY)
    assert err is None and ok["old"] == 0.2 and ok["value"] == 0.3
    ok, err = PC.check_param_change({"path": "phase_switch.stall_rounds", "value": 4, "card": "curve_pacing_s_curve",
                                     "reason": "x"}, CARDS, POLICY)
    assert err is None and ok["value"] == 4 and isinstance(ok["value"], int)
    assert "not editable" in PC.check_param_change({"path": "budget.gpu_h", "value": 1, "card": "review_pdca"},
                                                   CARDS, POLICY)[1]
    assert "outside" in PC.check_param_change({"path": "early_stop.audit_p", "value": 0.01, "card": "review_pdca"},
                                              CARDS, POLICY)[1]
    assert "may not change" in PC.check_param_change({"path": "phase_switch.stall_rounds", "value": 4,
                                                      "card": "review_pdca"}, CARDS, POLICY)[1]
    assert "unknown card" in PC.check_param_change({"path": "early_stop.audit_p", "value": 0.3, "card": "x"},
                                                   CARDS, POLICY)[1]


def test_manager_sets_seeds_per_candidate_for_the_dataset(tmp_path):
    cards = dict(CARDS, endgame_ocba={"may_change": ["promote"]})
    pol = {"promote": {"default_seeds": 2, "max_extra_seeds": 2}}
    ok, err = PC.check_param_change({"path": "promote.default_seeds", "value": 1, "card": "endgame_ocba",
                                     "reason": "seed sd 0.05 against gaps of 1-2"}, cards, pol)
    assert err is None and ok["value"] == 1 and isinstance(ok["value"], int)
    assert "whole number" in PC.check_param_change({"path": "promote.default_seeds", "value": 1.5,
                                                    "card": "endgame_ocba"}, cards, pol)[1]
    assert "whole number" in PC.check_param_change({"path": "promote.max_extra_seeds", "value": 2.5,
                                                    "card": "endgame_ocba"}, cards, pol)[1]
    assert "outside" in PC.check_param_change({"path": "promote.default_seeds", "value": 4,
                                               "card": "endgame_ocba"}, cards, pol)[1]
    assert "may not change" in PC.check_param_change({"path": "promote.default_seeds", "value": 1,
                                                      "card": "review_pdca"}, cards, pol)[1]
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False)
    d = env.driver
    first = [int(s) for s in d.task.spec["seeds"]][0]
    d.policy = dict(d.policy, promote=dict(d.policy["promote"], default_seeds=1))
    assert d.base_seeds == 1 and d._base_seed_list() == [first]
    assert len(d._base_seed_list(control=True)) == 2           # controls keep the seed noise measurable
    d.policy = dict(d.policy, promote=dict(d.policy["promote"], default_seeds=3))
    assert len(d._base_seed_list()) == 3 and len(d._base_seed_list(control=True)) == 3


def test_seed_spread_reports_typical_spread_next_to_pooled(monkeypatch):
    def node(vals, kind="proposal", fid="full"):
        return {"kind": kind, "status": "done", "fidelity": fid, "_vals": vals}
    nodes = {f"n{i}": node([70.0 + 0.4 * (i % 2), 70.4 - 0.4 * (i % 2)]) for i in range(6)}
    nodes["bad"] = node([70.0, 40.0])                              # one collapsed seed
    nodes["ctl"] = node([70.0, 90.0], kind="control")             # controls are not candidates
    monkeypatch.setattr(PC.PH, "seed_values", lambda st, nid: dict(enumerate(st["nodes"][nid]["_vals"])))
    sp = PC.seed_spread({"nodes": nodes})["full"]
    assert sp["nodes"] == 7 and sp["unstable"] == 1
    assert abs(sp["median_sd"] - 0.2828) < 1e-3 and sp["sd"] > 7         # pooled is dominated by the collapse


def test_audit_fraction_follows_calibration_with_frozen_floor():
    base = {"audit_p": 0.2}
    assert PC.audit_p(base, {}) == 0.2
    bad = {"curve": {"n": 4, "coverage_80": 0.4}, "audit": {"finished": 3, "would_be_wrong_kills": 2}}
    assert abs(PC.audit_p(base, bad) - 0.45) < 1e-9
    good = {"curve": {"n": 5, "coverage_80": 0.9}, "audit": {"finished": 5, "would_be_wrong_kills": 0}}
    assert PC.audit_p(base, good) == 0.1
    assert PC.audit_p({"audit_p": 0.06}, good) == PC.FROZEN["audit_p_min"]
    u = PC.audit_draw("run", "n0001:train:s0")
    assert 0.0 <= u < 1.0 and u == PC.audit_draw("run", "n0001:train:s0")


def test_pacer_end_to_end_on_live_policy(tmp_path):
    # rounds 1-2 hold the good ideas; later rounds are flat, so the curve plateaus and pacing questions follow
    table = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(table)), legacy_policy=False)
    reason = env.driver.run_forever(max_ticks=3000)
    st = env.state
    assert reason in ("budget", "converged"), env.driver.summary()
    assert st["phase_history"][0]["phase"] == "architecture"
    nodes = st["nodes"]
    # controls for both fidelities in use (scouting runs at low, the stage at full)
    ctl = Counter(n["fidelity"] for n in nodes.values() if n["kind"] in ("seed", "control"))
    assert ctl["low"] == 1 and ctl["full"] == 1
    # new families are scouted at the low fidelity
    first = next(n for n in nodes.values() if n.get("created_by") == "round:1:p0")
    assert first["fidelity"] == "low"
    # the manager gated families and every gate refers to a known family
    gates = env.events("gate")
    assert gates and {g["data"]["family"] for g in gates} <= {n["family"] for n in nodes.values()}
    assert "c:1:manager" in st["activities"]
    # developed families run at the top fidelity
    dev = {g["data"]["family"] for g in gates if g["data"]["stage"] == "develop"}
    later = [n for n in nodes.values() if n["family"] in dev and n["kind"] in ("proposal", "verify", "tune")
             and n["created_seq"] > min(g["seq"] for g in gates if g["data"]["family"] == n["family"])]
    assert later and all(n["fidelity"] == "full" for n in later)
    # pacing: questions were answered; an advance moves along the ladder in order
    pace = st["pace"]
    assert pace
    ladder = ["architecture", "inference", "ensemble"]
    phases = [p["phase"] for p in st["phase_history"]]
    assert phases == ladder[:len(phases)]
    if reason == "converged":
        assert pace[-1]["decision"] == "stop" and phases[-1] == "ensemble"
    # go gates carry an absolute prediction at the top fidelity, and the review checks it on top-fidelity nodes
    go = [g for g in gates if g["data"]["decision"] == "go"]
    assert go and all(g["data"]["predicted_best"] == 0.75 and g["data"]["top_fidelity"] == "full" for g in go)
    cal = PC.calibration(st, env.driver.sigma())
    assert "gates" in cal and not any(k.startswith("gates_legacy") for k in cal)
    doss_fams = PC.top_by_fidelity(st)
    assert all(set(v) <= {"low", "full"} for v in doss_fams.values())
    # every audit draw is logged with its propensity
    for n in nodes.values():
        a = n.get("audit")
        if a:
            assert 0.05 <= a["p"] <= 0.5 and a["spared"] == (a["u"] < a["p"])
    # scores of different fidelities never compete: incumbent and final pick are top-fidelity nodes
    fin = env.notes("run_finished")[-1]
    assert fin["best_node"] is None or nodes[fin["best_node"]]["fidelity"] == "full"
    inc = env.driver.incumbent()[0]
    assert inc is None or nodes[inc]["fidelity"] == "full"
    # developed directions reached the top fidelity
    assert any(n["fidelity"] == "full" and n["status"] == "done" for n in later)
    assert st["ledger"]["gpu_h_a100eq"] <= env.driver.limits.gpu_h_a100eq + 1e-9
    env.run.verify()


def test_loop_a_tunes_developed_compositions(tmp_path):
    import yaml
    table = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(table)), legacy_policy=False,
              task_overrides={"budget": {"gpu_h_a100eq": 24.0, "job_time_cap_min": 120}})
    seed = env.driver.seed_dir()
    (seed / "config.yaml").write_text("train:\n  lr: 0.1\n  epochs: 10\npost:\n  threshold: 0.5\n")
    (seed / "hp_space.yaml").write_text(yaml.safe_dump({
        "train.lr": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
        "train.epochs": {"type": "int", "low": 5, "high": 50},
        "post.threshold": {"type": "float", "low": 0.2, "high": 0.8, "stage": "inference"}}))
    env.driver.run_forever(max_ticks=3000)
    st = env.state
    tunes = {nid: n for nid, n in st["nodes"].items() if n["kind"] == "tune"}
    assert tunes, "no tuning trials were created"
    by_root = Counter(n["proposal"]["root"] for n in tunes.values())
    assert max(by_root.values()) <= 4
    sources = {n["proposal"]["source"] for n in tunes.values()}
    assert "random" in sources and "llm" in sources
    ws = env.driver.ws
    for nid, n in tunes.items():
        root = n["proposal"]["root"]
        assert n["parents"] == [root] and st["nodes"][root]["kind"] != "tune"
        assert n["status"] in ("done", "killed", "ready", "queued", "running", "implemented", "dryrun") \
            or env.driver.frozen(nid), (nid, n["status"], n["status_history"][-1])   # hold freezes pending trials
        if n.get("commit"):
            cfg = yaml.safe_load(ws.git("show", f"{n['commit']}:config.yaml").stdout)
            for k, v in n["proposal"]["config_patch"].items():
                sec, key = k.split(".")
                assert cfg[sec][key] == v
                if k == "post.threshold":   # only tunable from the inference stage on
                    assert st["nodes"][nid]["created_seq"] > next(
                        p["seq"] for p in st["phase_history"] if p["phase"] == "inference")
    # the LLM tuner ran sequentially: each llm trial was created after every earlier trial of its root finished
    for nid, n in tunes.items():
        if n["proposal"]["source"] != "llm":
            continue
        earlier = [t for t, m in tunes.items() if m["proposal"]["root"] == n["proposal"]["root"]
                   and m["proposal"]["trial"] < n["proposal"]["trial"]]
        for t in earlier:
            fin = next(h["seq"] for h in st["nodes"][t]["status_history"]
                       if h["status"] in ("done", "killed", "failed", "invalid"))
            assert fin < n["created_seq"]
    env.run.verify()


def test_precheck_rejects_before_implementation(tmp_path):
    def precheck(req):
        return DR.reply({"decision": "reject", "reason": "uses selection images for decisions"})
    env = Env(tmp_path, llm=DR.fake_llm(overrides={"prechecker": precheck}), legacy_policy=False)
    for _ in range(80):
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
    props = [n for n in env.state["nodes"].values() if n["kind"] == "proposal"]
    assert props and all(n["status"] == "invalid" and n["status_history"][-1]["cause"] == "precheck" for n in props)
    assert not any(k.endswith(":developer") for k in env.state["activities"])   # no developer session was spent


def test_potential_uses_real_scores_when_curves_are_proxies(tmp_path):
    metric = {"name": "score", "higher_is_better": True, "reported_split": "val", "selection_split": "val",
              "curve_comparable": False}
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False, task_overrides={"metric": metric})
    seen = []
    for _ in range(400):
        env.driver.tick()
        env.clock.advance(env.cfg.poll_s)
        st = env.state
        for nid, n in st["nodes"].items():
            if n["kind"] == "proposal" and n["status"] == "running":
                p = POT.node_potential(st, nid, env.task.spec, env.driver.sigma())
                if p:
                    seen.append(p["basis"])
        if seen:
            break
    assert seen and all(b.startswith("prior") for b in seen)
    assert not any(n.get("stop_cause") == "early_stop" for n in env.state["nodes"].values())   # no proxy kills


def test_child_prior_is_robust_and_shrunk_per_family(monkeypatch):
    """Unscored nodes without comparable curves: typical child gain over the parent, median/MAD (a collapsed run
    does not move it), per family shrunk towards the run-wide value, which is shrunk towards (0, 3 sigma)."""
    gains = {"a1": -1.0, "a2": -1.2, "a3": -0.8, "a4": -40.0, "b1": 1.0}
    nodes = {nid: {"kind": "proposal", "status": "done", "family": nid[0]} for nid in gains}
    nodes["c0"] = {"kind": "control", "status": "done", "family": "control"}
    st = {"nodes": nodes, "last_seq": None}
    monkeypatch.setattr(POT, "gain_over_parent", lambda state, nid, sigma: gains.get(nid))
    pri = POT.child_gain_prior(st, 1.0)
    g_all, sd_all, n_all = pri["_all"]
    assert n_all == 5 and -1.0 < g_all < 0.0                      # median -1.0 over 5, 3 pseudo-children at 0
    g_a, sd_a, n_a = pri["a"]
    assert n_a == 4 and g_all > g_a > -1.1 and sd_a < 3.0          # the -40 collapse moves neither centre nor spread
    assert pri["b"][0] > g_all and pri["b"][2] == 1
    assert "c" not in pri and POT.child_gain_prior({"nodes": {}, "last_seq": None}, 1.0)["_all"] == (0.0, 3.0, 0)


def test_manager_can_rescale_sigma_for_the_dataset(tmp_path):
    ok, err = PC.check_param_change({"path": "pacer.sigma_scale", "value": 0.5, "card": "review_pdca",
                                     "reason": "seed spread 0.4 vs sigma 1.0"}, CARDS, {"pacer": {"sigma_scale": 1.0}})
    assert err is None and ok["value"] == 0.5
    assert "outside" in PC.check_param_change({"path": "pacer.sigma_scale", "value": 0.1, "card": "review_pdca"},
                                              CARDS, {})[1]
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False, task_overrides={"calibration": {"sigma": 0.02}})
    assert env.driver.sigma() == 0.02
    env.driver.policy = dict(env.driver.policy, pacer=dict(env.driver.policy["pacer"], sigma_scale=0.5))
    assert abs(env.driver.sigma() - 0.01) < 1e-12


def test_generalisation_check_pairs_items_and_refuses_killing_a_tie(tmp_path):
    table = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(table)), legacy_policy=False)
    env.driver.policy["allocate"]["managed"] = False   # slot-filled supply: several families reach the top fidelity
    env.driver.run_forever(max_ticks=3000)
    d, st = env.driver, env.state
    inc = d.search_incumbent()[0]
    rows = PC.generalisation_rows(st, env.task.spec, inc)
    assert rows and all(r["pair"] is None for r in rows)          # the toy evaluator writes no per-item values
    other = rows[0]

    def emit(nid, vals):
        jk = next(j["key"] for j in PC.PH.node_jobs(st, nid, "train"))
        env.run.emit("item_scores", {"node_id": nid, "job_key": jk, "seed": 0, "split": "val", "metric": "score",
                                     "values": vals})
    base = {f"i{k}": 0.5 + 0.01 * k for k in range(40)}
    emit(inc, base)
    # a small gap under item-to-item noise: a tie, so a kill is refused
    emit(other["node"], {k: v - 0.001 + (0.02 if i % 2 else -0.02) for i, (k, v) in enumerate(base.items())})
    p = PC.paired_gap(st, other["node"], inc)
    assert p["n"] == 40 and p["tie"] and abs(p["gap"] + 0.001) < 1e-9
    assert d._gate_conflict(other["family"], "kill", "closed", d.family_table()).startswith("kill, but its best node")
    assert "tie with the incumbent" in PC.dossier(
        state=st, task_spec=env.task.spec, policy=d.policy, sigma=d.sigma(), sigma_src="x",
        incumbent=d.search_incumbent(), budget_gpu_h=1.0, phases=d.phases, table=d.family_table(), calib={},
        plateau=PC.plateau_stats(st, d.sigma(), env.task.spec), gate_families=[], pace=None, stop_allowed=False)
    # consistently worse on every item (the latest values of a job replace the earlier ones): not a tie
    emit(other["node"], {k: v - 0.05 for k, v in base.items()})
    p = PC.paired_gap(st, other["node"], inc)
    assert not p["tie"] and abs(p["gap"] + 0.05) < 1e-9
    conflict = d._gate_conflict(other["family"], "kill", "closed", d.family_table())
    assert conflict is None or not conflict.startswith("kill, but its best node")


def test_paired_gap_resamples_whole_groups(tmp_path):
    table = {(1, 0): 0.30, (1, 1): 0.66}
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(table)), legacy_policy=False)
    env.driver.run_forever(max_ticks=600)
    st = env.state
    a, b = [nid for nid, n in st["nodes"].items() if n["scores"]][:2]

    def emit(nid, vals):
        jk = next(j["key"] for j in PC.PH.node_jobs(st, nid, "train"))
        env.run.emit("item_scores", {"node_id": nid, "job_key": jk, "seed": 0, "split": "val", "metric": "score",
                                     "values": vals})
    keys = [f"g{g}_{i}" for g in range(8) for i in range(10)]
    emit(b, {k: 0.5 for k in keys})
    # a small gap that changes sign from group to group, nearly constant inside each group
    emit(a, {k: 0.5 - 0.02 + (0.05 if int(k[1]) % 2 else -0.05) + 0.001 * int(k.split("_")[1]) for k in keys})
    flat = PC.paired_gap(st, a, b)
    grouped = PC.paired_gap(st, a, b, PC.group_fn({"metric": {"item_group": "^([^_]+)_"}}))
    assert flat["groups"] is None and grouped["groups"] == 8
    assert abs(flat["gap"] - grouped["gap"]) < 1e-12 and grouped["se"] >= flat["se"]
    assert not flat["tie"] and grouped["tie"]
    assert PC.group_fn({"metric": {}}) is None


def test_manager_ends_stages_unasked_and_sees_no_planned_total(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.66})), legacy_policy=False)
    env.driver.run_forever(max_ticks=400)
    d, st = env.driver, env.state
    assert not any("budget_end" in p for p in d.phases)
    d._pace_question = None
    names = [p["name"] for p in d.phases]
    env.run.emit("phase_changed", {"phase": names[0], "reason": "test: back to the first stage"})
    phase, n_pace = st["phase"], len(st["pace"])
    d._apply_manager(99, {"pace": {"decision": "stay", "reason": "x"}}, gave_up=False)
    assert st["phase"] == phase and len(st["pace"]) == n_pace          # an unasked stay records nothing
    d._apply_manager(99, {"pace": {"decision": "advance", "reason": "stage done"}}, gave_up=False)
    assert st["phase"] == names[names.index(phase) + 1] and st["pace"][-1]["by"] == "manager"
    line = PC.spend_line(st, 1e9)
    assert "No GPU-h total is planned" in line and "Safety limit" not in line
    assert "Safety limit near" in PC.spend_line(st, st["ledger"]["gpu_h_a100eq"] / 0.9)


def test_stall_count_moves_only_on_real_top_fidelity_scores(tmp_path, monkeypatch):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30, (1, 1): 0.61, (2, 0): 0.70})),
              legacy_policy=False)
    env.driver.run_forever(max_ticks=1500)
    st, spec, sig = env.state, env.task.spec, env.driver.sigma()
    top = POT.top_fidelity(spec)
    low = [nid for _, nid, _ in PC._progress(st, spec, sig) if st["nodes"][nid].get("fidelity") != top]
    assert low, "the run should have finished lower-fidelity candidates"
    before = PC.stall_count(st, spec, sig)
    # an over-optimistic estimate for every lower-fidelity node no longer hides real top-fidelity progress
    monkeypatch.setattr(POT, "node_potential", lambda *a, **k: {"mu": 1e9, "sd": 0.0})
    assert PC.stall_count(st, spec, sig) == before


def test_dossier_reports_parameter_reversals_and_added_seed_share(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round({(1, 0): 0.30})), legacy_policy=False)
    env.driver.start()
    for v in (0.2, 0.3, 0.4, 0.3, 0.4):
        env.run.emit("policy_changed", {"version": "t", "reason": "test", "param_changes": {"pacer": {"explore_frac": v}}})
    line = PC.stability_line(env.state)
    assert "pacer.explore_frac changed 5x, 2 reversal(s) (now 0.4)" in line and "no training jobs yet" in line
