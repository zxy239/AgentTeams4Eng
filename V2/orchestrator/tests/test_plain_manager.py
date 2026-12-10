"""Arm A0 (the Loop C ablation): ours with the plain LLM manager instead of PACER (run config ``policy_variant: plain``,
framework/plain/). Loop A and Loop B stay on; PACER's computations are off."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from rsi.config import ConfigError, load_run_config  # noqa: E402
from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import plain as PL  # noqa: E402
from rsi.evolve.slots.allocate import allocate  # noqa: E402
from rsi.llm.roles import RoleRegistry  # noqa: E402
from test_driver import Env, q_by_round, run_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FW = REPO / "framework"                      # this checkout's framework (the fixture points at the installed one)
TABLE = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
PACER_WORDS = ("sigma", "option value", "potential", "stage-gate", "s-curve", "ocba", "card", "pacer", "loop c",
               "plateau", "hit rate", "calibration", "predicted_best", "param_changes")


def plain_env(tmp_path, llm=None, **kw):
    return Env(tmp_path, llm=llm or DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
               cfg_overrides={"framework_root": str(FW), "policy_variant": "plain", **kw.pop("cfg_overrides", {})},
               **kw)


def pacer_env(tmp_path, **kw):
    return Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
               cfg_overrides={"framework_root": str(FW)}, **kw)


def plain_prompts(env):
    return [c.prompt for c in env.llm.calls if c.role == "manager"]


def dossier_part(prompt):
    return prompt.split("# State of the search", 1)[1].split("# Project memory", 1)[0]


# -- configuration ------------------------------------------------------------------------------------------------------
def test_config_variant_selects_the_plain_policy_and_enters_the_sha(tmp_path):
    base = load_run_config(run_config(tmp_path, framework_root=str(FW)))
    plain = load_run_config(run_config(tmp_path, run_id="toy-plain", framework_root=str(FW), policy_variant="plain"))
    assert base.policy_path == FW / "policy.yaml" and "policy_variant" not in base.to_dict()
    assert plain.policy_path == FW / "plain" / "policy.yaml" and plain.to_dict()["policy_variant"] == "plain"
    plain.run_id = base.run_id
    assert plain.sha() != base.sha()
    pol = plain.policy()
    assert "plain_manager" in pol and not {"pacer", "early_stop", "promote", "phase_switch"} & set(pol)
    live = base.policy()
    for sec in ("phases", "allocate", "loop_a", "buffer", "selection", "memory", "inference_cost_cap"):
        assert pol[sec] == live[sec], sec                  # Loop A/B sections are copied unchanged
    assert pol["context"]["token_budget"] == live["context"]["token_budget"]
    assert pol["plain_manager"]["call_every"] == live["pacer"]["gate_every"]
    assert pol["default_seeds"] == live["promote"]["default_seeds"]
    with pytest.raises(ConfigError):
        load_run_config(run_config(tmp_path, arm="baseline", run_id="b", policy_variant="plain"))


def test_a0_config_is_the_proposed_config_with_the_plain_variant():
    """The plain-manager runs differ from the Proposed runs only in the policy variant (and the run id)."""
    a0p, a2p = REPO / "configs" / "dowser-A0m5r1.yaml", REPO / "configs" / "dowser-A2m5.yaml"
    if not (a0p.exists() and a2p.exists()):
        pytest.skip("the run configs are not part of this package")
    a0, a2 = yaml.safe_load(a0p.read_text()), yaml.safe_load(a2p.read_text())
    assert a0.pop("policy_variant") == "plain" and a0["arm"] == "ours"
    a0.pop("run_id"), a2.pop("run_id")
    assert a0 == a2
    load_run_config(a0p)


def test_roles_use_the_variants_prompts_and_schema():
    reg = RoleRegistry(FW).variant("plain")
    assert reg.template_path("manager") == FW / "prompts" / "../plain/prompts/manager.md"
    assert reg.template_path("strategist").resolve() == FW / "plain" / "prompts" / "strategist.md"
    assert reg.template_path("researcher") == FW / "prompts" / "researcher.md"     # no variant file: unchanged
    props = reg.get("manager").output_schema["properties"]
    assert set(props) == set(PL.ANSWER_FIELDS)
    assert set(props["gates"]["items"]["properties"]) == set(PL.GATE_FIELDS)
    assert "param_changes" in RoleRegistry(FW).get("manager").output_schema["properties"]   # the default is intact


# -- flags ----------------------------------------------------------------------------------------------------------------
def test_manager_and_pacer_flags_per_policy(tmp_path):
    d = plain_env(tmp_path / "p").driver
    assert d.manager_on and not d.pacer_on and d.plain
    d = pacer_env(tmp_path / "a").driver
    assert d.manager_on and d.pacer_on and not d.plain
    d = Env(tmp_path / "l").driver                                    # the frozen legacy policy: neither
    assert not d.manager_on and not d.pacer_on and not d.plain
    d = Env(tmp_path / "b", arm="baseline").driver
    assert not d.manager_on and not d.pacer_on


# -- prompt and dossier ---------------------------------------------------------------------------------------------------
def test_plain_prompt_is_neutral_and_shows_no_hidden_limit():
    text = (FW / "plain" / "prompts" / "manager.md").read_text().lower()
    for w in PACER_WORDS + ("usd", "spend", "budget", "target", "stage-gate"):
        assert w not in text, w
    assert len(text.split()) < 600                  # a short system prompt (PACER's manager.md: ~2200 words)
    strat = (FW / "plain" / "prompts" / "strategist.md").read_text()
    assert "Loop C" not in strat and "gate decisions" not in strat


def test_plain_dossier_has_results_and_no_pacer_numbers(tmp_path):
    env = plain_env(tmp_path)
    env.driver.run_forever(max_ticks=3000)
    prompts = plain_prompts(env)
    assert prompts and all(p.startswith("You lead an algorithm-search project") for p in prompts)
    for p in prompts:
        doss = dossier_part(p).lower()
        for w in PACER_WORDS + ("llm_usd", "100.0"):
            assert w not in doss, (w, doss[:2000])
        assert "## families" in doss and "current stage:" in doss and "newest finished candidates" in doss
    assert any("finalists" in dossier_part(p).lower() for p in prompts)       # shown once a stop is possible
    assert any("a stop is possible now with skip_reason" in dossier_part(p).lower() for p in prompts)
    rows = env.driver._supply_families()
    assert rows and not any(k in r for r in rows.values() for k in ("potential_mu", "potential_sd", "option_value"))
    env.run.verify()


def test_managed_supply_orders_plain_families_by_best_score():
    view = {"slots_needed": 4, "managed": True, "families": {
        "a": {"gate": "go", "quota": 3, "best_signed": 0.5, "stage": "develop"},
        "b": {"gate": "go", "quota": 3, "best_signed": 0.7, "stage": "develop"},
        "c": {"gate": "go", "quota": 3, "best_signed": None, "stage": "develop"}}}
    req = allocate(view, {"managed": True})["requests"]
    assert req == [{"family": "a", "count": 1}, {"family": "b", "count": 3}]   # b first (best), c (no score) last


# -- answers --------------------------------------------------------------------------------------------------------------
def test_pacer_only_fields_of_a_plain_answer_are_refused(tmp_path):
    env = plain_env(tmp_path)
    d, st = env.driver, env.state
    while "c:1:apply" not in st["activities"]:      # up to the manager's first decision
        env.ticks(1)
    assert not d.converged()
    fam = next(n["family"] for n in st["nodes"].values() if n["kind"] == "proposal")
    pol_before, methods_before = len(st["policy"]["history"]), repr(d.cmethods.m)
    res = d._apply_manager(900, {
        "gates": [{"family": fam, "decision": "go", "max_nodes": 2, "reason": "x", "stage": "confirm",
                   "predicted_best": 0.9, "min_parallel": 3}],
        "param_changes": [{"path": "pacer.gate_every", "value": 3, "card": "x", "reason": "x"}],
        "method_change": {"method": "plateau", "hypothesis": "x", "code": "def run(i, p): return []"},
        "selection_change": {"expand": 10, "reason": "x"}, "cards_used": ["x"]}, gave_up=False)
    g = st["gates"][fam]
    assert g["decision"] == "go" and g["max_nodes"] == 2 and g["stage"] == "develop"
    assert "predicted_best" not in g and "min_parallel" not in g
    dropped = {r.get("field") for r in res["rejected"]}
    assert {"param_changes", "method_change", "selection_change", "cards_used", "gates.predicted_best",
            "gates.min_parallel", "gates.stage"} <= dropped
    assert len(st["policy"]["history"]) == pol_before and repr(d.cmethods.m) == methods_before
    res = d._apply_manager(901, {"gates": [{"family": fam, "decision": "recycle", "reason": "x"}]}, gave_up=False)
    assert res["rejected"] and st["gates"][fam]["decision"] == "go"


# -- PACER computations off, Loop A / B on ---------------------------------------------------------------------------------
def test_no_extra_seeds_early_stops_or_kill_audits_in_plain(tmp_path):
    env = plain_env(tmp_path)
    d = env.driver

    def boom(view, params):
        raise AssertionError("a PACER slot ran in the plain arm")
    d.start()          # (the stage ladder's first stage is entered through phase_switch's "start" in every arm)
    d.slots.update(early_stop=boom, promote=boom, phase_switch=boom)
    d.run_forever(max_ticks=3000)
    st = env.state
    first = int(d.task.spec["seeds"][0])
    cands = [n for n in st["nodes"].values() if n["kind"] in ("proposal", "composition", "tune")]
    assert cands and all(list(n["seeds"]) == [first] for n in cands)        # default_seeds 1, never an extra seed
    assert all(len(n["seeds"]) == 2 for n in st["nodes"].values() if n["kind"] in ("seed", "control"))
    assert not any(n.get("stop_cause") == "early_stop" or n.get("audit") for n in st["nodes"].values())
    assert not env.notes("promote") and not env.notes("kill_audit_draw") and not env.notes("gate_conflict")
    assert not any(n["kind"] == "verify" for n in st["nodes"].values())
    assert not any(e["data"].get("param_changes") for e in env.events("policy_changed"))
    assert {n["fidelity"] for n in st["nodes"].values()} == {d.phase_fidelity()}   # nothing scouted at low fidelity


def test_loop_a_tunes_go_families_in_plain(tmp_path):
    env = plain_env(tmp_path, task_overrides={"budget": {"gpu_h_a100eq": 24.0, "job_time_cap_min": 120}})
    seed = env.driver.seed_dir()
    (seed / "config.yaml").write_text("train:\n  lr: 0.1\n  epochs: 10\npost:\n  threshold: 0.5\n")
    (seed / "hp_space.yaml").write_text(yaml.safe_dump({
        "train.lr": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
        "train.epochs": {"type": "int", "low": 5, "high": 50}}))
    env.driver.run_forever(max_ticks=3000)
    st, d = env.state, env.driver
    tunes = [n for n in st["nodes"].values() if n["kind"] == "tune"]
    assert tunes
    lead = d._leader_root()
    for n in tunes:
        root = n["proposal"]["root"]
        g = st["gates"].get(st["nodes"][root]["family"]) or {}
        assert g.get("decision") == "go" or root == lead or n["created_seq"] < g.get("seq", 0)
    assert {n["proposal"]["source"] for n in tunes} >= {"random", "llm"}
    assert d.leader_tuned()


def test_prechecker_review_rounds_and_audit_repairs_run_in_plain(tmp_path):
    def precheck(req):
        return DR.reply({"decision": "reject", "reason": "uses selection images for decisions"})
    env = plain_env(tmp_path / "pre", llm=DR.fake_llm(overrides={"prechecker": precheck}))
    env.ticks(80)
    props = [n for n in env.state["nodes"].values() if n["kind"] == "proposal"]
    assert props and all(n["status"] == "invalid" and n["status_history"][-1]["cause"] == "precheck" for n in props)

    seen: set = set()

    def reviewer(req):
        if req.node_id not in seen:
            seen.add(req.node_id)
            return DR.reply({"decision": "repair", "reason": "the abort rule is only logged"})
        return DR.reviewer_fn(req)

    def auditor(req):
        return DR.reply({"verdict": "bug", "finding": "the loss is never used", "repair": "use the loss"})
    env = plain_env(tmp_path / "rev", llm=DR.fake_llm(quality=q_by_round(TABLE),
                                                      overrides={"reviewer": reviewer, "auditor": auditor}))
    env.ticks(400)
    nodes = env.state["nodes"].values()
    assert any(n.get("review_notes") for n in nodes)                     # repair -> back to the developer
    assert any(n.get("impl_audit", {}).get("verdict") == "bug" for n in nodes)
    assert any(n.get("repair_of") for n in nodes)                         # the auditor's bug got a repair node


def test_stop_blocker_has_no_plateau_requirement_in_plain(tmp_path, monkeypatch):
    for env in (plain_env(tmp_path / "p"), pacer_env(tmp_path / "a")):
        env.driver.run_forever(max_ticks=400)
        d = env.driver
        names = [p["name"] for p in d.phases]
        env.run.emit("phase_changed", {"phase": names[-1], "reason": "test"})
        monkeypatch.setattr(d, "stall_count", lambda: 0)
        monkeypatch.setattr(d, "_search_idle", lambda: False)
        monkeypatch.setattr(d, "leader_tuned", lambda: True)
        monkeypatch.setattr(d, "_impl_pending", lambda fam: None)
        blocker = d.stop_blocker()
        if d.plain:
            assert blocker is None
        else:
            assert "without an improvement" in blocker
    d = plain_env(tmp_path / "q").driver
    d.run_forever(max_ticks=400)
    monkeypatch.setattr(d, "leader_tuned", lambda: False)
    assert "tuning trials of the leading candidate" in d.stop_blocker(any_stage=True)
    monkeypatch.setattr(d, "leader_tuned", lambda: True)
    monkeypatch.setattr(d, "_impl_pending", lambda fam: "implementation evidence pending: audit of n0001")
    assert "implementation evidence pending" in d.stop_blocker(any_stage=True)


def test_plain_manager_advances_through_the_stages_and_stops(tmp_path):
    env = plain_env(tmp_path)
    reason = env.driver.run_forever(max_ticks=6000)
    st = env.state
    assert reason == "converged", env.driver.summary()
    assert [p["phase"] for p in st["phase_history"]] == [p["name"] for p in env.driver.phases]
    assert all(p["by"] == "manager" for p in st["pace"])
    stop = st["pace"][-1]
    assert stop["decision"] == "stop" and stop["phase"] == env.driver.phases[-1]["name"]
    fin = env.notes("run_finished")[-1]
    assert fin["reason"] == "converged" and fin["best_node"] is not None
    assert not env.notes("step_failed")
    # after the stop: no LLM call and no training started
    later = [e for e in env.events() if e["seq"] > stop["seq"]]
    started = {e["data"]["key"] for e in later if e["type"] == "job_submitted" and e["data"].get("purpose") == "train"}
    assert not started
    calls_after = [e for e in later if e["type"] == "llm_call"]
    assert not calls_after, [c["data"].get("role") for c in calls_after]
    env.run.verify()


def test_plain_seeds_the_initial_rules_without_r5_to_r10(tmp_path):
    from rsi import memory as M
    d = plain_env(tmp_path).driver
    d.start()
    ids = sorted(r.id for r in M.active_rules(d.run))
    full = [r.id for r in M.load_initial_rules(FW / "rules" / "initial_rules.md")]
    assert ids == sorted(x for x in full if x not in {f"R{i}" for i in range(5, 11)})
    assert {"R1", "R2", "R3", "R4"} <= set(ids)
    assert d.rules_path() == FW / "plain" / "rules" / "initial_rules.md"
    assert "Loop C" not in d.rules_path().read_text()


def test_plain_answer_stripping():
    s, dropped = PL.strip_answer({"gates": [{"family": "a", "decision": "go", "stage": "x"}], "report": "r",
                                  "summary": "s"})
    assert s == {"gates": [{"family": "a", "decision": "go"}], "report": "r"}
    assert dropped == ["summary", "gates.stage"]
    assert PL.finished_since({"nodes": {}, "jobs": {}}, 0) == 0
