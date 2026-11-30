"""Loop C level-3 self-improvement (rsi.evolve.methods): C0 equivalence, the restricted and sandboxed method runner,
the replay -> shadow -> adopt -> monitor / roll back protocol, replay from the log, and the fixed-C0 arm."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import methods as MT  # noqa: E402
from rsi.evolve import potential as POT  # noqa: E402
from rsi.supervise import sandbox as SB  # noqa: E402
from test_driver import Env, q_by_round  # noqa: E402

TABLE = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61, (3, 0): 0.68, (3, 1): 0.64}
BAD_IMPORT = "import os\ndef run(inputs, params):\n    return [os.getcwd() for _ in inputs]\n"
BAD_OPEN = "def run(inputs, params):\n    return [open('/etc/passwd').read() for _ in inputs]\n"
FLAT = "def run(inputs, params):\n    return [{'mu': 0.0, 'sd': 1.0} for _ in inputs]\n"


def env_done(tmp_path, ticks=2500, **kw):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
              options={"method_sandbox": False}, **kw)
    env.driver.run_forever(max_ticks=ticks)
    return env


def test_c0_sources_match_the_built_in_behaviour(tmp_path):
    env = env_done(tmp_path)
    st, sig = env.state, env.driver.sigma()
    kids = MT._children(st, sig)
    assert kids
    fams = sorted({st["nodes"][k]["family"] for _, k, _ in kids})
    cases = [MT.child_case(st, sig, None, f, st["last_seq"] + 1, kids) for f in fams]
    cases.append(MT.child_case(st, sig, None, None, st["last_seq"] + 1, kids))
    out = MT.run_method(MT.C0_SOURCES["child_gain"], MT.C0_PARAMS["child_gain"], cases)
    native = POT._child_gain_prior(st, sig)
    assert abs(out[-1]["mu"] - native["_all"][0]) < 1e-9 and abs(out[-1]["sd"] - native["_all"][1]) < 1e-9
    for f, o in zip(fams, out):
        assert abs(o["mu"] - native[f][0]) < 1e-9 and abs(o["sd"] - native[f][1]) < 1e-9
    rng = random.Random(3)
    for _ in range(20):
        h = [{"node": f"n{i}", "child": rng.random() < 0.8, "gain": rng.gauss(-0.5, 1.2), "improved": rng.random() < 0.1,
              "fidelity": "full", "family": "f"} for i in range(rng.randint(5, 70))]
        for w in (4, 8, 16):
            assert MT.run_method(MT.C0_SOURCES["plateau"], {"window": w}, [{"history": h}])[0] == MT.plateau_c0(h, w)


def test_method_namespace_is_restricted_and_outputs_are_checked():
    with pytest.raises(MT.MethodError, match="not allowed"):
        MT.run_method(BAD_IMPORT, {}, [{}])
    with pytest.raises(MT.MethodError, match="open"):
        MT.run_method(BAD_OPEN, {}, [{}])
    with pytest.raises(MT.MethodError, match="one output per input"):
        MT.run_method("def run(inputs, params):\n    return []\n", {}, [{}, {}])
    with pytest.raises(MT.MethodError, match="timed out"):
        MT.run_method("def run(inputs, params):\n    while True:\n        pass\n", {}, [{}], timeout=2)
    assert MT.child_losses([{"mu": 0.0, "sd": 0.0}], [1.0]) is None
    assert MT.plateau_loss([999], [{"child": True, "gain": 0.0, "improved": False}]) is None
    assert abs(MT.crps_normal(0.0, 0.0, 1.0) - 0.2337) < 1e-3


@pytest.mark.skipif(not SB.available(), reason="no sandbox engine on this host")
def test_method_runs_inside_the_os_sandbox(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False)
    d = env.driver
    assert d.opts.get("method_sandbox", True)
    assert d._run_method(FLAT, {}, [{}, {}]) == [{"mu": 0.0, "sd": 1.0}] * 2
    with pytest.raises(MT.MethodError):
        d._run_method("import builtins\ndef run(inputs, params):\n    return [1 for _ in inputs]\n", {}, [{}])


def test_every_knowledge_card_parses(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False)
    d = env.driver
    root = Path(d.cfg.framework_root) / "knowledge_cards"
    assert len(d._load_cards()) == len([f for f in root.glob("*.md") if f.name != "README.md"])
    assert len(d._load_library()) == len(list((root / "library").glob("*.md"))) >= 6


def test_protocol_replay_shadow_adopt_and_roll_back(tmp_path, monkeypatch):
    env = env_done(tmp_path)
    d, st = env.driver, env.state
    reg = d.cmethods
    calls = {"better": True}

    def fake_compare(method, new, old, state, spec, sigma, runner, since_seq=None):
        b = calls["better"]
        return {"n": 12, "loss_new": 1.0 if b else 2.0, "loss_old": 2.0 if b else 1.0,
                "diff": -1.0 if b else 1.0, "se": 0.1, "better": b}
    monkeypatch.setattr(MT, "compare", fake_compare)
    monkeypatch.setattr(MT, "child_gain_cases", lambda state, sigma: ([{}] * 12, [0.0] * 12, [], []))
    res = d._apply_manager(50, {"method_change": {"method": "child_gain", "hypothesis": "the prior is biased",
                                                  "card": "forecast_calibration", "code": FLAT}}, gave_up=False)
    assert res["method_change"]["decision"] == "shadow" and reg.m["child_gain"]["pending"]["v"] == 1
    again = d._apply_manager(51, {"method_change": {"method": "child_gain", "hypothesis": "x",
                                                    "card": "forecast_calibration", "code": FLAT}}, gave_up=False)
    assert any("shadow" in r.get("error", "") for r in again["rejected"])
    start = reg.m["child_gain"]["pending"]["start_count"]
    monkeypatch.setattr(MT, "resolved_count", lambda *a, **k: start + MT.SHADOW_CASES)
    reg.step(st, env.task.spec, d.sigma(), st["last_seq"])
    assert reg.m["child_gain"]["active"] == 1 and reg.m["child_gain"]["prev"] == 0
    d._install_method_hooks()
    pri = POT.child_gain_prior(st, d.sigma())
    assert pri["_all"][0] == 0.0 and pri["_all"][1] == 1.0          # the adopted method now drives the potentials
    calls["better"] = False
    monkeypatch.setattr(MT, "resolved_count", lambda *a, **k: start + MT.SHADOW_CASES + MT.MONITOR_CASES)
    reg.step(st, env.task.spec, d.sigma(), st["last_seq"])
    assert reg.m["child_gain"]["active"] == 0
    d._install_method_hooks()
    assert str(d.cfg.run_id) not in POT.PRIOR_HOOKS
    kinds = [n["kind"] for n in env.notes("method_proposed") + env.notes("method_adopted")
             + env.notes("method_rolled_back")]
    assert kinds.count("method_adopted") == 1 and kinds.count("method_rolled_back") == 1
    # the registry is rebuilt from the log by a new process
    d2 = env.restart()
    assert d2.cmethods.summary() == reg.summary()
    env.run.verify()


def test_real_comparison_rejects_worse_and_broken_methods(tmp_path):
    env = env_done(tmp_path)
    d = env.driver
    worse = "def run(inputs, params):\n    return [{'mu': 50.0, 'sd': 0.01} for _ in inputs]\n"
    r = d._apply_manager(60, {"method_change": {"method": "child_gain", "hypothesis": "h", "card": "forecast_calibration",
                                                "code": worse}}, gave_up=False)
    n_cases = len(MT.child_gain_cases(env.state, d.sigma())[0])
    if n_cases < MT.REPLAY_MIN_CASES:   # too few resolved children: refused before any replay, with the reason
        assert any("resolved children" in x.get("error", "") for x in r["rejected"]) and "method_change" not in r
    else:
        assert r["method_change"]["decision"] == "rejected"
    r = d._apply_manager(61, {"method_change": {"method": "plateau", "hypothesis": "h", "card": "cusum_change_detection",
                                                "code": BAD_IMPORT}}, gave_up=False)
    assert r.get("method_change", {}).get("decision") == "rejected", r
    assert "not allowed" in env.notes("method_rejected")[-1]["reason"]
    # one candidate per method every method_review_every manager calls
    sp = d._method_spacing()
    r = d._apply_manager(61 + sp - 1, {"method_change": {"method": "plateau", "hypothesis": "h", "code": FLAT}},
                         gave_up=False)
    assert any(f"from manager call {61 + sp}" in x.get("error", "") for x in r["rejected"])
    r = d._apply_manager(61 + sp, {"method_change": {"method": "plateau", "hypothesis": "h", "card": "no_such_card",
                                                     "code": FLAT}}, gave_up=False)
    assert any("unknown card" in x.get("error", "") for x in r["rejected"])
    # cards are starting points, not a requirement: a method of the manager's own, or a combination, is evaluated
    r = d._apply_manager(61 + sp, {"method_change": {"method": "plateau", "hypothesis": "h", "code": FLAT,
                                                     "source": "own derivation from the run's alarm history"}},
                         gave_up=False)
    assert "method_change" in r and env.notes("method_proposed")[-1]["source"].startswith("own derivation")
    r = d._apply_manager(60 + 2 * sp, {"method_change": {"method": "child_gain", "hypothesis": "h", "code": worse,
                                                         "cards": ["forecast_calibration", "empirical_bayes_shrinkage"]}},
                         gave_up=False)
    if n_cases >= MT.REPLAY_MIN_CASES:
        assert env.notes("method_proposed")[-1]["card"] == "forecast_calibration, empirical_bayes_shrinkage"
    assert d.cmethods.m["child_gain"]["active"] == 0 and d.cmethods.m["plateau"]["active"] == 0


def test_fixed_c0_arm_refuses_method_changes_and_keeps_parameter_edits(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
              options={"method_sandbox": False}, policy_over={})
    d = env.driver
    d.policy["pacer"] = dict(d.policy["pacer"], self_modify=False)
    d.start()
    r = d._apply_manager(70, {"method_change": {"method": "plateau", "hypothesis": "h", "card": "sequential_testing",
                                                "code": FLAT},
                              "param_changes": [{"path": "pacer.explore_frac", "value": 0.3,
                                                 "card": "portfolio_stage_gate", "reason": "x"}]}, gave_up=False)
    assert any("keeps C0 fixed" in x.get("error", "") for x in r["rejected"])
    assert r["params"] == ["pacer.explore_frac"]           # level 2 stays (only level 3 is ablated)
    d.policy["pacer"] = dict(d.policy["pacer"], param_edits=False)
    r = d._apply_manager(71, {"param_changes": [{"path": "pacer.explore_frac", "value": 0.4,
                                                 "card": "portfolio_stage_gate", "reason": "x"}]}, gave_up=False)
    assert not r["params"] and d.policy["pacer"]["explore_frac"] == 0.3
    assert "keeps C0 fixed" in d._methods_text(False)


def test_dossier_shows_methods_and_asks_for_a_review_with_the_library(tmp_path, monkeypatch):
    env = env_done(tmp_path)
    d = env.driver
    assert MT._children(env.state, d.sigma())
    monkeypatch.setattr(MT, "REPLAY_MIN_CASES", 1)
    assert d._method_review_due(100) and not d._method_review_due(3)
    text = d._methods_text(True)
    assert "Method review is due" in text and "cusum_change_detection" in text and "def run" in text
    assert "diagnostics" in text
    short = d._methods_text(False)
    assert "Knowledge library" not in short and "Library cards" in short


def test_end_to_end_manager_rewrites_a_method_through_replay_and_shadow(tmp_path, monkeypatch):
    """The scripted manager proposes a wider-spread child_gain method when a review is due; the run carries it
    through replay and shadow on real newly resolved cases (no monkeypatched comparison)."""
    import json
    import re
    monkeypatch.setattr(MT, "REPLAY_MIN_CASES", 3)
    monkeypatch.setattr(MT, "SHADOW_CASES", 3)
    wide = MT.C0_SOURCES["child_gain"].replace('out.append({"mu": g, "sd": max(sd, 1e-3)})',
                                               'out.append({"mu": g, "sd": max(2.0 * sd, 1e-3)})')
    asked = []

    def manager(req):
        txt = DR.manager_fn(req)
        if "Method review is due" in req.prompt and not asked:
            asked.append(1)
            obj = json.loads(re.search(r"```json\n(.*)\n```", txt, re.S).group(1))
            obj["method_change"] = {"method": "child_gain", "hypothesis": "intervals too narrow: coverage below 0.8",
                                    "card": "forecast_calibration", "code": wide}
            return DR.reply(obj)
        return txt
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"manager": manager}),
              legacy_policy=False, options={"method_sandbox": False},
              policy_over={"pacer": {**yaml_policy()["pacer"], "method_review_every": 2}})
    env.driver.run_forever(max_ticks=3000)
    prop = env.notes("method_proposed")
    assert asked and prop and prop[0]["method"] == "child_gain" and prop[0]["card"] == "forecast_calibration"
    ev = env.notes("method_evaluated")
    assert ev and ev[0]["stage"] == "replay" and ev[0]["n"] >= 3
    if ev[0]["decision"] == "shadow":
        later = [e for e in ev if e["stage"] == "shadow"]
        assert later and later[0]["decision"] in ("adopted", "rejected")
    env.run.verify()
    before = env.driver.cmethods.summary()
    print("method events:", [(e["stage"], e["decision"], e.get("loss_new"), e.get("loss_old"), e.get("n")) for e in ev])
    assert env.restart().cmethods.summary() == before


def yaml_policy():
    import yaml
    return yaml.safe_load(open(Path(__file__).resolve().parents[2] / "framework" / "policy.yaml"))


def test_manager_schema_takes_a_method_change_as_the_prompt_asks():
    """dowser-A2m2: the schema still required the pre-level-3 field "card"; a Sonnet manager that wrote the prompt's
    {method, hypothesis, code, params, cards, source} lost the whole decision call to a SchemaError."""
    from rsi.llm.base import validate_schema
    from rsi.llm.roles import DEFAULT_ROLES
    schema = DEFAULT_ROLES["manager"].output_schema
    mc = {"method": "plateau", "hypothesis": "h", "code": "def run(inputs, params):\n    return {}", "params": {},
          "cards": ["sequential_testing"], "source": "own"}
    base = {"summary": "s", "gates": []}
    assert validate_schema({**base, "method_change": mc}, schema) == []
    assert validate_schema({**base, "method_change": {"method": "plateau", "code": "x"}}, schema)  # hypothesis needed
