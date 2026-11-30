from rsi.evolve.slots import SLOTS


def test_early_stop_keeps_without_control():
    assert SLOTS["early_stop"]({"curve": [[1, 0.1]] * 5, "control": None, "sigma": 0.01, "schedule_steps": 10},
                               {})["action"] == "keep"


def test_early_stop_kills_far_below_control():
    v = {"curve": [[100, .5], [200, .5], [300, .5]], "control": [[100, .6], [300, .6]], "sigma": .01,
         "schedule_steps": 1000}
    assert SLOTS["early_stop"](v, {"rungs": [.25], "kill_margin_sigma": 1, "min_points": 3})["action"] == "stop"


def test_early_stop_respects_lower_is_better():
    v = {"curve": [[100, .5], [200, .5], [300, .5]], "control": [[300, .6]], "sigma": .01, "schedule_steps": 1000,
         "higher_is_better": False}
    assert SLOTS["early_stop"](v, {"rungs": [.25], "min_points": 3})["action"] == "keep"


def test_promote_close_call_gets_seed_then_decides():
    p = {"close_call_sigma": 1.0, "max_extra_seeds": 1}
    assert SLOTS["promote"]({"values": [.6], "incumbent": .605, "sigma": .01}, p)["action"] == "extra_seed"
    assert SLOTS["promote"]({"values": [.6], "incumbent": .605, "sigma": .01, "extra_seeds_used": 1},
                            p)["action"] == "reject"
    assert SLOTS["promote"]({"values": [.63], "incumbent": .605, "sigma": .01}, p)["action"] == "accept"


def test_allocate_first_stage_opens_new_families():
    out = SLOTS["allocate"]({"phase": "architecture", "first_stage": True, "slots_needed": 4, "families": {}},
                            {"min_open_families": 5})
    assert out["requests"] == [{"family": None, "count": 4}]


def test_allocate_scouts_then_option_value_and_skips_gated():
    fams = {"a": {"n": 3, "stage": "develop", "gate": "go", "option_value": 3.0},
            "b": {"n": 1, "stage": "scout", "gate": None, "option_value": None},
            "c": {"n": 4, "stage": "develop", "gate": "go", "option_value": 1.0},
            "d": {"n": 2, "stage": "scout", "gate": "hold", "option_value": 9.0},
            "e": {"n": 2, "stage": "closed", "gate": "kill", "option_value": 9.0}}
    out = SLOTS["allocate"]({"phase": "architecture", "first_stage": False, "slots_needed": 5, "families": fams},
                            {"scout_quota": 2, "explore_frac": 0.2})
    req = {r["family"]: r["count"] for r in out["requests"]}
    assert req == {None: 1, "b": 1, "a": 2, "c": 1}          # explore 1, scout b to its quota, rest 3:1 by value


def test_phase_switch_backstop_plateau_and_stay():
    phases = [{"name": "architecture", "budget_end": .8}, {"name": "inference", "budget_end": .9},
              {"name": "ensemble"}]
    sw = SLOTS["phase_switch"]
    base = {"phases": phases, "budget_gpu_h": 100, "gpu_h": 10, "rounds_since_improvement": 0, "stay_at": None}
    assert sw({**base, "phase": None}, {})["next_phase"] == "architecture"
    d = sw({**base, "phase": "architecture", "gpu_h": 81}, {})
    assert d["next_phase"] == "inference" and not d["needs_confirm"]
    d = sw({**base, "phase": "architecture", "rounds_since_improvement": 3}, {"stall_rounds": 3})
    assert d["next_phase"] == "inference" and d["needs_confirm"]
    # after a 'stay' at 3, the question comes back only after 3 more stalled candidates
    assert not sw({**base, "phase": "architecture", "rounds_since_improvement": 5, "stay_at": 3},
                  {"stall_rounds": 3})["needs_confirm"]
    assert sw({**base, "phase": "architecture", "rounds_since_improvement": 6, "stay_at": 3},
              {"stall_rounds": 3})["needs_confirm"]
    d = sw({**base, "phase": "ensemble", "rounds_since_improvement": 4}, {"stall_rounds": 3})
    assert d["next_phase"] is None and d["needs_confirm"]     # last stage: the stop question


