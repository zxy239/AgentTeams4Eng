import json
import shutil

import pytest

from rsi.core.run import Run
from rsi.memory import (Card, MemoryValidationError, Notebook, Rule, all_latest, append_notes, audit_memory,
                        build_baseline_context, build_card_numbers, build_context, build_family_numbers,
                        cards_for_family, context_tokens_by_role, current_notes, duplicate_idea_rate, history,
                        latest, make_card, make_family_summary, make_notebook, make_rule, memory_size_over_time,
                        parse_rules_markdown, process_metrics, rank_cards, rebuild_views, recent_cards,
                        repeat_failure_rate, seed_rules, stale_cards, store_context, truncate_oldest, validate_card,
                        validate_family_summary, validate_notebook, validate_rule, write_card,
                        write_family_summary, write_notebook, write_rule)
from rsi.memory import load_initial_rules
from rsi.memory.numcheck import check_prose, extract_numbers

RULES_MD = """# Initial rules

Preamble text is ignored.

## R1: Dry-run before training
Rule: Every candidate must pass a dry-run
  before any training job.
Why: Crashes waste GPU hours.
How to apply: Submit a short job first; train only if it passes.
Scope: global

## R2: Cheap first
Rule: Prefer cheap variants in the breadth phase.
Scope: proto, aug
Confidence: medium
"""


# -- synthetic run ---------------------------------------------------------------------------------------------------
def _node(run, nid, fam, hyp, parents=(), kind="proposal", config=None, fidelity="full"):
    run.emit("node_created", {"node_id": nid, "family": fam, "kind": kind, "hypothesis": hyp,
                              "parents": list(parents), "config": config or {}, "seeds": [0, 1],
                              "fidelity": fidelity, "created_by": "researcher"})


def _train(run, nid, vals, *, gpu=1.0, steps=(1000, 2000), status="done", infer=0.05, fail=False):
    for seed, v in enumerate(vals):
        key = f"{nid}:s{seed}"
        run.emit("job_submitted", {"key": key, "node_id": nid, "backend": "fake", "job_id": key,
                                   "purpose": "train", "seed": seed})
        run.emit("job_state", {"key": key, "state": "RUNNING", "gpu_type": "a100"})
        if fail:
            run.emit("job_state", {"key": key, "state": "FAILED", "exit_code": 1})
        else:
            for i, st in enumerate(steps):
                run.emit("metric", {"job_key": key, "node_id": nid, "step": st, "split": "sel", "metric": "miou",
                                    "value": round(v - 0.01 * (len(steps) - 1 - i), 6), "offset": i})
            run.emit("job_state", {"key": key, "state": "COMPLETED"})
            run.emit("score", {"node_id": nid, "split": "sel", "metric": "miou", "value": v, "seed": seed,
                               "job_key": key})
        run.emit("budget_charged", {"job_key": key, "gpu_h": gpu, "gpu_h_a100eq": gpu, "gpu_type": "a100"})
    if infer and not fail:
        run.emit("cost_measured", {"node_id": nid, "infer_s_per_img": infer, "device": "a100"})
    run.emit("node_status", {"node_id": nid, "status": status})


def build_tree(path, arm="ours"):
    run = Run(path)
    run.emit("run_started", {"run_id": "r1", "arm": arm, "task": "toy", "primary_metric": "sel/miou",
                             "budget": {"gpu_h_a100eq": 200}})
    run.emit("phase_changed", {"phase": "breadth"})
    _node(run, "n0001", "base", "UNet baseline with ResNet-50 encoder", kind="seed")
    _train(run, "n0001", [0.60, 0.62])
    _node(run, "n0002", "proto", "prototype matching head with cosine similarity", ["n0001"],
          config={"lr": 1e-4, "tags": ["proto-head", "cosine"]})
    _train(run, "n0002", [0.65, 0.66], infer=0.06)
    _node(run, "n0003", "proto", "prototype matching head with euclidean distance", ["n0001"],
          config={"tags": ["proto-head", "euclid"]})
    _train(run, "n0003", [0.58, 0.59])
    _node(run, "n0004", "aug", "strong colour jitter augmentation", ["n0001"], config={"tags": ["jitter"]})
    _train(run, "n0004", [0.0], fail=True, status="failed")
    _node(run, "n0005", "proto", "prototype head with learned temperature", ["n0002"])
    _train(run, "n0005", [0.659], status="killed", steps=(1000,))
    return run


def _cards(run):
    st = run.state
    write_card(run, make_card(st, "n0002", verdict="improved",
                              change_summary="Replaced the linear head with a cosine prototype-matching head "
                                             "(lr 1e-4).",
                              lesson="Cosine prototypes lifted sel mIoU to 0.66 (+0.04 over the parent, 6.5% "
                                     "relative) at 0.06 s/img; both 2 seeds agree."))
    write_card(run, make_card(st, "n0003", verdict="worse", change_summary="Euclidean distance prototypes.",
                              lesson="Euclidean distance hurt: best 0.59, 0.03 below the parent."))
    write_card(run, make_card(st, "n0004", verdict="failed", change_summary="Strong colour jitter.",
                              lesson="The job crashed before any evaluation; no score recorded."))
    write_card(run, make_card(st, "n0005", verdict="no_gain", change_summary="Learned temperature on top of n0002.",
                              lesson="Early-stopped at step 1000 with 0.659, no gain over the parent."))


def full_memory(path, arm="ours"):
    run = build_tree(path, arm)
    _cards(run)
    seed_rules(run, parse_rules_markdown(RULES_MD))
    write_rule(run, make_rule(run.state, "S1", "In proto, cosine similarity beat euclidean distance (0.66 vs 0.59).",
                              scope=["proto"], evidence=["n0002", "n0003"], confidence="medium"))
    st = run.state
    write_family_summary(run, make_family_summary(st, "proto", status="promising",
                                                  summary="Cosine head is best at 0.66; euclidean fell to 0.59."))
    write_family_summary(run, make_family_summary(st, "aug", status="open", summary="Colour jitter crashed once."))
    write_notebook(run, make_notebook(st, plan="Exploit the proto family; best so far 0.66 from n0002.",
                                      open_questions=["Does a learned temperature help with more steps?"],
                                      decisions=["Keep aug open until the crash is understood."]))
    return run


# -- numbers ---------------------------------------------------------------------------------------------------------
def test_extract_numbers_skips_identifiers():
    toks = [p.token for p in extract_numbers("n0003 ResNet-50 ViT-B/16 SAM2 3x3 512px got 0.66, 62.3% and 1,000 "
                                             "steps, lr 1e-4, 2x faster, 10k iters")]
    assert toks == ["0.66", "62.3%", "1,000", "1e-4", "2x", "10k"]
    assert check_prose("1,000 steps", [1000.0], field="f", small_int_max=10) == []
    assert check_prose("10k iters", [10000.0], field="f", small_int_max=10) == []
    assert check_prose("62% of 0.623", [0.623], field="f", small_int_max=10) == []
    assert check_prose("got 0.7", [0.623], field="f", small_int_max=10)


def test_build_card_numbers(tmp_path):
    run = build_tree(tmp_path)
    n = build_card_numbers(run.state, "n0002")
    s = n["scores"]["sel/miou"]
    assert (s["best"], s["best_seed"], s["by_seed"], s["n_seeds"]) == (0.66, "1", {"0": 0.65, "1": 0.66}, 2)
    assert s["mean"] == 0.655 and s["std"] == pytest.approx(0.007071, abs=1e-6)
    assert (s["parent_best"], s["delta"], s["gain"]) == (0.62, 0.04, 0.04)
    assert n["gpu_h_a100eq"] == 2.0 and n["infer_s_per_img"] == 0.06 and n["n_jobs"] == 2
    assert n["jobs_by_state"] == {"COMPLETED": 2} and n["max_step"] == 2000 and n["fidelity"] == "full"
    assert n["primary"] == "sel/miou" and n["status"] == "done" and not n["early_stopped"]
    k = build_card_numbers(run.state, "n0005")
    assert k["early_stopped"] and k["scores"]["sel/miou"]["std"] is None
    f = build_card_numbers(run.state, "n0004")
    assert f["scores"] == {} and f["jobs_by_state"] == {"FAILED": 1} and f["gpu_h_a100eq"] == 1.0
    assert build_card_numbers(run.state, "n0002") == n  # deterministic


# -- cards -----------------------------------------------------------------------------------------------------------
def test_card_accept_and_store(tmp_path):
    run = build_tree(tmp_path)
    _cards(run)
    c = latest(run, "card", "card-n0002")
    assert c.verdict == "improved" and c.numbers == build_card_numbers(run.state, "n0002")
    assert run.state["nodes"]["n0002"]["card_id"] == "card-n0002"
    assert [x.node_id for x in cards_for_family(run, "proto")] == ["n0002", "n0003", "n0005"]
    assert [x.node_id for x in recent_cards(run, 2)] == ["n0005", "n0004"]
    assert audit_memory(run) == []
    run.verify()


def test_card_rejects_fabricated_number(tmp_path):
    run = build_tree(tmp_path)
    c = make_card(run.state, "n0002", verdict="improved", change_summary="Cosine head.",
                  lesson="Reached 0.71 sel mIoU.")
    reasons = validate_card(c, run.state)
    assert any("'0.71'" in r for r in reasons)
    with pytest.raises(MemoryValidationError):
        write_card(run, c)
    assert run.state["memory"]["card"] == {}


def test_card_rejects_wrong_verdict(tmp_path):
    run = build_tree(tmp_path)
    st = run.state
    bad = [("n0003", "improved"), ("n0002", "worse"), ("n0002", "failed"), ("n0004", "inconclusive"),
           ("n0005", "improved")]
    for nid, verdict in bad:
        c = make_card(st, nid, verdict=verdict, change_summary="x", lesson="y")
        assert any("verdict" in r for r in validate_card(c, st)), (nid, verdict)
    assert validate_card(make_card(st, "n0003", verdict="no_gain", change_summary="x", lesson="y"), st) == []
    assert validate_card(make_card(st, "n0002", verdict="inconclusive", change_summary="x", lesson="y"), st) == []
    root = make_card(st, "n0001", verdict="improved", change_summary="x", lesson="y")  # no parent -> no delta
    assert any("inconclusive" in r for r in validate_card(root, st))


def test_card_reference_v2_same_fidelity_means_and_noise(tmp_path):
    """v2 (recorded by new runs): gain = seed mean vs the best same-fidelity parent's mean, tolerance >= the standard
    error of the difference; a parent at another fidelity gives no numeric verdict check. Runs without the key keep
    v1 (best seed vs any parent's best seed), so their cards do not turn stale."""
    def tree(path, memory):
        run = Run(path)
        run.emit("run_started", {"run_id": "r", "arm": "ours", "task": "toy", "primary_metric": "sel/miou",
                                 "budget": {"gpu_h_a100eq": 200}, **({"memory": memory} if memory else {})})
        run.emit("phase_changed", {"phase": "breadth"})
        _node(run, "n0001", "base", "baseline", kind="seed", fidelity="low")
        _train(run, "n0001", [0.60, 0.61])
        _node(run, "n0002", "proto", "same code at full", ["n0001"])
        _train(run, "n0002", [0.62, 0.70, 0.62, 0.70])           # mean 0.66, best 0.70
        _node(run, "n0003", "proto", "child of n0002", ["n0002", "n0001"])
        _train(run, "n0003", [0.64, 0.74])                        # mean 0.69 (+0.03, se ~0.05), best 0.74
        return run
    st = tree(tmp_path / "v2", {"card_reference": "v2"}).state
    s2 = build_card_numbers(st, "n0002")["scores"]["sel/miou"]
    assert s2["parent_best"] is None and s2["gain"] is None              # only a low-fidelity parent
    for v in ("improved", "no_gain", "worse"):
        assert validate_card(make_card(st, "n0002", verdict=v, change_summary="x", lesson="y"), st) == []
    s3 = build_card_numbers(st, "n0003")["scores"]["sel/miou"]
    assert s3["parent_best"] == 0.66 and abs(s3["gain"] - 0.03) < 1e-9 and s3["diff_se"] > 0.03
    assert validate_card(make_card(st, "n0003", verdict="no_gain", change_summary="x", lesson="y"), st) == []
    assert any("verdict" in r for r in validate_card(make_card(st, "n0003", verdict="improved",
                                                               change_summary="x", lesson="y"), st))
    st1 = tree(tmp_path / "v1", None).state                              # legacy: best vs best, any fidelity
    s1 = build_card_numbers(st1, "n0002")["scores"]["sel/miou"]
    assert s1["parent_best"] == 0.61 and "diff_se" not in s1
    assert any("verdict" in r for r in validate_card(make_card(st1, "n0002", verdict="no_gain",
                                                               change_summary="x", lesson="y"), st1))


def test_card_rejects_tampered_numbers_length_and_unfinished(tmp_path):
    run = build_tree(tmp_path)
    st = run.state
    c = make_card(st, "n0002", verdict="improved", change_summary="x", lesson="y")
    c.numbers["scores"]["sel/miou"]["best"] = 0.7
    assert any("numbers differ" in r for r in validate_card(c, st))
    long = make_card(st, "n0002", verdict="improved", change_summary="word " * 200, lesson="word " * 100)
    assert any("too long" in r for r in validate_card(long, st))
    _node(run, "n0009", "proto", "unfinished idea", ["n0002"])
    c = Card(id="card-n0009", node_id="n0009", family="proto", hypothesis="unfinished idea", change_summary="x",
             verdict="inconclusive", lesson="y", numbers=build_card_numbers(run.state, "n0009"))
    assert any("not finished" in r for r in validate_card(c, run.state))
    c.hypothesis = "something else"
    assert any("verbatim" in r for r in validate_card(c, run.state))


def test_card_supersede_chain_and_idempotency(tmp_path):
    run = build_tree(tmp_path)
    v1 = make_card(run.state, "n0003", verdict="worse", change_summary="Euclidean.", lesson="Worse than parent.")
    sha1 = write_card(run, v1)
    n_events = run.log.last_seq
    assert write_card(run, v1) == sha1 and run.log.last_seq == n_events  # retry: no duplicate event
    v2 = make_card(run.state, "n0003", verdict="no_gain", change_summary="Euclidean.", lesson="No gain.")
    assert (v2.version, v2.supersedes) == (2, sha1)
    write_card(run, v2)
    assert [c.lesson for c in history(run, "card", "card-n0003")] == ["Worse than parent.", "No gain."]
    assert latest(run, "card", "card-n0003").version == 2
    stale = make_card(run.state, "n0003", verdict="worse", change_summary="x", lesson="y")
    stale.version, stale.supersedes = 2, sha1  # concurrent writer based on v1
    assert any("expected 3" in r for r in validate_card(stale, run.state))
    assert audit_memory(run) == []


def test_stale_card_detected(tmp_path):
    run = build_tree(tmp_path)
    _cards(run)
    assert stale_cards(run) == []
    run.emit("score", {"node_id": "n0002", "split": "sel", "metric": "miou", "value": 0.67, "seed": 2})
    assert stale_cards(run) == ["card-n0002", "card-n0005"]  # n0005's parent best changed too
    assert audit_memory(run) == []  # cards were valid when written


def test_audit_catches_unvalidated_write(tmp_path):
    run = build_tree(tmp_path)
    c = make_card(run.state, "n0002", verdict="improved", change_summary="x", lesson="Reached 0.9.")
    sha = run.artifacts.put_json(c.to_payload())
    run.emit("memory_written", {"kind": "card", "id": c.id, "sha": sha, "supersedes": None, "node_id": "n0002"})
    probs = audit_memory(run)
    assert probs and any("'0.9'" in p for p in probs)


# -- rules -----------------------------------------------------------------------------------------------------------
def test_parse_initial_rules(tmp_path):
    p = tmp_path / "initial_rules.md"
    p.write_text(RULES_MD)
    rules = load_initial_rules(p)
    assert [r.id for r in rules] == ["R1", "R2"]
    r1, r2 = rules
    assert r1.title == "Dry-run before training" and r1.text == "Every candidate must pass a dry-run\nbefore any " \
                                                                 "training job."
    assert r1.why == "Crashes waste GPU hours." and r1.how_to_apply.startswith("Submit a short job")
    assert r1.scope == ["global"] and r1.confidence == "high" and r1.source == "initial"
    assert r2.scope == ["aug", "proto"] and r2.confidence == "medium" and r2.why == ""
    for bad in ["## R1: a\nWhy: no rule field\n", "## R1: a\nRule: x\n## R1: b\nRule: y\n",
                "## R1: a\nstray text\nRule: x\n", "no sections at all", "## R1: a\nRule: x\nConfidence: huge\n"]:
        with pytest.raises(ValueError):
            parse_rules_markdown(bad)


def test_rule_validation(tmp_path):
    run = build_tree(tmp_path)
    st = run.state
    ok = make_rule(st, "S1", "In proto, cosine beat euclidean (0.66 vs 0.59).", scope=["proto"],
                   evidence=["n0002", "n0003"])
    assert validate_rule(ok, st) == []
    assert any("not in state" in r for r in validate_rule(
        make_rule(st, "S1", "x", scope=["proto"], evidence=["n0099"]), st))
    assert any("at least one evidence" in r for r in validate_rule(make_rule(st, "S1", "x", scope=["proto"]), st))
    assert any("does not match" in r for r in validate_rule(
        make_rule(st, "S1", "Cosine reached 0.71.", scope=["proto"], evidence=["n0002"]), st))
    assert any("task-specific constants" in r for r in validate_rule(
        make_rule(st, "S2", "Stop families below 0.6.", scope="global", evidence=["n0003"]), st))
    assert validate_rule(make_rule(st, "S2", "Stop a family after 3 failures.", scope="global",
                                   evidence=["n0003"]), st) == []
    assert validate_rule(make_rule(st, "H1", "Use 1e-4 learning rate.", source="human"), st) == []
    write_rule(run, ok)
    dup = make_rule(st, "S1", "Another rule with the same id.", scope=["proto"], evidence=["n0002"])
    dup.version, dup.supersedes = 1, None
    assert any("expected 2" in r for r in validate_rule(dup, run.state))
    retire = make_rule(run.state, "S1", ok.text, scope=["proto"], evidence=ok.evidence, active=False)
    write_rule(run, retire)
    assert [r.active for r in history(run, "rule", "S1")] == [True, False]


def test_seed_rules_idempotent(tmp_path):
    run = build_tree(tmp_path)
    rules = parse_rules_markdown(RULES_MD)
    seed_rules(run, rules)
    n = run.log.last_seq
    seed_rules(run, parse_rules_markdown(RULES_MD))
    assert run.log.last_seq == n
    changed = parse_rules_markdown(RULES_MD.replace("Prefer cheap", "Always prefer cheap"))
    seed_rules(run, changed)
    assert [r.version for r in all_latest(run, "rule")] == [1, 2]


# -- families / notebook / notes -------------------------------------------------------------------------------------
def test_family_summary(tmp_path):
    run = full_memory(tmp_path)
    st = run.state
    fs = latest(run, "family", "proto")
    assert (fs.best_node, fs.n_nodes, fs.n_done, fs.n_killed, fs.best_score) == ("n0002", 3, 2, 1, 0.66)
    assert build_family_numbers(st, "aug")["n_failed"] == 1
    bad = make_family_summary(st, "proto", summary="ok", status="open")
    bad.n_nodes = 5
    assert any("numeric fields" in r for r in validate_family_summary(bad, st))
    fab = make_family_summary(st, "proto", summary="Best is 0.75.", status="open")
    assert any("'0.75'" in r for r in validate_family_summary(fab, st))
    assert any("status" in r for r in validate_family_summary(
        make_family_summary(st, "proto", summary="ok", status="dead"), st))
    assert validate_family_summary(make_family_summary(st, "nope", summary="ok", status="open"), st)


def test_notebook(tmp_path):
    run = full_memory(tmp_path)
    st = run.state
    nb = latest(run, "notebook", "notebook")
    assert nb.phase == "breadth" and nb.version == 1
    wrong = make_notebook(st, plan="x")
    wrong.phase = "final"
    assert any("phase" in r for r in validate_notebook(wrong, st))
    assert any("too long" in r for r in validate_notebook(make_notebook(st, plan="word " * 1000), st))
    assert any("'0.93'" in r for r in validate_notebook(make_notebook(st, plan="Target 0.93."), st))
    # a number the roles were given in the task brief (the human reference) is citable (dowser-A2r3: the notebook
    # was rejected 9 times in a row for citing the reference's 2.63 s/img)
    assert validate_notebook(make_notebook(st, plan="Target 0.93."), st, [0.93]) == []
    assert any("items" in r for r in validate_notebook(make_notebook(st, plan="x", open_questions=["q"] * 20), st))
    assert validate_notebook(Notebook(phase="breadth", plan="x", open_questions=[""], version=2,
                                      supersedes=st["memory"]["notebook"]["notebook"][0]["sha"]), st)


def test_notes_append_and_truncate(tmp_path):
    run = build_tree(tmp_path, arm="baseline")
    append_notes(run, "round 1: tried cosine head, it helped.", token_cap=20)
    append_notes(run, "round 2: euclidean head was worse.", token_cap=20)
    append_notes(run, "round 3: colour jitter crashed the job.", token_cap=20)
    text = current_notes(run)
    assert "round 3" in text and "round 1" not in text  # oldest dropped first
    vs = run.state["memory"]["notes"]["notes"]
    assert len(vs) == 3 and vs[1]["supersedes"] == vs[0]["sha"] and vs[2]["supersedes"] == vs[1]["sha"]
    assert truncate_oldest("a " * 100, 13).split() == ["a"] * 10
    with pytest.raises(ValueError):
        append_notes(run, "  ")
    assert audit_memory(run) == []


# -- context ---------------------------------------------------------------------------------------------------------
def test_context_content_and_determinism(tmp_path):
    run = full_memory(tmp_path)
    _node(run, "n0006", "proto", "prototype matching head with euclidean distance metric", ["n0001"])
    a = build_context(run, "researcher", node_id="n0006", token_budget=100000, k_cards=3)
    b = build_context(run, "researcher", node_id="n0006", token_budget=100000, k_cards=3)
    assert a.text == b.text and a.refs == b.refs and not a.dropped and not a.over_budget
    for s in ("## Notebook", "## Rules", "**R1**", "**S1**", "**R2**", "Family proto", "card-n0003",
              "## Experiment tree", "tree.md (every node)", "Focus node n0006"):
        assert s in a.text, s
    assert "card-n0004" not in a.text  # k_cards=3; aug card ranks last
    assert [r["id"] for r in a.refs if r["kind"] == "card"][0] == "card-n0003"  # sibling + similar + same family
    assert {"kind": "notebook", "id": "notebook", "version": 1,
            "sha": run.state["memory"]["notebook"]["notebook"][0]["sha"]} in a.refs
    run.snapshot()
    for again in (Run(tmp_path), Run(tmp_path, use_snapshot=False)):
        assert build_context(again, "researcher", node_id="n0006", token_budget=100000, k_cards=3).text == a.text
    sha = store_context(run, a, "researcher-n0006")
    assert run.artifacts.get_json(sha)["text"] == a.text
    assert (tmp_path / "contexts" / "researcher-n0006.md").read_text() == a.text


def test_context_scoped_rules(tmp_path):
    run = full_memory(tmp_path)
    t = build_context(run, "developer", family="aug", token_budget=100000).text
    assert "**R1**" in t and "**R2**" in t and "**S1**" not in t  # S1 is scoped to proto only
    t = build_context(run, "strategist", token_budget=100000).text
    assert "**S1**" in t


def test_context_budget_drop_order(tmp_path):
    run = full_memory(tmp_path)
    full = build_context(run, "researcher", family="proto", token_budget=100000, k_cards=8)
    ranking = [c.id for _, c in rank_cards(run, node_id=None, family="proto")]
    card_refs = [r["id"] for r in full.refs if r["kind"] == "card"]
    assert card_refs == ranking
    first_rows = {"n0001", "n0002", "n0004"}  # best row of each family (kept with its family header)
    saw_drop = False
    for budget in range(full.est_tokens, 0, -5):
        p = build_context(run, "researcher", family="proto", token_budget=budget, k_cards=8)
        kept = {(r["kind"], r["id"]) for r in p.refs}
        dropped = {(r["kind"], r["id"]) for r in p.dropped}
        saw_drop |= bool(dropped)
        kept_cards = [r["id"] for r in p.refs if r["kind"] == "card"]
        assert kept_cards == ranking[:len(kept_cards)]  # lowest-ranked cards go first
        if any(k == "card" for k, _ in dropped):
            assert not any(k == "node" and i not in first_rows for k, i in kept)
        if any(k == "card" for k, _ in dropped):
            assert ("family", "aug") not in kept  # other-family one-liners go before any card
        if any(k == "node" and i in first_rows for k, i in dropped):
            assert not kept_cards  # compact facts outlive card prose
        if any(k == "rule" for k, _ in dropped):
            assert not kept_cards and not any(k == "node" for k, _ in kept)
        assert "## Notebook" in p.text and "## Rules" in p.text and "tree.md (every node)" in p.text
        assert ("notebook", "notebook") in kept
        assert p.over_budget == (p.est_tokens > budget)
        if dropped:
            assert "Omitted for the token budget" in p.text
    assert saw_drop
    tiny = build_context(run, "researcher", family="proto", token_budget=1, k_cards=8)
    assert tiny.over_budget and [r["kind"] for r in tiny.refs] == ["notebook"]


def test_baseline_context(tmp_path):
    ours = full_memory(tmp_path / "ours")
    base = build_tree(tmp_path / "base", arm="baseline")
    append_notes(base, "round 1: cosine head helped; euclidean was worse.")
    p = build_baseline_context(base, "researcher", token_budget=100000)
    assert "## Notes" in p.text and "cosine head helped" in p.text and "## Experiment tree" in p.text
    assert "## Rules" not in p.text and "card-" not in p.text
    q = build_context(ours, "researcher", token_budget=100000)
    assert p.sections["tree"] == q.sections["tree"]  # same raw facts for both arms
    assert p.refs[0]["kind"] == "notes"
    assert build_baseline_context(Run(tmp_path / "base", use_snapshot=False), "researcher",
                                  token_budget=100000).text == p.text


# -- views -----------------------------------------------------------------------------------------------------------
def test_views_regenerate_identically(tmp_path):
    run = full_memory(tmp_path)
    append_notes(run, "a note")
    paths = rebuild_views(run)
    out = tmp_path / "memory"
    assert {"cards/card-n0002.md", "rules.md", "families.md", "notebook.md", "notes.md", "tree.md"} <= set(paths)
    before = {p: (out / p).read_text() for p in paths}
    assert "0.66" in before["cards/card-n0002.md"] and "Generated view" in before["rules.md"]
    (out / "cards" / "card-n9999.md").write_text("orphan")
    (out / "rules.md").write_text("hand edit")
    rebuild_views(run)
    assert not (out / "cards" / "card-n9999.md").exists()
    assert (out / "rules.md").read_text() == before["rules.md"]
    shutil.rmtree(out)
    rebuild_views(Run(tmp_path, use_snapshot=False))
    assert {p: (out / p).read_text() for p in paths} == before


# -- metrics ---------------------------------------------------------------------------------------------------------
def test_process_metrics(tmp_path):
    run = full_memory(tmp_path)
    _node(run, "n0006", "proto", "prototype matching head with euclidean distance metric", ["n0001"])
    _node(run, "n0007", "aug", "colour jitter with stronger hue shifts", ["n0001"], config={"tags": ["jitter"]})
    _node(run, "n0008", "proto", "prototype matching head with cosine similarity and dropout", ["n0002"])
    rf = repeat_failure_rate(run.state)
    assert rf["n_proposals"] == 7 and rf["pairs"] == [("n0006", "n0003"), ("n0007", "n0004")]
    assert rf["rate"] == pytest.approx(2 / 7)
    du = duplicate_idea_rate(run.state)
    assert du["pairs"] == [("n0006", "n0003"), ("n0007", "n0004"), ("n0008", "n0002")]
    pk = build_context(run, "analyst", token_budget=100000)
    sha = store_context(run, pk, "analyst-1")
    run.emit("llm_call", {"key": "l1", "role": "researcher", "backend": "fake", "input_tokens": 1000,
                          "cache_read": 500})
    run.emit("llm_call", {"key": "l2", "role": "researcher", "backend": "fake", "input_tokens": 500})
    run.emit("llm_call", {"key": "l3", "role": "analyst", "backend": "fake", "context_sha": sha})
    ct = context_tokens_by_role(run.log.iter(), run.artifacts)
    assert ct["researcher"] == {"calls": 2, "mean_tokens": 1000.0, "total_tokens": 2000}
    assert ct["analyst"]["mean_tokens"] == pk.est_tokens
    size = memory_size_over_time(run)
    n_writes = sum(len(v) for b in run.state["memory"].values() for v in b.values())
    assert len(size) == n_writes and [s["seq"] for s in size] == sorted(s["seq"] for s in size)
    assert size[-1]["items"] == {"card": 4, "family": 2, "notebook": 1, "rule": 3}
    pm = process_metrics(run)
    assert pm["repeat_failure"] == rf and json.dumps(pm)  # JSON-serialisable for the paper pipeline
    # a near-duplicate created BEFORE the failure was known is not a repeat failure
    run2 = Run(tmp_path / "early")
    run2.emit("run_started", {"run_id": "r2", "arm": "ours", "task": "toy", "primary_metric": "sel/miou"})
    _node(run2, "a", "f", "deeper decoder with skip attention")
    _node(run2, "b", "f", "deeper decoder with skip attention")  # proposed while "a" was still pending
    _train(run2, "a", [0.0], fail=True, status="failed")
    _node(run2, "c", "f", "deeper decoder with skip attention")  # proposed after "a" failed
    assert repeat_failure_rate(run2.state)["pairs"] == [("c", "a")]
    assert duplicate_idea_rate(run2.state)["pairs"] == [("b", "a"), ("c", "a")]
