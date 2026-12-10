"""Experiment design support (BENCHMARKS §6): per-arm policy overrides, the baseline's own finish decision,
branching a run (fixed-C0 arm), audits of closed families, and the post-hoc analysis."""
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from rsi import analysis as AN  # noqa: E402
from rsi import fork as FK  # noqa: E402
from rsi.config import ConfigError, load_run_config  # noqa: E402
from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import pacer as PC  # noqa: E402
from rsi.evolve import potential as POT  # noqa: E402
from test_driver import Env, FakeAlt, q_by_round, run_config  # noqa: E402

TABLE = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
FIXED_C0 = {"pacer": {"self_modify": False}}


def test_policy_overrides_are_merged_and_part_of_the_config_sha(tmp_path):
    a = load_run_config(run_config(tmp_path, "ours", "a"))
    b = load_run_config(run_config(tmp_path, "ours", "a", policy_overrides=FIXED_C0))
    assert a.policy()["pacer"].get("self_modify", True) is True
    assert b.policy()["pacer"]["self_modify"] is False
    assert b.policy()["pacer"]["explore_frac"] == a.policy()["pacer"]["explore_frac"]   # deep merge
    assert a.sha() != b.sha() and "policy_overrides" not in a.to_dict()


def test_baseline_agent_finishes_its_own_search(tmp_path):
    base = DR.baseline_fn(q_by_round(TABLE))
    rounds = []

    def agent(req):
        rounds.append(1)
        txt = base(req)
        if len(rounds) < 4:
            return txt
        import re
        obj = json.loads(re.search(r"```json\n(.*)\n```", txt, re.S).group(1))
        obj.update(finish=True, finish_reason="three rounds without a better result")
        return DR.reply(obj)
    env = Env(tmp_path, arm="baseline", llm=DR.fake_llm(quality=q_by_round(TABLE),
                                                        overrides={"baseline_agent": agent}))
    reason = env.driver.run_forever(max_ticks=4000)
    assert reason == "converged"
    stop = [p for p in env.state["pace"] if p["decision"] == "stop"]
    assert stop and stop[0]["by"] == "baseline_agent" and "three rounds" in stop[0]["reason"]
    # the finishing answer's proposals are not created and no LLM session starts after the stop (dowser-A0 audit)
    seq = next(e["seq"] for e in env.events("pace") if e["data"]["decision"] == "stop")
    assert not [e for e in env.events("node_created") if e["seq"] > seq]
    assert not [e for e in env.events("llm_call") if e["seq"] > seq and e["data"]["role"] != "baseline_agent"]
    env.run.verify()


def test_baseline_agent_is_told_why_experiments_failed_and_the_data_rules(tmp_path):
    """dowser-A0: rejections never reached the agent, the data rules were not in its prompt, its pointers named
    ours-only memory files, and the program's own curve estimate was labelled as the evaluator's score."""
    prompts, reviews = [], []
    base = DR.baseline_fn(q_by_round(TABLE))

    def agent(req):
        prompts.append(req.prompt)
        return base(req)

    def reviewer(req):
        reviews.append(1)
        ok = len(reviews) > 1
        return DR.reply({"decision": "approve" if ok else "reject",
                         "reason": "ok" if ok else "Adds flip TTA that the proposal does not ask for."})
    env = Env(tmp_path, arm="baseline", llm=DR.fake_llm(quality=q_by_round(TABLE),
                                                        overrides={"baseline_agent": agent, "reviewer": reviewer}))
    env.ticks(400)
    assert len(prompts) >= 3
    assert all("# Data rules and caps" in p and "Boosters (TTA, ensembling, post-processing) allowed now: yes" in p
               for p in prompts)
    assert any("ended invalid (review): Adds flip TTA" in p for p in prompts)
    assert not any("cards/" in p or "notebook.md" in p for p in prompts)
    # nothing of Loop C's stage ladder reaches the baseline's prompts (stages, phases, tuning loop)
    hits = [(w, p[max(0, p.index(w) - 80):p.index(w) + 40]) for p in prompts
            for w in ("Phase:", "current stage", "stage ladder", "in this phase", "hp_space") if w in p]
    assert not hits, hits[:2]


def test_kill_audit_retests_a_closed_family_and_reports_the_outcome(tmp_path, monkeypatch):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d, st = env.driver, env.state
    d.run_forever(max_ticks=900)
    top = POT.top_fidelity(env.task.spec)
    fams = {}
    for nid, n in st["nodes"].items():
        if n["kind"] not in ("seed", "control") and n["status"] == "done":
            fams.setdefault(n["family"], []).append(n.get("fidelity"))
    low_only = [f for f, fids in fams.items() if top not in fids]
    if not low_only:
        pytest.skip("no family scored only below the top fidelity in this toy run")
    fam = low_only[0]
    monkeypatch.setattr(PC, "audit_draw", lambda *a: 0.0)
    env.run.emit("gate", {"family": fam, "decision": "kill", "stage": "closed", "reason": "test", "by": "manager"})
    d._schedule_kill_audit(fam)
    draws = env.notes("kill_audit_draw")
    assert draws and draws[-1]["drawn"] and draws[-1]["thin"]
    audit = next(nid for nid, n in st["nodes"].items() if str(n.get("created_by", "")).startswith("audit:"))
    assert d.is_audit(audit) and st["nodes"][audit]["fidelity"] == top
    d._enforce_gate_kills()
    assert st["nodes"][audit]["status"] != "killed"                  # audits of closed families are exempt
    for _ in range(600):
        if st["nodes"][audit]["status"] in ("done", "failed"):
            break
        env.ticks(1)
    if st["nodes"][audit]["status"] == "done":
        rows = d.audit_rows()
        assert rows and rows[0]["family"] == fam and rows[0]["verdict"]
        out = AN.analyze(env.cfg.run_dir, env.task.spec)
        assert out["audits"]["finished"] and out["audits"]["misjudgment_share"] is not None


def test_fork_branches_a_run_without_touching_the_source(tmp_path):
    a = Env(tmp_path, run_id="toy-src", llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    a.ticks(120)
    src_events = (a.cfg.run_dir / "events.jsonl").read_text()
    seq = a.state["last_seq"]
    cfg_b = load_run_config(run_config(tmp_path, "ours", "toy-branch", policy_overrides=FIXED_C0))
    with pytest.raises(ConfigError, match="adopted no method"):
        FK.fork(a.cfg.run_dir, cfg_b, "first_adoption")
    info = FK.fork(a.cfg.run_dir, cfg_b, seq)
    assert info["at_seq"] == seq and (cfg_b.run_dir / "run.yaml").exists()
    b = Env(tmp_path, run_id="toy-branch", llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
            cfg_overrides={"policy_overrides": FIXED_C0})
    st = b.state
    assert st["run"]["run_id"] == "toy-branch" and st["run"]["forked_from"] == {"run_id": "toy-src", "seq": seq}
    assert all(st["jobs"][k]["state"] == "LOST" for k in info["lost_jobs"])
    fork_ts = next(e["ts"] for e in b.run.log.iter(after_seq=seq - 1, upto_seq=seq))
    for k in info["lost_jobs"]:                      # charged up to the fork point, not up to the fork's launch
        j = st["jobs"][k]
        assert j.get("end_ts") == fork_ts
    assert b.driver._foreign_jobs and not b.driver._self_modify()
    reason = b.driver.run_forever(max_ticks=3000)
    assert reason in ("budget", "converged")
    assert (a.cfg.run_dir / "events.jsonl").read_text() == src_events        # the source is untouched
    resub = [k for k in st["jobs"] if any(k.startswith(l.rsplit(":r", 1)[0]) and k != l for l in info["lost_jobs"])]
    assert not info["lost_jobs"] or resub
    b.run.verify()
    with pytest.raises(ConfigError, match="already holds a run"):
        FK.fork(a.cfg.run_dir, cfg_b, seq)


def test_analysis_reports_every_section_on_a_toy_run(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    env.driver.run_forever(max_ticks=1500)
    out = AN.analyze(env.cfg.run_dir, env.task.spec, thresholds=[0.6])
    for k in ("process", "curve", "decisions", "audits", "calibration", "complementarity"):
        assert k in out
    assert out["curve"] and out["process"]["gpu_h"] > 0 and out["process"]["llm_calls"] > 0
    assert "reported >= 0.6" in out["process"]["milestones"]
    json.dumps(out, default=str)


def _toy_with_pool(tmp_path, run_id=None, exclude=("im00.png", "im01.png"), **kw):
    """Toy task that gives only a training pool and the reported split (train / val): splits/unlabelled.txt and an
    unlabelled/ symlink dir; no selection split, so the run carves its own."""
    from test_driver import toy_task
    root = toy_task(tmp_path)
    view = root / "data_view"
    imgs = tmp_path / "imgs"
    imgs.mkdir(exist_ok=True)
    pool = [f"im{i:02d}.png" for i in range(40)]
    for f in pool:
        (imgs / f).write_text("x")
    (view / "splits").mkdir(parents=True, exist_ok=True)
    (view / "splits" / "unlabelled.txt").write_text("".join(f + "\n" for f in pool))
    (view / "unlabelled").mkdir(exist_ok=True)
    for f in pool:
        if not (view / "unlabelled" / f).is_symlink():
            (view / "unlabelled" / f).symlink_to(imgs / f)
    spec = yaml.safe_load((root / "task.yaml").read_text())
    spec["data_view"] = [e for e in spec.get("data_view") or [] if e.get("dest") not in ("splits", "unlabelled")] + [
        {"src": "data_view/splits", "dest": "splits"}, {"src": "data_view/unlabelled", "dest": "unlabelled"}]
    spec["metric"] = dict(spec["metric"], selection_split="sel", selection={"exclude": list(exclude)})
    (root / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False, run_id=run_id, **kw)


SMALL_SEL = {"selection": {"initial_frac": 0.25, "min_items": 6, "low_frac": 0.5}}


def test_a_train_val_task_gets_its_selection_pool_carved_and_grown_by_the_run(tmp_path):
    env = _toy_with_pool(tmp_path, run_id="toy-a", policy_over=SMALL_SEL)
    d = env.driver
    d.start()
    view = d.data_view
    sel, rest = d._sel_lists()
    assert len(sel) == 10 and len(rest) == 30 and not {"im00.png", "im01.png"} & set(sel)
    assert (view / "splits").is_dir() and not (view / "splits").is_symlink()
    assert (view / "splits" / "sel.txt").read_text().split() == sel
    assert (view / "splits" / "sel_low.txt").read_text().split() == sel[:10]        # at least 20 (here all)
    assert env.notes("selection_expanded")[0]["by"] == "C0"
    nid = next(iter(env.state["nodes"]))
    assert any("sel.v1.txt" in line for line in d._job_env(nid, "train", 0))
    r = d._apply_manager(80, {"selection_change": {"expand": 6, "reason": "finalists tie, item SE > seed sd"}},
                         gave_up=False)
    assert r["selection"]["selection"] == 16
    sel, rest = d._sel_lists()
    assert (view / "splits" / "unlabelled.txt").read_text().split() == rest and not set(sel) & set(rest)
    assert (view / "splits" / "sel.v1.txt").read_text().split() == sel[:10]
    assert sorted(p.name for p in (view / "sel").iterdir()) == sorted(sel)
    assert sorted(p.name for p in (view / "unlabelled").iterdir()) == sorted(rest)
    assert any("sel.v2.txt" in line for line in d._job_env(nid, "train", 0))
    over = d._apply_manager(81, {"selection_change": {"expand": 50, "reason": "x"}}, gave_up=False)
    assert over["selection"]["selection"] == 20          # capped at half of the training pool
    none_left = d._apply_manager(82, {"selection_change": {"expand": 1, "reason": "x"}}, gave_up=False)
    assert any("at most 0" in x.get("error", "") for x in none_left["rejected"])
    d2 = env.restart()
    d2.start()
    assert d2._sel_lists() == d._sel_lists() and len(env.notes("selection_expanded")) == 3
    env.run.verify()
    env3 = _toy_with_pool(tmp_path, run_id="toy-c", policy_over=SMALL_SEL)
    env3.driver.start()
    assert env3.driver._sel_lists()[0] == env.notes("selection_expanded")[0]["added"]   # same draw in every arm


def test_a_job_that_lost_a_pool_item_to_a_selection_expansion_is_resubmitted(tmp_path):
    """dowser-A2 n0014: the expansion moved an unlabelled image into the selection pool while the job read it."""
    from rsi.evolve.driver import job_key
    env = _toy_with_pool(tmp_path, run_id="toy-r", policy_over=SMALL_SEL)
    d = env.driver
    d.start()
    t_sub = d.clock()
    out = tmp_path / "job_out"
    out.mkdir()
    env.run.emit("job_submitted", {"key": job_key("n0001", "train", 0), "node_id": "n0001", "backend": "remote",
                                   "job_id": "1", "purpose": "train", "seed": 0, "outputs_dir": str(out)})
    env.clock.advance(5)
    d._apply_manager(80, {"selection_change": {"expand": 6, "reason": "tie"}}, gave_up=False)
    gone = d._sel_added[-1][2][0]
    (out / "slurm-1.out").write_text(f"FileNotFoundError: [Errno 2] No such file: '{d.data_view}/unlabelled/{gone}'\n")
    j = {"key": job_key("n0001", "train", 0), "submitted_ts": t_sub - 1, "end_ts": None, "outputs_dir": str(out)}
    assert d.view_race(j)
    assert not d.view_race(dict(j, submitted_ts=d.clock() + 10))          # submitted after the expansion
    env.run.emit("job_state", {"key": j["key"], "state": "FAILED", "start_ts": t_sub, "end_ts": d.clock(),
                               "exit_code": 1})
    r1 = dict(j, key=job_key("n0001", "train", 0, 1), node_id="n0001", purpose="train", seed=0)
    assert not d.view_race(r1)           # resubmitted once already after a view race
    (out / "slurm-1.out").write_text("FileNotFoundError: config.yaml\n")
    assert not d.view_race(j)                                              # the method's own missing file


def test_a_failed_remote_job_waits_for_its_log_before_the_retry_checks(tmp_path):
    """dowser-A2r3 n0040/n0051/n0052: the remote backend reported FAILED before the final sync brought the log back, so the
    retry checks read nothing (and cached that) and the node failed instead of being resubmitted."""
    from rsi.evolve.driver import job_key
    env = _toy_with_pool(tmp_path, run_id="toy-l", policy_over=SMALL_SEL)
    d = env.driver
    d.start()
    d.opts["env_mismatch_backends"] = ["remote"]   # its software differs from the main backend's
    synced: set[str] = set()
    d.pool.outputs_local = lambda j: j["key"] in synced
    out = tmp_path / "job_out"
    out.mkdir()
    j = {"key": job_key("n0001", "train", 0), "state": "FAILED", "backend": "remote", "end_ts": d.clock(),
         "outputs_dir": str(out)}
    assert d._log_pending(j)
    assert not d._log_pending(dict(j, end_ts=d.clock() - d.LOG_WAIT_S - 1))   # no longer waited for
    assert not d._log_pending(dict(j, state="COMPLETED"))
    assert not d.env_failure(j)                                                # nothing to read yet, not cached
    (out / "slurm-1.out").write_text("ModuleNotFoundError: No module named 'x'\n")
    synced.add(j["key"])
    assert not d._log_pending(j) and d.env_failure(j)


def _record_failed(env, key: str, outputs_dir: str, ts: float) -> None:
    """An earlier attempt of the slot in the log: submitted, failed (its log in ``outputs_dir``)."""
    env.run.emit("job_submitted", {"key": key, "node_id": "n0001", "backend": "remote", "job_id": key, "purpose": "train",
                                   "seed": 0, "outputs_dir": outputs_dir})
    env.run.emit("job_state", {"key": key, "state": "FAILED", "start_ts": ts, "end_ts": ts, "exit_code": 1})


def test_a_job_lost_to_a_storage_outage_is_resubmitted_once(tmp_path):
    """dowser-A2r3 n0144/n0145/n0146: a remote shared filesystem dropped out under three running jobs (transport endpoint
    shutdown, cuDNN unreadable, a job whose EXIT trap never wrote _exit_code); they were failed as the methods'."""
    from rsi.evolve.driver import job_key
    env = _toy_with_pool(tmp_path, run_id="toy-s", policy_over=SMALL_SEL)
    d = env.driver
    d.start()
    d.pool.outputs_local = lambda j: True
    base = {"state": "FAILED", "backend": "remote", "end_ts": d.clock()}
    for i, log in enumerate(["BrokenPipeError: [Errno 108] Cannot send after transport endpoint shutdown",
                             "Could not load library libcudnn_cnn_train.so.8: cannot open shared object file"]):
        out = tmp_path / f"o{i}"
        out.mkdir()
        (out / "_started").write_text("1")
        (out / "_exit_code").write_text("1")
        (out / "slurm-1.out").write_text(log + "\n")
        j = dict(base, key=job_key("n0001", "train", 0), outputs_dir=str(out))
        assert d.storage_failure(j)
        r1 = dict(j, key=job_key("n0001", "train", 0, 1), node_id="n0001", purpose="train", seed=0)
        if i == 0:
            assert d.storage_failure(r1)      # no earlier attempt lost to the infrastructure yet
            _record_failed(env, j["key"], str(out), d.clock())
        assert not d.storage_failure(r1)      # one retry only
    out = tmp_path / "trap"
    out.mkdir()
    (out / "_started").write_text("1")
    (out / "slurm-1.out").write_text("[A1] support mIoU 92.56\n")
    assert d.storage_failure(dict(base, key=job_key("n0001", "train", 0), outputs_dir=str(out)))
    (out / "_exit_code").write_text("1")
    (out / "slurm-1.out").write_text("ValueError: the method's own bug\n")
    assert not d.storage_failure(dict(base, key=job_key("n0001", "train", 0), outputs_dir=str(out)))


def test_nodes_are_ranked_on_the_selection_items_they_all_share():
    """dowser-A2r3: a node reusing models trained before the selection pool grew is scored on the first version only,
    later nodes on the grown pool, whose added items scored about 1.4 mIoU lower. Ranking the plain means made every
    node of the grown pool lose to the incumbent line by about 4 sigma; means now cover the shared items."""
    from rsi.core import state as S
    from rsi.evolve import phases as PH
    seq = iter(range(1, 1000))

    def ev(t, d):
        return {"type": t, "data": d, "seq": next(seq), "ts": 0.0}
    v1 = {f"a{i}": 84.0 for i in range(4)}
    added = {f"b{i}": 70.0 for i in range(6)}
    evs = [ev("run_started", {"run_id": "r", "arm": "ours", "task": "t", "primary_metric": "sel/miou",
                              "metric_directions": {"sel/miou": "max"}})]
    for nid, items in (("old", {k: v + 0.0 for k, v in v1.items()}),
                       ("new", {**{k: v + 0.5 for k, v in v1.items()}, **added})):
        evs += [ev("node_created", {"node_id": nid, "family": "f", "kind": "proposal", "fidelity": "full"}),
                ev("score", {"node_id": nid, "split": "sel", "metric": "miou", "seed": 0, "job_key": f"{nid}:train:s0",
                             "value": sum(items.values()) / len(items)}),
                ev("item_scores", {"node_id": nid, "job_key": f"{nid}:train:s0", "seed": 0, "split": "sel",
                                   "metric": "miou", "values": items}),
                ev("node_status", {"node_id": nid, "status": "done"})]
    st = S.fold(evs)
    assert PH.node_mean(st, "old") == 84.0 and PH.node_mean(st, "new") == 84.5    # plain means: 84.0 vs 75.8
    assert PH.promote_view(st, "new", sigma_value=0.25, base_seeds=1)["incumbent"] == 84.0
    # a low-fidelity node's items do not shrink the full-fidelity basis
    st = S.fold([ev("node_created", {"node_id": "low", "family": "f", "kind": "proposal", "fidelity": "low"}),
                 ev("item_scores", {"node_id": "low", "job_key": "low:train:s0", "seed": 0, "split": "sel",
                                    "metric": "miou", "values": {"a0": 1.0}})], st)
    assert PH.node_mean(st, "new") == 84.5


def test_a_given_selection_split_is_used_as_is(tmp_path):
    env = Env(tmp_path, llm=DR.fake_llm(), legacy_policy=False)
    assert env.driver._sel_cfg() is None
    r = env.driver._apply_manager(83, {"selection_change": {"expand": 5, "reason": "x"}}, gave_up=False)
    assert any("used as is" in x.get("error", "") for x in r["rejected"])


def test_manager_chooses_the_final_among_finalists(tmp_path, monkeypatch):
    env = Env(tmp_path, llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    d = env.driver
    d.run_forever(max_ticks=1500)
    monkeypatch.setattr(d, "final_eligible", lambda nid: True)
    fin = d.finalists()
    assert fin
    best = fin[0]
    other = next((n for n in fin[1:]), best)
    monkeypatch.setattr(d, "stop_allowed", lambda any_stage=False: True)
    d._pace_question = None
    outsider = next((n for n, x in env.state["nodes"].items() if x["status"] == "done" and n not in fin
                     and x["kind"] not in ("seed", "control")), None)
    if outsider:     # a final outside the finalists is refused (the stop itself stands, with the rule's final)
        r = d._apply_manager(84, {"pace": {"decision": "stop", "reason": "x", "final": outsider}}, gave_up=False)
        assert any(x.get("final") == outsider for x in r["rejected"]) and not d._stop_pace().get("final")
        env.run.emit("pace", {"decision": "stay", "phase": env.state["phase"], "reason": "test", "by": "manager"})
    r = d._apply_manager(85, {"pace": {"decision": "stop", "reason": "converged", "final": other,
                                       "final_reason": "more seeds"}}, gave_up=False)
    assert env.state["pace"][-1]["final"] == other and d.final_pick()[0] == other
    # after the stop a further answer changes nothing (it could undo or rewrite the stop)
    r = d._apply_manager(86, {"pace": {"decision": "advance", "reason": "y"},
                              "gates": [{"family": env.state["nodes"][best]["family"], "decision": "go",
                                         "max_nodes": 3, "reason": "more"}]}, gave_up=False)
    assert d.converged() and d.final_pick()[0] == other and r["rejected"] and not r["gates"]


def test_a_stale_selection_list_that_the_task_does_not_expose_is_ignored(tmp_path):
    env = _toy_with_pool(tmp_path, run_id="toy-stale", policy_over=SMALL_SEL)
    stale = tmp_path / "tasks" / "toy" / "data_view" / "splits" / "sel.txt"
    stale.write_text("im05.png\nim06.png\n")
    d = env.driver
    d.start()
    assert d._sel_cfg() is not None and len(d._sel_lists()[0]) == 10
    assert (d.data_view / "splits" / "sel.txt").read_text().split() == d._sel_lists()[0]


def _fold_events():
    from rsi.core import state as S
    seq = iter(range(1, 10000))

    def ev(t, d):
        return {"type": t, "data": d, "seq": next(seq), "ts": 0.0}
    return S, ev


def test_added_seeds_are_judged_by_the_seeds_a_node_was_created_with():
    """dowser-A2r3: after the manager lowered promote.default_seeds from 2 to 1, every seed 1 of the older nodes
    counted as an added seed (share 15% -> 58%), which blocked all extra seeds for close calls."""
    from rsi.evolve import pacer as PC
    from rsi.evolve import phases as PH
    S, ev = _fold_events()
    evs = [ev("run_started", {"run_id": "r", "arm": "ours", "task": "t", "primary_metric": "val/miou",
                              "metric_directions": {"val/miou": "max"}})]
    for nid, seeds, extra in (("old", [0, 1], []), ("new", [0], [1])):
        evs.append(ev("node_created", {"node_id": nid, "family": "f", "kind": "proposal", "fidelity": "full",
                                       "seeds": seeds}))
        if extra:
            evs.append(ev("node_field", {"node_id": nid, "field": "seeds", "value": seeds + extra}))
        for s in seeds + extra:
            for r in ("", ":r1") if (nid, s) == ("old", 1) else ("",):   # a retry of the same seed counts once
                evs.append(ev("job_submitted", {"key": f"{nid}:train:s{s}{r}", "node_id": nid, "backend": "b",
                                                "job_id": f"{nid}{s}{r}", "purpose": "train", "seed": s}))
    st = S.fold(evs)
    assert PC.added_seed_share(st) == (1, 4)           # only "new" seed 1 was added after creation
    assert PH.promote_view(st, "old", sigma_value=1.0, base_seeds=1)["extra_seeds_used"] == 0
    assert PH.promote_view(st, "new", sigma_value=1.0, base_seeds=1)["extra_seeds_used"] == 1


def test_a_kill_before_any_training_is_not_evidence_and_an_advance_answers_the_plateau_question():
    from rsi.evolve import pacer as PC
    from rsi.evolve import phases as PH
    S, ev = _fold_events()
    evs = [ev("run_started", {"run_id": "r", "arm": "ours", "task": "t", "primary_metric": "val/miou",
                              "metric_directions": {"val/miou": "max"}}),
           ev("phase_changed", {"phase": "architecture", "reason": "start"})]
    for nid, trained in (("untrained", False), ("trained", True)):
        evs.append(ev("node_created", {"node_id": nid, "family": "f", "kind": "proposal", "fidelity": "full"}))
        if trained:
            evs += [ev("job_submitted", {"key": f"{nid}:train:s0", "node_id": nid, "backend": "b", "job_id": "1",
                                         "purpose": "train", "seed": 0}),
                    ev("job_state", {"key": f"{nid}:train:s0", "state": "RUNNING", "start_ts": 1.0})]
            # a mid-training kill is evidence only for a repair whose loss turned non-finite again (a manager
            # kill or an early stop of a model not trained to the end says nothing about its idea)
            evs.append(ev("node_field", {"node_id": nid, "field": "repair_of", "value": "n0000"}))
        evs.append(ev("node_status", {"node_id": nid, "status": "killed", "cause": "health" if trained else "manager"}))
    st = S.fold(evs)
    assert not PC._evidence(st, st["nodes"]["untrained"]) and PC._evidence(st, st["nodes"]["trained"])
    assert PC.gate_due(st, {"gate_every": 1}, 0) == ["f"]
    assert PC.gate_due(st, {"gate_every": 2}, 0) == []   # only one of the two kills is evidence
    # the stall an advance answered is not asked again in the new stage
    st = S.fold([ev("pace", {"decision": "advance", "phase": "architecture", "next_phase": "inference", "stall": 25}),
                 ev("phase_changed", {"phase": "inference", "reason": "manager"})], st)
    assert PH.phase_view(st, [{"name": "architecture"}, {"name": "inference"}], budget_gpu_h=None,
                         sigma_value=1.0)["stay_at"] == 25


def test_first_adoption_branches_before_the_adopting_shadow_verdict():
    """dowser-A2r4: the old fork point (just before ``method_adopted``) kept the shadow verdict "adopted", and the
    fixed-C0 branch inherited the candidate as pending and adopted it at its first tick."""
    ev = [{"seq": 1, "type": "run_started", "data": {}},
          {"seq": 2, "type": "note", "data": {"kind": "method_evaluated", "stage": "replay", "decision": "shadow"}},
          {"seq": 3, "type": "score", "data": {}},
          {"seq": 4, "type": "note", "data": {"kind": "method_evaluated", "stage": "shadow", "decision": "adopted"}},
          {"seq": 5, "type": "note", "data": {"kind": "method_adopted"}}]
    assert FK.fork_point(ev, "first_adoption") == 3


def test_fixed_c0_never_evaluates_an_inherited_candidate(tmp_path, monkeypatch):
    b = Env(tmp_path, run_id="toy-branch", llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
            cfg_overrides={"policy_overrides": FIXED_C0})
    d = b.driver
    assert not d._self_modify()
    d.cmethods.m["child_gain"]["pending"] = {"v": 1, "seq": 0, "start_count": 0}
    monkeypatch.setattr(d, "sigma", lambda: 1.0)
    monkeypatch.setattr(d.cmethods, "step", lambda *a, **k: pytest.fail("fixed C0 evaluated a candidate"))
    d._method_step()
    assert "in shadow" not in d._methods_text(review=False)


def test_fork_finds_inherited_models_where_the_source_run_left_them(tmp_path):
    """dowser-A1r4: a reused model of an inherited job was looked up under the branch's own run id (remote job dir,
    store status) and the source had moved the local copy away after the fork point: no checkpoint was ever found."""
    a = Env(tmp_path, run_id="toy-src", llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False)
    a.ticks(60)
    seq = a.state["last_seq"]
    key = next(k for k, j in a.state["jobs"].items() if ":train:" in k and j["state"] == "COMPLETED")
    a.run.emit("note", {"kind": "artifacts_stored", "job_key": key, "paths": ["model", "pred"], "backend": "alt"})
    cfg_b = load_run_config(run_config(tmp_path, "ours", "toy-branch", policy_overrides=FIXED_C0))
    FK.fork(a.cfg.run_dir, cfg_b, seq)
    b = Env(tmp_path, run_id="toy-branch", llm=DR.fake_llm(quality=q_by_round(TABLE)), legacy_policy=False,
            cfg_overrides={"policy_overrides": FIXED_C0})
    d = b.driver
    d.pool.backends["alt"] = FakeAlt()
    j = b.state["jobs"][key]
    shutil.rmtree(Path(j["outputs_dir"]) / "model", ignore_errors=True)    # moved away by the source after the fork
    assert key in d._foreign_jobs
    assert d._model_locations(j) == {"alt": f"/alt/toy-src/{j.get('backend_key') or key}/outputs"}


def test_baseline_agent_that_waits_is_asked_again_only_when_a_result_arrives(tmp_path):
    """dowser-A0 / second A0 review: an agent that left slots free was asked again every tick."""
    base = DR.baseline_fn(q_by_round(TABLE))
    calls = []

    def agent(req):
        calls.append(req.key)
        if len(calls) == 1:
            return base(req)
        obj = json.loads(__import__("re").search(r"```json\n(.*)\n```", base(req), __import__("re").S).group(1))
        obj.update(proposals=[], notes_append="waiting for the running results")
        return DR.reply(obj)
    env = Env(tmp_path, arm="baseline", llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"baseline_agent": agent}))
    t0 = env.clock.t
    env.ticks(150)
    finished = sum(n["status"] in ("done", "killed", "failed", "invalid") for n in env.state["nodes"].values())
    idle_rounds = int((env.clock.t - t0) // env.driver.BASELINE_IDLE_REASK_S) + 1
    assert 1 < len(calls) <= finished + 2 + idle_rounds, (len(calls), finished, idle_rounds)


def test_without_a_cost_meter_no_final_is_labelled_the_managers(tmp_path):
    """Without a cost meter nothing is measured, so no node may be final (by design); the empty final of the
    baseline was labelled final_by "manager"."""
    base = DR.baseline_fn(q_by_round(TABLE))
    rounds = []

    def agent(req):
        rounds.append(1)
        txt = base(req)
        if len(rounds) < 4:
            return txt
        obj = json.loads(__import__("re").search(r"```json\n(.*)\n```", txt, __import__("re").S).group(1))
        obj.update(finish=True, finish_reason="done")
        return DR.reply(obj)
    env = Env(tmp_path, arm="baseline", task_overrides={"cost_meter": None},
              llm=DR.fake_llm(quality=q_by_round(TABLE), overrides={"baseline_agent": agent}))
    assert env.driver.run_forever(max_ticks=4000) == "converged"
    fin = env.notes("run_finished")[-1]
    assert fin["best_node"] is None and fin["best_overall"] is not None and fin["final_by"] == "rule"


def test_several_fidelities_need_an_explicit_default(tmp_path):
    spec = yaml.safe_load((Path(__file__).parent / "fixtures" / "toy_task" / "task.yaml").read_text())
    fid = dict(spec["fidelity"])
    one = next(iter(fid.values()))
    with pytest.raises(ConfigError, match="default_fidelity"):
        Env(tmp_path, arm="baseline", task_overrides={"fidelity": {"quick": one, "standard": one},
                                                      "default_fidelity": None})


def test_baseline_agent_stops_candidates_still_in_preparation(tmp_path):
    """dowser-A0 smoke: the agent's stops of candidates still being implemented or dry-run were ignored (only queued
    or running ones could be stopped, while the manager may kill any unfinished candidate), so they trained against
    its decision."""
    env = Env(tmp_path, arm="baseline", llm=DR.fake_llm(quality=q_by_round(TABLE)))
    d, st = env.driver, env.state
    prep = []
    for _ in range(200):
        env.ticks(1)
        prep = [nid for nid, n in st["nodes"].items() if n["kind"] not in ("seed", "control")
                and n["status"] in ("implemented", "dryrun", "ready")]
        if prep:
            break
    assert prep
    res = d._apply_baseline(99, {"stop": [prep[0], "n9999"], "proposals": []}, {"new_results": []},
                            "bround:99:apply")
    assert res["stopped"] == [prep[0]] and res["ignored"] == ["n9999"]
    assert st["nodes"][prep[0]]["status"] == "killed" and st["nodes"][prep[0]].get("stop_cause") == "agent_stop"
