"""``rsi`` command line (``python -m rsi.cli ...`` or ``python -m rsi ...``).

Every command addresses one run, by ``--config run.yaml`` or ``--run-dir runs/<id>`` (default: ``$RSI_RUN_DIR``).

Run control
  init                       freeze the config and initialise the run (no job, no LLM call)
  run [--max-ticks N] [--dry | --live]
                             drive the loop. ``--dry``: fake cluster + scripted fake LLM, in this process only.
                             Real backends (Slurm, Claude CLI) are used only with ``--live`` (safety interlock).
  tick [--dry | --live]      one tick
Read-only views
  status [--json]            phase, ledger, nodes table, buffer, running jobs
  node <id>                  L0 raw view: hypothesis, proposal, commit, config, curves, scores, card, audit flags
  search <query>             lexical search over cards and hypotheses
  views                      regenerate the markdown views under runs/<id>/memory/
  verify                     Run.verify() + memory.audit_memory(); exit 1 on any problem
  rollback-view --seq N      state summary as of event N (read-only)
Development phase (write the same events as the automated roles)
  intervene --text "..."     log an ``intervention`` event
  propose --family F --title T --hypothesis H [--parents ...] [--checkpoints ...] [--tags ...]
  implement <node> --commit SHA
  card <node> --summary S --verdict V --lesson L
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
import yaml

from rsi import memory as M
from rsi.config import ConfigError, RunConfig, freeze, load_run_config, load_task
from rsi.core.run import Run
from rsi.memory import render as RD
from rsi.memory._base import score_stats
from rsi.memory.metrics import tokenize

EXIT_PROBLEMS = 1
EXIT_USAGE = 2


class CLIError(Exception):
    pass


# -- loading -----------------------------------------------------------------------------------------------------------
def _config(args) -> RunConfig:
    if getattr(args, "config", None):
        return load_run_config(args.config)
    run_dir = getattr(args, "run_dir", None) or os.environ.get("RSI_RUN_DIR")
    if not run_dir:
        raise CLIError("give --config run.yaml or --run-dir runs/<id> (or set RSI_RUN_DIR)")
    frozen = Path(run_dir) / "run.yaml"
    if not frozen.exists():
        raise CLIError(f"{frozen} not found: initialise the run with `rsi init --config run.yaml` first")
    return load_run_config(frozen)


def _open_run(cfg: RunConfig, *, must_exist: bool = True, clock=None) -> Run:
    if must_exist and not (cfg.run_dir / "events.jsonl").exists():
        raise CLIError(f"no run at {cfg.run_dir}")
    return Run(cfg.run_dir, **({"clock": clock} if clock else {}))


def build_driver(cfg: RunConfig, *, mode: str, options: dict | None = None):
    """mode: "init" (no backends), "dry" (fake cluster + fake LLM, in-process clock) or "live" (config backends).
    ``options``: driver options on top of ``cfg.options`` (e.g. ``{"llm_sync": True}`` for a single tick)."""
    opts = {**(cfg.options or {}), **(options or {})}
    from rsi.evolve.driver import Driver
    from rsi.llm.roles import RoleRegistry
    from rsi.llm.router import Router, RouterPolicy
    from rsi.sched.pool import Pool

    task = load_task(cfg.task_path)
    roles = RoleRegistry(cfg.framework_root, overrides=(cfg.llm or {}).get("roles"))
    # router knobs: run config llm.router, overridden by options.router (infrastructure: may change on a restart)
    rpol = RouterPolicy(**{**((cfg.llm or {}).get("router") or {}), **((cfg.options or {}).get("router") or {})})
    if mode == "init":
        run = Run(cfg.run_dir)
        return Driver(run, cfg, task, pool=Pool([]), router=None, roles=roles, options=opts)
    if mode == "dry":
        from rsi.evolve import dryrun as DR
        from rsi.sched.fake import FakeClock

        clock = FakeClock()
        if (cfg.run_dir / "events.jsonl").exists():
            probe = Run(cfg.run_dir)
            if any(j["state"] in ("PENDING", "RUNNING") for j in probe.state["jobs"].values()):
                raise CLIError("a dry run cannot resume a run with active jobs (the fake cluster lived in the "
                               "previous process); use a new run_id")
            last = max([e["ts"] for e in probe.log.iter()] or [clock.t])
            clock.t = max(clock.t, float(last) + 60.0)
        run = Run(cfg.run_dir, clock=clock)
        backend = DR.fake_backend(cfg.run_id, clock, metric=task.metric["name"],
                                  cost_device=(task.spec.get("cost_meter") or {}).get("reference_device"),
                                  split=task.metric.get("selection_split", task.metric["reported_split"]),
                                  **((cfg.backends or {}).get("fake") or {}))
        pool = Pool([backend], factors=cfg.a100eq_factors, clock=clock, pin_backend=backend.name)
        router = Router(DR.fake_llm(), None, rpol, sleep=lambda s: None, clock=clock)
        return Driver(run, cfg, task, pool=pool, router=router, roles=roles, clock=clock, sleep=clock.advance,
                      options=opts)
    if mode != "live":
        raise ValueError(mode)
    # live: real backends from the config, in the configured preference order
    from rsi.llm.claude_cli import ClaudeCLIBackend
    from rsi.sched.fake import FakeBackend
    from rsi.sched.slurm_cluster import SlurmBackend

    kinds = {"slurm": SlurmBackend, "fake": FakeBackend}
    backends = []
    task_defaults = task.spec.get("backend_defaults") or {}   # task-specific backend settings
    backend_factors: dict[str, float] = {}   # A100-eq factors declared with a backend (its own hardware)
    for name, kw in (cfg.backends or {}).items():
        kw = dict(kw or {})
        kind = kw.pop("kind", name)
        kw = {**(task_defaults.get(kind) or {}), **kw}
        backend_factors.update({str(k): float(v) for k, v in (kw.pop("a100eq_factors", None) or {}).items()})
        if kind not in kinds:
            raise CLIError(f"unknown backend kind {kind!r}")
        backends.append(kinds[kind](cfg.run_id, name=name, **kw))
    if not backends:
        raise CLIError("no backends configured")
    factors = {**backend_factors, **cfg.a100eq_factors}    # run-level factors win
    _check_factors(backends, factors)
    llm = cfg.llm or {}
    primary = ClaudeCLIBackend(**(llm.get("primary") or {}))
    fallback = ClaudeCLIBackend(**llm["fallback"]) if llm.get("fallback") else None
    # further API accounts by name (``llm.apis: {api:official: {...}}``), routed per role by ``router.api_roles``
    apis = {name: ClaudeCLIBackend(**{**kw, "name": name}) for name, kw in (llm.get("apis") or {}).items()}
    run = Run(cfg.run_dir)
    cm = task.spec.get("cost_meter") or {}
    pool = Pool(backends, factors=factors, pin_backend=str(cm.get("backend", backends[0].name)),
                cost_gpu=str(cm.get("gpu", "a100")),
                max_queued_per_backend=int((cfg.options or {}).get("max_queued_per_backend", 1)))
    return Driver(run, cfg, task, pool=pool, router=Router(primary, fallback, rpol, apis=apis), roles=roles,
                  options=opts)


def _check_factors(backends, factors: dict[str, float]) -> None:
    """Every GPU type a backend can run on needs an A100-eq factor (or a ``default``): an unknown type would be
    charged at 1.0 and silently distort the budget."""
    from rsi.sched.base import JobSpec
    if "default" in factors:
        return
    missing = set()
    for b in backends:
        for gpu in ("any", "a100", "large"):
            spec = JobSpec(key="factor-check", node_id=None, command="true", workdir="/", outputs_dir="/", gpu=gpu)
            try:
                labels = b.gpu_labels(spec)
            except Exception:
                labels = []
            missing |= {f"{b.name}:{t}" for t in labels if t and t not in factors}
    if missing:
        raise CLIError("no A100-eq factor for GPU type(s) " + ", ".join(sorted(missing)) + ": add them to "
                       "a100eq_factors (run config) or to the backend's own a100eq_factors")


def _mode(args) -> str:
    if getattr(args, "dry", False) and getattr(args, "live", False):
        raise CLIError("--dry and --live are exclusive")
    if getattr(args, "dry", False):
        return "dry"
    if getattr(args, "live", False):
        return "live"
    raise CLIError("this command drives the loop: pass --dry (fake cluster and LLM) or --live (real Slurm jobs and "
                   "LLM calls)")


# -- commands: run control -------------------------------------------------------------------------------------------
def _run_id_used_elsewhere(cfg: RunConfig) -> list[str]:
    """Other run directories (e.g. an archived copy) whose frozen config has this run_id. Backends name jobs by
    run_id and job key: a new run under an old id reads the old run's results as its own (dowser-A2m3, restarted after
    its first starts were archived)."""
    out = []
    for f in sorted(Path(cfg.runs_root).glob("*/run.yaml")):
        if f.parent.resolve() == Path(cfg.run_dir).resolve():
            continue
        try:
            if (yaml.safe_load(f.read_text()) or {}).get("run_id") == cfg.run_id:
                out.append(str(f.parent))
        except (OSError, yaml.YAMLError):
            continue
    return out


def cmd_init(args) -> int:
    cfg = load_run_config(args.config)
    used = _run_id_used_elsewhere(cfg)
    if used and not (Path(cfg.run_dir) / "events.jsonl").exists():
        raise CLIError(f"run_id {cfg.run_id!r} was used by {', '.join(used)}: its jobs would be "
                       f"read as this run's; choose a new run_id")
    freeze(cfg)
    d = build_driver(cfg, mode="init")
    d.start()
    print(f"initialised {cfg.run_dir} (arm {cfg.arm}, phase {d.state['phase']}, {len(d.state['nodes'])} node(s))")
    return 0


def cmd_run(args) -> int:
    cfg = _config(args)
    freeze(cfg)
    d = build_driver(cfg, mode=_mode(args))
    reason = d.run_forever(max_ticks=args.max_ticks)   # drains in-flight LLM sessions before returning
    print(json.dumps({"stopped": reason, **d.summary()}, sort_keys=True))
    return 0


def cmd_tick(args) -> int:
    cfg = _config(args)
    freeze(cfg)
    d = build_driver(cfg, mode=_mode(args), options={"llm_sync": True})   # one blocking step
    print(json.dumps(d.tick(), sort_keys=True))
    return 0


# -- commands: views ---------------------------------------------------------------------------------------------------
def _status_dict(st: dict) -> dict:
    nodes = []
    key = M.primary_key(st)
    for nid, n in st["nodes"].items():
        s = score_stats(st, n).get(key) if key else None
        best = {"mean": s["mean"], "n": s["n_seeds"]} if s else None
        nodes.append({"id": nid, "family": n["family"], "kind": n["kind"], "status": n["status"],
                      "cause": n.get("stop_cause"), "seeds": n.get("seeds"), "score": best,
                      "gpu_h": round(st["ledger"]["gpu_h_a100eq_by_node"].get(nid, 0.0), 4)})
    running = [{"key": k, "node": j["node_id"], "purpose": j["purpose"], "state": j["state"], "backend": j["backend"],
                "job_id": j["job_id"]} for k, j in st["jobs"].items() if j["state"] in ("PENDING", "RUNNING")]
    led = st["ledger"]
    return {"run": {k: st["run"].get(k) for k in ("run_id", "arm", "task", "primary_metric")},
            "phase": st["phase"], "last_seq": st["last_seq"],
            "ledger": {"gpu_h_a100eq": round(led["gpu_h_a100eq"], 4), "by_phase": {
                k: round(v, 4) for k, v in led["gpu_h_a100eq_by_phase"].items()},
                "budget_gpu_h_a100eq": (st.get("budget") or {}).get("gpu_h_a100eq"),
                "refunded_gpu_h_a100eq": round(led.get("gpu_h_a100eq_refunded", 0.0), 4),
                "llm_calls": led["llm"]["calls"], "llm_cost_usd": round(led["llm"]["cost_usd"], 4),
                "api_usd": round(led["api_usd"], 4)},
            "buffer": {"ready": sum(n["status"] == "ready" for n in st["nodes"].values()),
                       "pipeline": sum(n["status"] in ("proposed", "implementing", "implemented", "dryrun")
                                       for n in st["nodes"].values())},
            "nodes": nodes, "running_jobs": running, "audit_flags": len(st["audit"]),
            "interventions": len(st["interventions"]),
            # the manager asked to stop and the stop is waiting (the last pace event is that refusal)
            "stop_blocked": ((st.get("pace") or [{}])[-1].get("stop_blocked") or None)}


def _print_status(d: dict) -> None:
    r = d["run"]
    led = d["ledger"]
    print(f"run {r['run_id']} ({r['arm']}, task {r['task']}), phase {d['phase']}, events {d['last_seq']}")
    print(f"GPU-h (A100-eq): {led['gpu_h_a100eq']} / {led['budget_gpu_h_a100eq']}  by phase {led['by_phase']}"
          + (f"  (infrastructure losses refunded: {led['refunded_gpu_h_a100eq']})" if led["refunded_gpu_h_a100eq"] else ""))
    print(f"LLM: {led['llm_calls']} calls, {led['llm_cost_usd']} USD (API {led['api_usd']} USD)")
    print(f"buffer: {d['buffer']['ready']} ready, {d['buffer']['pipeline']} in the pipeline; "
          f"audit flags {d['audit_flags']}; interventions {d['interventions']}")
    if d.get("stop_blocked"):
        print(f"stop requested by the manager, waiting: {d['stop_blocked']}")
    print(f"{'node':7} {'family':14} {'kind':11} {'status':12} {'cause':12} {'seeds':10} {'mean':>9} {'GPU-h':>7}")
    for n in d["nodes"]:
        mean = f"{n['score']['mean']:.4f}" if n["score"] else "-"
        print(f"{n['id']:7} {n['family'][:14]:14} {n['kind']:11} {n['status']:12} {str(n['cause'] or '-'):12} "
              f"{','.join(map(str, n['seeds'] or [])):10} {mean:>9} {n['gpu_h']:>7}")
    print(f"running jobs: {len(d['running_jobs'])}")
    for j in d["running_jobs"]:
        print(f"  {j['key']} on {j['backend']} ({j['job_id']}): {j['state']}")


def cmd_status(args) -> int:
    run = _open_run(_config(args))
    d = _status_dict(run.state)
    if args.json:
        print(json.dumps(d, sort_keys=True, indent=1))
    else:
        _print_status(d)
    return 0


def cmd_analyze(args) -> int:
    """Post-hoc analysis of the run (rsi.analysis): process metrics, quality-cost curve, decisions, audits,
    calibration, complementarity."""
    from rsi import analysis as AN
    cfg = _config(args)
    task = load_task(cfg.task_path)
    out = AN.analyze(cfg.run_dir, task.spec, thresholds=args.threshold or None)
    text = AN.dump(out, args.out)
    if not args.out:
        print(text)
    else:
        print(f"wrote {args.out}")
    return 0


def cmd_fork(args) -> int:
    """Branch a run (rsi.fork): the new config's run continues from the source run's history up to the fork point."""
    from rsi import fork as FK
    cfg = load_run_config(args.config)
    at = args.at if args.at in ("first_adoption", "end") else int(args.at)
    info = FK.fork(args.from_run_dir, cfg, at)
    print(json.dumps({k: (v if k != "lost_jobs" else len(v)) for k, v in info.items()}, indent=1))
    return 0


def cmd_node(args) -> int:
    cfg = _config(args)
    run = _open_run(cfg)
    st = run.state
    n = st["nodes"].get(args.node_id)
    if n is None:
        raise CLIError(f"unknown node {args.node_id}")
    print(f"# Node {n['id']} ({n['kind']}, family {n['family']}) — {n['status']}"
          + (f" (cause {n['stop_cause']})" if n.get("stop_cause") else ""))
    print(f"parents: {', '.join(n['parents']) or '-'}; fidelity {n.get('fidelity')}; seeds {n.get('seeds')}")
    print(f"hypothesis: {n.get('hypothesis') or '-'}")
    if n.get("proposal"):
        print("proposal: " + json.dumps(n["proposal"], sort_keys=True))
    print(f"commit: {n.get('commit') or '-'}  workspace: {json.dumps(n.get('workspace_ref'))}")
    print(f"config: {json.dumps(n.get('config') or {}, sort_keys=True)}")
    print("status history: " + " -> ".join(h["status"] for h in n["status_history"]))
    if n.get("commit") and (cfg.run_dir / "workspace" / ".git").exists():
        from rsi.evolve.workspace import GitError, Workspace
        try:
            print(Workspace(cfg.run_dir / "workspace", cfg.run_dir / "worktrees").show_stat(n["commit"]).rstrip())
        except GitError as e:
            print(f"(git: {e})")
    print("jobs:")
    for k in n["jobs"]:
        j = st["jobs"].get(k, {})
        print(f"  {k}: {j.get('purpose')} {j.get('state')} gpu {j.get('gpu_type')} exit {j.get('exit_code')} "
              f"outputs {j.get('outputs_dir')}")
    print("curves (last points):")
    for jk, curves in sorted(n["metrics"].items()):
        for name, series in sorted(curves.items()):
            tail = ", ".join(f"{s}:{v:.4g}" if isinstance(v, (int, float)) else f"{s}:{v}" for s, v in series[-5:])
            print(f"  {jk} {name} ({len(series)} points): {tail}")
    print("scores: " + (", ".join(f"{s['split']}/{s['metric']}={s['value']:.6g} (seed {s.get('seed')})"
                                  for s in n["scores"]) or "-"))
    card = M.latest(run, "card", M.card_id(n["id"])) if n.get("card_id") else None
    if card is not None:
        print(RD.render_card(card, stale=M.is_stale(card, st), full=True))
    else:
        print("card: -")
    print("audit flags: " + ("; ".join(f"{f['severity']}: {f['reason']}" for f in n["flags"]) or "-"))
    return 0


def search(run, query: str, limit: int = 20) -> list[tuple[float, str, str]]:
    """(score, id, line) over latest cards and node hypotheses/titles; token overlap with the query."""
    q = tokenize(query)
    if not q:
        return []
    st = run.state
    out = []
    cards = {c.node_id: c for c in M.all_latest(run, "card")}
    for nid, n in st["nodes"].items():
        title = (n.get("proposal") or {}).get("title", "")
        text = " ".join([n["family"], title, n.get("hypothesis") or ""])
        c = cards.get(nid)
        if c is not None:
            text += " " + " ".join([c.change_summary, c.verdict, c.lesson])
        toks = tokenize(text)
        hit = len(q & toks)
        if hit:
            score = hit / len(q) + 0.1 * (c is not None)
            line = f"{nid} [{n['family']}, {n['status']}] {title or (n.get('hypothesis') or '')[:80]}"
            if c is not None:
                line += f" | card: {c.verdict}: {c.lesson[:100]}"
            out.append((round(score, 6), nid, line))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out[:limit]


def cmd_search(args) -> int:
    run = _open_run(_config(args))
    hits = search(run, args.query, args.limit)
    for score, _, line in hits:
        print(f"{score:.2f}  {line}")
    if not hits:
        print("no match")
    return 0


def cmd_views(args) -> int:
    run = _open_run(_config(args))
    for p in M.rebuild_views(run):
        print(p)
    return 0


def cmd_verify(args) -> int:
    run = _open_run(_config(args))
    problems = []
    try:
        run.verify()
    except AssertionError as e:
        problems.append(str(e))
    problems += M.audit_memory(run)
    for p in problems:
        print(f"PROBLEM: {p}")
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return EXIT_PROBLEMS if problems else 0


def cmd_rollback_view(args) -> int:
    run = _open_run(_config(args))
    if not 0 <= args.seq <= run.log.last_seq:
        raise CLIError(f"--seq must be within 0..{run.log.last_seq}")
    st = run.rebuild(upto_seq=args.seq)
    d = _status_dict(st)
    if args.json:
        print(json.dumps(d, sort_keys=True, indent=1))
    else:
        print(f"(read-only view as of event {args.seq}; the log is not modified)")
        _print_status(d)
    return 0


# -- commands: development phase -----------------------------------------------------------------------------------
def cmd_intervene(args) -> int:
    run = _open_run(_config(args))
    ev = run.emit("intervention", {"by": args.by or getpass.getuser(), "text": args.text})
    print(f"intervention logged as event {ev['seq']}")
    return 0


def cmd_refund(args) -> int:
    """Take back the GPU-h of charged jobs that were lost to an infrastructure failure the framework did not catch
    itself (e.g. a framework bug found later); logged as ``budget_refunded`` with the reason."""
    from rsi.sched import accounting as ACC
    run = _open_run(_config(args))
    for key in args.job:
        d = ACC.refund(run, key, args.reason, by=args.by or getpass.getuser())
        print(f"{key}: " + (f"{d['gpu_h_a100eq']:.4f} A100-eq GPU-h refunded" if d else "not charged or already refunded"))
    return 0


def _dev_driver(args):
    cfg = _config(args)
    _open_run(cfg)
    d = build_driver(cfg, mode="init")
    d.start()
    return d


def cmd_propose(args) -> int:
    d = _dev_driver(args)
    if args.from_node:   # dev phase: re-create a node's proposal unchanged (e.g. after a false-positive audit)
        src = d.state["nodes"].get(args.from_node)
        if src is None or not src.get("proposal"):
            raise CLIError(f"no proposal recorded for node {args.from_node}")
        raw = dict(src["proposal"])
    else:
        missing = [k for k in ("family", "title", "hypothesis") if not getattr(args, k)]
        if missing:
            raise CLIError(f"--{', --'.join(missing)} required (or --from-node)")
        raw = {"family": args.family, "title": args.title, "hypothesis": args.hypothesis,
               "parents": args.parents or [], "checkpoints": args.checkpoints or [], "tags": args.tags or [],
               "kind": "composition" if args.composition else "proposal"}
    prop, err = d.validate_proposal(raw)
    if err:
        raise CLIError(err)
    nid = d.create_node(prop, created_by=f"human:{d.state['last_seq'] + 1}")
    print(nid)
    return 0


def cmd_revive(args) -> int:
    """Dev phase: a node failed for an infrastructure reason (no job ran, or the backend's software was wrong): mark
    its failed latest jobs LOST (the driver then resubmits them) and put it back into the pipeline. Logged as an
    intervention with the reason."""
    d = _dev_driver(args)
    st = d.state
    n = st["nodes"].get(args.node)
    if n is None or n["status"] not in ("failed",):
        raise CLIError(f"node {args.node} is not failed")
    lost = []
    for purpose in ("dryrun", "train"):
        for j in d.latest_jobs(args.node, purpose).values():
            if j["state"] in ("FAILED", "TIMEOUT"):
                lost.append(j["key"])
    if not lost:
        raise CLIError(f"node {args.node} has no failed job to retry")
    d.run.emit("intervention", {"by": "human", "text": f"revive {args.node}: {args.reason} (jobs {', '.join(lost)})"})
    for k in lost:
        d.run.emit("job_retry", {"key": k, "node_id": args.node, "reason": args.reason})
    dry = d.latest_jobs(args.node, "dryrun").get(None)
    status = "ready" if dry is not None and dry["state"] == "COMPLETED" and dry["key"] not in lost else "implemented"
    d.run.emit("node_status", {"node_id": args.node, "status": status, "cause": "revived", "reason": args.reason})
    print(f"{args.node}: {status}; retry {', '.join(lost)}")
    return 0


def cmd_implement(args) -> int:
    d = _dev_driver(args)
    try:
        sha = d.record_implementation(args.node_id, args.commit)
    except (KeyError, ValueError) as e:
        raise CLIError(str(e)) from None
    print(f"{args.node_id} implemented at {sha}")
    return 0


def cmd_card(args) -> int:
    cfg = _config(args)
    run = _open_run(cfg)
    if args.node_id not in run.state["nodes"]:
        raise CLIError(f"unknown node {args.node_id}")
    card = M.make_card(run.state, args.node_id, change_summary=args.summary, verdict=args.verdict,
                       lesson=args.lesson)
    try:
        M.write_card(run, card)
    except M.MemoryValidationError as e:
        for r in e.reasons:
            print(f"REJECTED: {r}")
        return EXIT_PROBLEMS
    print(f"{card.id} written (version {card.version})")
    return 0


# -- parser ----------------------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="run config YAML")
    common.add_argument("--run-dir", help="run directory (contains run.yaml); default $RSI_RUN_DIR")
    drive = argparse.ArgumentParser(add_help=False)
    drive.add_argument("--dry", action="store_true", help="fake cluster + scripted fake LLM (offline)")
    drive.add_argument("--live", action="store_true", help="real Slurm backends and LLM calls from the config")

    p = argparse.ArgumentParser(prog="rsi", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", parents=[common], help="freeze the config and initialise the run")
    s.set_defaults(fn=cmd_init)
    s = sub.add_parser("run", parents=[common, drive], help="drive the loop")
    s.add_argument("--max-ticks", type=int, default=None)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("tick", parents=[common, drive], help="one tick")
    s.set_defaults(fn=cmd_tick)
    s = sub.add_parser("status", parents=[common], help="phase, ledger, nodes, buffer, running jobs")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("analyze", parents=[common], help="post-hoc analysis (results and discussion numbers)")
    s.add_argument("--out", default=None)
    s.add_argument("--threshold", type=float, action="append",
                   help="reported score to reach (repeatable; default: the task's human reference)")
    s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("fork", help="branch a run at an event (e.g. the fixed-C0 arm at the first method adoption)")
    s.add_argument("--from-run-dir", required=True)
    s.add_argument("--config", required=True, help="run config of the branch (new run_id, policy_overrides)")
    s.add_argument("--at", default="first_adoption", help="first_adoption | end | <event seq>")
    s.set_defaults(fn=cmd_fork)
    s = sub.add_parser("node", parents=[common], help="raw (L0) view of one node")
    s.add_argument("node_id")
    s.set_defaults(fn=cmd_node)
    s = sub.add_parser("search", parents=[common], help="lexical search over cards and hypotheses")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_search)
    s = sub.add_parser("views", parents=[common], help="regenerate markdown memory views")
    s.set_defaults(fn=cmd_views)
    s = sub.add_parser("verify", parents=[common], help="replay and memory audit")
    s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("rollback-view", parents=[common], help="state summary at an earlier event (read-only)")
    s.add_argument("--seq", type=int, required=True)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_rollback_view)
    s = sub.add_parser("intervene", parents=[common], help="log a human intervention")
    s.add_argument("--text", required=True)
    s.add_argument("--by", default=None)
    s.set_defaults(fn=cmd_intervene)
    s = sub.add_parser("refund", parents=[common], help="take back the GPU-h of jobs lost to an infrastructure failure")
    s.add_argument("--job", action="append", required=True, help="job key (repeatable)")
    s.add_argument("--reason", required=True)
    s.add_argument("--by", default=None)
    s.set_defaults(fn=cmd_refund)
    s = sub.add_parser("propose", parents=[common], help="dev phase: create a proposal node")
    s.add_argument("--family")
    s.add_argument("--title")
    s.add_argument("--hypothesis")
    s.add_argument("--from-node", help="copy the full proposal of this node")
    s.add_argument("--parents", nargs="*")
    s.add_argument("--checkpoints", nargs="*", help="nodes whose trained models the candidate reuses")
    s.add_argument("--tags", nargs="*")
    s.add_argument("--composition", action="store_true")
    s.set_defaults(fn=cmd_propose)
    s = sub.add_parser("revive", parents=[common], help="dev phase: retry a node that failed for infrastructure")
    s.add_argument("node")
    s.add_argument("--reason", required=True)
    s.set_defaults(fn=cmd_revive)
    s = sub.add_parser("implement", parents=[common], help="dev phase: record a node's implementation commit")
    s.add_argument("node_id")
    s.add_argument("--commit", required=True)
    s.set_defaults(fn=cmd_implement)
    s = sub.add_parser("card", parents=[common], help="dev phase: write a node's card")
    s.add_argument("node_id")
    s.add_argument("--summary", required=True)
    s.add_argument("--verdict", required=True, choices=list(M.VERDICTS))
    s.add_argument("--lesson", required=True)
    s.set_defaults(fn=cmd_card)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (CLIError, ConfigError) as e:
        print(f"rsi: error: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
