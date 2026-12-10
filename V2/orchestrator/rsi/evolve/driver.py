"""Loop B driver: the main loop of a run, one deterministic ``tick()`` at a time (ARCHITECTURE.md §8).

Every decision goes through a decision slot (``rsi.evolve.slots``, fed by the views in ``rsi.evolve.phases``) or an
LLM role (``rsi.llm.roles``); this module only sequences them, records them as events and enforces the
infrastructure rules (budget, audit, idempotency). Each stage of Loop B is a small method so it can be reworked
without touching the others.

Tick stages
-----------
0. ``_recover_submissions``  pending submit intents (crash between intent and ``job_submitted``) are reconciled
                              through ``Pool.submit`` (adopt the cluster job or resubmit), before anything else.
1. ``_ingest``               ``Pool.poll`` (job_state, budget_charged) + ``Pool.ingest_metrics`` (metric).
2. ``_decide_jobs``          per node: kills are enforced (STOP file + cancel), dry-run outcome -> ready/failed,
                              queued/running status, ``score`` from trusted_result.json, ``early_stop`` slot (ours),
                              completion -> ``promote`` slot (ours: extra seed / done) or done/failed.
   ``_ingest_costs``         cost.json of finished cost jobs -> ``cost_measured`` (+ cap flag/note).
6a ``_dispatch``             free GPUs are filled from the existing buffer before any LLM work starts (refinement
                              of §8: a long LLM session must not leave GPUs idle).
   ``_harvest``              record LLM calls that finished on worker threads (see "LLM concurrency").
3. ``_write_cards``          ours: analyst card for every finished node (numbers from State, prose validated).
4. ``_phase``                ``phase_switch`` slot -> ``phase_changed``; ours: strategist review + Loop C stub at
                              each boundary; a control node is created for a fidelity that has none.
5. ``_supply``               if the pipeline is below ``buffer.ready_target``: ours: ``allocate`` slot ->
                              researcher; baseline: baseline_agent (proposals, stops, notes). Then every pipeline
                              node advances: developer (own worktree, one commit) -> reviewer.
6b ``_dispatch``             dry-runs of approved candidates first (they unblock the pipeline), then cost
                              measurements, then pending seeds of in-flight nodes, then ready nodes (controls
                              first); every submission passes ``supervise.budget.check_submission`` and, for
                              training, the inference-cost gate (``_cost_gate``).

LLM concurrency
---------------
A tick never waits for a model session. ``_llm`` builds the request on the main thread, ``Router.begin`` writes the
intent, and ``Router.execute`` runs on a bounded ``ThreadPoolExecutor`` (``options.llm_workers``, default 3, raised
towards ``options.llm_workers_max`` while GPUs wait for candidates: ``Driver.llm_cap``); the step returns ``inflight``. At most one call per node is in flight (the developer owns its worktree) and one per
round/phase key (attempt keys are sequential). Each tick, ``_harvest`` records finished calls in key order
(``Router.finish``: llm_call events, activity_completed/failed — all events are emitted on the main thread, Run.emit
is not thread-safe), and the stage that launched a call applies its result when it runs next and finds the recorded
activity — exactly the resume path. A rate-limited outcome pauses new launches until ``retry_at`` (stored in a
``note kind=llm_rate_limited``, re-read on restart); auth errors stop supply (needs_human). A crash leaves the calls
in flight as pending intents; the next process re-launches them under the same keys (the developer's worktree is
hard-reset first). ``options.llm_sync=True`` runs every call inline in the tick (the pre-concurrency behaviour, used
by the determinism and tick-by-tick tests and by ``rsi tick``). Run end and ``max_ticks`` drain in-flight calls
(up to ``llm_drain_s``) so their results are recorded.

Trusted scoring and inference cost (ARCHITECTURE.md §3, §8)
------------------------------------------------------------
Every train/dry-run job is two phases in one script: the candidate command in the sandbox
(``supervise.sandbox.wrap_command``), then ``task.yaml: evaluator.command`` outside it, which writes
``trusted_result.json``. Scores come only from that file. Candidate-written ``metrics.jsonl`` curves are used for
early stopping only: a candidate faking its curve can at most avoid an early kill, never improve its score. Cost
jobs (``task.yaml: cost_meter``; pinned to the cost hardware by the pool) measure a node's predict entry; a node
about to become the incumbent, and every node finishing in the final phase, is measured. Measured > explore cap ->
excluded from incumbency; final pick = best node measured within the final cap.

Crash safety
------------
Nothing is kept only in memory: every stage derives what to do from State, and every side effect is either an
event, an activity (``Run.activity``: LLM calls, job submissions, allocation decisions, round/phase applications) or
an idempotent file operation (git with fixed dates -> identical commits; STOP files; cancels). A crash at any point
leaves either a completed record (reused on resume, never re-executed) or a pending intent (re-executed: LLM calls are
repeated at most once per crash, job submissions are reconciled with the cluster first). Steps that emit several
events (proposal rounds, phase reviews, baseline rounds) run inside a step activity and are written so a re-execution
skips what already happened. ``Driver(...)`` on the same run dir after a crash continues exactly where the log ends.

In-memory state is limited to throttles (auth block, notes already emitted, cancels already sent) and the calls
in flight; losing it on a crash only causes one extra attempt (in-flight calls are re-run once). The rate-limit
pause is restored from the log.
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import shlex
import shutil
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import yaml

from rsi import memory as M
from rsi.config import TRAIN_REPORT, ConfigError, RunConfig, Task, load_run_config
from rsi.core import ids
from rsi.core import state as S
from rsi.llm.base import AuthError, LLMResult, RateLimited, check_git_access
from rsi.llm.router import AttemptOutcome, LLMTicket
from rsi.llm.router import attempt_of as ids_attempt
from rsi.sched import accounting as ACC
from rsi.sched.base import EXIT_CODE_FILE, STAGED_INPUTS_DIR, JobSpec, SubmitError
from rsi.sched.pool import SUBMIT_KIND, spec_from_job
from rsi.supervise import budget as B
from rsi.supervise import permissions as P
from rsi.supervise.audit import AuditPolicy, audit_result
from rsi.supervise.dataview import build_data_view
from rsi.supervise.sandbox import argv_wrap, wrap_command

from . import loop_a as LA
from . import methods as MT
from . import pacer as PC
from . import phases as PH
from . import plain as PL
from . import composer as CP
from . import potential as POT
from .slots import SLOTS
from .workspace import SMOKE_DIR, GitError, Workspace

SMOKE_JOBS = "jobs"     # <worktree>/.smoke/jobs/<id>/{src,out,request.json,status.json}: smoke jobs (_serve_smoke)
SMOKE_CLIENT = Path(__file__).with_name("smoke_client.py")     # installed as .smoke/bin/rsi-smoke

log = logging.getLogger("rsi.evolve.driver")

TERMINAL = S.TERMINAL_NODE_STATUSES
PIPELINE = ("proposed", "implementing", "implemented", "dryrun", "ready")
IMPL_PENDING = "implementation evidence pending"
ABORT_EXIT = 3   # a candidate's pre-registered abort rule ended its run (developer contract: exit 3, "ABORT: <reason>")
# failures of the environment before a job ran (submission, workspace, reviewer unavailable): revivable by the manager
INFRA_CAUSES = ("submit", "workspace", "review_error")
INFLIGHT = ("queued", "running")
ACTIVE_JOB = ("PENDING", "RUNNING")
CONTROL_KINDS = PH.CONTROL_KINDS
PROPOSAL_KINDS = PH.PROPOSAL_KINDS
STOP_FILE = "STOP"
UNCOUNTED_ERRORS = ("RateLimited", "AuthError")   # failures that do not use up an LLM attempt
SELF_WAIT = "past its reserved share"   # the router's own reserve rule (router.execute): no model was called

# Infrastructure knobs (not research policy). Override with Driver(options={...}).
DEFAULT_OPTIONS: dict[str, Any] = {
    "llm_max_attempts": 3,          # counted failures (schema, timeout, ...) per LLM step before giving up
    "llm_max_total_attempts": 50,   # hard cap including rate-limited attempts
    "card_max_attempts": 2,         # analyst attempts before a fallback card (verdict from the numbers)
    "result_grace_s": 1800.0,       # wait this long after a job ended for result.json (remote output sync)
    "job_retries_lost": 1,          # resubmissions of a train/dry-run job whose node was LOST
    "env_mismatch_backends": [],   # backends whose software differs from the main one: env failures there retry elsewhere
    "small_gpu_types": ["turing", "pascal", "a100_1g.10gb"],   # a train job that runs out of memory or time on
                                    # one of these is resubmitted once with gpu="large" (A100/H100 class)
    "diff_max_chars": 30000,
    "tree_per_family": 1000,        # rows per family in the baseline experiment table
    "max_tags": 8,
    "max_checkpoint_nodes": 16,     # nodes whose trained models one candidate may reuse (field checkpoints)
    "keep_snapshots": 5,
    "llm_workers": 3,               # concurrent LLM sessions (worker threads); see "LLM concurrency" above
    "llm_workers_max": 6,           # more sessions (up to this) while free GPUs outnumber the ready candidates: the
                                    # supply pipeline, not the GPUs, was the bottleneck of the DOWSER dev run
    "llm_sync": False,              # True: run every LLM call inline in the tick (deterministic; tests, `rsi tick`)
    "llm_drain_s": 3600.0,          # at run end / max_ticks: wait this long for in-flight LLM sessions
    # hard stop at this LLM spend (CLI-reported total, USD); None: none. An infrastructure limit set by the user: no
    # role is told about it (the search has to converge on its own); at the limit in-flight calls and jobs are
    # cancelled and the run finishes with its best result (dowser-m3c: $80)
    "llm_usd_stop": None,
    "max_queued_per_backend": 1,    # our GPU jobs allowed to wait in one cluster's queue (rsi.sched.pool.Pool.pick)
    "repost_after_s": 1800.0,       # a train/dry-run job still pending after this while a GPU it may use is free now
                                    # (another backend, or another GPU type of the same one) is cancelled and resubmitted
    "repost_max": 2,
    "probe_new_backends": True,     # a backend without a scored job yet takes one train/dry-run job at a time
    "suspect_sigma": 10.0,          # a rejected candidate this many sigma below the incumbent is flagged suspect_result                # reposts per job slot (node, purpose, seed)
}

SEL_MAX_FRAC = 0.5      # at most this share of the unlabelled pool may move into the selection pool (frozen)


def _fmt_num(x: Any) -> str:
    return "-" if x is None else f"{float(x):.3g}"


REMEDY_STATUSES = ("tested", "weak", "untested", "outside_phase", "ruled_out")
REMEDY_MAX_ITEMS = 30


def clean_remedy_map(raw: Any) -> list[dict]:
    """The researcher's ``remedy_map`` (error component -> remedy type -> status), validated leniently: malformed
    items are dropped and the size is capped; a bad map never fails the call (dowser-A2m4: rewritten as free text in
    every call, the statuses drifted, a confounded test turned into "ruled out" two calls later)."""
    out = []
    for it in raw if isinstance(raw, list) else []:
        if not isinstance(it, dict):
            continue
        err, typ = (" ".join(str(it.get(k) or "").split())[:160] for k in ("error", "type"))
        status = "_".join(str(it.get("status") or "").strip().lower().replace("-", " ").split())
        ev = it.get("evidence")
        ev = "; ".join(map(str, ev)) if isinstance(ev, list) else str(ev or "")
        if err and typ and status in REMEDY_STATUSES:
            out.append({"error": err, "type": typ, "status": status, "evidence": " ".join(ev.split())[:300]})
        if len(out) >= REMEDY_MAX_ITEMS:
            break
    return out


TRUSTED_RESULT = "trusted_result.json"   # written by the task's evaluator (phase 2 of a job), never by candidates
COST_FILE = "cost.json"                  # written by the task's cost meter
JOB_TMP = "_tmp"                         # per-job temp dir (inside outputs_dir), removed before the evaluator runs
PREDICT_DIR = "predict"                  # cost jobs: the candidate's predict entry writes here, not in outputs_dir
CHECKPOINT_DIR = STAGED_INPUTS_DIR        # staged models of earlier nodes (node field checkpoints), removed after the job
MODEL_MANIFEST = "model_manifest.json"    # inventory of a training job's model/ (file names, tensor keys, shapes)
_MANIFEST_SCRIPT = Path(__file__).with_name("model_manifest.py")
# Paths the sandboxed candidate may write (expanded by the sandbox launcher at run time on the node where the job
# runs, so the same script works wherever the backend puts the outputs/worktree, e.g. on a remote cluster).
_CANDIDATE_WRITABLE = ("$RSI_OUTPUTS_DIR", "$RSI_WORKDIR", f"$RSI_OUTPUTS_DIR/{JOB_TMP}")
_PREDICT_WRITABLE = ("$RSI_PREDICT_OUT", "$RSI_WORKDIR", f"$RSI_OUTPUTS_DIR/{JOB_TMP}")
_JOB_RE = re.compile(r"^(?P<node>[^:]+):(?P<purpose>train|dryrun|costcal|cost|smoke)(?::s(?P<seed>-?\d+))?(?::r(?P<retry>\d+))?$")
_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_TAG_RE = re.compile(r"[^a-z0-9_-]+")


def job_key(node_id: str, purpose: str, seed: int | None = None, retry: int = 0) -> str:
    """Deterministic job key: ``<node>:train:s<seed>[:r<retry>]``, ``<node>:dryrun[:r<retry>]``,
    ``<node>:cost[:r<retry>]`` or ``<node>:smoke[:r<n>]`` (a developer session's n-th smoke job)."""
    k = f"{node_id}:{purpose}"
    if seed is not None:
        k += f":s{int(seed)}"
    if retry:
        k += f":r{int(retry)}"
    return k


def parse_job_key(key: str) -> dict | None:
    m = _JOB_RE.match(key or "")
    if not m:
        return None
    return {"node": m.group("node"), "purpose": m.group("purpose"),
            "seed": int(m.group("seed")) if m.group("seed") is not None else None,
            "retry": int(m.group("retry") or 0)}


def safe_name(key: str) -> str:
    return _SAFE_RE.sub("_", key).strip("_") or "x"


def _fingerprint(files: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for f in files:
        try:
            data = Path(f).read_bytes()
        except OSError:
            data = b"<missing>"
        try:
            rel = str(Path(f).relative_to(root))
        except ValueError:
            rel = str(f)
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()[:16]


def _read_json_file(directory: str | None, name: str) -> Any:
    """JSON content of ``directory/name``; None when missing, unreadable, not a regular file (a symlink planted by
    candidate code is refused) or not valid JSON."""
    if not directory:
        return None
    p = Path(directory) / name
    try:
        if p.is_symlink() or not p.is_file():
            return None
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def deep_merge(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out



@dataclass
class Outcome:
    """Result of one LLM step: ok (result available), deferred (try later: paused/rate-limited/auth/no free worker),
    inflight (the call runs on a worker thread; its result is recorded by a later harvest), failed (this attempt
    failed; the next tick uses a new attempt key) or gave_up (attempts exhausted)."""
    status: str
    result: LLMResult | None = None
    key: str | None = None
    attempt: int = 0
    high: bool = False            # a high-severity audit finding on this call
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def waiting(self) -> bool:
        """Nothing to apply now: the caller returns and looks again next tick."""
        return self.status in ("deferred", "failed", "inflight")


@dataclass
class _InFlight:
    """One LLM call running on a worker thread (main-thread bookkeeping only)."""
    key: str
    role: str
    node_id: str | None
    ticket: LLMTicket
    future: Any
    workdir: Path
    launched_ts: float = 0.0


class Driver:
    def __init__(self, run, cfg: RunConfig, task: Task, *, pool, router, roles,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 policy: dict | None = None, options: dict | None = None, slots: dict | None = None,
                 executor: Any = None):
        self.run, self.cfg, self.task = run, cfg, task
        run.given_numbers = [p.value for p in M.numcheck.extract_numbers(task.brief)]   # e.g. the human reference
        self.pool, self.router = pool, router
        # a policy variant's own prompts and output schemas (``RoleRegistry.variant``)
        self.roles = roles.variant(cfg.policy_variant) if getattr(cfg, "policy_variant", None) else roles
        self.clock, self._sleep = clock, sleep
        self.arm = cfg.arm
        self.ours = cfg.arm == "ours"
        self.base_policy = copy.deepcopy(policy if policy is not None else cfg.policy())
        self.policy = copy.deepcopy(self.base_policy)
        self.opts = {**DEFAULT_OPTIONS, **(options or {})}
        self.slots = {**SLOTS, **(slots or {})}
        self.framework = Path(cfg.framework_root)
        self.ws = Workspace(run.dir / "workspace", run.dir / "worktrees")
        self.data_view = run.dir / "data_view"
        self.limits = B.BudgetLimits.from_config(self.budget_config())
        self.hidden = P.hidden_paths_for_task(
            {"hidden": task.hidden_paths, "visible": task.spec.get("visible_paths") or [],
             "eval_dir": task.spec.get("eval_dir", "eval")},
            task_dir=task.root, run_dir=run.dir, runs_root=cfg.runs_root, framework_root=cfg.framework_root)
        self.phases = list(self.policy.get("phases") or [{"name": "main", "budget_frac": 1.0}])
        self._check_task()
        # throttles (in memory only; see the module docstring)
        self._paused_until = 0.0       # subscription pause (rate limit or the router's reserve rule)
        self._api_paused_until: dict[str, float] = {}   # API backend -> pause (its own rate limit): its roles wait
        self._baseline_idle: tuple[int, float] = (-1, 0.0)   # (round, since): the baseline agent idles by choice
        self._self_paused = False       # the pause is the router's own reserve rule (re-checked every tick)
        self._auth_blocked = False
        self._llm_blocked_tick = False
        self._noted: set = set()
        self._composer_gave_up: set[str] = set()   # composer questions whose call gave up (asked; not repeated)
        self._backend_alive: dict[str, tuple[bool, float]] = {}   # backend -> (alive, since)
        self._cancelled: set[str] = set()
        self._audited: dict[str, bool] = {}
        self._result_missing: set[str] = set()
        self._items_scan_ts = -1e18                # last scan for per-item values added after a job was scored
        self._card_failed: set[str] = set()
        self._card_rejections: dict[str, list[dict]] = {}   # node -> validation reasons of its rejected cards
        self._settings_cache: dict[tuple[str, str], str] = {}
        self._submit_checked: set[str] = set()     # completed submit activities known to have job_submitted
        self._checked_out: dict[str, str] = {}     # node -> commit its worktree was verified at (this process)
        self._log_size = -1                        # events.jsonl size after our last tick (external-writer check)
        self._started = False
        self._cost_missing: set[str] = set()       # cost jobs that completed without a readable cost.json
        self._oom_cache: dict[str, bool] = {}       # job key -> its log shows a CUDA out-of-memory error
        self._env_cache: dict[str, bool] = {}       # job key -> it failed on a mismatched backend's software
        self._cost_submit_failed: set[str] = set() # cost jobs whose submission failed for good (this process)
        self._idle_at_call: bool | None = None     # ``_search_idle`` before the manager answer being applied
        self._cost_wanted_cache: tuple[int, list[str]] = (-1, [])
        self._sandbox_noted = False
        self._pace_question: dict | None = None     # set by _phase when curve pacing asks the manager
        self._cancel_sent: set[str] = set()         # LLM sessions asked to stop (closed families)
        self._cards: dict[str, dict] | None = None
        # LLM worker pool (see "LLM concurrency" in the module docstring)
        self._executor = executor                  # injected (tests) or created on first use
        self._own_executor = executor is None
        self._inflight: dict[str, _InFlight] = {}  # activity key -> call running on a worker thread
        snap = run.latest_snapshot()
        self._last_snapshot = int(snap.stem.split("_")[1]) if snap is not None else 0
        # Loop C's own control methods (level 3 self-improvement; rsi.evolve.methods), rebuilt from the log
        self.cmethods = MT.MethodRegistry(run.artifacts, lambda kind, **d: run.emit("note", {"kind": kind, **d}),
                                          self._run_method)
        self._plateau_cache: tuple | None = None
        self._prior_cache: tuple | None = None
        self._method_count = -1
        self._library: dict[str, dict] | None = None
        self._foreign_jobs: set[str] = set()     # jobs inherited from the run this one was forked from (rsi.fork)
        self._sel_added: list[tuple[int, float, list[str]]] = []   # (seq, ts, items) of each selection expansion
        self._sel_cfg_cache: dict | None = None
        self._replay_log()
        self._extend_visible()
        self._install_method_hooks()

    def _extend_visible(self) -> None:
        """Carve-outs known only after the log is read: the LLM runtimes' own installations (``install_dirs``), and
        for a fork the diagnostics and logs of the jobs it inherited, which stay in the source run's directory (hidden
        as another run). Only those: the source run also holds the jobs of the discarded branch."""
        extra = [d for b in self._llm_backends() for d in (getattr(b, "install_dirs", lambda: [])() or [])]
        for k in sorted(self._foreign_jobs):
            od = (self.state["jobs"].get(k) or {}).get("outputs_dir")
            if od and not Path(od).resolve().is_relative_to(self.run.dir.resolve()):
                extra.append(str(Path(od) / "diagnostics"))
                extra += [str(f) for f in sorted(Path(od).glob("slurm-*.out"))]
        if extra:
            h = self.hidden
            self.hidden = P.HiddenPaths.of(h.hidden, list(h.carve_outs) + extra, h.secret, h.internal)

    # == configuration ================================================================================================
    def budget_config(self) -> dict:
        """Budget limits: task.yaml ``budget`` overridden by the run config; inference caps from task.yaml
        ``inference`` (else ``human_reference.infer_s_per_img`` and the policy's ``inference_cost_cap``)."""
        budget = {**(self.task.spec.get("budget") or {}), **(self.cfg.budget or {})}
        inf = dict(self.task.spec.get("inference") or {})
        caps = self.base_policy.get("inference_cost_cap") or {}
        mean, _ = self.human_reference_cost()
        if "reference_s_per_img" not in inf and mean is not None:
            inf["reference_s_per_img"] = mean
        inf.setdefault("cap_explore", caps.get("explore", 5.0))
        inf.setdefault("cap_final", caps.get("final", 1.0))
        return {"budget": budget, "inference": inf}

    def human_reference_cost(self) -> tuple[float | None, float | None]:
        """(mean, median) per-image inference cost of the human reference, from task.yaml ``human_reference``:
        ``infer_s_per_img: <mean>`` or ``infer_s_per_img: {mean, median}``, optionally
        ``infer_s_per_img_median``. Caps apply to the mean; the median is reported alongside."""
        ref = self.task.human_reference.get("infer_s_per_img")
        median = self.task.human_reference.get("infer_s_per_img_median")
        mean = None
        if isinstance(ref, dict):
            mean, median = ref.get("mean"), ref.get("median", median)
        elif ref is not None:
            mean = ref
        return (float(mean) if mean is not None else None, float(median) if median is not None else None)

    def reference_median(self) -> float | None:
        return self.human_reference_cost()[1]

    def _check_task(self) -> None:
        spec = self.task.spec
        fid = spec.get("fidelity") or {}
        if len(fid) > 1 and spec.get("default_fidelity") not in fid:
            # default_fidelity() would fall back to the alphabetically first one, not the top fidelity
            raise ConfigError("task.yaml with several fidelities needs default_fidelity (one of "
                              f"{sorted(fid)})")
        ev = spec.get("evaluator")
        if not isinstance(ev, dict) or not isinstance(ev.get("command"), str) or not ev["command"].strip():
            raise ConfigError("task.yaml needs evaluator.command: the trusted scorer run after the candidate in every "
                              "train job (scores are never read from candidate output)")
        if not isinstance(ev.get("predictions", []), list):
            raise ConfigError("task.yaml evaluator.predictions must be a list of file names in the outputs dir")
        cm = spec.get("cost_meter")
        if cm is not None and (not isinstance(cm, dict) or not isinstance(cm.get("command"), str)
                               or int(cm.get("time_limit_min", 30)) <= 0):
            raise ConfigError("task.yaml cost_meter needs {command, gpu?, cpus?, time_limit_min > 0}")
        if cm is not None and int(cm.get("time_limit_min", 30)) > self.limits.job_time_cap_min:
            # every cost job would be refused, nothing measured, and (with a cost meter) no node could ever become
            # incumbent or final
            raise ConfigError(f"task.yaml cost_meter.time_limit_min {cm.get('time_limit_min')} exceeds the per-job "
                              f"cap budget.job_time_cap_min {self.limits.job_time_cap_min:g}")
        if cm is not None and not isinstance((spec.get("commands") or {}).get("predict"), str):
            raise ConfigError("task.yaml cost_meter needs commands.predict (the candidate's predict entry)")
        dgpu = str((spec.get("dryrun") or {}).get("gpu", (spec.get("resources") or {}).get("gpu", "any")))
        if dgpu not in ("none", "any", "a100"):
            raise ConfigError("task.yaml dryrun.gpu must be none|any|a100")
        if not isinstance((spec.get("dryrun") or {}).get("require_score", False), bool):
            raise ConfigError("task.yaml dryrun.require_score must be true or false")
        cmds = spec.get("commands") or {}
        if not isinstance(cmds.get("train"), str):
            raise ConfigError("task.yaml needs commands.train (str.format fields: seed, steps, fidelity, node_id)")
        sample = {"seed": 0, "steps": 1, "fidelity": "x", "node_id": "n0001", "purpose": "train", "task_dir": "/t",
                  "eval_dir": "/t/eval", "outputs": "/o", "result": "/o/r.json"}
        templates = [(f"commands.{k}", v) for k, v in cmds.items()] + [("evaluator.command", ev["command"])]
        if cm is not None:
            templates.append(("cost_meter.command", cm["command"]))
        for name, tmpl in templates:
            try:
                str(tmpl).format_map(sample)
            except (KeyError, IndexError, ValueError) as e:
                raise ConfigError(f"task.yaml {name}: bad template field {e}") from None
        fid = spec.get("fidelity")
        if not isinstance(fid, dict) or not fid or not all(isinstance(v, dict) for v in fid.values()):
            raise ConfigError("task.yaml fidelity must map names to {steps, time_limit_min, gpu_h_est?}")
        for name, f in fid.items():
            if int(f.get("time_limit_min", 0)) <= 0:
                raise ConfigError(f"task.yaml fidelity.{name}.time_limit_min must be positive")
        if not isinstance(spec.get("seeds"), list) or not spec["seeds"]:
            raise ConfigError("task.yaml seeds must be a non-empty list of integers")
        if self.base_seeds < 1:
            raise ConfigError("default_seeds must be >= 1")

    def _replay_log(self) -> None:
        """Restore what lives in the log but not in State: Loop C parameter changes and the LLM rate-limit pause
        (``note kind=llm_rate_limited``), so a restarted orchestrator honours a pending back-off. A pause the
        router imposed itself (reserve rule) is not restored: the router re-derives it from the replayed usage. A
        ``note kind=llm_pause_cleared`` (supervisor) lifts every pause logged before it."""
        for ev in self.run.log.iter():
            d = ev["data"]
            if ev["type"] == "policy_changed" and d.get("param_changes"):
                self.policy = deep_merge(self.policy, d["param_changes"])
            elif (ev["type"] == "note" and d.get("kind") == "llm_rate_limited" and d.get("retry_at") is not None
                  and not d.get("self_imposed")):
                if str(d.get("backend") or "").startswith("api"):
                    b = d["backend"]
                    self._api_paused_until[b] = max(self._api_paused_until.get(b, 0.0), float(d["retry_at"]))
                else:
                    self._paused_until = max(self._paused_until, float(d["retry_at"]))
            elif ev["type"] == "note" and d.get("kind") == "llm_pause_cleared":
                self._paused_until, self._api_paused_until = 0.0, {}
            if ev["type"] == "note" and str(d.get("kind", "")).startswith("method_"):
                self.cmethods.observe(d, ev["seq"])
            if ev["type"] == "note" and d.get("kind") == "selection_expanded":
                self._sel_added.append((ev["seq"], ev["ts"], list(d.get("added") or [])))
            if ev["type"] == "note" and d.get("kind") == "forked":
                self._foreign_jobs |= set(d.get("shared_jobs") or [])
            if ev["type"] == "note" and d.get("once"):
                self._noted.add(str(d["once"]))            # _note_once: not again after a restart
            elif ev["type"] == "note" and d.get("kind") == "artifacts_store_failed" and d.get("job_key"):
                self._noted.add(self._once_id(("store_failed", d["job_key"])))   # notes logged before "once"
            elif (ev["type"] == "llm_call" and d.get("backend") == "subscription" and d.get("rate_limit")
                  and self.router is not None and hasattr(self.router, "observe_rate_limit")):
                self.router.observe_rate_limit(d["rate_limit"])   # last known subscription usage
        self.phases = list(self.policy.get("phases") or self.phases)

    @property
    def state(self) -> dict:
        return self.run.state

    def params(self, slot: str) -> dict:
        return dict(self.policy.get(slot) or {})

    def primary_metric(self) -> str:
        m = self.task.metric
        return f"{m.get('selection_split', m['reported_split'])}/{m['name']}"

    def default_fidelity(self) -> str:
        fid = self.task.spec["fidelity"]
        d = self.task.spec.get("default_fidelity")
        return d if d in fid else ("full" if "full" in fid else sorted(fid)[0])

    def phase_spec(self, phase: str | None = None) -> dict:
        phase = phase if phase is not None else self.state.get("phase")
        return next((p for p in self.phases if p["name"] == phase), {})

    def phase_fidelity(self) -> str:
        f = self.phase_spec().get("max_fidelity")
        return f if f in self.task.spec["fidelity"] else self.default_fidelity()

    def fid_spec(self, fidelity: str | None) -> dict:
        fid = self.task.spec["fidelity"]
        return fid.get(fidelity) or fid[self.default_fidelity()]

    def sigma(self) -> float | None:
        """Seed noise sigma, times the manager's ``pacer.sigma_scale`` (a dataset-level correction under PACER)."""
        base = PH.sigma(self.state, self.task.spec)[0]
        return base * self._sigma_scale() if base else base

    def _sigma_scale(self) -> float:
        sc = (self.policy.get("pacer") or {}).get("sigma_scale") if self.pacer_on else None
        return float(sc) if isinstance(sc, (int, float)) and not isinstance(sc, bool) and sc > 0 else 1.0

    # == start ========================================================================================================
    def start(self) -> None:
        """Idempotent run initialisation (safe to call after a crash at any point, and on every resume)."""
        st = self.state
        if not st["run"]:
            self.run.emit("run_started", {
                "run_id": self.cfg.run_id, "arm": self.arm, "task": self.task.name, "config_sha": self.cfg.sha(),
                "budget": dict(self.budget_config()["budget"]), "a100eq_factors": dict(self.cfg.a100eq_factors),
                "primary_metric": self.primary_metric(),
                "metric_directions": {self.primary_metric(): "max" if self.task.metric["higher_is_better"]
                                      else "min"},
                "memory": self._memory_caps(), "policy_version": self.base_policy.get("version"),
                "framework_sha": self.framework_sha(), "task_sha": self.task_sha(),
                "with_prior": self.cfg.with_prior})
        else:
            r = st["run"]
            if r.get("run_id") != self.cfg.run_id or r.get("arm") != self.arm:
                raise ConfigError(f"run dir belongs to run {r.get('run_id')}/{r.get('arm')}")
            if r.get("config_sha") and r["config_sha"] != self.cfg.sha():
                frozen = Path(self.run.dir) / "run.yaml"
                old = load_run_config(frozen) if frozen.exists() else None
                same = (old is not None and r["config_sha"] in (*old.legacy_shas(), old.sha())
                        and old.sha() == self.cfg.sha())
                if not same:
                    raise ConfigError("run config differs from the one recorded in run_started (configs are "
                                      "immutable; only options and backends may change)")
                self._note_once(("backends_changed", self.cfg.sha()), "infrastructure_changed",
                                msg="backends/options differ from the recorded config (allowed)")
            for name, now in (("framework_sha", self.framework_sha()), ("task_sha", self.task_sha())):
                if r.get(name) and r[name] != now:
                    self._note_once(("changed", name, now), "inputs_changed", what=name, recorded=r[name], now=now,
                                    msg="framework/task files changed since run_started (allowed in the dev phase; "
                                        "a locked run should not see this)")
        if st["policy"]["version"] is None:
            self.run.emit("policy_changed", {"version": self.base_policy.get("version") or "unversioned",
                                             "reason": "initial policy"})
        self._initial_carve()
        self._ensure_data_view()
        seed_commit = self.ws.init(self.seed_dir(), date=st["run"]["started_ts"])
        if self.ours:
            M.seed_rules(self.run, M.load_initial_rules(self.rules_path()))
        if st["phase"] is None:
            d = self.slots["phase_switch"](PH.phase_view(st, self.phases, budget_gpu_h=self.limits.gpu_h_a100eq,
                                                         sigma_value=self.sigma()), self.params("phase_switch"))
            if d.get("next_phase"):
                self.run.emit("phase_changed", {"phase": d["next_phase"], "reason": d.get("reason", "start")})
        self._ensure_controls(seed_commit)
        self._note_budget_plan()
        self._started = True

    def _note_budget_plan(self) -> None:
        """Record the LLM budget this process runs under (run protocol: decided before the run, reported on every
        change): subscription switch points, in-flight headroom, API cap and what is spent; ``unset`` items are
        warned about, since the run then has no planned limit there."""
        r = self.router
        pol = getattr(r, "policy", None)
        if r is None or pol is None:
            return
        led = self.state["ledger"]
        plan = {"switch_at_utilization": pol.switch_at_utilization, "inflight_headroom": pol.inflight_headroom,
                "reserve_above_utilization": pol.reserve_above_utilization,
                "api_usd_cap": round(r.api_cap(self.state), 2) if hasattr(r, "api_cap") else None,
                "api_usd_spent": round(float(led.get("api_usd", 0.0)), 2),
                "developer_calls": int(((led["llm"].get("by_role") or {}).get("developer") or {}).get("calls", 0))}
        unset = [k for k in ("switch_at_utilization", "api_usd_cap") if not plan[k]]
        self._note("llm_budget_plan", **plan, **({"unset": unset} if unset else {}))

    def framework_sha(self) -> str:
        """Fingerprint of what steers the agents: the arm's policy, prompts, initial rules, baseline program."""
        files = [self.cfg.policy_path, self.framework / "rules" / "initial_rules.md",
                 self.framework / "baseline" / "program.md"] + sorted((self.framework / "prompts").glob("*.md")) \
            + sorted((self.framework / "knowledge_cards").glob("*.md")) \
            + sorted((self.framework / "knowledge_cards" / "library").glob("*.md"))
        var = self._variant_root()
        if var is not None:   # a policy variant's own rules and prompts (its policy is cfg.policy_path)
            files += sorted((var / "rules").glob("*.md")) + sorted((var / "prompts").glob("*.md"))
        return _fingerprint(files, self.framework)

    def _variant_root(self) -> Path | None:
        var = getattr(self.cfg, "policy_variant", None)
        return self.framework / var if var else None

    def rules_path(self) -> Path:
        """The initial rule base: the policy variant's own when it has one, else the framework's."""
        var = self._variant_root()
        if var is not None and (var / "rules" / "initial_rules.md").is_file():
            return var / "rules" / "initial_rules.md"
        return self.framework / "rules" / "initial_rules.md"

    def task_sha(self) -> str:
        files = [self.task.root / "task.yaml"] + sorted(p for p in self.seed_dir().rglob("*")
                                                         if p.is_file() and "__pycache__" not in p.parts)
        return _fingerprint(files, self.task.root)

    def _memory_caps(self) -> dict:
        caps: dict[str, Any] = {"card_reference": "v2"}   # recorded at run start; older runs keep v1 (memory._base)
        notes = self.base_policy.get("notes") or {}
        if "token_cap" in notes:
            caps["notes_token_cap"] = int(notes["token_cap"])
        return caps

    GENESIS_TRIES = 3
    GENESIS_PARALLEL = 3   # first programs of different method families tried at once, from the first attempt on

    @property
    def genesis(self) -> bool:
        """the task package gives no seed program; the developer writes the first program (the seed node) from the
        brief and the program contract, and it is the control from then on."""
        return not self.cfg.with_prior and "seed_program" not in self.task.spec

    def seed_dir(self) -> Path:
        """The seed program; a with-prior run (``run.yaml: with_prior``) uses ``seed_program_prior``. Without one
        (``genesis``) the workspace starts from a directory that holds only a README."""
        key = "seed_program_prior" if self.cfg.with_prior else "seed_program"
        if key not in self.task.spec and self.cfg.with_prior:
            raise ConfigError("with_prior is set but the task has no seed_program_prior")
        if self.genesis:
            d = Path(self.run.dir) / "genesis_seed"
            if not (d / "README.md").exists():
                d.mkdir(parents=True, exist_ok=True)
                (d / "README.md").write_text("Empty workspace: the developer writes the first program of the task "
                                             "(see task.yaml: brief, contract).\n")
            return d
        return self.task.root / str(self.task.spec.get(key, "seed"))

    def _ensure_data_view(self) -> None:
        spec = self.task.spec.get("data_view") or []
        cfg = self._sel_cfg()
        if cfg:      # the run manages its own selection pool and the training pool it is drawn from
            spec = [e for e in spec if str((e or {}).get("dest")) not in (cfg["sel"], cfg["pool"], "splits")]
        if spec:
            # the run-local selection files are regular files: no pruning walk over them
            build_data_view(self.data_view, spec, self.hidden, base_dir=self.task.root, prune=not cfg)
        self._sync_selection_view()

    # == selection pool: the framework's own business (the task gives only its data partition) =========================
    def _sel_base(self) -> dict[str, list[str]]:
        d = self.task.root / "data_view" / "splits"
        return {p.stem: [x.strip() for x in p.read_text().splitlines() if x.strip()]
                for p in sorted(d.glob("*.txt")) if ".v" not in p.stem} if d.is_dir() else {}

    def _sel_cfg(self) -> dict | None:
        """How candidates are selected is the framework's choice; the task only gives its data partition. When the
        partition includes a selection split (train / val / test: select on val, report test; the task exposes it in
        its data view) it is used as is. When
        it gives only training data and the reported split (train / val), each run carves its own selection pool out of
        the training pool (``splits/<pool>.txt``: ``metric.selection.pool``, default ``train`` if listed, else
        ``unlabelled``) and Loop C may grow it. ``metric.selection.exclude``: documented duplicates that must not
        straddle training and selection."""
        if self._sel_cfg_cache is not None:
            return self._sel_cfg_cache or None
        m = self.task.metric
        sel = str(m.get("selection_split") or "sel")
        base = self._sel_base()
        opt = m.get("selection") or {}
        pool = str(opt.get("pool") or ("train" if "train" in base else "unlabelled"))
        # given = the task exposes the selection split to candidates in its data view (a list file alone is not)
        given = any(str((e or {}).get("dest")) == sel for e in self.task.spec.get("data_view") or [])
        cfg = {} if given or pool not in base or sel == m.get("reported_split") else \
            {"sel": sel, "pool": pool, "exclude": list(opt.get("exclude") or [])}
        self._sel_cfg_cache = cfg
        return cfg or None

    def _sel_lists(self) -> tuple[list[str], list[str]]:
        """(selection pool, training pool) of the run: what Loop C has moved so far."""
        cfg = self._sel_cfg()
        moved = [f for _, _, fs in self._sel_added for f in fs]
        gone = set(moved)
        return moved, [f for f in self._sel_base()[cfg["pool"]] if f not in gone]

    def _sel_room(self) -> int:
        """Images the selection pool may still take: at most ``SEL_MAX_FRAC`` of the training pool ever moves."""
        cfg = self._sel_cfg()
        return int(SEL_MAX_FRAC * len(self._sel_base()[cfg["pool"]])) - len(self._sel_lists()[0]) if cfg else 0

    def _initial_carve(self) -> None:
        """C0's starting pool: ``selection.initial_frac`` of the training pool, at least ``selection.min_items``."""
        cfg = self._sel_cfg()
        if not cfg or self._sel_added:
            return
        sp = self.params("selection")
        n = len(self._sel_base()[cfg["pool"]])
        k = max(int(sp.get("min_items", 40)), round(float(sp.get("initial_frac", 0.15)) * n))
        self._expand_selection(k, "initial selection pool carved from the training pool (C0)", "C0")

    def _sync_selection_view(self) -> None:
        """Run-local ``splits/``, ``<sel>/`` and ``<pool>/`` of the data view (one symlink per item), plus the
        immutable ``splits/<sel>.v<k>.txt`` of every version: a job is scored on the version current when it was
        submitted (``RSI_SEL_LIST``), so an item added later never counts against a job that did not predict it. The
        low-fidelity list is a fixed prefix of the first pool (at least 20 items, ``selection.low_frac``)."""
        cfg = self._sel_cfg()
        if not cfg:
            return
        name, pool = cfg["sel"], cfg["pool"]
        base, src = self._sel_base(), self.task.root / "data_view"
        sel, rest = self._sel_lists()
        sp = self.data_view / "splits"
        if sp.is_symlink():
            sp.unlink()
        sp.mkdir(parents=True, exist_ok=True)

        def write(path: Path, lst: list[str]) -> None:
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text("".join(f + "\n" for f in lst))
            os.replace(tmp, path)
        first = self._sel_added[0][2] if self._sel_added else []
        n_low = max(min(20, len(first)), round(float(self.params("selection").get("low_frac", 1 / 3)) * len(first)))
        lists = dict(base, **{name: sel, f"{name}_low": first[:n_low], pool: rest})
        for k, lst in lists.items():
            write(sp / f"{k}.txt", lst)
        cur: list[str] = []
        for v, (_, _, fs) in enumerate(self._sel_added, start=1):
            cur = cur + fs
            write(sp / f"{name}.v{v}.txt", cur)
        for d, lst in ((name, sel), (pool, rest)):
            p = self.data_view / d
            if p.is_symlink():
                p.unlink()
            p.mkdir(parents=True, exist_ok=True)
            want = {f: os.path.realpath(src / pool / f) for f in lst}
            for e in p.iterdir():
                if e.is_symlink() and e.name not in want:
                    e.unlink()
            for f, target in want.items():
                if not (p / f).is_symlink():
                    os.symlink(target, p / f)

    def _sel_version(self, nid: str | None = None) -> int:
        """Selection version a job of ``nid`` is scored on: the current one; for a node that reuses trained models,
        the one current when its first source started training (an item added later may sit in that model's
        training data)."""
        v = len(self._sel_added)
        srcs = self.node_checkpoints(nid) if nid else []
        starts = [j.get("submitted_ts") for src in srcs for j in PH.node_jobs(self.state, src, "train")
                  if j.get("submitted_ts")]
        if starts:
            v = sum(1 for _, ts, _ in self._sel_added if ts < min(starts))
        return v

    def _expand_selection(self, k: Any, reason: str, by: str, call: Any = None) -> dict:
        """Move ``k`` randomly drawn training-pool items into the selection pool (Loop C's choice when selection
        noise, not seed noise, limits its decisions). Candidates trained from now on are scored on the larger pool and
        train on ``k`` fewer items; earlier ones keep their scores. Drawn with the task's seed, so arms of one case
        that expand at the same version draw the same items."""
        cfg = self._sel_cfg()
        if not cfg:
            return {"error": "the task gives a selection split: it is used as is"}
        room = self._sel_room()
        if not isinstance(k, int) or isinstance(k, bool) or k < 1 or room < 1:
            return {"error": f"expand by a positive integer, at most {max(0, room)} more items"}
        sel, rest = self._sel_lists()
        rest = [f for f in rest if f not in set(cfg["exclude"])]
        rng = random.Random(hashlib.sha256(f"{self.task.name}|sel|{len(self._sel_added)}".encode()).hexdigest())
        pick = rng.sample(sorted(rest), min(k, room, len(rest)))
        ev = self.run.emit("note", {"kind": "selection_expanded", "version": len(self._sel_added) + 1, "added": pick,
                                    "reason": str(reason)[:500], "by": by, "call": call})
        self._sel_added.append((ev["seq"], ev["ts"], pick))
        self._sync_selection_view()
        return {"version": len(self._sel_added), "added": len(pick), "selection": len(sel) + len(pick)}

    def _selection_noise(self) -> str | None:
        """A trigger, once per selection version and number of finalists: several finalists tie on the paired check
        while the seeds agree (item SE above the seed sd), and the pool can still grow."""
        if self._sel_room() < 1:
            return None
        fin = self.finalists()
        sd = (PC.seed_spread(self.state).get(POT.top_fidelity(self.task.spec)) or {}).get("median_sd")
        ses = [p["se"] for x in fin[1:] if (p := PC.paired_gap(self.state, x, fin[0], PC.group_fn(self.task.spec)))]
        tag = ("sel_noise", len(self._sel_added), len(fin))
        if len(fin) < 2 or not ses or sd is None or min(ses) <= sd or tag in self._noted:
            return None
        self._noted.add(tag)
        return (f"selection noise: {len(fin)} finalists tie on the paired check with item SE {min(ses):.3g} above the "
                f"seed sd {sd:.3g}: more seeds will not separate them; consider expanding the selection pool")

    def _selection_text(self) -> str:
        cfg = self._sel_cfg()
        if not cfg:
            return ""
        sel, rest = self._sel_lists()
        sp = PC.seed_spread(self.state).get(POT.top_fidelity(self.task.spec)) or {}
        inc = self.search_incumbent()[0]
        ses = [r["pair"]["se"] for r in PC.generalisation_rows(self.state, self.task.spec, inc) if r.get("pair")][:5]
        n = max(1, len(sel))
        return ("## Selection pool (yours to size)\n"
                f"Top-fidelity candidates are scored on {len(sel)} items set aside from the training pool (version "
                f"{len(self._sel_added)}); {len(rest)} remain for training. Typical seed sd "
                f"{_fmt_num(sp.get('median_sd'))}; item SE of the best families' paired gaps to the incumbent: "
                f"{', '.join(_fmt_num(x) for x in ses) or '-'}. When the item SE is larger than the seed sd, more "
                "seeds do not separate candidates; more selection items do. `selection_change {expand: k}` moves k "
                f"randomly drawn training items into the pool (at most {max(0, self._sel_room())} more): candidates "
                f"trained from then on are scored on n+k items (item SE x sqrt(n/(n+k)), e.g. "
                f"x{math.sqrt(n / (n + 50)):.2f} for k=50) and train on k fewer items; earlier candidates keep their "
                "scores (they never predicted the new items).")

    def _ensure_controls(self, seed_commit: str | None = None) -> None:
        """One control node (unchanged seed program) per fidelity in use: the seed node first, then a 'control' node
        for every fidelity without one (same-setting controls, rule R7) — the stage's fidelity and, for ours, the
        scouting fidelity."""
        st = self.state
        wanted = [self.phase_fidelity()]
        scout = (self.policy.get("pacer") or {}).get("scout_fidelity")
        if self.ours and scout in self.task.spec["fidelity"] and scout not in wanted:
            wanted.append(scout)
        for fid in wanted:
            if any(n["kind"] in CONTROL_KINDS and n.get("fidelity") == fid for n in st["nodes"].values()):
                continue
            kind = "seed" if not any(n["kind"] == "seed" for n in st["nodes"].values()) else "control"
            nid = ids.node_id(st)
            gen = self.genesis and kind == "seed"
            self.run.emit("node_created", {
                "node_id": nid, "parents": [], "family": "seed", "kind": kind, "fidelity": fid,
                "hypothesis": ("First program: method proposed by the researcher, written by the developer (control)."
                               if gen else "Seed program of the task, unchanged (control)."),
                "seeds": self._base_seed_list(control=True),
                "created_by": f"driver:{kind}:{fid}"})
        self._finish_control_setup()

    def _finish_control_setup(self) -> None:
        seed_commit = self.ws.head()
        if self.genesis:   # the first program the agents wrote; the other controls copy it once it passed
            seed = next(((k, n) for k, n in self.state["nodes"].items() if n["kind"] == "seed"), None)
            seed_commit = seed[1].get("commit") if seed and self._seed_settled(seed[0]) else None
            if seed_commit is None:
                return
        for nid, n in self.state["nodes"].items():
            if n["kind"] not in CONTROL_KINDS or n["status"] != "proposed":
                continue
            if n["commit"] is None:
                self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": seed_commit})
            self._set_status(nid, "implemented", reason="seed program")

    def _seed_settled(self, nid: str) -> bool:
        """The first program has been trained and scored (genesis): it is the control from now on, the other controls
        copy it and the search starts, so data view, evaluator and backends have run end to end before any other
        candidate exists, and a first program that fails can be replaced without orphaning children. Without genesis
        the seed program is given and settled from the start."""
        n = self.state["nodes"][nid]
        return not self.genesis or (bool(n.get("commit")) and bool(n["scores"]))

    def _first_alt(self, n: dict) -> bool:
        """A further first program tried alongside the seed after a failed attempt (``GENESIS_PARALLEL``): a
        candidate written from scratch; the first of them, or the seed, to be trained and scored becomes the seed."""
        return self.genesis and n["kind"] == "proposal" and bool((n.get("proposal") or {}).get("first_program"))

    def _first_alts_alive(self) -> list[str]:
        return [k for k, n in self.state["nodes"].items() if self._first_alt(n) and n["status"] not in TERMINAL]

    def _genesis_promote(self) -> None:
        """A further first program trained and scored before the seed: it becomes the seed (the control from now on)
        and the seed's own attempt stops (a decision, not evidence). The other further first programs go on as
        ordinary candidates."""
        st = self.state
        seed = next((k for k, n in st["nodes"].items() if n["kind"] == "seed"), None)
        if seed is None or self._seed_settled(seed):
            return
        alt = next((k for k, n in sorted(st["nodes"].items(), key=lambda kv: PC.finish_seq(kv[1]))
                    if self._first_alt(n) and n.get("commit") and n["scores"] and n["status"] == "done"), None)
        if alt is None:
            return
        for nid, kind, fam in ((seed, "proposal", f"first-{seed}"), (alt, "seed", "seed")):
            self.run.emit("node_field", {"node_id": nid, "field": "kind", "value": kind})
            self.run.emit("node_field", {"node_id": nid, "field": "family", "value": fam})
        if st["nodes"][seed]["status"] not in TERMINAL:
            self._cancel_calls(seed)
            self._kill(seed, "genesis_superseded", f"first program {alt} was trained and scored first")
        self._note("genesis_promoted", node_id=alt, replaced=seed)

    def _genesis_tries(self, nid: str) -> int:
        return int(self.state["nodes"][nid].get("infra_revives") or 0)

    def genesis_gave_up(self) -> bool:
        """Every attempt at a first program failed: the run has no control and ends (``stop_reason``)."""
        if not self.genesis:
            return False
        seed = next((k for k, n in self.state["nodes"].items() if n["kind"] == "seed"), None)
        n = self.state["nodes"].get(seed) if seed else None
        return (n is not None and n["status"] in ("failed", "invalid") and not n["scores"]
                and self._genesis_tries(seed) + 1 >= self.GENESIS_TRIES and not self._first_alts_alive())

    def _genesis_step(self, nid: str) -> None:
        """V2 (``genesis``): the researcher proposes the first program, with no constraint on the method beyond the
        task's brief and rules and the stage's moves; the developer writes it, the reviewer checks it like any
        candidate, then its dry-run and its training must pass. An attempt that ends without a score (no proposal,
        developer blocked, review invalid, dry-run or training failed) starts over with a new proposal that knows why,
        up to ``GENESIS_TRIES`` attempts; then the run ends (``genesis_gave_up``)."""
        n = self.state["nodes"][nid]
        tries = self._genesis_tries(nid)
        if n["status"] in ("failed", "invalid"):
            if self.genesis_gave_up():
                self._note_once(("genesis_gave_up", nid), "genesis_failed", node_id=nid, attempts=tries + 1,
                                msg="no first program passed (proposal, implementation, review, dry-run, training)")
                return
            if tries + 1 >= self.GENESIS_TRIES:
                return    # the seed's attempts are used up; further first programs are still running
            why = str((n.get("status_history") or [{}])[-1].get("reason") or n["status"])[:500]
            for field, value in (("infra_revives", tries + 1), ("commit", None), ("review_notes", []),
                                 ("review_concern", None), ("training", {}), ("proposal", {"failed_attempt": why})):
                self.run.emit("node_field", {"node_id": nid, "field": field, "value": value})
            self.run.emit("node_status", {"node_id": nid, "status": "proposed", "cause": "revived",
                                          "reason": f"first program: attempt {tries + 2}"})
            return
        if n["status"] == "proposed" and (n.get("proposal") or {}).get("attempt") != tries:
            self._genesis_proposal(nid, tries)
            return
        if n["status"] in ("proposed", "implementing") and self.llm_ok("developer"):
            self._implement(nid)
        n = self.state["nodes"][nid]
        if n["status"] == "implemented" and not self._review_approved(nid) and self.llm_ok("reviewer"):
            self._review(nid)
        if n["status"] == "implemented" and self._review_approved(nid):
            # a new attempt's program: the earlier attempt's failed jobs run again on it, only after its review
            for purpose in ("dryrun", "train"):
                for j in self.latest_jobs(nid, purpose).values():
                    if j["state"] in ("FAILED", "TIMEOUT", "LOST", "CANCELLED") and not j.get("retry_requested"):
                        self.run.emit("job_retry", {"key": j["key"], "node_id": nid,
                                                    "reason": f"first program: attempt {tries + 1}"})

    GENESIS_REQUEST = (
        "Nothing has run yet and the workspace holds only a README. Propose the FIRST program of this task: one "
        "proposal (unless asked below for more), with parents [] and no checkpoints. The method is yours to choose: whatever you judge most promising "
        "for the task's goal within the brief, its rules, the program contract and the current stage's moves. It "
        "becomes the control that every later candidate is compared against and the base the first proposals build "
        "on, and the developer writes it from scratch as one runnable program that must pass the smoke test, keeping "
        "its settings in config.yaml. There are no results to diagnose: ground the proposal in the brief and your "
        "knowledge of this kind of problem, and state in the hypothesis the result you expect and what would show it "
        "wrong; `expected_gain_sigma` is 0 (there is nothing to gain over), `remedy_map` may be empty.")

    def _genesis_proposal(self, nid: str, attempt: int) -> None:
        """The researcher's proposal of the first program (attempt ``attempt``), stored as the seed node's proposal;
        a call that yields none fails the attempt."""
        n = self.state["nodes"][nid]
        failed = (n.get("proposal") or {}).get("failed_attempt")
        k = self._genesis_width()     # before the new proposal replaces the record of the failed attempt

        def build():
            pack = self._pack("researcher")
            req = self.GENESIS_REQUEST + (f"\n\nAttempt {attempt + 1} of {self.GENESIS_TRIES}: the previous first "
                                          f"program failed ({failed}). Propose a program that avoids that cause (the "
                                          f"same method done right, or another)." if failed else "")
            if k > 1:
                req += (f" You may propose up to {k} first programs, each a different method family (another "
                        "formulation or solver, not variants or settings of one method)"
                        + (", all avoiding that cause" if failed else "") + ", your preferred one first: they are "
                        "written and run in parallel, and the first to be trained and scored becomes the control; the "
                        "others go on as candidates.")
            return {"task_brief": self._brief(), "phase": self._phase_text(), "context": pack.text,
                    "request": req}, pack

        out = self._llm("researcher", ids.activity_key("genesis", attempt, "researcher"), build, workdir=self.ws.root)
        if out.waiting:
            return
        props = [p for p in ((out.result.structured or {}).get("proposals") or [])
                 if isinstance(p, dict)] if out.ok and not out.high else []
        if not props:
            why = ("high-severity audit finding on the researcher call" if out.ok and out.high else
                   f"the researcher gave no proposal ({out.status})")
            self._set_status(nid, "failed", cause="genesis_proposal", reason=why)
            return
        scope = ("first program of the task: the workspace holds only a README; write the complete program the "
                 "program contract asks for")
        clean = [{f: v for f, v in p.items() if f not in ("parents", "checkpoints", "family", "kind")} for p in props]
        prop = dict(clean[0], attempt=attempt, scope=scope)
        self.run.emit("node_field", {"node_id": nid, "field": "proposal", "value": prop})
        self._note("genesis_proposal", node_id=nid, attempt=attempt + 1, title=str(prop.get("title", ""))[:200])
        seed = self.state["nodes"][nid]
        for i, extra in enumerate(clean[1:k], start=1):
            by = f"driver:genesis:{attempt}:{i}"
            alt = self._node_by_creator(by)
            if alt is None:
                alt = ids.node_id(self.state)
                self.run.emit("node_created", {
                    "node_id": alt, "parents": [], "family": f"first-{alt}", "kind": "proposal",
                    "hypothesis": str(extra.get("hypothesis") or extra.get("title") or "further first program"),
                    "fidelity": seed.get("fidelity"), "seeds": list(seed.get("seeds") or self._base_seed_list(True)),
                    "tags": [], "created_by": by})
                self.run.emit("node_field", {"node_id": alt, "field": "proposal",
                                             "value": dict(extra, attempt=attempt, first_program=True, scope=scope)})
                self._note("genesis_proposal", node_id=alt, attempt=attempt + 1,
                           title=str(extra.get("title", ""))[:200], parallel=True)

    def _genesis_width(self) -> int:
        """First programs to propose now: up to ``GENESIS_PARALLEL``, less the further first programs still running,
        from the first attempt on (in earlier test runs one method family was proposed five times in a row and
        each run waited hours on it)."""
        return max(1, self.GENESIS_PARALLEL - len(self._first_alts_alive()))

    @property
    def base_seeds(self) -> int:
        """Seeds of each new candidate: ``promote.default_seeds`` of the current policy (Loop C may lower it on a
        dataset whose seed noise is small against the gaps that decide, or raise it on a noisy one)."""
        promote = self.policy.get("promote") or {}
        return int(promote.get("default_seeds", self.policy.get("default_seeds", 1)))

    def _base_seed_list(self, control: bool = False) -> list[int]:
        """Seeds of a new node. With a manager (PACER or plain) controls keep at least two, so the seed noise that
        Loop B's audits and researcher feedback use stays measurable (the baseline arm does not use it)."""
        n = self.base_seeds
        if control and self.manager_on:
            n = max(n, 2)
        seeds = [int(s) for s in self.task.spec["seeds"]]
        out = seeds[:n]
        while len(out) < n:
            out.append((max(out) + 1) if out else 0)
        return out

    # == tick =========================================================================================================
    def tick(self) -> dict:
        if not self._started:
            self.start()
        self._refresh_if_changed()
        self._llm_blocked_tick = False
        self._llm_cap_tick = None
        self._recover_submissions()
        self._ingest()
        self._decide_jobs()
        self._watch_backends()
        self._manage_artifacts()
        self._repost_stuck()
        self._drop_unwanted_costs()
        self._backfill_items()
        self._ingest_calibration()
        self._ingest_costs()
        self._serve_smoke()
        self._dispatch()
        self._harvest()
        if not (self.converged() if not self.ours else self.manager_on and self.converged()):
            self._review_implemented()
            self._audit_results()
        if self.ours:
            self._write_cards()
            self._refresh_views()
        self._phase()
        if self.manager_on:
            self._manage()
        if self.pacer_on:
            self._method_step()
        if self.composer_on and not self.converged():
            self._compose_step()
        self._supply()
        self._dispatch()
        self._maybe_snapshot()
        self._log_size = self._events_size()
        return self.summary()

    def _events_size(self) -> int:
        try:
            return self.run.log.path.stat().st_size
        except OSError:
            return -1

    def _refresh_if_changed(self) -> None:
        """Fold events appended by another writer (CLI ``intervene``/``propose``, a second process) since our last
        tick. Skipped when the log size is unchanged: a full ``Run.refresh`` re-reads the whole log."""
        if self._log_size < 0 or self._events_size() != self._log_size:
            self.run.refresh()

    def run_forever(self, max_ticks: int | None = None) -> str:
        """Tick until the budget is exhausted with nothing running, a STOP file appears in the run dir, or
        ``max_ticks``. Returns the stop reason."""
        self.start()
        n = 0
        while True:
            if self.stop_file_present():
                return self._finish("stop_file")
            if self._spend_reached():
                return self._hard_stop("llm_budget")
            self.tick()
            n += 1
            reason = self.stop_reason()
            if reason:
                return self._finish(reason)
            if max_ticks is not None and n >= max_ticks:
                self.close()
                return "max_ticks"
            self._sleep(self.cfg.poll_s)

    def stop_file_present(self) -> bool:
        return (self.run.dir / STOP_FILE).exists()

    def _spend_reached(self) -> bool:
        cap = self.opts.get("llm_usd_stop")
        return cap is not None and float(self.state["ledger"]["llm"]["cost_usd"]) >= float(cap)

    def _hard_stop(self, reason: str) -> str:
        """The user's spend limit: cancel the LLM sessions and jobs still running (their results would come too late
        to count) and finish with the best result so far."""
        for key in list(self._inflight):
            if key not in self._cancel_sent and hasattr(self.router, "cancel"):
                self._cancel_sent.add(key)
                self.router.cancel(key)
        for key, j in list(self.state["jobs"].items()):
            if j["state"] in ACTIVE_JOB:
                try:
                    self.pool.cancel(self.run, key)
                except Exception as e:
                    self._note("cancel_failed", job_key=key, error=str(e)[:300])
        self._note("hard_stop", reason=reason, llm_usd=round(float(self.state["ledger"]["llm"]["cost_usd"]), 2),
                   limit=self.opts.get("llm_usd_stop"))
        return self._finish(reason)

    def stop_reason(self) -> str | None:
        st = self.state
        if self.stop_file_present():
            return "stop_file"
        if any(j["state"] in ACTIVE_JOB for j in st["jobs"].values()):
            return None
        if self._inflight:
            return None
        if self.genesis_gave_up():
            return "genesis_failed"     # no first program could be written, trained and scored: nothing to search
        if self.converged() and any(self._cost_pending(nid) for nid in self.cost_wanted()):
            # a contender's cost measurement is running, its result still syncing back (e.g. from a remote backend), or it can
            # still be submitted and paid (one at a time)
            return None
        if any(n["status"] in INFLIGHT for n in st["nodes"].values()):
            return None     # jobs ended but their results are not read yet (e.g. still syncing back from a remote backend)
        if self.ours and not self._auth_blocked and self._llm_work_pending():
            return None
        if self.manager_on and self.converged() and not self._auth_blocked and self._stop_check():
            return None      # the stop's evidence failed: the manager is asked whether the stop stands
        if self.converged():
            return "converged"     # before the budget check: a manager's stop is reported as such
        if self.remaining_gpu_h() < self._min_estimate():
            return "budget"
        if self._auth_blocked:
            return "needs_human"
        return None

    def _llm_work_pending(self) -> bool:
        if any(self._card_due(nid) for nid in self.state["nodes"]):
            return True
        return not self.converged() and bool(self._pending_reviews())

    def _finish(self, reason: str) -> str:
        self.close()   # record in-flight LLM sessions first (a STOP file waits for them, up to llm_drain_s)
        best, val = self.final_pick()
        overall, overall_val = PH.best_node(self.state)
        cost = (self.state["nodes"][best].get("cost") or {}) if best else {}
        stop = self._stop_pace()
        self.run.emit("note", {"kind": "run_finished", "reason": reason, "best_node": best, "best_mean": val,
                               "final_by": "manager" if best is not None and stop.get("final") == best else "rule",
                               "best_overall": overall, "best_overall_mean": overall_val,
                               "best_cost": {"infer_s_per_img": cost.get("infer_s_per_img"),
                                             "infer_s_per_img_median": cost.get("infer_s_per_img_median"),
                                             "reference": self.limits.infer_ref_s_per_img,
                                             "reference_median": self.reference_median(),
                                             "cap_final": self.limits.cap_final} if best else None,
                               "primary": PH.primary(self.state), "phase": self.state.get("phase"),
                               # the leader (the manager's final, else the best) could not be measured within the
                               # final cap before the end (meter failed, budget, hard stop): reported, never the final
                               "unmeasured_leader": self._unmeasured_leader(best)})
        try:
            M.rebuild_views(self.run)
        except Exception as e:  # views are conveniences; never fail the run for them
            log.warning("rebuilding memory views failed: %s", e)
        self.run.snapshot()
        self._last_snapshot = self.state["last_seq"]
        return reason

    def _unmeasured_leader(self, final: str | None) -> str | None:
        if self.cost_meter() is None:
            return None
        lead = self._stop_pace().get("final") or self.search_incumbent()[0]
        if not lead or lead == final or self._cost_value(lead) is not None:
            return None
        return lead

    def _refresh_views(self) -> None:
        """Keep ``<run>/memory/`` current while the run goes: the agents' raw-data pointers name it, but it was only
        written at the run's end (dowser-A2r4: all 50 of the manager's reads failed; dowser-A2m2 never had it)."""
        seq = self.state["last_seq"]
        if seq == getattr(self, "_views_seq", None):
            return
        try:
            M.rebuild_views(self.run)
        except Exception as e:  # views are conveniences; never fail the run for them
            log.warning("rebuilding memory views failed: %s", e)
        self._views_seq = seq

    def _maybe_snapshot(self) -> None:
        if self.state["last_seq"] - self._last_snapshot >= max(1, int(self.cfg.snapshot_every)):
            self.run.snapshot()
            self._last_snapshot = self.state["last_seq"]
            self._prune_snapshots()

    def _prune_snapshots(self) -> None:
        """Keep the newest ``keep_snapshots`` snapshots (they only speed up loading; rollback uses full replay)."""
        keep = int(self.opts["keep_snapshots"])
        snaps = sorted((self.run.dir / "snapshots").glob("state_*.json"))
        for p in snaps[:-keep] if keep > 0 else []:
            try:
                p.unlink()
            except OSError:
                pass

    def summary(self) -> dict:
        st = self.state
        by_status: dict[str, int] = {}
        for n in st["nodes"].values():
            by_status[n["status"]] = by_status.get(n["status"], 0) + 1
        return {"seq": st["last_seq"], "phase": st["phase"], "nodes": dict(sorted(by_status.items())),
                "ready": self.ready_count(), "active_jobs": sum(j["state"] in ACTIVE_JOB for j in st["jobs"].values()),
                "gpu_h_a100eq": round(st["ledger"]["gpu_h_a100eq"], 6),
                "remaining_gpu_h": round(self.remaining_gpu_h(), 6), "llm_calls": st["ledger"]["llm"]["calls"],
                "llm_inflight": len(self._inflight)}

    # == helpers: events ==============================================================================================
    def _set_status(self, nid: str, status: str, *, cause: str | None = None, reason: str | None = None) -> None:
        if self.state["nodes"][nid]["status"] == status:
            return
        data: dict[str, Any] = {"node_id": nid, "status": status}
        if reason:
            data["reason"] = str(reason)[:500]
        if cause:
            data["cause"] = cause
        self.run.emit("node_status", data)

    def _note(self, kind: str, **data: Any) -> None:
        self.run.emit("note", {"kind": kind, **data})

    @staticmethod
    def _once_id(tag: Any) -> str:
        return "|".join(map(str, tag)) if isinstance(tag, tuple) else str(tag)

    def _note_once(self, tag: Any, kind: str, **data: Any) -> None:
        """A note emitted once per condition, also across restarts (its ``once`` id is replayed from the log)."""
        oid = self._once_id(tag)
        if tag in self._noted or oid in self._noted:
            return
        self._noted.add(tag)
        self._noted.add(oid)
        self._note(kind, once=oid, **data)

    def _kill(self, nid: str, cause: str, reason: str) -> None:
        self._set_status(nid, "killed", cause=cause, reason=reason)
        self._enforce_stop(nid)

    def _cancel_calls(self, nid: str) -> None:
        """Cancel the LLM calls still working on a node (e.g. its developer): before a decided kill (manager, baseline
        agent)."""
        for key, t in list(self._inflight.items()):
            if t.node_id == nid and key not in self._cancel_sent and hasattr(self.router, "cancel"):
                self._cancel_sent.add(key)
                self.router.cancel(key)

    # == helpers: jobs and budget =====================================================================================
    def node_ids(self) -> list[str]:
        return sorted(self.state["nodes"], key=lambda n: self.state["nodes"][n]["created_seq"])

    def latest_jobs(self, nid: str, purpose: str) -> dict[Any, dict]:
        """Latest attempt per seed (train) or the latest dry-run (key None)."""
        out: dict[Any, tuple[int, dict]] = {}
        for j in PH.node_jobs(self.state, nid, purpose):
            p = parse_job_key(j["key"]) or {"seed": j.get("seed"), "retry": 0}
            s = p["seed"] if purpose == "train" else None
            if s not in out or p["retry"] >= out[s][0]:
                out[s] = (p["retry"], j)
        return {s: v[1] for s, v in out.items()}

    def _job_estimate(self, key: str) -> float | None:
        p = parse_job_key(key)
        if p is None or p["node"] not in self.state["nodes"]:
            return None
        j = self.state["jobs"].get(key) or {}
        if j.get("gpu") == "none":
            return 0.0          # CPU-only jobs hold no GPU budget
        if p["purpose"] in ("dryrun", "smoke"):
            return self._dryrun_estimate()
        if p["purpose"] in ("cost", "costcal"):
            return self._cost_estimate()
        return self._train_estimate(self.state["nodes"][p["node"]])

    def _train_estimate(self, node: dict) -> float:
        f = self.fid_spec(node.get("fidelity"))
        return float(f.get("gpu_h_est", float(f["time_limit_min"]) / 60.0))

    def _dryrun_spec(self) -> dict:
        return dict(self.task.spec.get("dryrun") or {})

    def _dryrun_estimate(self) -> float:
        d = self._dryrun_spec()
        return float(d.get("gpu_h_est", float(d.get("time_limit_min", 15)) / 60.0))

    def cost_meter(self) -> dict | None:
        cm = self.task.spec.get("cost_meter")
        return dict(cm) if isinstance(cm, dict) and cm.get("command") else None

    def _cost_estimate(self) -> float:
        cm = self.cost_meter() or {}
        return float(cm.get("gpu_h_est", float(cm.get("time_limit_min", 30)) / 60.0))

    def reservations(self) -> dict[str, float]:
        out = {}
        for key, j in self.state["jobs"].items():
            if not j.get("charged"):
                est = self._job_estimate(key)
                if est is not None:
                    out[key] = est
        return out

    def remaining_gpu_h(self) -> float:
        return B.remaining_gpu_h(self.state, self.limits, self.reservations())

    def _min_estimate(self) -> float:
        fake = {"fidelity": self.phase_fidelity()}
        return self._train_estimate(fake)

    def free_gpus(self) -> int:
        return sum(max(0, int(v)) for v in self.pool.capacity().values())

    def ready_count(self) -> int:
        return sum(n["status"] == "ready" and not self.frozen(nid) for nid, n in self.state["nodes"].items())

    def buffer_ok(self) -> bool:
        """The ready buffer covers the free GPU capacity (passed to the router: API fallback only when it does not)."""
        return self.ready_count() >= self.free_gpus()

    def slots_needed(self) -> int:
        """Candidates to add to the pipeline: ``buffer.ready_target`` is the minimum; with ``buffer.scale_with_gpus``
        (default on) the target grows with the GPU slots the backends can take now (capped by ``buffer.max_target``),
        so a large cluster is not starved by a buffer sized for a small one."""
        buf = self.policy.get("buffer") or {}
        target = int(buf.get("ready_target", 3))
        if buf.get("scale_with_gpus", True):
            target = max(target, min(self.free_gpus(), int(buf.get("max_target", 12))))
        # a candidate frozen by a hold takes no slot: otherwise holds starve the supply, the incumbent's tuning trials
        # are never created and a stop can never pass (the dowser-A2m2 stop deadlock in another form)
        return target - sum(n["status"] in PIPELINE and not self.frozen(nid) for nid, n in self.state["nodes"].items())

    def _max_per_call(self) -> int:
        return int((self.policy.get("buffer") or {}).get("max_proposals_per_call", 4))

    # == stage 0: recover pending submissions =========================================================================
    def _recover_submissions(self) -> None:
        """Finish submissions interrupted by a crash, before anything else looks at capacity: a pending submit
        intent (crash between intent and completion: ``Pool.submit`` reconciles with the cluster and adopts the job,
        or resubmits if the cluster never saw it) and a completed submit activity without ``job_submitted``."""
        st = self.state
        keys = set()
        gpu: dict[str, str] = {}   # the GPU kind chosen at submission (a dry-run may have gone to the CPU)
        for akey in self.run.pending_intents(SUBMIT_KIND):
            info = st["intents"][akey].get("info") or {}
            keys.add(info.get("job_key"))
            if info.get("gpu"):
                gpu[info.get("job_key")] = info["gpu"]
        for akey, rec in st["activities"].items():
            if rec["kind"] == SUBMIT_KIND and akey not in self._submit_checked:
                jk = akey.split(":", 1)[1].split("#", 1)[0]
                if jk in st["jobs"]:
                    self._submit_checked.add(akey)
                else:
                    keys.add(jk)
        for jk in sorted(k for k in keys if k):
            p = parse_job_key(jk)
            if p is None or jk in st["jobs"] or p["node"] not in st["nodes"] or p["purpose"] == "smoke":
                continue          # (a smoke job's session ended with the crash: nobody waits for it)
            spec = self._job_spec(p["node"], p["purpose"], p["seed"], p["retry"], gpu=gpu.get(jk))
            if spec is not None:
                self._pool_submit(p["node"], spec)

    # == stage 1: ingest ==============================================================================================
    def _ingest(self) -> None:
        self.pool.poll(self.run)
        self.pool.ingest_metrics(self.run)

    # == stage 2: decisions on running work ===========================================================================
    def _decide_jobs(self) -> None:
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            if n["status"] in TERMINAL:
                self._enforce_stop(nid)
                continue
            if n["status"] == "implemented" and self.latest_jobs(nid, "dryrun") and self._review_approved(nid):
                self._set_status(nid, "dryrun")   # crash between job_submitted and the status change
            if n["status"] == "dryrun":
                self._check_dryrun(nid)
            elif n["status"] in ("ready",) + INFLIGHT:
                self._sync_inflight(nid)
                self._score_completed(nid)
                if self.ours and n["kind"] in PROPOSAL_KINDS and n["status"] == "running" and self._health_check(nid):
                    continue
                if (self.ours and "early_stop" in self.policy and n["kind"] in PROPOSAL_KINDS
                        and n["status"] == "running"):   # (the plain-manager policy has no early stopping)
                    self._early_stop(nid)
                if n["status"] in INFLIGHT:
                    self._maybe_finish(nid)

    # == artifact store ===============================================================================================
    MAX_STORE_INFLIGHT = 8
    def _store_backend(self) -> Any:
        """The backend that keeps the large job outputs (its ``store_paths``, e.g. a cluster without a quota), or None."""
        for b in (getattr(self.pool, "backends", None) or {}).values():
            if getattr(b, "store_paths", None):
                return b
        return None

    def _results_read(self, j: dict) -> bool:
        n = self.state["nodes"].get(j.get("node_id"))
        if n is None or n["status"] in TERMINAL or j["state"] != "COMPLETED":
            return True             # nothing (more) to read; logs and result files are not store paths
        return any(s.get("job_key") == j["key"] for s in n["scores"])

    def _cost_models(self) -> set[str]:
        """Outputs dirs whose model a cost measurement still needs (wanted, retried or running) on this cluster;
        none when cost jobs run on the artifact store itself."""
        if self._ref_remote():
            return set()
        nids = {nid for nid in self.cost_wanted() if self._cost_status(nid)[0] in ("none", "retry", "running")}
        nids |= {j.get("node_id") for j in self.state["jobs"].values()
                 if j.get("purpose") == "cost" and j["state"] in ACTIVE_JOB}
        return {od for nid in nids if nid in self.state["nodes"] and (od := self._cost_train_outputs(nid))}

    def _manage_artifacts(self) -> None:
        """Move the large outputs of finished jobs off the local filesystem (quota): once a job's results are read,
        the store backend copies its store paths (a job that ran there has them already) and checks them; only then is
        the local copy deleted (note ``artifacts_stored``). Models a cost measurement still needs stay (see ``_cost_model_ready``)."""
        store = self._store_backend()
        if store is None or not store.reachable():
            return
        keep = self._cost_models() | self._checkpoint_models()
        outputs_local = getattr(self.pool, "outputs_local", lambda j: True)
        inflight = 0
        for key, j in self.state["jobs"].items():
            od = j.get("outputs_dir")
            if (not od or od in keep or j["state"] not in S.TERMINAL_JOB_STATES
                    or j.get("purpose") in ("cost", "costcal", "smoke")):
                continue
            if key in self._foreign_jobs:
                continue          # a job of the run this one was forked from: its files are read, never moved
            present = [p for p in store.store_paths if (Path(od) / p).is_dir()]
            if not present or not self._results_read(j) or not outputs_local(j):
                continue
            st = store.store(spec_from_job(j), start=inflight < self.MAX_STORE_INFLIGHT, ran_here=j["backend"] == store.name)
            if st == "pending":
                inflight += 1
            elif st == "failed":
                self._note_once(("store_failed", key), "artifacts_store_failed", job_key=key, backend=store.name)
            elif st == "ok":
                try:
                    for p in present:
                        shutil.rmtree(Path(od) / p)
                except OSError as e:
                    log.warning("cannot delete stored outputs of %s: %s", key, e)
                    continue
                self._note("artifacts_stored", job_key=key, paths=present, backend=store.name)

    def _checkpoint_models(self) -> set[str]:
        """Outputs dirs whose model an unfinished node reuses (``checkpoints``): a local copy stays until the node is
        done, so a job placed on this cluster still finds it."""
        out: set[str] = set()
        for nid, n in self.state["nodes"].items():
            if n["status"] not in TERMINAL and self.node_checkpoints(nid):
                out |= {s["job"]["outputs_dir"] for s in self.checkpoint_sources(nid)}
        return out

    def _watch_backends(self) -> None:
        """Record when a remote backend stops or resumes answering (notes ``backend_down`` /
        ``backend_up``), so an outage is in the event log and not only in the orchestrator's stdout."""
        for name, b in (getattr(self.pool, "backends", None) or {}).items():
            if not hasattr(b, "reachable"):
                continue
            try:
                alive = bool(b.reachable())
            except Exception:   # a probe failure counts as down
                alive = False
            prev = self._backend_alive.get(name)
            if prev is None:
                self._backend_alive[name] = (alive, self.clock())
                if not alive:
                    self._note("backend_down", backend=name, msg="not answering (at start)")
            elif prev[0] != alive:
                self._backend_alive[name] = (alive, self.clock())
                self._note("backend_up" if alive else "backend_down", backend=name,
                           after_min=round((self.clock() - prev[1]) / 60, 1))

    def _repost_stuck(self) -> None:
        """Move a job out of a stuck queue: a train or dry-run job still pending ``repost_after_s`` after submission,
        while a GPU it may use is free right now (on another backend, or of another GPU type on the same backend:
        the backend picked a type that looked free but was taken first), is marked for resubmission (``job_retry``)
        and cancelled, so the next placement follows the current availability. At most ``repost_max`` times per
        node, purpose and seed (note ``job_reposted``), and on the same backend only once."""
        wait, mx = float(self.opts["repost_after_s"]), int(self.opts["repost_max"])
        if wait <= 0 or not hasattr(self.pool, "startable_now"):
            return
        st, now = self.state, self.clock()
        res = self.task.spec.get("resources") or {}
        for key, j in list(st["jobs"].items()):
            if (j["state"] != "PENDING" or j.get("purpose") not in ("train", "dryrun") or j.get("retry_requested")
                    or key in self._cancelled
                    or now - float(j.get("submitted_ts") or now) < wait):
                continue
            nid = j.get("node_id")
            if nid not in st["nodes"] or st["nodes"][nid]["status"] in TERMINAL:
                continue
            slot = [x for x in PH.node_jobs(st, nid, j["purpose"]) if x.get("seed") == j.get("seed")]
            if sum(1 for x in slot if str((x.get("retry_requested") or {}).get("reason", "")).startswith("repost")) >= mx:
                continue
            allowed = None
            if self.node_checkpoints(nid):
                _, allowed = self._checkpoint_plan(nid)
                if allowed is None:
                    continue
            spec = replace(spec_from_job(j), cpus=int(res.get("cpus", 4)), mem_gb=int(res.get("mem_gb", 28)))
            free = self.pool.startable_now(spec, allowed)
            if j["purpose"] in ("train", "dryrun"):   # a backend this job must avoid is not a place to move it to
                avoid = set(self._avoid_backends(nid, None if j["purpose"] == "dryrun" else j.get("seed"),
                                                 purpose=j["purpose"]))
                free = [b for b in free if b not in avoid]
            if not free:
                continue
            if free == [j["backend"]] and any(
                    str((x.get("retry_requested") or {}).get("reason", "")).endswith(f"free on {j['backend']}")
                    for x in slot):
                # reposted on the same backend once already and still pending: the free GPUs there are held for
                # jobs ahead in its queue (Slurm priority), and every repost resets this job's queue age to zero
                # (11-10: our jobs never climbed the queue). Keep it queued unless another backend is free.
                continue
            waited = round((now - float(j["submitted_ts"])) / 60)
            self.run.emit("job_retry", {"key": key, "node_id": nid,
                                        "reason": f"repost: pending {waited} min on {j['backend']} while a GPU is "
                                                  f"free on {', '.join(free)}"})
            try:
                self.pool.cancel(self.run, key)
            except Exception as e:
                self._note_once(("cancel", key), "cancel_failed", job_key=key, error=str(e)[:300])
                continue
            self._cancelled.add(key)
            self._note("job_reposted", job_key=key, node_id=nid, backend=j["backend"], waited_min=waited, free=free)

    def _cost_model_ready(self, nid: str) -> bool:
        """The node's trained model is in its local outputs dir for the cost meter; else ask the store for it (False
        until it arrived). Nothing in the store, or a failed fetch: True, and the measurement fails on its own."""
        store, od = self._store_backend(), self._cost_train_outputs(nid)

        def local() -> bool:
            return any((Path(od) / p).is_dir() for p in store.store_paths)

        if store is None or od is None or local():
            return True
        j = next((j for j in self.latest_jobs(nid, "train").values() if j.get("outputs_dir") == od), None)
        if j is None:
            return True
        st = store.fetch(spec_from_job(j))
        if st == "ok" and local():
            return True
        if st == "ok":                       # fetched before, deleted since: fetch again
            st = store.fetch(spec_from_job(j), again=True)
        if st in ("none", "failed"):
            self._note_once(("fetch", j["key"], st), "artifacts_fetch_" + st, job_key=j["key"], backend=store.name)
            return True
        return False

    def _enforce_stop(self, nid: str) -> None:
        """A terminal node must have no active job: write the STOP file (graceful stop, see the developer prompt) and
        cancel. Re-issued after a restart, so a crash between the decision and the cancel is harmless. A cost
        measurement of a 'done' node is not cancelled (it is what the node is waiting for)."""
        done = self.state["nodes"][nid]["status"] == "done"
        for j in PH.node_jobs(self.state, nid):
            if j["state"] not in ACTIVE_JOB or j["key"] in self._cancelled or (done and j["purpose"] in ("cost",
                                                                                                         "costcal")):
                continue
            od = j.get("outputs_dir")
            if od:
                try:
                    Path(od).mkdir(parents=True, exist_ok=True)
                    (Path(od) / STOP_FILE).write_text("stop requested by the orchestrator\n")
                except OSError as e:
                    log.warning("cannot write STOP file for %s: %s", j["key"], e)
            try:
                self.pool.cancel(self.run, j["key"])
            except Exception as e:
                self._note_once(("cancel", j["key"]), "cancel_failed", job_key=j["key"], error=str(e)[:300])
                continue
            self._cancelled.add(j["key"])

    # == smoke tests as jobs =====================================================================================
    def _serve_smoke(self) -> None:
        """A developer session's smoke tests run as jobs, never on the workspace machine (in a test run the
        developer trained on the orchestrator's CPU for an hour). Its ``rsi-smoke`` (``smoke_client.py``) copies the
        workspace to ``.smoke/jobs/<id>/src`` and writes ``request.json``; this submits the task's smoke command there
        (purpose ``smoke``: sandboxed like phase 1, no evaluator, so no score reaches the session), outputs in
        ``.smoke/jobs/<id>/out``, and keeps ``status.json`` current. The newest request of a node supersedes older
        ones; the smoke jobs of a node whose session has ended are cancelled. They are charged like every job."""
        sessions = {t.node_id for t in self._inflight.values() if t.role == "developer" and t.node_id}
        jobs = [j for j in self.state["jobs"].values() if j.get("purpose") == "smoke"]
        for j in jobs:
            if j["state"] in ACTIVE_JOB and j.get("node_id") not in sessions:
                self._cancel_smoke(j)
        by_out = {j.get("outputs_dir"): j for j in jobs}
        for nid in sorted(sessions):
            root = self.ws.worktree_path(nid) / SMOKE_DIR / SMOKE_JOBS
            dirs = sorted((p.parent for p in root.glob("*/request.json") if p.parent.name.isdigit()),
                          key=lambda d: int(d.name))
            for i, d in enumerate(dirs):
                j = by_out.get(str(d / "out"))
                if j is not None:
                    if i < len(dirs) - 1 and j["state"] in ACTIVE_JOB:
                        self._cancel_smoke(j)
                    self._smoke_status(d, j)
                elif i < len(dirs) - 1:
                    self._smoke_status(d, None, "REFUSED", f"superseded by smoke job {dirs[-1].name}")
                elif (_read_json_file(str(d), "status.json") or {}).get("state", "WAITING") == "WAITING":
                    self._smoke_submit(nid, d)

    def _smoke_submit(self, nid: str, d: Path) -> None:
        if self.stop_file_present():
            return self._smoke_status(d, None, "REFUSED", "the run is stopping")
        gpu = self._job_gpu("dryrun")
        dec = B.check_submission(self.state, self.limits, node_id=nid, time_limit_min=self._job_time(nid, "dryrun"),
                                 request_gpu_h_a100eq=self._dryrun_estimate() if gpu != "none" else 0.0,
                                 stage="explore", reservations=self.reservations(), needs_gpu=gpu != "none")
        if not dec:
            return self._smoke_status(d, None, "REFUSED", dec.reason)
        key = job_key(nid, "smoke", None, len(PH.node_jobs(self.state, nid, "smoke")))
        res = self.task.spec.get("resources") or {}
        dspec = self._dryrun_spec()
        cmds = self.task.spec.get("commands") or {}
        seed = self._base_seed_list()[0]
        cand = str(cmds.get("smoke") or cmds.get("dryrun") or cmds["train"]).format_map(
            self._template_fields(nid, "dryrun", seed))
        wrapped = self._sandboxed(cand, writable=list(_CANDIDATE_WRITABLE), gpu=gpu)
        body = [f'mkdir -p "$RSI_OUTPUTS_DIR/{JOB_TMP}"', "(", f'export TMPDIR="$RSI_OUTPUTS_DIR/{JOB_TMP}"',
                wrapped.rstrip("\n"), ")", "_rc=$?", f'rm -rf "$RSI_OUTPUTS_DIR/{JOB_TMP}"', "exit $_rc"]
        # the session's files are on this cluster's file system: never a backend with remote outputs
        remote = {n for n, b in (getattr(self.pool, "backends", None) or {}).items() if getattr(b, "remote_outputs", False)}
        spec = JobSpec(key=key, node_id=nid, command="\n".join(self._job_env(nid, "dryrun", seed) + body),
                       workdir=str(d / "src"), outputs_dir=str(d / "out"), gpu=gpu,
                       cpus=int(dspec.get("cpus", res.get("cpus", 4))), mem_gb=int(dspec.get("mem_gb", res.get("mem_gb", 28))),
                       time_limit_min=self._job_time(nid, "dryrun"), purpose="smoke", seed=None,
                       avoid_backends=tuple(sorted(remote)))
        try:
            jid = self.pool.submit(self.run, spec)
        except SubmitError as e:
            return self._smoke_status(d, None, "WAITING", f"submission failed, retried shortly: {str(e)[:200]}")
        if jid is None:
            return self._smoke_status(d, None, "WAITING", "the cluster cannot take it now; it starts when it can")
        self._note("smoke_job", node_id=nid, job_key=key, request=int(d.name))
        self._smoke_status(d, self.state["jobs"].get(key) or {"key": key, "state": "PENDING"})

    def _cancel_smoke(self, j: dict) -> None:
        if j["key"] in self._cancelled:
            return
        try:
            self.pool.cancel(self.run, j["key"])
        except Exception as e:
            self._note_once(("cancel", j["key"]), "cancel_failed", job_key=j["key"], error=str(e)[:300])
            return
        self._cancelled.add(j["key"])

    def _smoke_status(self, d: Path, j: dict | None, state: str | None = None, reason: str | None = None) -> None:
        """Write ``status.json`` of a smoke request when it changed (read by the session's ``rsi-smoke``)."""
        if j is not None:
            state = j["state"]
            if state == "PENDING":
                reason = "queued on the cluster"
            elif state == "CANCELLED" and j["key"] in self._cancelled:
                reason = "cancelled by the orchestrator (superseded by a newer smoke job)"
        st = {"state": state, "terminal": state in S.TERMINAL_JOB_STATES or state == "REFUSED", "reason": reason}
        if j is not None:
            st.update(job_key=j["key"], job_id=j.get("job_id"), exit_code=j.get("exit_code"), gpu_type=j.get("gpu_type"))
            if j.get("start_ts") and j.get("end_ts"):
                st["elapsed_s"] = round(float(j["end_ts"]) - float(j["start_ts"]), 1)
        path = d / "status.json"
        text = json.dumps(st, sort_keys=True)
        try:
            if path.exists() and path.read_text() == text:
                return
            tmp = d / "status.json.tmp"
            tmp.write_text(text)
            os.replace(tmp, path)
        except OSError as e:
            log.warning("cannot write %s: %s", path, e)

    def _worktree_changed(self, wt: Path, base: str) -> bool:
        """The worktree holds work beyond ``base``: commits on the node's branch (a developer may commit before it
        answers) or uncommitted files besides ``.smoke``."""
        try:
            if self.ws.head(wt) not in (None, base):
                return True
            out = self.ws.git("status", "--porcelain", "--untracked-files=all", cwd=wt, check=False).stdout
        except GitError:
            return False
        return any(line[3:].strip() and not line[3:].strip().strip('"').startswith(SMOKE_DIR + "/")
                   for line in out.splitlines())

    def _install_smoke_client(self, workdir: Path) -> dict[str, str]:
        """``.smoke/bin/rsi-smoke`` in a developer's workspace (after its reset), and the session env that finds it."""
        bindir = workdir / SMOKE_DIR / "bin"
        bindir.mkdir(parents=True, exist_ok=True)
        dst = bindir / "rsi-smoke"
        shutil.copyfile(SMOKE_CLIENT, dst)
        os.chmod(dst, 0o755)
        return {"RSI_SMOKE_JOBS": str(workdir / SMOKE_DIR / SMOKE_JOBS),
                "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"}

    def _check_dryrun(self, nid: str) -> None:
        last = self.latest_jobs(nid, "dryrun").get(None)
        if last is None or last["state"] in ACTIVE_JOB:
            return
        if last["state"] == "COMPLETED" and last.get("exit_code") in (0, None):
            rep = _read_json_file(last.get("outputs_dir"), TRAIN_REPORT)
            if rep is None and self._log_pending(last):
                return  # its outputs are still on their way back
            scored = self._read_result(last) is not None
            if isinstance(rep, dict) and self._dryrun_spec().get("require_score") and not scored:
                # a task whose evaluator scores a reduced job (task.yaml dryrun.require_score) fails a dry run it
                # cannot score: the program does not write a scorable result (seen only by the driver)
                if _read_json_file(last.get("outputs_dir"), TRUSTED_RESULT) is None and self._log_pending(last):
                    return
                self._set_status(nid, "failed", cause="dryrun",
                                 reason="dry-run completed but the evaluator found nothing to score in its outputs")
            elif isinstance(rep, dict):
                # V2 (config.TRAINING_RULE): the dry run checks the code path (it ran and wrote its outputs and its
                # report); whether training converges is the full run's report, and the evaluator scores the result
                self._set_status(nid, "ready", reason="dry-run passed" + ("" if rep.get("converged") is True else
                                 f" (its reduced job did not converge: {str(rep.get('achieved'))[:160]})"))
            else:
                self._set_status(nid, "failed", cause="dryrun", reason="dry-run completed without a train report")
        elif self._pending_dryrun(nid) is not None:
            return  # resubmitted by dispatch (LOST, retry requested, or a backend environment failure)
        elif self._log_pending(last):
            return  # the retry checks read its log, which is still on its way back
        else:
            self._set_status(nid, "failed", cause="dryrun",
                             reason=f"dry-run {last['state']} (exit {last.get('exit_code')})")

    def _sync_inflight(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        tj = PH.node_jobs(self.state, nid, "train")
        if not tj:
            return
        if n["status"] == "ready":
            self._set_status(nid, "queued")
        if n["status"] == "queued" and any(j["state"] != "PENDING" for j in tj):
            self._set_status(nid, "running")

    def _read_result(self, job: dict) -> list[dict] | None:
        """Scores from ``outputs_dir/trusted_result.json`` — written by the task's evaluator in phase 2 of the job
        script, outside the candidate sandbox: ``{split, metric, value}`` or ``{"scores": [...]}``. A candidate's own
        ``result.json`` (or anything else it writes) is never read as a score."""
        obj = _read_json_file(job.get("outputs_dir"), TRUSTED_RESULT)
        if obj is None:
            return None
        items = obj.get("scores") if isinstance(obj, dict) and isinstance(obj.get("scores"), list) else [obj]
        out = []
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("metric"), str):
                continue
            v = it.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                continue
            out.append({"split": str(it.get("split", "val")), "metric": it["metric"], "value": float(v)})
        return out or None

    PROFILE_KEYS = ("band_iou_fg", "inner_iou_fg", "boundary_iou", "boundary_f", "boundary_precision",
                    "boundary_recall", "fp_rate", "fn_rate", "fp_share_of_errors")

    def _emit_diagnostics(self, nid: str, job: dict) -> None:
        """The evaluator's error profile of the selection split (optional ``diagnostics.<split>`` of the trusted
        result), kept once per node from its first scored seed: numbers for the analyst's card and the researcher's
        evidence, and where the per-image values and error maps are."""
        if self.state["nodes"][nid].get("diagnostics"):
            return
        obj = _read_json_file(job.get("outputs_dir"), TRUSTED_RESULT)
        split = str(PH.primary(self.state)).split("/")[0]
        d = ((obj or {}).get("diagnostics") or {}).get(split) if isinstance(obj, dict) else None
        if not isinstance(d, dict):
            return
        prof = {k: d[k] for k in self.PROFILE_KEYS if isinstance(d.get(k), (int, float))}
        rr = d.get("region_recall") or {}
        prof.update({f"recall_{k}": v.get("recall") for k, v in rr.items() if isinstance(v, dict)
                     and isinstance(v.get("recall"), (int, float))})
        worst = [w.get("image") for w in (d.get("worst_images") or [])[:6] if isinstance(w, dict)]
        out = str(job.get("outputs_dir") or "")
        self.run.emit("node_field", {"node_id": nid, "field": "diagnostics", "value": {
            "profile": prof, "worst_images": worst, "seed": job.get("seed"),
            "files": {"error_maps": f"{out}/diagnostics/errmap/<image>.jpg",
                      "per_image": f"{out}/diagnostics/per_image.json"}}})

    # == optional metric composer (rsi.evolve.composer) =============================================================
    @property
    def composer_on(self) -> bool:
        """The policy enables the composer (``composer.enabled``) and the task declares components to compose."""
        return (self.ours and bool((self.policy.get("composer") or {}).get("enabled"))
                and bool(CP.components(self.task.metric)))

    def _composite_split(self) -> str:
        m = self.task.metric
        return str(m.get("selection_split") or m["reported_split"])

    def _brief(self) -> str:
        """The task brief the roles see; with a composed decision score, what that score is."""
        comp = (self.state.get("run") or {}).get("composer")
        return self.task.brief + (f"\n\n{CP.describe(comp['rule'], comp['version'])}" if comp else "")

    def _job_components(self, nid: str, job_key: str) -> dict[str, float]:
        keys = {c["key"] for c in CP.components(self.task.metric)}
        return {f"{r['split']}/{r['metric']}": r["value"] for r in self.state["nodes"][nid]["scores"]
                if r.get("job_key") == job_key and f"{r['split']}/{r['metric']}" in keys}

    def _emit_composite(self, nid: str, job: dict, version: int | None = None, rule: dict | None = None) -> None:
        """The composite score of one scored job under the rule in force (or the given one, when re-scoring)."""
        if rule is None:
            comp = (self.state.get("run") or {}).get("composer")
            if not comp:
                return
            rule, version = comp["rule"], comp["version"]
        v = CP.value(rule, self._job_components(nid, job["key"]))
        if v is not None:
            self.run.emit("score", {"node_id": nid, "split": self._composite_split(),
                                    "metric": f"{CP.METRIC_PREFIX}{version}", "value": v, "seed": job.get("seed"),
                                    "job_key": job["key"]})

    def _composer_asked(self) -> set[str]:
        """Composer questions already asked (completed, failed or given up)."""
        return {k.split(":", 2)[1].split("#")[0] for d in (self.state["activities"], self.state["failed_activities"])
                for k in d if k.startswith("composer:")} | self._composer_gave_up

    def _composer_ready(self) -> bool:
        """The search may start: a rule exists and has been checked against the measured control, or the control
        ended without a score (nothing to check against)."""
        if not (self.state.get("run") or {}).get("composer"):
            return False
        seed = next((k for k, n in self.state["nodes"].items() if n["kind"] == "seed"), None)
        if seed is None or "control" in self._composer_asked():
            return True
        n = self.state["nodes"][seed]
        return n["status"] in TERMINAL and not any(self._job_components(seed, r.get("job_key"))
                                                   for r in n["scores"] if r.get("job_key"))

    def _compose_due(self) -> tuple[str, str] | None:
        """(tag, why) of the composer question due now, or None. Asked once per tag: the first rule; once the
        control's components are measured (to set offsets and scales from real values); at the start of each later
        stage. Never in the final stage and never past ``composer.max_versions``."""
        comp = (self.state.get("run") or {}).get("composer")
        if not comp:
            return "initial", "There is no decision score yet: write the first rule from the task and the components."
        pol = self.policy.get("composer") or {}
        if len(comp["history"]) >= int(pol.get("max_versions", 3)) or self.phase_spec().get("final"):
            return None
        asked = self._composer_asked()
        seed = next((k for k, n in self.state["nodes"].items() if n["kind"] == "seed"), None)
        if seed and "control" not in asked and any(self._job_components(seed, r.get("job_key"))
                                                    for r in self.state["nodes"][seed]["scores"] if r.get("job_key")):
            return "control", ("The control's components are now measured: check offsets and scales against them "
                               "and keep the rule unless they show it misranks or one term dominates.")
        ph = str(self.state.get("phase") or "")
        first = (comp["history"][0].get("basis") or {}).get("phase")
        if ph and ph != first and f"phase-{ph}" not in asked:
            return f"phase-{ph}", (f"Stage {ph} has begun: keep the rule unless the evidence shows it misranks "
                                   "candidates.")
        return None

    def _composer_evidence(self, limit: int = 15) -> str:
        keys = [c["key"] for c in CP.components(self.task.metric)]
        rows = []
        for nid, n in sorted(self.state["nodes"].items(), key=lambda kv: kv[1]["created_seq"]):
            vals: dict[str, list[float]] = {}
            for r in n["scores"]:
                k = f"{r['split']}/{r['metric']}"
                if k in keys:
                    vals.setdefault(k, []).append(float(r["value"]))
            if vals:
                rows.append(f"- {nid} ({n['kind']}, {n['family']}): " + ", ".join(
                    f"{k} mean {sum(v) / len(v):.4g} over {len(v)} seed(s)" for k, v in vals.items()))
        return "\n".join(rows[-limit:]) or "- no scored candidate yet"

    def _compose_step(self) -> None:
        due = self._compose_due()
        if due is None or not self.llm_ok("composer"):
            return
        tag, why = due
        comps = CP.components(self.task.metric)
        comp = (self.state.get("run") or {}).get("composer")

        def build():
            return {"task_brief": self.task.brief,
                    "components": "\n".join(f"- {c['key']} ({'higher' if c['higher_is_better'] else 'lower'} is "
                                            "better)" for c in comps),
                    "current": CP.describe(comp["rule"], comp["version"]) if comp else "none yet",
                    "evidence": self._composer_evidence(), "request": why}, None

        out = self._llm("composer", ids.activity_key("composer", tag), build, workdir=self.ws.root)
        if out.waiting:
            return
        if not out.ok:
            self._composer_gave_up.add(tag)     # asked: a call that gave up is not repeated every tick
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        rule, err = CP.validate(s.get("rule"), comps) if s.get("decision") == "compose" else (None, None)
        if err:
            self._note("composer_invalid", question=tag, error=err[:300])
        if rule is None and comp is None:   # the first rule cannot be skipped: a plain, documented default
            rule, _ = CP.validate({"combine": "worst_of", "reason": "framework default (the composer gave no valid "
                                   "rule)", "terms": [{"key": c["key"]} for c in comps]}, comps)
        if rule is None:
            self._note_once(("composer_kept", tag), "composer_kept", question=tag,
                            reason=str(s.get("reason") or out.status)[:500])
            return
        if not rule["reason"]:
            rule["reason"] = str(s.get("reason") or "")[:800]
        version = (comp["version"] if comp else 0) + 1
        for nid, n in self.state["nodes"].items():      # re-score every earlier job under the new rule
            for jk in sorted({r.get("job_key") for r in n["scores"] if r.get("job_key")}):
                self._emit_composite(nid, {"key": jk, "seed": (self.state["jobs"].get(jk) or {}).get("seed")},
                                     version=version, rule=rule)
        self._note_once("composer_mechanisms", "composer_active",
                        msg="the composite has no learning curves and no per-item values: early stop, curve "
                            "extrapolation and the per-item paired check are off while it is the decision score")
        self.run.emit("metric_composed", {
            "version": version, "rule": rule, "reason": rule["reason"],
            "primary_metric": f"{self._composite_split()}/{CP.METRIC_PREFIX}{version}",
            "basis": {"tag": tag, "phase": self.state.get("phase")}})

    def _emit_training(self, nid: str, job: dict) -> None:
        """the program's training report (``train_report.json``, framework rule ``config.TRAINING_RULE``), one
        summary per seed in the node field ``training``. Written by the candidate, so it is information for the agents
        and for the evidence rule, never a score. A missing or unreadable report is recorded as such."""
        rep = _read_json_file(job.get("outputs_dir"), TRAIN_REPORT)
        if not isinstance(rep, dict):
            rep = {"stopped_by": "no report"}
        conv, it = rep.get("converged"), rep.get("iterations")
        row = {"job": job["key"], "converged": conv if isinstance(conv, bool) else None,
               "stopped_by": str(rep.get("stopped_by") or "")[:40],
               "criterion": str(rep.get("criterion") or "")[:200], "achieved": str(rep.get("achieved") or "")[:200],
               "iterations": it if isinstance(it, int) and not isinstance(it, bool) else None}
        cur = dict(self.state["nodes"][nid].get("training") or {})
        cur[str(job.get("seed"))] = row
        self.run.emit("node_field", {"node_id": nid, "field": "training", "value": cur})

    def _aborted(self, job: dict) -> bool:
        """The evaluator reports (optional ``details.<split>.n_predicted``) that the candidate predicted nothing on
        the selection split."""
        obj = _read_json_file(job.get("outputs_dir"), TRUSTED_RESULT)
        split = str(PH.primary(self.state)).split("/")[0]
        d = ((obj or {}).get("details") or {}).get(split) if isinstance(obj, dict) else None
        n = d.get("n_predicted") if isinstance(d, dict) else None
        return isinstance(n, int) and not isinstance(n, bool) and n == 0

    MAX_ITEMS = 20000
    ITEMS_RESCAN_S = 1800.0
    BASELINE_IDLE_REASK_S = 1800     # baseline agent: nothing under way and it proposed nothing

    def _read_items(self, job: dict) -> list[dict]:
        """Per-item values of the selection metric from ``trusted_result.json`` (optional ``"items": [{split, metric,
        values: {item id: value}}]``, e.g. per-image mIoU when the metric is a macro average over images): the basis of
        the paired image-resampling check in the manager's dossier. Other splits and metrics are ignored, so the
        reported split never reaches the search."""
        obj = _read_json_file(job.get("outputs_dir"), TRUSTED_RESULT)
        key = PH.primary(self.state)
        if not isinstance(obj, dict) or not isinstance(obj.get("items"), list) or not key or "/" not in key:
            return []
        split, metric = key.split("/", 1)
        out = []
        for it in obj["items"]:
            if not isinstance(it, dict) or it.get("split") != split or it.get("metric") != metric:
                continue
            vals = it.get("values")
            if not isinstance(vals, dict) or not 0 < len(vals) <= self.MAX_ITEMS:
                continue
            clean = {str(k)[:200]: float(v) for k, v in vals.items()
                     if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))}
            if clean:
                out.append({"split": split, "metric": metric, "values": clean})
        return out[:1]

    def _emit_items(self, nid: str, j: dict) -> bool:
        items = self._read_items(j)
        for it in items:
            self.run.emit("item_scores", {"node_id": nid, "job_key": j["key"], "seed": j.get("seed"), **it})
        return bool(items)

    def _backfill_items(self) -> None:
        """Per-item values that appear after a job was scored (its evaluator was re-run, e.g. on stored predictions):
        scanned at start and then every ``ITEMS_RESCAN_S``."""
        now = self.clock()
        if now - self._items_scan_ts < self.ITEMS_RESCAN_S:
            return
        self._items_scan_ts = now
        for nid, n in self.state["nodes"].items():
            scored = {s.get("job_key") for s in n["scores"]}
            have = n.get("items") or {}
            for j in PH.node_jobs(self.state, nid, "train"):
                if j["key"] in scored and j["key"] not in have:
                    self._emit_items(nid, j)

    def _score_completed(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        scored = {s.get("job_key") for s in n["scores"]}
        for j in PH.node_jobs(self.state, nid, "train"):
            if j["state"] != "COMPLETED" or j["key"] in scored or j["key"] in self._result_missing:
                continue
            if self._aborted(j):
                # the candidate wrote no prediction for the selection split (e.g. its own pre-registered abort):
                # not a result of the method, so no score (a missing mask would count as all-background)
                self._result_missing.add(j["key"])
                self._note_once(("aborted", j["key"]), "job_aborted", node_id=nid, job_key=j["key"],
                                reason="no prediction for the selection split")
                continue
            res = self._read_result(j)
            if res is None:
                ended = j.get("end_ts") or j.get("submitted_ts") or 0.0
                # the evaluator's own verdict "nothing to score" is final at once; only a missing file waits for sync
                verdict = _read_json_file(j.get("outputs_dir"), TRUSTED_RESULT) is not None
                if verdict or self.clock() - float(ended) > float(self.opts["result_grace_s"]):
                    self._result_missing.add(j["key"])
                    self._note_once(("noresult", j["key"]), "result_missing", node_id=nid, job_key=j["key"])
                continue
            for sc in res:
                self.run.emit("score", {"node_id": nid, **sc, "seed": j.get("seed"), "job_key": j["key"]})
            self._emit_items(nid, j)
            self._emit_diagnostics(nid, j)
            self._emit_composite(nid, j)

    def _health_check(self, nid: str) -> bool:
        """V2 (user 2026-11-30): the framework itself stops a candidate whose training has clearly failed, without a
        comparison: a loss series (``metrics.jsonl``, name containing "loss") whose latest value turned non-finite after
        finite ones (the parser records it as None; a placeholder that was never finite is not a failure). A first
        failure is most likely a bug: it gets a repair (``_repair``) and is not evidence; a repair that fails the same
        way is (``pacer._evidence``). Returns True when the node was killed."""
        n = self.state["nodes"][nid]
        for j in self.latest_jobs(nid, "train").values():
            if j["state"] != "RUNNING":
                continue
            for series, pts in ((n.get("metrics") or {}).get(j["key"]) or {}).items():
                vals = [p for p in pts if isinstance(p, (list, tuple)) and len(p) > 1]
                if ("loss" in series.lower() and vals and vals[-1][1] is None
                        and any(p[1] is not None for p in vals[:-1])):
                    why = f"{j['key']}: its training loss turned non-finite ({series} at step {vals[-1][0]})"
                    self._kill(nid, "health", f"{why}: a clear failure")
                    self._repair(nid, "the framework's health check", f"{why}; find the cause (most likely a bug: "
                                 "a scale, a division, a learning rate, a log of zero) and remove it.")
                    return True
        return False

    def _early_stop(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        steps = self.fid_spec(n.get("fidelity")).get("steps")
        sig = self.sigma()
        for seed, j in sorted(self.latest_jobs(nid, "train").items(), key=lambda kv: str(kv[0])):
            if j["state"] != "RUNNING":
                continue
            view = PH.early_stop_view(self.state, nid, j["key"], sigma_value=sig, schedule_steps=steps)
            d = self.slots["early_stop"](view, self.params("early_stop"))
            if d.get("action") == "stop" and not self.curves_comparable():
                continue   # the curve is the program's own proxy: no basis for a kill against the control's proxy
            if d.get("action") == "stop":
                if (self.pacer_on and "audit_p" in self.params("early_stop")
                        and self._audit_spare(nid, j["key"], d.get("reason"))):
                    continue
                self._kill(nid, "early_stop", f"{j['key']} vs control {view.get('control_node')}: {d.get('reason')}")
                return

    def pending_train(self, nid: str) -> list[tuple[int, int]]:
        """(seed, retry) of train jobs the node still needs submitted."""
        n = self.state["nodes"][nid]
        latest = self.latest_jobs(nid, "train")
        out = []
        for seed in n.get("seeds") or []:
            j = latest.get(int(seed))
            if j is None:
                out.append((int(seed), 0))
            elif j.get("retry_requested"):
                out.append((int(seed), (parse_job_key(j["key"]) or {"retry": 0})["retry"] + 1))
            elif j["state"] == "LOST":
                if self._infra_retry_ok(j):
                    out.append((int(seed), (parse_job_key(j["key"]) or {"retry": 0})["retry"] + 1))
            elif j["state"] in ("FAILED", "TIMEOUT") and j.get("gpu") != "large" and self.small_gpu_failure(j):
                out.append((int(seed), (parse_job_key(j["key"]) or {"retry": 0})["retry"] + 1))
            elif j["state"] == "FAILED" and j.get("backend") not in self._avoid_backends(nid, seed, exclude=j["key"]) \
                    and self.env_failure(j):
                out.append((int(seed), (parse_job_key(j["key"]) or {"retry": 0})["retry"] + 1))
            elif j["state"] == "FAILED" and (self.view_race(j) or self.storage_failure(j)):
                out.append((int(seed), (parse_job_key(j["key"]) or {"retry": 0})["retry"] + 1))
        return out

    LOG_WAIT_S = 1800.0

    def _infra_retry_ok(self, j: dict) -> bool:
        """Earlier jobs of this slot (node, purpose, seed) lost to infrastructure (LOST, storage outage, view race)
        are fewer than ``job_retries_lost``. Queue reposts and retries for other causes do not count (dowser-A2r3
        compared the key's retry index, which reposts also raise, so a reposted job hit by an outage was failed as
        the method's)."""
        k = parse_job_key(j["key"]) or {"retry": 0, "node": j.get("node_id"), "purpose": j.get("purpose")}
        nid, purpose = j.get("node_id") or k["node"], j.get("purpose") or k["purpose"]
        slot = [x for x in (PH.node_jobs(self.state, nid, purpose) if nid in self.state["nodes"] else [])
                if x.get("seed") == j.get("seed") and (parse_job_key(x["key"]) or {"retry": 0})["retry"] < k["retry"]]
        lost = sum(1 for x in slot if x["state"] == "LOST" or (x["state"] == "FAILED" and (
            self._storage_sign(x) or self._view_race_sign(x))))
        return lost < int(self.opts["job_retries_lost"])

    def _log_pending(self, j: dict) -> bool:
        """A failed job of a remote backend whose log has not been synced back yet. The retry checks
        (``small_gpu_failure``, ``env_failure``, ``view_race``) read that log, so a node waits for it before it is
        failed, at most ``LOG_WAIT_S`` after the job ended (then it is judged on what is there, e.g. backend down)."""
        if j["state"] not in ("FAILED", "TIMEOUT") or getattr(self.pool, "outputs_local", lambda j: True)(j):
            return False
        return self.clock() - float(j.get("end_ts") or 0.0) < self.LOG_WAIT_S

    def view_race(self, j: dict) -> bool:
        """The job failed opening a pool item that a selection expansion moved out of the data view while the job
        was queued or running (the view is shared and changes in place): an infrastructure failure, resubmitted at
        most ``job_retries_lost`` times; the new job sees the new view."""
        return self._view_race_sign(j) and self._infra_retry_ok(j)

    def _view_race_sign(self, j: dict) -> bool:
        cfg = self._sel_cfg()
        if not cfg:
            return False
        t0, t1 = float(j.get("submitted_ts") or 0), float(j.get("end_ts") or self.clock())
        if not any(t0 <= ts <= t1 for _, ts, _ in self._sel_added):
            return False
        tail = self._job_log_tail(j)
        return "FileNotFoundError" in tail and f"/{cfg['pool']}/" in tail

    _STORAGE_ERR = re.compile(r"transport endpoint|Stale file handle|Input/output error|"
                              r"cannot open shared object file", re.I)

    def storage_failure(self, j: dict) -> bool:
        """The job failed because the backend's shared filesystem dropped out under it (2026-11-09:
        "Cannot send after transport endpoint shutdown", cuDNN libraries unreadable): a storage error in its log, or
        a job that started but whose EXIT trap could not even write ``_exit_code``. An infrastructure failure,
        resubmitted at most ``job_retries_lost`` times (on any backend)."""
        if j["state"] != "FAILED" or self._log_pending(j):
            return False
        return self._storage_sign(j) and self._infra_retry_ok(j)

    def _storage_sign(self, j: dict) -> bool:
        out = Path(j.get("outputs_dir") or "/nonexistent")
        if (out / "_started").exists() and not (out / EXIT_CODE_FILE).exists():
            return True
        return bool(self._STORAGE_ERR.search(self._job_log_tail(j)))

    _ENV_ERR = re.compile(r"ModuleNotFoundError|ImportError|has no attribute|unexpected keyword argument|"
                          r"SyntaxError|no kernel image is available|not compiled with|GLIBC_|illegal instruction|"
                          r"does not support bfloat16|bf16 is not supported|CUBLAS_STATUS_NOT_SUPPORTED|"
                          r"CUBLAS_STATUS_ARCH_MISMATCH",
                          re.I)

    def _job_log_tail(self, j: dict, n: int = 65536) -> str:
        out = []
        for f in sorted(Path(j.get("outputs_dir") or "/nonexistent").glob("slurm-*.out")):
            try:
                with open(f, "rb") as fh:
                    fh.seek(0, 2)
                    fh.seek(max(0, fh.tell() - n))
                    out.append(fh.read().decode("utf-8", "replace"))
            except OSError:
                continue
        return "\n".join(out)

    def env_failure(self, j: dict) -> bool:
        """The job failed on a backend whose software differs from the dev environment (``env_mismatch_backends``,
        e.g. an older torch or another CPU architecture) with an import / API / binary error: retried elsewhere."""
        if j.get("backend") not in set(self.opts["env_mismatch_backends"]):
            return False
        hit = self._env_cache.get(j["key"])
        if hit is None:
            hit = bool(self._ENV_ERR.search(self._job_log_tail(j)))
            if not self._log_pending(j):
                self._env_cache[j["key"]] = hit
        return hit

    def _avoid_backends(self, nid: str, seed: Any, exclude: str | None = None,
                        purpose: str = "train") -> tuple[str, ...]:
        """Backends where an earlier job of this node (and seed) failed for an environment reason."""
        return tuple(sorted({j["backend"] for j in PH.node_jobs(self.state, nid)
                             if j["purpose"] == purpose and j.get("seed") == seed and j["key"] != exclude
                             and j["state"] == "FAILED" and self.env_failure(j)}))

    def _probe_avoid(self) -> set[str]:
        """Backends that have not yet produced a scored job in this run take one train / dry-run job of ours at a
        time (a probe), so an environment defect there costs one job instead of a batch: in the first night of the
        DOWSER dev run 18 dry-runs failed on a second cluster for reasons that had nothing to do with the candidates (mirror race,
        evaluator path, missing bfloat16). A passed dry-run proves the backend too: with scored jobs alone, dry-runs
        (first in the queue) kept the one slot on each backend and no training started (dowser-A0 smoke, 11-10).
        Option ``probe_new_backends``."""
        if not self.opts.get("probe_new_backends", True):
            return set()
        names = set((getattr(self.pool, "backends", None) or {}).keys())
        if len(names) < 2:
            return set()
        scored = {s.get("job_key") for n in self.state["nodes"].values() for s in n.get("scores") or []}
        proven, active = set(), {}
        for key, j in self.state["jobs"].items():
            be = j.get("backend")
            if key in scored or (j.get("purpose") == "dryrun" and j["state"] == "COMPLETED"
                                 and j.get("exit_code") in (0, None)):
                proven.add(be)
            elif j["state"] in ACTIVE_JOB and j.get("purpose") in ("train", "dryrun"):
                active[be] = active.get(be, 0) + 1
        return {b for b in names - proven if active.get(b, 0) >= 1}

    def small_gpu_failure(self, j: dict) -> bool:
        """The job ran out of GPU memory or time on a small GPU type (infrastructure, not a result of the idea)."""
        if j.get("gpu_type") not in set(self.opts["small_gpu_types"]):
            return False
        if j["state"] == "TIMEOUT":
            return True
        hit = self._oom_cache.get(j["key"])
        if hit is None:
            tail = self._job_log_tail(j)
            hit = "CUDA out of memory" in tail or "OutOfMemoryError" in tail
            if not self._log_pending(j):
                self._oom_cache[j["key"]] = hit
        return hit

    def _needs_large(self, nid: str, seed: Any) -> bool:
        return any(j["purpose"] == "train" and j.get("seed") == seed and j["state"] in ("FAILED", "TIMEOUT")
                   and self.small_gpu_failure(j) for j in PH.node_jobs(self.state, nid))

    def _awaiting_result(self, nid: str) -> bool:
        scored = {s.get("job_key") for s in self.state["nodes"][nid]["scores"]}
        return any(j["state"] == "COMPLETED" and j["key"] not in scored and j["key"] not in self._result_missing
                   for j in self.latest_jobs(nid, "train").values())

    def _maybe_finish(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        latest = self.latest_jobs(nid, "train")
        for j in latest.values():   # every ended training job, scored or not (an exit-3 abort reports "abort")
            if j["state"] not in ACTIVE_JOB and ((n.get("training") or {}).get(str(j.get("seed"))) or {}).get(
                    "job") != j["key"]:
                self._emit_training(nid, j)
                n = self.state["nodes"][nid]
        if not latest or self.pending_train(nid) or any(j["state"] in ACTIVE_JOB for j in latest.values()):
            return
        if self._awaiting_result(nid):
            return
        if any(self._log_pending(j) for j in latest.values()):
            return   # a failed seed may still be retried once its log is back
        if not PH.seed_values(self.state, nid):
            states = ",".join(f"{s}:{j['state']}" for s, j in sorted(latest.items()))
            why = ""
            if all(j["state"] == "FAILED" and j.get("exit_code") == ABORT_EXIT for j in latest.values()):
                # its own pre-registered abort rule ended it: a negative result about the idea, not a crash (it is
                # not audited or repaired as one; the abort line from the log is the reason)
                why = next((ln.strip() for j in latest.values() for ln in self._job_log_tail(j, 4000).splitlines()
                            if ln.strip().startswith("ABORT")), "")
            if why:   # exit 3 with the candidate's own "ABORT: ..." line
                self._set_status(nid, "failed", cause="aborted", reason=why[:300])
                return
            self._set_status(nid, "failed", cause="train_failed", reason=f"no scored seed ({states})")
            return
        reason = "all seeds finished"
        if self.ours and "promote" in self.policy and n["kind"] in PROPOSAL_KINDS:   # (none in the plain policy)
            view = PH.promote_view(self.state, nid, sigma_value=self.sigma(), base_seeds=self.base_seeds,
                                   exclude=self.cost_excluded())
            view.update(top_fidelity=self.at_top_fidelity(nid), extra_share=self.extra_seed_share(),
                        plateau=self.pacer_on and self.stall_count() >= int(
                            self.params("phase_switch").get("stall_rounds", 3)))
            d = self.slots["promote"](view, self.params("promote"))
            reason = f"promote: {d.get('action')} ({d.get('reason')})"
            gap = d.get("gap")
            if d.get("action") == "reject" and isinstance(gap, (int, float)) and gap < -float(self.opts["suspect_sigma"]):
                # far below anything the family has produced: more likely a bug (empty / all-foreground masks,
                # a broken load) than evidence about the idea
                flags = list(n.get("flags") or [])
                flags.append({"severity": "warn", "kind": "suspect_result",
                              "reason": f"{gap:.1f} sigma below the incumbent: check the predictions for an "
                                        f"implementation error before reading this as evidence against the family"})
                self.run.emit("node_field", {"node_id": nid, "field": "flags", "value": flags})
                self._note("suspect_result", node_id=nid, gap_sigma=round(gap, 2))
            n_extra = int(d.get("n_extra") or 0)
            if n_extra > 0 and self.converged():
                reason += "; no extra seed after the stop"
                n_extra = 0
            vals = list(PH.seed_values(self.state, nid).values())
            if d.get("action") == "extra_seed" and n_extra > 0 and len(vals) >= 2 and max(vals) - min(vals) < 1e-9:
                # every seed gave the same score (a deterministic candidate, e.g. prediction only): more seeds
                # cannot change the mean
                reason += "; no extra seed: all seeds scored identically"
                n_extra = 0
            if d.get("action") == "extra_seed" and n_extra > 0:
                need = self._train_estimate(n) * n_extra
                if B.check_gpu_budget(self.state, self.limits, need, self.reservations()):
                    new = self._extra_seeds(n, n_extra, nid)
                    if new:
                        self.run.emit("node_field", {"node_id": nid, "field": "seeds",
                                                     "value": list(n["seeds"]) + new})
                        self._note("promote", node_id=nid, action="extra_seed", seeds=new, reason=d.get("reason"))
                        return
                    # a seed the reused checkpoints do not have would fail at its end (GPR n0056 seed 2, ~2 GPU-h)
                    reason += "; no extra seed: the checkpoints this candidate reuses have no further seed"
                else:
                    reason += "; extra seed not affordable"
        self._set_status(nid, "done", reason=reason)

    def extra_seed_share(self) -> float:
        extra, n = PC.added_seed_share(self.state)
        return extra / n if n else 0.0

    def _extra_seeds(self, node: dict, k: int, nid: str | None = None) -> list[int]:
        """Up to ``k`` new seeds for ``node``. When it reuses checkpoints of other nodes (``node_checkpoints``), only
        seeds every reused node has a scored model for (a program that loads its parent's model of the same seed
        failed at the end of training when the parent lacked that seed)."""
        used = {int(s) for s in node.get("seeds") or []}
        allowed = self._reusable_seeds(nid) if nid is not None else None
        if allowed is not None:
            return sorted(s for s in allowed if s not in used)[:k]
        out = []
        for s in [int(x) for x in self.task.spec["seeds"]]:
            if len(out) >= k:
                break
            if s not in used:
                out.append(s)
                used.add(s)
        while len(out) < k:
            s = max(used) + 1 if used else 0
            out.append(s)
            used.add(s)
        return out

    def _reusable_seeds(self, nid: str) -> set[int] | None:
        """Seeds for which every node ``nid`` reuses checkpoints of has a completed, scored training job (None: it
        reuses none)."""
        srcs = [s for s in self.node_checkpoints(nid) if s != nid and s in self.state["nodes"]]
        if not srcs:
            return None
        have: dict[str, set[int]] = {s: set() for s in srcs}
        for c in self.checkpoint_sources(nid):
            if c["seed"] is not None:
                have[c["node"]].add(int(c["seed"]))
        return set.intersection(*have.values())

    def _seed_inputs(self, nid: str, seed: int) -> str:
        """Whether the checkpoints training seed ``seed`` of ``nid`` may load exist: "ok"; "wait" (a reused node still
        trains that seed); "missing" (a reused node is finished without it)."""
        allowed = self._reusable_seeds(nid)
        if allowed is None or int(seed) in allowed:
            return "ok"
        for src in self.node_checkpoints(nid):
            n = self.state["nodes"].get(src)
            if n is not None and src != nid and n["status"] not in TERMINAL and int(seed) in \
                    {int(x) for x in n.get("seeds") or []}:
                return "wait"
        return "missing"

    # == stage 6: dispatch ============================================================================================
    def _command(self, name: str, **fields: Any) -> str:
        cmds = self.task.spec.get("commands") or {}
        tmpl = cmds.get(name) or cmds["train"]
        return str(tmpl).format_map(fields)

    def _job_gpu(self, purpose: str) -> str:
        res = self.task.spec.get("resources") or {}
        if purpose == "dryrun":
            return str(self._dryrun_spec().get("gpu", res.get("gpu", "any")))
        if purpose == "cost":
            return self._ref_gpu()
        if purpose == "costcal":
            return "any"
        return str(res.get("gpu", "any"))

    def workdir(self, nid: str) -> Path:
        """The node's worktree, checked out at its commit (verified once per process)."""
        sha = self.state["nodes"][nid]["commit"]
        path = self.ws.worktree_path(nid)
        if self._checked_out.get(nid) != sha or not path.exists():
            path = self.ws.checkout(nid, sha)
            self._checked_out[nid] = sha
        return path

    REVIEW_ROUNDS = 2   # code-review feedback rounds on the same node before it runs with the concern recorded

    def _round_key(self, nid: str, role: str) -> str:
        """Activity key of the developer or reviewer step in the node's current review round (and revival: a revived
        candidate gets fresh attempts at the step whose attempts the environment used up)."""
        r = len(self.state["nodes"][nid].get("review_notes") or [])
        v = int(self.state["nodes"][nid].get("infra_revives") or 0)
        return ids.activity_key(nid, role + (f"-r{r}" if r else "") + (f"-v{v}" if v else ""))

    def _review_approved(self, nid: str) -> bool:
        n = self.state["nodes"][nid]
        if (n["kind"] in CONTROL_KINDS and not (self.genesis and n["kind"] == "seed")) or n["kind"] in ("tune",
                                                                                                          "verify"):
            return True       # no new code to review (the first program the agents wrote is reviewed like any)
        if n.get("review_concern"):     # runs with the reviewer's unresolved concern recorded
            return True
        base = self._round_key(nid, "reviewer")
        att = self._attempts(base)
        if not att or att[-1][1] != "completed":
            return False
        res = self._recorded(ids.activity_key(base, attempt=att[-1][0]))
        return (res.structured or {}).get("decision") == "approve"

    def _pending_dryrun(self, nid: str) -> int | None:
        last = self.latest_jobs(nid, "dryrun").get(None)
        if last is None:
            return 0
        r = (parse_job_key(last["key"]) or {"retry": 0})["retry"]
        if last.get("retry_requested") or (last["state"] == "LOST" and self._infra_retry_ok(last)):
            return r + 1
        if (last["state"] == "FAILED" and self.env_failure(last)
                and last.get("backend") not in self._avoid_backends(nid, None, exclude=last["key"], purpose="dryrun")):
            return r + 1   # the dry-run failed on a mismatched backend's software/hardware: try another backend
        if last["state"] == "FAILED" and (self.view_race(last) or self.storage_failure(last)):
            return r + 1
        return None


    def _job_time(self, nid: str, purpose: str) -> int:
        if purpose == "dryrun":
            return int(self._dryrun_spec().get("time_limit_min", 15))
        if purpose in ("cost", "costcal"):
            return int((self.cost_meter() or {}).get("time_limit_min", 30))
        return int(self.fid_spec(self.state["nodes"][nid].get("fidelity"))["time_limit_min"])

    def _job_env(self, nid: str, purpose: str, seed: int | None) -> list[str]:
        n = self.state["nodes"][nid]
        lines = ['export RSI_OUTPUTS="$RSI_OUTPUTS_DIR"',  # name used by the developer prompt and the seed programs
                 f"export RSI_SEED={'' if seed is None else int(seed)}",
                 f"export RSI_FIDELITY={shlex.quote(str(n.get('fidelity') or ''))}",
                 f"export RSI_PURPOSE={purpose}"]
        if self.data_view.exists():
            lines.append(f"export RSI_DATA_VIEW={shlex.quote(str(self.data_view))}")
        if self._sel_cfg():
            lines.append("export RSI_SEL_LIST=" + shlex.quote(str(self.data_view / "splits" /
                                                                  f"{self._sel_cfg()['sel']}.v{self._sel_version(nid)}.txt")))
        return lines

    def _sandbox_hidden(self) -> list[str]:
        return self.hidden.deny_targets()

    def _sandboxed(self, cmd: str, *, writable: list[str], gpu: str, visible: tuple[str, ...] = ()) -> str:
        """``cmd`` (candidate code) wrapped by the OS sandbox: hidden paths unreadable, only ``writable`` writable,
        ``visible`` re-exposed read-only inside a hidden path."""
        net = (self.task.spec.get("sandbox") or {}).get("network")
        kw = {} if net is None else {"network": bool(net)}
        wrapped, info = wrap_command(cmd, hidden=self._sandbox_hidden(), writable=writable, gpu=gpu != "none",
                                     visible=visible, **kw)
        if not self._sandbox_noted:   # once per process: was candidate code isolated?
            self._sandbox_noted = True
            self._note("sandbox_status", enforced=bool(info.enforced), tool=info.tool, note=str(info.note)[:300],
                       **({} if info.enforced else {"msg": "candidate code in jobs is NOT isolated: the trusted "
                                                         "evaluator still scores it, but hidden paths are readable"}))
        return wrapped

    def _task_env(self) -> list[str]:
        eval_dir = self.task.root / str(self.task.spec.get("eval_dir", "eval"))
        return [f"export RSI_TASK_DIR={shlex.quote(str(self.task.root))}",
                f"export RSI_EVAL_DIR={shlex.quote(str(eval_dir))}"]

    def _template_fields(self, nid: str, purpose: str, seed: int | None) -> dict[str, Any]:
        n = self.state["nodes"][nid]
        f = self.fid_spec(n.get("fidelity"))
        eval_dir = self.task.root / str(self.task.spec.get("eval_dir", "eval"))
        return {"seed": seed, "steps": f.get("steps", 0), "fidelity": n.get("fidelity"), "node_id": nid,
                "purpose": purpose, "task_dir": shlex.quote(str(self.task.root)),
                "eval_dir": shlex.quote(str(eval_dir)), "outputs": '"$RSI_OUTPUTS_DIR"',
                "result": f'"$RSI_OUTPUTS_DIR/{TRUSTED_RESULT}"'}

    def _two_phase_command(self, nid: str, purpose: str, seed: int | None, candidate: str, *, gpu: str,
                           checkpoints: list[dict] | None = None) -> str:
        """Job body of a train / dry-run job (ARCHITECTURE.md §3 "Trusted scoring").

        Phase 1 runs the candidate's command (train + predict) in the sandbox; it may write only its outputs dir,
        its worktree and a per-job temp dir, and it must leave the prediction files declared in
        ``task.yaml: evaluator.predictions`` in the outputs dir. Phase 2 runs ``task.yaml: evaluator.command`` from
        the task package, outside the sandbox: it reads the predictions (and the hidden labels) and writes
        ``outputs_dir/trusted_result.json`` — the only file the driver reads scores from. Anything the candidate
        left at that path is deleted first; prediction files must be regular, singly-linked files (no symlink or
        hard link to a hidden file). A failing candidate fails the job before the evaluator runs (``set -e``).
        ``checkpoints``: models of earlier nodes staged before phase 1 (``_checkpoint_lines``) and removed after it.
        """
        ev = self.task.spec["evaluator"]
        wrapped = self._sandboxed(candidate, writable=list(_CANDIDATE_WRITABLE), gpu=gpu)
        ck = self._checkpoint_lines(nid, checkpoints or [])
        drop = f'rm -rf "$RSI_OUTPUTS_DIR/{CHECKPOINT_DIR}"'
        lines = [*ck,
                 "# ---- phase 1: candidate code (sandboxed) ----",
                 f'mkdir -p "$RSI_OUTPUTS_DIR/{JOB_TMP}"',
                 f'rm -rf "$RSI_OUTPUTS_DIR/{TRUSTED_RESULT}"',
                 "(",
                 f'export TMPDIR="$RSI_OUTPUTS_DIR/{JOB_TMP}"',
                 wrapped.rstrip("\n"),
                 ")" + (f" || {{ _rc=$?; {drop}; exit $_rc; }}" if ck else ""),
                 "# ---- phase 2: trusted evaluator (task package, outside the sandbox) ----",
                 *([drop] if ck else []),
                 f'rm -rf "$RSI_OUTPUTS_DIR/{JOB_TMP}" "$RSI_OUTPUTS_DIR/{TRUSTED_RESULT}"',
                 *self._task_env(),
                 *([f'timeout 300 {shlex.quote(self._task_python())} {shlex.quote(str(_MANIFEST_SCRIPT))} '
                    f'"$RSI_OUTPUTS_DIR/model" "$RSI_OUTPUTS_DIR/{MODEL_MANIFEST}" || true']
                   if purpose == "train" else []),
                 '_rsi_pred() { local f="$RSI_OUTPUTS_DIR/$1"; '
                 'if [ -L "$f" ] || [ ! -f "$f" ] || [ "$(stat -c %h -- "$f")" != "1" ]; then '
                 'echo "rsi: prediction file $1 is missing, not a regular file, or hard-linked" >&2; exit 4; fi; }']
        lines += [f"_rsi_pred {shlex.quote(str(p))}" for p in ev.get("predictions") or []]
        lines += ['cd "$RSI_TASK_DIR"',
                  str(ev["command"]).format_map(self._template_fields(nid, purpose, seed))]
        return "\n".join(lines)

    def _task_python(self) -> str:
        """The task's Python (first word of its evaluator or train command when that is a Python), else python3: it
        writes the model inventory, reading torch files with ``weights_only=True`` (no code of the candidate runs)."""
        cmds = self.task.spec.get("commands") or {}
        for c in ((self.task.spec.get("evaluator") or {}).get("command"), cmds.get("train")):
            w = shlex.split(str(c))[0] if c else ""
            if os.path.basename(w).startswith("python"):
                return w
        return "python3"

    def _cost_train_outputs(self, nid: str) -> str | None:
        """Outputs dir of the node's reference training job (lowest scored seed): the predict entry's model."""
        scored = {s.get("job_key") for s in self.state["nodes"][nid]["scores"]}
        jobs = [j for j in self.latest_jobs(nid, "train").values()
                if j["state"] == "COMPLETED" and j["key"] in scored and j.get("outputs_dir")]
        jobs.sort(key=lambda j: (j.get("seed") is None, j.get("seed") or 0))
        return jobs[0]["outputs_dir"] if jobs else None

    def _cost_command(self, nid: str, *, gpu: str, train_out: str | None = None) -> str | None:
        """Job body of a cost measurement: the task's cost meter (trusted, outside the sandbox) times the
        candidate's ``commands.predict`` entry, which it runs as ``bash -c "$RSI_PREDICT_CMD"`` (sandboxed; it may
        write only ``$RSI_OUTPUTS_DIR/predict``, its worktree and a temp dir), and writes ``cost.json``
        ``{infer_s_per_img_mean, infer_s_per_img_median, peak_mem_gb, device}`` in the outputs dir. ``train_out``:
        the training outputs on an alternate backend (their model is copied into this job's dir first)."""
        remote_model = train_out is not None
        train_out = train_out or self._cost_train_outputs(nid)
        if train_out is None:
            return None
        cm = self.cost_meter() or {}
        predict = (f'cd "$RSI_WORKDIR" && export RSI_OUTPUTS="$RSI_PREDICT_OUT" TMPDIR="$RSI_OUTPUTS_DIR/{JOB_TMP}" '
                   f'&& {self._command("predict", **self._template_fields(nid, "cost", None))}')
        # the training outputs are read-only to predict; on an alternate backend they sit under its (hidden) job root
        wrapped = self._sandboxed(predict, writable=list(_PREDICT_WRITABLE), gpu=gpu, visible=("$RSI_TRAIN_OUTPUTS",))
        lines = [f"export RSI_TRAIN_OUTPUTS={shlex.quote(train_out)}"]
        if remote_model:
            # another job's dir is hidden from candidate code on that backend: copy the trained model into this job's
            # outputs first (trusted phase, untimed); a top-level model/ stays on the backend (artifact store)
            lines = [f'mkdir -p "$RSI_OUTPUTS_DIR/model" && cp -a {shlex.quote(train_out)}/model/. '
                     f'"$RSI_OUTPUTS_DIR/model/"',
                     'export RSI_TRAIN_OUTPUTS="$RSI_OUTPUTS_DIR"']
        lines += [f'export RSI_PREDICT_OUT="$RSI_OUTPUTS_DIR/{PREDICT_DIR}"',
                  f'mkdir -p "$RSI_PREDICT_OUT" "$RSI_OUTPUTS_DIR/{JOB_TMP}"',
                  f'rm -rf "$RSI_OUTPUTS_DIR/{COST_FILE}"',
                  f"export RSI_PREDICT_CMD={shlex.quote(wrapped)}",
                  f"export RSI_COST_DEVICE={shlex.quote(gpu)}",
                  *self._task_env(),
                  'cd "$RSI_TASK_DIR"',
                  str(cm["command"]).format_map(self._template_fields(nid, "cost", None))]
        return "\n".join(lines)

    def _job_spec(self, nid: str, purpose: str, seed: int | None, retry: int, *,
                  gpu: str | None = None) -> JobSpec | None:
        n = self.state["nodes"][nid]
        if not n.get("commit"):
            return None
        try:
            workdir = self.workdir(nid)
        except GitError as e:
            if purpose not in ("cost", "costcal"):
                self._set_status(nid, "failed", cause="workspace", reason=str(e))
            return None
        key = job_key(nid, purpose, seed, retry)
        res = self.task.spec.get("resources") or {}
        f = self.fid_spec(n.get("fidelity"))
        outputs = str(self.run.dir / "jobs" / safe_name(key))
        gpu = gpu or self._job_gpu(purpose)
        cpus, mem = int(res.get("cpus", 4)), int(res.get("mem_gb", 28))
        ck_srcs, ck_backends = [], None
        if purpose == "train" and seed is not None and self.node_checkpoints(nid):
            have = self._seed_inputs(nid, seed)
            if have == "wait":
                self._note_once(("seed_wait", nid, seed), "checkpoints_waiting", node_id=nid, seed=seed,
                                msg="a reused node is still training this seed")
                return None
            seeds = [int(x) for x in n.get("seeds") or []]
            if have == "missing" and len(seeds) > 1 and not self.latest_jobs(nid, "train").get(int(seed)):
                # drop a seed the reused checkpoints lack before it runs (it would fail at its end); a node's
                # last seed is kept and fails fast on its own start-up check
                self.run.emit("node_field", {"node_id": nid, "field": "seeds",
                                             "value": [x for x in seeds if x != int(seed)]})
                self._note("seed_dropped", node_id=nid, seed=seed,
                           reason="the checkpoints this candidate reuses have no model for this seed")
                return None
        if purpose in ("train", "dryrun") and self.node_checkpoints(nid):
            ck_srcs, ck_backends = self._checkpoint_plan(nid)
            if ck_backends is None:       # a reused model is still on its way to a backend: submit later
                self._note_once(("ckpt_wait", nid), "checkpoints_waiting", node_id=nid,
                                msg="waiting until one backend holds every reused checkpoint")
                return None
        if purpose == "train":
            cand = self._command("train", seed=seed, steps=f.get("steps", 0), fidelity=n.get("fidelity"), node_id=nid)
            body = self._two_phase_command(nid, purpose, seed, cand, gpu=gpu, checkpoints=ck_srcs)
        elif purpose == "dryrun":
            d = self._dryrun_spec()
            cand = self._command("dryrun", seed=self._base_seed_list()[0], steps=f.get("steps", 0),
                                 fidelity=n.get("fidelity"), node_id=nid)
            body = self._two_phase_command(nid, purpose, seed, cand, gpu=gpu, checkpoints=ck_srcs)
            cpus, mem = int(d.get("cpus", cpus)), int(d.get("mem_gb", mem))
        else:
            cm = self.cost_meter() or {}
            on_alt = purpose == "costcal" or gpu != self._ref_gpu()
            alt = self._alt_cost_backend() if on_alt else None
            if alt is None and on_alt:
                return None
            remote = alt or (self.pool.pin_backend if self._ref_remote() else None)
            train_out = self._train_outputs_on(remote, nid) if remote else None
            if remote and train_out is None:      # the model has not reached the measuring backend yet
                return None
            body = self._cost_command(nid, gpu=gpu, train_out=train_out)
            if body is None:
                return None
            cpus, mem = int(cm.get("cpus", cpus)), int(cm.get("mem_gb", mem))
        avoid = self._avoid_backends(nid, None if purpose == "dryrun" else seed, purpose=purpose) \
            if purpose in ("train", "dryrun") else ()
        if purpose in ("cost", "costcal") and gpu != self._ref_gpu():
            avoid = (getattr(self.pool, "pin_backend", ""),)
        if purpose in ("train", "dryrun"):
            avoid = tuple(sorted(set(avoid) | self._probe_avoid()))
        if ck_srcs and ck_backends is not None:   # run where every reused checkpoint is
            names = set((getattr(self.pool, "backends", None) or {}).keys())
            avoid = tuple(sorted(set(avoid) | (names - ck_backends)))
        return JobSpec(key=key, node_id=nid, command="\n".join(self._job_env(nid, purpose, seed) + [body]),
                       workdir=str(workdir), outputs_dir=outputs, gpu=gpu, cpus=cpus, mem_gb=mem,
                       time_limit_min=self._job_time(nid, purpose), purpose=purpose, seed=seed,
                       avoid_backends=avoid)

    def dispatch_queue(self) -> list[tuple[str, str, int | None, int]]:
        """(node, purpose, seed, retry) in submission priority order."""
        st = self.state
        order = self.node_ids()
        q: list[tuple[str, str, int | None, int]] = []
        for nid in order:  # dry-runs first: short, and they unblock the pipeline
            s = st["nodes"][nid]["status"]
            if self.frozen(nid) or self.converged():   # after the stop no new candidate is trained
                continue
            if (s == "implemented" and self._review_approved(nid)) or s == "dryrun":
                r = self._pending_dryrun(nid)
                if r is not None:
                    q.append((nid, "dryrun", None, r))
        for nid in self._cost_to_submit():  # cost measurements: short; they decide incumbency / final eligibility
            if not self._cost_on_alt(nid) and not self._ref_remote() and not self._cost_model_ready(nid):
                continue
            st_, r = self._cost_status(nid)
            q.append((nid, "cost", None, r))
        for nid, r in ([] if self.converged() else self._calibration_to_submit()):   # calibrate alternate hardware
            q.append((nid, "costcal", None, r))
        for nid in order:  # extra / retried seeds of nodes already training
            if st["nodes"][nid]["status"] in INFLIGHT:
                q += [(nid, "train", s, r) for s, r in self.pending_train(nid)]
        ready = [nid for nid in order if st["nodes"][nid]["status"] == "ready" and not self.frozen(nid)]
        if self.converged():   # converged: only candidates whose training has started finish (see _settle_stop)
            ready = [nid for nid in ready if self._training_started(nid)]
        stage_rank = {"confirm": 0, "develop": 1}    # PACER: developed directions before scouts

        lead = self._leader_root() if self.manager_on else None

        def prio(nid: str) -> tuple:   # the leader's tuning trials first: a stop waits for them (``leader_tuned``)
            n = st["nodes"][nid]
            g = st["gates"].get(n["family"]) or {}
            lead_trial = lead is not None and n["kind"] == "tune" and (n.get("proposal") or {}).get("root") == lead
            return (n["kind"] not in CONTROL_KINDS, not lead_trial,
                    stage_rank.get(g.get("stage"), 2) if self.pacer_on else 0, n["created_seq"])
        ready.sort(key=prio)
        for nid in ready:
            q += [(nid, "train", s, r) for s, r in self.pending_train(nid)]
        return q

    def _cost_gate(self, nid: str) -> B.Decision:
        """Inference-cost check before training a candidate: the measured cost if any, else the proposal's
        ``predicted_cost_multiple`` x reference, against the explore cap (the final cap in the final phase).
        Controls are exempt (they are the reference program)."""
        n = self.state["nodes"][nid]
        if n["kind"] in CONTROL_KINDS:
            return B.OK
        value = (n.get("cost") or {}).get("infer_s_per_img")
        if value is None:
            mult = (n.get("proposal") or {}).get("predicted_cost_multiple")
            ref = self.limits.infer_ref_s_per_img
            value = float(mult) * ref if _finite(mult) and ref is not None else None
        return B.check_inference_cost(value, self.limits, "final" if self.is_final_phase() else "explore",
                                      require_measured=False)

    def _dispatch(self) -> None:
        """Submit what the queue asks for. GPU jobs wait while no GPU is free (CPU jobs further down the queue still
        go: CPU dry-runs never starve behind training); ``dryrun.cpu_fallback`` sends a dry-run to the CPU instead of
        waiting for a GPU."""
        if self.stop_file_present():
            return
        free = self.free_gpus()
        for nid, purpose, seed, retry in self.dispatch_queue():
            n = self.state["nodes"][nid]
            if purpose not in ("cost", "costcal") and n["status"] in TERMINAL:
                continue
            gpu = self._job_gpu(purpose)
            if purpose == "cost" and self._cost_on_alt(nid):
                gpu = "any"
            if purpose == "train" and retry > 0 and gpu == "any" and self._needs_large(nid, seed):
                gpu = "large"
            if gpu != "none" and free <= 0:
                if purpose == "dryrun" and self._dryrun_spec().get("cpu_fallback"):
                    gpu = "none"
                else:
                    continue
            key = job_key(nid, purpose, seed, retry)
            if gpu == "none":
                est = 0.0
            else:
                est = {"dryrun": self._dryrun_estimate, "cost": self._cost_estimate,
                       "costcal": self._cost_estimate}.get(purpose, lambda: self._train_estimate(n))()
            dec = B.check_submission(self.state, self.limits,
                                     node_id=None if purpose in ("cost", "costcal") else nid,
                                     time_limit_min=self._job_time(nid, purpose), request_gpu_h_a100eq=est,
                                     stage="explore", reservations=self.reservations(), needs_gpu=gpu != "none")
            if dec and purpose == "train":
                dec = self._cost_gate(nid)
                if not dec:
                    self._note_once(("refused", key, dec.reason), "submission_refused", node_id=nid, job_key=key,
                                    reason=dec.reason)
                    if n["status"] == "ready":
                        self._kill(nid, "cost_cap", dec.reason)
                    else:
                        self._on_refused(nid, dec.reason)
                    continue
            if not dec:
                self._note_once(("refused", key, dec.reason), "submission_refused", node_id=nid, job_key=key,
                                reason=dec.reason)
                if purpose not in ("cost", "costcal"):
                    self._on_refused(nid, dec.reason)
                continue
            spec = self._job_spec(nid, purpose, seed, retry, gpu=gpu)
            if spec is None:
                continue
            if self._pool_submit(nid, spec) is None:
                # this job could not be placed now (its allowed backends are busy, e.g. avoid_backends leaves only a
                # full cluster); later jobs may still fit elsewhere, so keep going (availability is cached)
                continue
            prev = self.state["jobs"].get(job_key(nid, purpose, seed, retry - 1)) if retry else None
            if prev is not None and not prev.get("retry_requested") and purpose in ("train", "dryrun"):
                # the framework resubmits a job on its own only for an infrastructure cause (lost, backend software,
                # small GPU, a view race): its GPU-h are not the method's (a requested retry is someone's judgement)
                ACC.refund(self.run, prev["key"], f"infrastructure retry of a {prev['state']} job")
            if gpu != "none":
                free = self.free_gpus()

    def _on_refused(self, nid: str, reason: str) -> None:
        """An in-flight node whose further seeds cannot be paid for is finished with what it has."""
        n = self.state["nodes"][nid]
        if n["status"] not in INFLIGHT or any(j["state"] in ACTIVE_JOB for j in PH.node_jobs(self.state, nid)):
            return
        if self._awaiting_result(nid):
            return
        if PH.seed_values(self.state, nid):
            self._set_status(nid, "done", reason=f"remaining seeds refused: {reason}")
        else:
            self._set_status(nid, "killed", cause="budget", reason=reason)

    def _pool_submit(self, nid: str, spec: JobSpec) -> str | None:
        try:
            jid = self.pool.submit(self.run, spec)
        except SubmitError as e:
            if spec.purpose in ("cost", "costcal"):   # the node keeps its result; it just stays unmeasured
                self._cost_submit_failed.add(spec.key)
                self._note_once(("cost_submit", spec.key), "cost_failed", node_id=nid, job_key=spec.key,
                                reason=str(e)[:300])
            else:
                self._set_status(nid, "failed", cause="submit", reason=str(e))
            return None
        if jid is None:
            return None
        n = self.state["nodes"][nid]
        if spec.purpose == "dryrun" and n["status"] == "implemented":
            self._set_status(nid, "dryrun")
        elif spec.purpose == "train" and n["status"] == "ready":
            self._set_status(nid, "queued")
        return jid

    # == inference cost: measurement, incumbency, final eligibility ===================================================
    def is_final_phase(self, phase: str | None = None) -> bool:
        """Phase spec ``final: true``, or (by default) a phase named finalise/finalize/final."""
        name = phase if phase is not None else self.state.get("phase")
        spec = self.phase_spec(name)
        if "final" in spec:
            return bool(spec["final"])
        return name in ("finalise", "finalize", "final")

    def _final_phase_seq(self) -> int | None:
        return next((p["seq"] for p in self.state["phase_history"] if self.is_final_phase(p["phase"])), None)

    def _done_seq(self, nid: str) -> int:
        return next((h["seq"] for h in reversed(self.state["nodes"][nid]["status_history"])
                     if h["status"] == "done"), 0)

    def _cost_value(self, nid: str) -> float | None:
        v = (self.state["nodes"][nid].get("cost") or {}).get("infer_s_per_img")
        return float(v) if _finite(v) else None

    def cost_excluded(self) -> set[str]:
        """Nodes whose MEASURED cost exceeds the explore cap: never incumbent / final (kept in memory)."""
        out = set()
        for nid in self.state["nodes"]:
            v = self._cost_value(nid)
            if v is not None and not B.check_inference_cost(v, self.limits, "explore"):
                out.add(nid)
        return out

    def final_eligible(self, nid: str) -> bool:
        """Measured cost <= cap_final x reference (unmeasured nodes are never eligible as final: a task needs a cost
        meter to name a final)."""
        return bool(B.check_inference_cost(self._cost_value(nid), self.limits, "final"))

    def incumbent(self) -> tuple[str | None, float | None]:
        """Best done node so far: with a cost meter, only nodes measured within the explore cap qualify (a node
        about to become the incumbent is measured first); without one, any node not excluded. With PACER only
        top-fidelity nodes qualify (lower-fidelity scores enter through the potential estimator)."""
        excluded = self.cost_excluded()
        top = self.at_top_fidelity if self.manager_on else (lambda nid: True)
        if self.cost_meter() is None:
            return PH.best_node(self.state, eligible=lambda nid: nid not in excluded and top(nid))
        return PH.best_node(self.state, eligible=lambda nid: self._cost_value(nid) is not None
                            and nid not in excluded and top(nid))

    def search_incumbent(self) -> tuple[str | None, float | None, bool]:
        """Reference for pacing the search (option values, gate conflicts, the manager's dossier): the incumbent, or,
        while the best top-fidelity node's cost is still unmeasured (e.g. stuck in the cost hardware's queue), that
        node as a provisional incumbent, like ``slots.promote`` (only a measured cost above the cap excludes).
        Returns (node, value, provisional). Final pick, stop rule and cost measurement keep the strict incumbent."""
        inc, inc_v = self.incumbent()
        excluded = self.cost_excluded()
        top = self.at_top_fidelity if self.manager_on else (lambda nid: True)
        best, best_v = PH.best_node(self.state, eligible=lambda nid: nid not in excluded and top(nid))
        if best is None or best == inc or (inc_v is not None and PH.sign(self.state) * (best_v - inc_v) <= 0):
            return inc, inc_v, False
        return best, best_v, True

    def final_pick(self) -> tuple[str | None, float | None]:
        """The node declared final: the manager's choice at its stop (``pace.final``, one of ``finalists``), else the
        best done node whose measured cost satisfies the final cap."""
        chosen = self._stop_pace().get("final")
        if chosen and chosen in self.state["nodes"] and chosen in self.finalists():
            return chosen, PH.node_mean(self.state, chosen)
        top = self.at_top_fidelity if self.manager_on else (lambda nid: True)
        return PH.best_node(self.state, eligible=lambda nid: self.final_eligible(nid) and top(nid)
                            and self.state["nodes"][nid]["kind"] not in CONTROL_KINDS)

    def finalists(self, measured: bool = True) -> list[str]:
        """Nodes the final may be chosen from: done, at the top fidelity, within the final cost cap, and not shown worse
        than the best such node (paired over items: positive or tied; without per-item values: within one sigma). The
        rule among them is the manager's (a win by less than the item error is noise). ``measured=False``: the
        contenders, also those whose cost is not measured yet (only a measured cost above the final cap excludes); the
        manager may choose its final among them and the cost meter measures it before the run ends."""
        top = self.at_top_fidelity if self.manager_on else (lambda nid: True)
        ok = self.final_eligible if measured else (
            lambda nid: self._cost_value(nid) is None or self.final_eligible(nid))
        best, bv = PH.best_node(self.state, eligible=lambda nid: ok(nid) and top(nid))
        if best is None:
            return []
        sig, sg, out = self.sigma() or 0.0, PH.sign(self.state), []
        for nid, n in self.state["nodes"].items():
            if n["status"] != "done" or n["kind"] in CONTROL_KINDS or not top(nid) or not ok(nid):
                continue
            if nid == best:
                out.append(nid)
                continue
            p = PC.paired_gap(self.state, nid, best, PC.group_fn(self.task.spec))
            m = PH.node_mean(self.state, nid)
            if (p is not None and (p["tie"] or p["gap"] > 0)) or (p is None and m is not None
                                                                   and sg * (bv - m) <= sig):
                out.append(nid)
        return sorted(out, key=lambda x: -sg * (PH.node_mean(self.state, x) or 0.0))

    def at_top_fidelity(self, nid: str) -> bool:
        """Scores at different fidelities are not comparable: under PACER the incumbent and the final pick come from
        the top fidelity (``potential.top_fidelity``)."""
        top = POT.top_fidelity(self.task.spec)
        return top is None or self.state["nodes"][nid].get("fidelity") == top

    def _cost_meter_usable(self) -> bool:
        if self.cost_meter() is None:
            return False
        pin = getattr(self.pool, "pin_backend", None)
        backends = getattr(self.pool, "backends", None)
        if pin is not None and isinstance(backends, dict) and pin not in backends:
            self._note_once("cost_meter_unplaceable", "cost_meter_unavailable", pin_backend=pin,
                            msg="cost jobs are pinned to a backend that is not configured; nothing is measured, so "
                                "no node can become incumbent or final")
            return False
        return True

    # -- alternate cost hardware: a calibrated per-device ratio converts its times to the reference ----------------
    def _alt_cost_backend(self) -> str | None:
        """First backend of ``cost_meter.alternates`` that is configured and reachable."""
        backends = getattr(self.pool, "backends", None) or {}
        for name in (self.cost_meter() or {}).get("alternates") or []:
            b = backends.get(str(name))
            if b is None:
                continue
            alive = getattr(b, "reachable", None)
            if alive is not None and not alive():
                continue
            return str(name)
        return None

    def _on_reference(self, device: str) -> bool:
        ref = (self.cost_meter() or {}).get("reference_device")
        return ref is None or str(ref) in str(device)

    def _ref_gpu(self) -> str:
        """GPU label of the reference cost hardware (``cost_meter.gpu``) on the pinned cost backend."""
        return str((self.cost_meter() or {}).get("gpu", "a100"))

    def _ref_remote(self) -> bool:
        """The pinned cost backend is the artifact store: models are timed where they are kept, never
        fetched back to the orchestrator's cluster."""
        store = self._store_backend()
        return store is not None and store.name == getattr(self.pool, "pin_backend", None)

    def _cost_current(self, nid: str) -> bool:
        """The node's cost was measured on the current reference hardware, unconverted. A cost from an earlier
        reference (``cost_meter.reference_device`` changed) or converted from another device is stale: it still
        counts until the node is measured again on the reference."""
        c = self.state["nodes"][nid].get("cost") or {}
        return bool(c) and "conversion_ratio" not in c and self._on_reference(str(c.get("device", "")))

    def _cost_from(self, nid: str, key: str) -> bool:
        return (self.state["nodes"][nid].get("cost") or {}).get("job_key") == key

    def _train_outputs_on(self, backend: str, nid: str) -> str | None:
        """The node's reference training outputs (its model) on ``backend``: the job dir of a training job that ran
        there, or of one whose model was moved to that backend's artifact store; None when the model is not there."""
        od = self._cost_train_outputs(nid)
        b = (getattr(self.pool, "backends", None) or {}).get(backend)
        if od is None or b is None or not hasattr(b, "job_dir"):
            return None
        j = next((j for j in self.latest_jobs(nid, "train").values() if j.get("outputs_dir") == od), None)
        if j is None:
            return None
        here = j.get("backend") == backend
        if j["key"] in self._foreign_jobs:
            stored = (j["key"], backend) in self._source_stored()
        else:
            stored = ("model" in (getattr(b, "store_paths", None) or [])
                      and not (Path(od) / "model").exists() and b.store(spec_from_job(j), start=False) == "ok")
        if not (here or stored):
            return None
        return self._remote_dir(b, j)

    def _remote_dir(self, b, j: dict) -> str:
        """Outputs dir of job ``j`` on remote backend ``b``. A job inherited from the run this one was forked from
        sits under that run's directory (dowser-A1r4 looked under its own run id: no reused checkpoint was found)."""
        key = j.get("backend_key") or j["key"]
        if j["key"] in self._foreign_jobs:
            return b.job_dir(key, run_id=self._source_run()) + "/outputs"
        return b.job_dir(key) + "/outputs"

    def _source_run(self) -> str | None:
        return (self.state["run"].get("forked_from") or {}).get("run_id")

    def _source_stored(self) -> set[tuple[str, str]]:
        """(job key, backend) of every model the source run moved to an artifact store (``artifacts_stored``, read
        from its own log: it may have moved inherited jobs after the fork point). Cached while that log is unchanged."""
        p = Path(self.cfg.runs_root) / str(self._source_run()) / "events.jsonl"
        try:
            mt = p.stat().st_mtime
        except OSError:
            return set()
        if getattr(self, "_src_stored", (None,))[0] != mt:
            out = set()
            with open(p) as f:
                for line in f:
                    if '"artifacts_stored"' in line:
                        d = json.loads(line)["data"]
                        if "model" in (d.get("paths") or []):
                            out.add((d.get("job_key"), d.get("backend")))
            self._src_stored = (mt, out)
        return self._src_stored[1]

    # == checkpoints of earlier nodes =================================================================================
    def node_checkpoints(self, nid: str) -> list[str]:
        """Nodes whose trained models ``nid`` reuses: its own ``checkpoints`` field; a tune or verify node runs its
        parent's code unchanged, so it reuses what that parent reuses."""
        n = self.state["nodes"][nid]
        while not n.get("checkpoints") and n["kind"] in ("tune", "verify") and n["parents"]:
            n = self.state["nodes"][n["parents"][0]]
        return list(n.get("checkpoints") or [])

    def checkpoint_sources(self, nid: str) -> list[dict]:
        """Trained models a node reuses (``node_checkpoints``, from the proposal or the developer): the latest
        completed, scored training job of every seed of each listed node. [{node, seed, job, fidelity}]"""
        st = self.state
        out = []
        for src in self.node_checkpoints(nid):
            n = st["nodes"].get(src)
            if n is None or src == nid:
                continue
            scored = {s.get("job_key") for s in n["scores"]}
            for seed, j in sorted(self.latest_jobs(src, "train").items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
                if j["state"] == "COMPLETED" and j["key"] in scored and j.get("outputs_dir"):
                    out.append({"node": src, "seed": seed, "job": j, "fidelity": n.get("fidelity")})
        return out

    def _model_locations(self, j: dict) -> dict[str, str]:
        """{backend: outputs dir that holds training job ``j``'s ``model/``} over the backends where it is now: the
        local filesystem (local outputs dir), the backend it ran on, or the artifact store it was moved to."""
        out: dict[str, str] = {}
        od = j["outputs_dir"]
        for name, b in (getattr(self.pool, "backends", None) or {}).items():
            if not hasattr(b, "job_dir"):                    # shares this filesystem
                if (Path(od) / "model").is_dir():
                    out[name] = od
                continue
            here = j.get("backend") == name
            if j["key"] in self._foreign_jobs:
                stored = (j["key"], name) in self._source_stored()
            else:
                stored = "model" in (getattr(b, "store_paths", None) or []) and \
                    b.store(spec_from_job(j), start=False) == "ok"
            if here or stored:
                out[name] = self._remote_dir(b, j)
        return out

    def _checkpoint_plan(self, nid: str) -> tuple[list[dict], set[str] | None]:
        """(sources with their locations, backends that hold all of them). None: no backend holds all yet (the
        artifact store is still moving one); the job waits. A source whose model is nowhere and will not arrive (no
        ``model/`` was saved, or the store failed) is dropped with a note, so a job never waits for it forever."""
        names = set((getattr(self.pool, "backends", None) or {}).keys())
        srcs, ok = [], set(names)
        store = self._store_backend()
        for s in self.checkpoint_sources(nid):
            loc = self._model_locations(s["job"])
            if not loc:
                st = store.store(spec_from_job(s["job"]), start=False) if store is not None else "none"
                if st in ("pending",) and store.reachable():
                    return srcs, None
                self._note_once(("ckpt_missing", nid, s["job"]["key"]), "checkpoint_missing", node_id=nid,
                                job_key=s["job"]["key"], msg="no saved model/ for this training job on any backend")
                continue
            srcs.append({**s, "locations": loc})
            ok &= set(loc)
        if self._fetch_checkpoints_home(srcs):   # a free GPU here and the copies are on their way: wait for them
            return srcs, None
        if srcs and not ok:
            return srcs, None
        return srcs, ok

    def _fetch_checkpoints_home(self, srcs: list[dict]) -> bool:
        """While this cluster has a free GPU and some reused models sit only in the artifact store, have the store
        copy them back into their outputs dirs here, so the job can also run here instead of waiting for the store's
        queue. The copies are kept while the node is unfinished (``_checkpoint_models``) and moved back afterwards by
        the artifact mover. Returns True while a fetch is still pending (the job waits for it rather than queueing on
        the store's backend; a failed fetch does not hold it)."""
        store = self._store_backend()
        backends = getattr(self.pool, "backends", None) or {}
        local = {n for n, b in backends.items() if not hasattr(b, "job_dir")}
        if store is None or not local or not store.reachable():
            return False
        try:
            free_here = sum(max(0, int(v)) for k, v in self.pool.capacity().items() if k in local)
        except Exception:   # never let a capacity probe stop the loop
            free_here = 0
        if free_here <= 0:
            return False
        pending = False
        for s in srcs:
            if local & set(s["locations"]) or s["job"]["key"] in self._foreign_jobs:
                continue
            st = store.fetch(spec_from_job(s["job"]))
            if st == "ok" and not (Path(s["job"]["outputs_dir"]) / "model").is_dir():
                st = store.fetch(spec_from_job(s["job"]), again=True)     # fetched before, moved away since
            if st in ("none", "failed"):
                self._note_once(("ckpt_fetch", s["job"]["key"], st), "artifacts_fetch_" + st,
                                job_key=s["job"]["key"], backend=store.name)
            elif st == "pending":
                pending = True
        return pending

    def _checkpoint_lines(self, nid: str, srcs: list[dict]) -> list[str]:
        """Trusted staging (before the sandboxed candidate): copy each source's ``model/`` into
        ``$RSI_CHECKPOINTS/<node>/s<seed>/`` and write ``manifest.json``; removed again after the job (it is input,
        not output: a model the predict entry needs must be in ``$RSI_OUTPUTS/model``)."""
        if not srcs:
            return []
        # no scores: the selection split may be the reported one (DOWSER selects on val), and a program must not choose
        # or weight members by evaluation scores
        manifest = [{"node": s["node"], "seed": s["seed"], "fidelity": s["fidelity"],
                     "path": f"{s['node']}/s{s['seed']}"} for s in srcs]
        lines = ["# ---- phase 0: checkpoints of earlier nodes (trusted copy; inputs of the candidate) ----",
                 f'export RSI_CHECKPOINTS="$RSI_OUTPUTS_DIR/{CHECKPOINT_DIR}"',
                 'rm -rf "$RSI_CHECKPOINTS" && mkdir -p "$RSI_CHECKPOINTS"',
                 '_rsi_ckpt() { local dst="$RSI_CHECKPOINTS/$1"; shift; local s; for s in "$@"; do '
                 'if [ -d "$s/model" ]; then mkdir -p "$dst" && cp -a "$s/model/." "$dst/" && return 0; fi; done; '
                 'echo "rsi: checkpoint $dst: no model/ found in $*" >&2; exit 4; }']
        for s in srcs:
            paths = list(dict.fromkeys(s["locations"].values()))
            lines.append(f"_rsi_ckpt {shlex.quote(s['node'] + '/s' + str(s['seed']))} "
                         + " ".join(shlex.quote(p) for p in paths))
        lines.append(f"printf '%s\\n' {shlex.quote(json.dumps(manifest))} > \"$RSI_CHECKPOINTS/manifest.json\"")
        return lines

    def _checkpoint_text(self, nid: str) -> str:
        """For the developer / reviewer: what the jobs of this node will find in ``$RSI_CHECKPOINTS``."""
        srcs = self.checkpoint_sources(nid)
        if not srcs:
            return ""
        rows, shown = [], set()
        for s in srcs:
            n = self.state["nodes"].get(s["node"]) or {}
            rows.append(f"  {s['node']}/s{s['seed']}/  (fidelity {s['fidelity']}; saved by branch node/{s['node']}, "
                        f"commit {str(n.get('commit') or '-')[:12]})")
            if s["node"] in shown:
                continue          # one inventory per source node (its seeds save the same format)
            shown.add(s["node"])
            rows += ["    " + x for x in self._manifest_lines(s["job"])]
        return ("Checkpoints staged in every dry-run and training job of this node, read-only inputs under "
                "$RSI_CHECKPOINTS (each directory is a copy of that job's $RSI_OUTPUTS/model; manifest.json lists "
                "them). Read the source node's saving code first (git show node/<src>:<file>) and load exactly that "
                "format; the saved files, keys and shapes:\n" + "\n".join(rows))

    def _manifest_lines(self, job: dict, max_lines: int = 40) -> list[str]:
        """The training job's model inventory (``model_manifest.json``), compact: one line per file, its keys."""
        man = _read_json_file(job.get("outputs_dir"), MODEL_MANIFEST)
        if not isinstance(man, dict) or not isinstance(man.get("files"), dict):
            return ["(no model inventory recorded: read the saving code)"]
        out = []
        for name, rec in man["files"].items():
            rec = rec if isinstance(rec, dict) else {}
            keys = rec.get("keys") if isinstance(rec.get("keys"), dict) else {}
            line = f"model/{name} ({rec.get('bytes', '?')} bytes)"
            if keys:
                items = [f"{k} {v[0]}" + (f" {v[1]}" if len(v) > 1 and v[1] else "") for k, v in list(keys.items())[:12]
                         if isinstance(v, list) and v]
                line += ": " + "; ".join(items) + (f"; ... {len(keys) - 12} more" if len(keys) > 12 else "")
            elif rec.get("unreadable"):
                line += f": keys not read ({rec['unreadable'][:80]})"
            out.append(line[:600])
            if len(out) >= max_lines:
                out.append(f"... {len(man['files']) - max_lines} more files")
                break
        return out

    def cost_conversion(self) -> dict[str, dict]:
        """{alternate device: {ratio, ratios, pairs, calibrated}}: per-image time on the alternate device over the
        reference time of the same node (``cost_calibration`` events). ``ratio`` is the smallest ratio seen, so a
        converted time (alternate time / ratio) errs on the slow side; ``calibrated`` once ``calibration_pairs``
        nodes were measured on both."""
        need = int((self.cost_meter() or {}).get("calibration_pairs", 3))
        by: dict[str, list[float]] = {}
        for c in self.state.get("cost_calibration") or []:
            if c["reference_s_per_img"] > 0 and c["infer_s_per_img"] > 0:
                by.setdefault(c["device"], []).append(c["infer_s_per_img"] / c["reference_s_per_img"])
        return {d: {"ratio": min(r), "ratios": [round(x, 4) for x in r], "pairs": len(r), "calibrated": len(r) >= need}
                for d, r in by.items()}

    def _alt_calibrated(self, backend: str) -> bool:
        conv = self.cost_conversion()
        devs = {c["device"] for c in self.state.get("cost_calibration") or [] if c.get("backend") == backend}
        return bool(devs) and all(conv[d]["calibrated"] for d in devs)

    def _cost_on_alt(self, nid: str) -> bool:
        """Measure this node on the alternate hardware: the reference GPU is not free right now, the alternate is
        calibrated and already holds the node's model (no copy back for the meter)."""
        alt = self._alt_cost_backend()
        if alt is None or not self._alt_calibrated(alt) or self._train_outputs_on(alt, nid) is None:
            return False
        cm = self.cost_meter() or {}
        probe = JobSpec(key=job_key(nid, "cost"), node_id=nid, command="", workdir=".", outputs_dir=".",
                        gpu=self._ref_gpu(), cpus=int(cm.get("cpus", 4)), mem_gb=int(cm.get("mem_gb", 28)),
                        time_limit_min=self._job_time(nid, "cost"), purpose="cost")
        startable = getattr(self.pool, "cost_startable_now", None)
        return not (startable is not None and startable(probe))

    CALIBRATION_RETRIES = 4       # a calibration run is short (one predict pass); few reference-measured nodes exist

    def _calibration_to_submit(self) -> list[tuple[str, int]]:
        """Nodes measured on the reference hardware to measure again on the alternate, until it is calibrated."""
        alt = self._alt_cost_backend()
        if alt is None or not self._cost_meter_usable() or self._alt_calibrated(alt):
            return []
        need = int((self.cost_meter() or {}).get("calibration_pairs", 3))
        have = sum(1 for c in self.state.get("cost_calibration") or [] if c.get("backend") == alt)
        seen = {c.get("job_key") for c in self.state.get("cost_calibration") or []}
        running, todo = 0, []
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            last = self.latest_jobs(nid, "costcal").get(None) if n["jobs"] else None
            retry = 0
            if last is not None:
                if last["state"] in ACTIVE_JOB:
                    running += 1
                    continue
                r = (parse_job_key(last["key"]) or {"retry": 0})["retry"]
                if last["key"] in seen or last["state"] == "COMPLETED" or r + 1 > self.CALIBRATION_RETRIES:
                    continue
                retry = r + 1          # a failed calibration run is retried (e.g. after a fix of the job script)
            ref = n.get("cost") or {}
            if ref.get("infer_s_per_img") and "measured_s_per_img" not in ref and self._on_reference(
                    str(ref.get("device", ""))) and self._train_outputs_on(alt, nid) is not None:
                todo.append((nid, retry))
        return todo[:max(0, need - have - running)]

    def _ingest_calibration(self) -> None:
        seen = {c.get("job_key") for c in self.state.get("cost_calibration") or []}
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            last = self.latest_jobs(nid, "costcal").get(None) if n["jobs"] else None
            if last is None or last["key"] in seen or last["state"] != "COMPLETED":
                continue
            ref = n.get("cost") or {}
            parsed = self._parse_cost(_read_json_file(last.get("outputs_dir"), COST_FILE))
            if parsed is None or not ref.get("infer_s_per_img") or self._on_reference(parsed["device"]):
                self._note_once(("costcal_bad", last["key"]), "cost_calibration_unusable", node_id=nid,
                                job_key=last["key"], reason="no cost.json, no reference cost, or run on the reference")
                continue
            self.run.emit("cost_calibration", {
                "node_id": nid, "device": parsed["device"], "infer_s_per_img": parsed["infer_s_per_img"],
                "reference_s_per_img": float(ref["infer_s_per_img"]), "reference_device": ref.get("device"),
                "backend": last.get("backend"), "job_key": last["key"]})

    def cost_wanted(self) -> list[str]:
        """Done, unmeasured nodes that need a cost measurement: every node that would beat the incumbent (about
        to become the best so far), and, in the final stage or after the stop, the contenders for the final."""
        if not self._cost_meter_usable():
            return []
        st = self.state
        if self._cost_wanted_cache[0] == st["last_seq"]:   # pure function of State: cache per log position
            return list(self._cost_wanted_cache[1])
        if self.converged():
            out = self._final_cost_queue()
            self._cost_wanted_cache = (st["last_seq"], list(out))
            return out
        _, inc_v = self.incumbent()
        sg = PH.sign(st)
        fseq = self._final_phase_seq()
        top = self.at_top_fidelity if self.manager_on else (lambda nid: True)   # only these can become incumbent
        out = []
        for nid in self.node_ids():
            n = st["nodes"][nid]
            if n["status"] != "done" or not top(nid) or (n.get("cost") and self._cost_current(nid)):
                continue
            if n.get("cost"):          # stale (earlier reference hardware or converted): measure it again
                out.append(nid)
                continue
            m = PH.node_mean(st, nid)
            if m is None:
                continue
            if inc_v is None or sg * m > sg * inc_v:
                out.append(nid)
        if fseq is not None:
            # final stage: the final is chosen among the contenders (not shown worse than the best), so measure them;
            # nodes shown worse never need a measurement
            for nid in self.finalists(measured=False):
                if not st["nodes"][nid].get("cost") and nid not in out:
                    out.append(nid)
        self._cost_wanted_cache = (st["last_seq"], list(out))
        return out

    def _final_cost_queue(self) -> list[str]:
        """After the stop only the final needs a measured cost: the contenders, the manager's chosen final first, then
        best first, up to the first one measured within the final cap (``final_pick`` names it). A failed or
        over-cap measurement passes to the next contender, so a stop never waits on one broken measurement; after two
        failed measurements in a run where the meter never measured anything, the meter is broken and measuring ends."""
        st, sg = self.state, PH.sign(self.state)
        chosen = self._stop_pace().get("final")
        cont = sorted(self.finalists(measured=False), key=lambda nid: -sg * (PH.node_mean(st, nid) or 0.0))
        out, fails = [], 0
        order = ([chosen] if chosen in st["nodes"] else []) + [x for x in cont if x != chosen]
        for nid in order:
            if st["nodes"][nid].get("cost") and self._cost_current(nid):
                if self.final_eligible(nid):
                    break
                continue
            if self._cost_status(nid)[0] == "failed":
                fails += bool(self.latest_jobs(nid, "cost"))   # a measurement that ran (no model: not the meter)
                if (fails >= 2 and not any(self._cost_current(x) for x in st["nodes"] if st["nodes"][x].get("cost"))
                        and not any(self._cost_status(x)[0] == "running" for x in order)):
                    return []       # the meter has never worked in this run: the finish reports the unmeasured leader
                continue            # a failure of this contender (e.g. out of memory): the next one is measured
            out.append(nid)
        return out

    def _cost_to_submit(self) -> list[str]:
        """Wanted measurements that can start now: one at a time, best candidate first (the manager's final first): the
        first one within the cap becomes the incumbent and makes the others unnecessary (dowser-A2r3 queued 12 at once
        on a busy cluster, all pending for hours; ``_drop_unwanted_costs`` withdraws the ones overtaken)."""
        wanted = [nid for nid in self.cost_wanted() if self._cost_status(nid)[0] in ("none", "retry", "running")]
        if any(self._cost_status(nid)[0] == "running" for nid in wanted):
            return []
        sg = PH.sign(self.state)
        chosen = self._stop_pace().get("final")
        wanted.sort(key=lambda nid: (nid != chosen, -sg * (PH.node_mean(self.state, nid) or 0.0)))
        return wanted[:1]

    def _cost_status(self, nid: str) -> tuple[str, int]:
        """(status, retry) of a node's cost measurement: none | running | measured | retry | failed."""
        last = self.latest_jobs(nid, "cost").get(None)
        if last is None:
            if job_key(nid, "cost") in self._cost_submit_failed or self._cost_train_outputs(nid) is None:
                return "failed", 0
            return "none", 0
        r = (parse_job_key(last["key"]) or {"retry": 0})["retry"]
        if last["state"] in ACTIVE_JOB:
            return "running", r
        if self.state["nodes"][nid].get("cost") and self._cost_current(nid):
            return "measured", r
        gone = job_key(nid, "cost", None, r + 1) in self._cost_submit_failed   # the retry could not be submitted
        if self._cost_from(nid, last["key"]):      # stale measurement from this job: a new one on the reference
            return ("failed", r) if gone else ("retry", r + 1)
        if last["state"] == "COMPLETED":
            return ("failed", r) if last["key"] in self._cost_missing else ("running", r)
        if last["state"] == "LOST" and r < int(self.opts["job_retries_lost"]) \
                and job_key(nid, "cost", None, r + 1) not in self._cost_submit_failed:
            return "retry", r + 1
        if last["state"] == "CANCELLED" and not last.get("start_ts"):   # withdrawn before it ran: measure later
            return ("failed", r) if gone else ("retry", r + 1)
        return "failed", r

    def _drop_unwanted_costs(self) -> None:
        """Withdraw queued (not yet started) cost measurements of nodes no longer wanted, e.g. overtaken by a
        better node, so they do not hold the cost hardware's queue."""
        wanted = set(self.cost_wanted())
        for key, j in list(self.state["jobs"].items()):
            if (j.get("purpose") != "cost" or j["state"] not in ACTIVE_JOB or j.get("start_ts")
                    or j.get("node_id") in wanted or key in self._cancelled):
                continue
            try:
                self.pool.cancel(self.run, key)
            except Exception as e:
                self._note_once(("cancel", key), "cancel_failed", job_key=key, error=str(e)[:300])
                continue
            self._cancelled.add(key)
            self._note("cost_withdrawn", job_key=key, node_id=j.get("node_id"), reason="no longer a contender")

    def _cost_pending(self, nid: str) -> bool:
        """A wanted measurement that is running or can still be submitted (budget and time cap allow it)."""
        if nid not in self.cost_wanted():
            return False
        status, _ = self._cost_status(nid)
        if status == "running":
            return True
        if status not in ("none", "retry"):
            return False
        return bool(B.check_submission(self.state, self.limits, node_id=None,
                                       time_limit_min=self._job_time(nid, "cost"),
                                       request_gpu_h_a100eq=self._cost_estimate(), reservations=self.reservations(),
                                       needs_gpu=self._job_gpu("cost") != "none"))

    @staticmethod
    def _parse_cost(obj: Any) -> dict | None:
        if not isinstance(obj, dict) or not _finite(obj.get("infer_s_per_img_mean")) \
                or float(obj["infer_s_per_img_mean"]) < 0:
            return None
        out = {"infer_s_per_img": float(obj["infer_s_per_img_mean"]),
               "device": str(obj.get("device") or "unknown")[:100]}
        for src, dst in (("infer_s_per_img_median", "infer_s_per_img_median"), ("peak_mem_gb", "peak_mem_gb"),
                         ("n_images", "n_images")):
            if _finite(obj.get(src)):
                out[dst] = float(obj[src])
        return out

    def _ingest_costs(self) -> None:
        """``cost.json`` of finished cost jobs -> ``cost_measured``; a node above the explore cap gets an info flag
        and a note (excluded from incumbency, kept in memory)."""
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            last = self.latest_jobs(nid, "cost").get(None) if n["jobs"] else None
            if last is None or last["state"] in ACTIVE_JOB or (n.get("cost") and (self._cost_current(nid)
                                                                                  or self._cost_from(nid, last["key"]))):
                continue
            if last["state"] != "COMPLETED":
                if not (last["state"] == "LOST" and self._cost_status(nid)[0] == "retry"):
                    self._note_once(("cost_failed", last["key"]), "cost_failed", node_id=nid, job_key=last["key"],
                                    reason=f"cost job {last['state']} (exit {last.get('exit_code')})")
                continue
            if last["key"] in self._cost_missing:
                continue
            parsed = self._parse_cost(_read_json_file(last.get("outputs_dir"), COST_FILE))
            if parsed is None:
                ended = last.get("end_ts") or last.get("submitted_ts") or 0.0
                if self.clock() - float(ended) > float(self.opts["result_grace_s"]):
                    self._cost_missing.add(last["key"])
                    self._note_once(("cost_missing", last["key"]), "cost_failed", node_id=nid, job_key=last["key"],
                                    reason="cost.json missing or invalid")
                continue
            if not self._on_reference(parsed["device"]):
                conv = self.cost_conversion().get(parsed["device"])
                if not conv or not conv["calibrated"]:
                    self._cost_missing.add(last["key"])
                    self._note_once(("cost_unconverted", last["key"]), "cost_failed", node_id=nid,
                                    job_key=last["key"], reason=f"measured on {parsed['device']}, which has no "
                                                                f"calibrated conversion to the reference")
                    continue
                raw = parsed["infer_s_per_img"]
                parsed = dict(parsed, infer_s_per_img=raw / conv["ratio"], measured_s_per_img=raw,
                              conversion_ratio=conv["ratio"], conversion_pairs=conv["pairs"])
                if "infer_s_per_img_median" in parsed:
                    parsed["infer_s_per_img_median"] = parsed["infer_s_per_img_median"] / conv["ratio"]
            self.run.emit("cost_measured", {"node_id": nid, **parsed, "job_key": last["key"]})
            d = B.check_inference_cost(parsed["infer_s_per_img"], self.limits, "explore")
            if not d:
                flags = list(n.get("flags") or [])
                flags.append({"severity": "info", "kind": "cost_cap", "reason": d.reason})
                self.run.emit("node_field", {"node_id": nid, "field": "flags", "value": flags})
                self._note("cost_cap_exceeded", node_id=nid, stage="explore", reason=d.reason,
                           msg="excluded from incumbency (kept in memory)")

    # == LLM steps ====================================================================================================
    def llm_ok(self, role: str | None = None) -> bool:
        """An LLM call of ``role`` may start now. A pause from the router's own reserve rule ends as soon as the
        router no longer counts the subscription as saturated (the in-flight sessions behind it have finished), and
        any pause ends early for a role whose call fits the API cap (``_fallback_ends_pause``)."""
        if self._auth_blocked or self._llm_blocked_tick:
            return False
        if self._on_api(role):   # each backend's pause holds back only the roles it serves (dowser-A2m3b review)
            name = getattr(self.router.api_backend(role), "name", "api")
            return self.clock() >= self._api_paused_until.get(name, 0.0)
        if self.clock() >= self._paused_until:
            return True
        if self._self_paused and self.router is not None and hasattr(self.router, "subscription_saturated") \
                and not self.router.subscription_saturated():
            self._paused_until, self._self_paused = 0.0, False
            self._note("llm_pause_lifted", reason="the subscription is below its switch point again")
            return True
        return self._fallback_ends_pause(role or "developer")

    def _on_api(self, role: str | None) -> bool:
        """The role's next call goes to the API backend first (``router.api_roles``, within the API cap)."""
        r = self.router
        roles = getattr(getattr(r, "policy", None), "api_roles", None) or ()
        if not role or role not in roles or r.api_backend(role) is None:
            return False
        try:
            return bool(r.api_allowed(r.snapshot(self.state), role))   # roles: a list or a role -> backend map
        except Exception:   # never let the probe stop the loop
            return False

    def _fallback_ends_pause(self, role: str = "developer") -> bool:
        """A subscription rate-limit pause ends early when the router would send the next call to the API anyway:
        the remaining wait exceeds ``fallback_if_wait_over_s`` and the fallback is usable now (key present, cap left,
        not parked after an account error). The next call is rejected by the subscription within seconds and the
        router moves it to the API. Covers a key added during the pause and pauses replayed from the log."""
        r = self.router
        pol = getattr(r, "policy", None)
        thr = getattr(pol, "fallback_if_wait_over_s", None)
        if getattr(pol, "switch_at_utilization", None) is not None:
            thr = 0.0                       # switch-at-utilization mode never waits while the API is usable
        if r is None or thr is None or self._paused_until - self.clock() <= float(thr):
            return False
        try:
            return bool(r.api_allowed(r.snapshot(self.state), role))
        except Exception:   # never let the probe stop the loop
            return False

    def _attempts(self, base: str) -> list[tuple[int, str, str | None]]:
        st = self.state
        out = []
        k = 1
        while True:
            key = ids.activity_key(base, attempt=k)
            if key in st["activities"]:
                out.append((k, "completed", None))
            elif key in st["failed_activities"]:
                out.append((k, "failed", st["failed_activities"][key]["error"]))
            elif key in st["intents"]:
                out.append((k, "pending", None))
            else:
                return out
            k += 1

    def _recorded(self, key: str) -> LLMResult:
        rec = self.state["activities"][key]
        data = self.run.artifacts.get_json(rec["artifact"]) if rec.get("artifact") else rec["result"]
        return LLMResult.from_dict(data)

    def _settings(self, role: str, workdir: Path) -> str:
        ck = (role, str(workdir))
        if ck not in self._settings_cache:
            r = self.roles.get(role)
            settings = P.build_settings(r.allowed_tools, self.hidden, workspace=str(workdir))
            self._settings_cache[ck] = str(P.write_settings(self.run.dir, role, settings))
        return self._settings_cache[ck]

    def _audit(self, key: str, res: LLMResult, node_id: str | None, workdir: Path) -> bool:
        if key in self._audited:
            return self._audited[key]
        findings, high = audit_result(self.run, key, res, AuditPolicy(self.hidden, str(workdir)), node_id=node_id)
        if high and node_id and self.state["nodes"][node_id]["status"] not in TERMINAL:
            first = next(f for f in findings if f.severity == "high")
            self._set_status(node_id, "invalid", cause="audit", reason=f"{key}: {first.reason}")
        self._audited[key] = high
        return high

    def _llm(self, role: str, base: str, build: Callable[[], tuple[dict, Any]], *, workdir: Path,
             node_id: str | None = None, before_call: Callable[[], Any] | None = None, new_attempt: bool = False,
             max_attempts: int | None = None) -> Outcome:
        """One LLM step with deterministic attempt keys ``<base>[#n]``.

        A completed attempt is returned as recorded (and audited once per process); ``new_attempt=True`` asks for
        the next attempt after a completed one was rejected by the caller. A pending intent (crash during the call)
        is re-launched under the same key, unless it is running on a worker thread of this process (``inflight``).
        Failed attempts move on to ``#n+1``; rate-limit and auth failures do not count towards ``max_attempts``.

        Launching: ``build`` (context pack, prompt fields) and ``before_call`` (e.g. the developer's worktree reset)
        run on the main thread, then ``Router.begin`` writes the intent. With ``llm_sync`` the call is executed and
        settled inline (``ok``/``failed``/``deferred``); otherwise it is handed to the worker pool and ``inflight``
        is returned — the result is recorded by ``_harvest`` and applied when the caller runs again.
        """
        max_attempts = int(max_attempts or self.opts["llm_max_attempts"])
        att = self._attempts(base)
        if att and att[-1][1] == "completed" and not new_attempt:
            k = att[-1][0]
            key = ids.activity_key(base, attempt=k)
            res = self._recorded(key)
            return Outcome("ok", res, key, k, self._audit(key, res, node_id, workdir))
        used = sum(1 for _, s, e in att if s == "completed" or (s == "failed" and not
                                                                  str(e or "").startswith(UNCOUNTED_ERRORS)))
        if att and att[-1][1] == "pending":
            k = att[-1][0]
            if ids.activity_key(base, attempt=k) in self._inflight:
                return Outcome("inflight", key=ids.activity_key(base, attempt=k), attempt=k)
        else:
            k = len(att) + 1
            # a wait the router imposed on itself never called a model: it does not use up the total cap either
            # (dowser-A2m3b: a 100-minute wait for the 5-hour reset re-tried every ~2 minutes towards the 50 cap)
            tried = sum(1 for _, s, e in att if not (s == "failed" and SELF_WAIT in str(e or "")))
            if used >= max_attempts or tried >= int(self.opts["llm_max_total_attempts"]):
                return Outcome("gave_up", attempt=len(att), error=(att[-1][2] if att else None))
        if not self.llm_ok(role) or not self._can_launch(node_id):
            return Outcome("deferred")
        key = ids.activity_key(base, attempt=k)
        fields, pack = build()
        req = self.roles.request(role, key=key, workdir=str(workdir), fields=fields,
                                 settings_path=self._settings(role, workdir), run_dir=str(self.run.dir),
                                 node_id=node_id, add_dirs=[str(self.data_view)] if self.data_view.exists() else [])
        prev = att[-1] if att and att[-1][1] == "failed" else None
        if prev and not str(prev[2] or "").startswith(UNCOUNTED_ERRORS):   # say why the last answer was unusable
            req = replace(req, prompt=req.prompt + f"\n\n(Your previous attempt at this request could not be used: "
                          f"{str(prev[2])[:400]}. Answer again, avoiding that problem.)")
        if "Bash" in req.allowed_tools:   # the smoke test runs as given, without re-deriving the job environment
            req = replace(req, env={**req.env, "RSI_DATA_VIEW": str(self.data_view),
                                    "RSI_OUTPUTS": str(Path(workdir) / SMOKE_DIR / "out"), **self._session_threads()})
        if pack is not None:
            sha = M.store_context(self.run, pack, safe_name(key))
            self._note("context", key=key, role=role, pack_sha=sha, est_tokens=pack.est_tokens,
                       dropped=len(pack.dropped))
        if before_call is not None:
            before_call()
        if role == "developer" and "Bash" in req.allowed_tools:   # its smoke tests run as jobs (_serve_smoke)
            req = replace(req, env={**req.env, **self._install_smoke_client(Path(workdir))})
        if role == "developer":
            why = self._developer_preflight(req, node_id)
            if why:   # the session could not read its parent's code: an infrastructure fault, not the developer's
                self._note_once(("developer_preflight", node_id, why[:80]), "developer_preflight_failed",
                                node_id=node_id, reason=why[:300])
                return Outcome("deferred", key=key, attempt=k, error=why)
        req = self.router.prepare(self.run, req, node_id=node_id)
        try:
            ticket = self.router.begin(self.run, req)
        except AuthError as e:      # router auth cool-down: nothing was called, the key is not burned
            return self._llm_error(key, role, k, e)
        if self.opts["llm_sync"]:
            outcome = self.router.execute(req, self.router.snapshot(self.state), buffer_ok=self.buffer_ok)
            return self._settle(ticket, outcome, workdir)
        try:
            fut = self._llm_executor().submit(self.router.execute, req, self.router.snapshot(self.state),
                                              buffer_ok=self.buffer_ok())
        except RuntimeError as e:   # executor shut down: the intent stays pending and is re-launched next tick
            self._executor = None if self._own_executor else self._executor
            self._note_once(("executor", str(e)[:100]), "llm_launch_failed", key=key, error=str(e)[:300])
            return Outcome("deferred", key=key, attempt=k, error=str(e))
        self._inflight[key] = _InFlight(key, role, node_id, ticket, fut, Path(workdir), self.clock())
        return Outcome("inflight", key=key, attempt=k)

    def _llm_backends(self) -> list:
        r = self.router
        out = [b for b in (getattr(r, "primary", None), getattr(r, "fallback", None)) if b is not None]
        out += [b for b in (getattr(r, "apis", None) or {}).values() if b is not None and b not in out]
        return out

    def _developer_preflight(self, req, node_id: str | None) -> str | None:
        """Before a developer session: the worktree's git metadata exists and every parent's branch can be read from
        it (``git log node/<parent>``), checked by each runtime adapter in use (``LLMBackend.preflight``)."""
        n = self.state["nodes"].get(node_id) or {}
        parents = [p for p in n.get("parents") or [] if p in self.state["nodes"]] or [None]
        for b in self._llm_backends() or [None]:
            check = getattr(b, "preflight", None)
            for p in parents:
                branch = self.ws.branch(p) if p else None
                why = check(req, parent_branch=branch) if callable(check) else check_git_access(req.workdir, branch)
                if why:
                    return why
        return None

    def _settle(self, ticket: LLMTicket, outcome: AttemptOutcome, workdir: Path) -> Outcome:
        """Main thread: record a finished call (``Router.finish``) and turn its error into an Outcome."""
        key, role, node_id = ticket.req.key, ticket.req.role, ticket.req.node_id
        k = ids_attempt(key)
        try:
            res = self.router.finish(self.run, ticket, outcome)
        except Exception as e:
            return self._llm_error(key, role, k, e)
        return Outcome("ok", res, key, k, self._audit(key, res, node_id, workdir))

    def _llm_error(self, key: str, role: str, k: int, e: Exception) -> Outcome:
        if isinstance(e, RateLimited):
            own = bool(getattr(e, "self_imposed", False))
            name = str(getattr(getattr(e, "result", None), "backend", None) or "")
            api = name.startswith("api")
            if api:
                self._api_paused_until[name] = max(self._api_paused_until.get(name, 0.0), float(e.retry_at))
            else:
                self._self_paused = own and (self._self_paused or self.clock() >= self._paused_until)
                self._paused_until = max(self._paused_until, float(e.retry_at))
                self._llm_blocked_tick = True
            self._note("llm_rate_limited", key=key, role=role, retry_at=round(float(e.retry_at), 3),
                       **({"self_imposed": True} if getattr(e, "self_imposed", False) else {}),
                       **({"backend": name} if api else {}))
            return Outcome("deferred", key=key, attempt=k, error=str(e))
        if isinstance(e, AuthError):
            self._auth_blocked = True
            self._note_once("auth", "needs_human", key=key, role=role,
                            error=f"LLM authentication failed; supply stopped until restart: {str(e)[:300]}")
            return Outcome("deferred", key=key, attempt=k, error=str(e))
        # LLMError (schema, timeout, ...) or a backend bug (recorded as activity_failed): never kill the loop
        self._note("llm_failed", key=key, role=role, error=f"{type(e).__name__}: {str(e)[:300]}")
        return Outcome("failed", key=key, attempt=k, error=str(e))

    # -- LLM worker pool ---------------------------------------------------------------------------------------------
    def _llm_executor(self):
        if self._executor is None:
            self._executor = cf.ThreadPoolExecutor(max_workers=self._llm_workers_max(), thread_name_prefix="rsi-llm")
        return self._executor

    def _can_launch(self, node_id: str | None) -> bool:
        """A free worker, and no other call in flight for the same node (one session per worktree)."""
        if self.opts["llm_sync"]:
            return True
        if len(self._inflight) >= self.llm_cap():
            return False
        return node_id is None or all(t.node_id != node_id for t in self._inflight.values())

    def _llm_workers_max(self) -> int:
        base = max(1, int(self.opts["llm_workers"]))
        return max(base, int(self.opts.get("llm_workers_max") or base))

    def llm_cap(self) -> int:
        """Concurrent LLM sessions allowed now: ``llm_workers``, raised towards ``llm_workers_max`` by the number of
        free GPUs without a ready candidate (computed once per tick, ``_llm_cap_tick``)."""
        base = max(1, int(self.opts["llm_workers"]))
        hi = self._llm_workers_max()
        if hi == base:
            return base
        cap = getattr(self, "_llm_cap_tick", None)
        if cap is None:
            hungry = max(0, self.free_gpus() - self.ready_count())
            cap = min(hi, base + hungry)
            self._llm_cap_tick = cap
        return cap

    def _session_threads(self) -> dict[str, str]:
        """Thread caps for an agent's commands: this process's CPUs shared by the most sessions that run at once.
        Without them every smoke test's torch/BLAS started one thread per core of the whole node (dowser-A2m2,
        11-11: load 84 on the job's 4 CPUs with five CPU dry-runs; eight developer sessions hit the 1-hour limit)."""
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        n = str(max(1, cpus // max(1, self._llm_workers_max())))
        return {k: n for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}

    def node_busy(self, nid: str) -> bool:
        return any(t.node_id == nid for t in self._inflight.values())

    def _harvest(self) -> int:
        """Record every finished in-flight call, in key order (deterministic), on the main thread. The effects
        (nodes, commits, cards, ...) are applied by the stage that launched the call when it runs next and finds
        the recorded result. A cancelled future never ran: its intent stays pending and is re-launched later."""
        n = 0
        for key in sorted(k for k, t in self._inflight.items() if t.future.done()):
            t = self._inflight.pop(key)
            if t.future.cancelled():
                continue
            try:
                outcome = t.future.result()
            except Exception as e:   # execute() reports backend errors in the outcome; this is defensive
                outcome = AttemptOutcome(key=key, exception=e, exception_trace=traceback.format_exc()[-4000:])
            self._settle(t.ticket, outcome, t.workdir)
            n += 1
        return n

    def _drain(self, timeout_s: float | None = None) -> int:
        """Wait (up to ``timeout_s``, default ``llm_drain_s``) for the in-flight calls, then record them. Calls still
        running afterwards stay pending intents (re-launched by the next process)."""
        if not self._inflight:
            return 0
        timeout = float(self.opts["llm_drain_s"] if timeout_s is None else timeout_s)
        cf.wait([t.future for t in self._inflight.values()], timeout=timeout)
        return self._harvest()

    def close(self, timeout_s: float | None = None) -> None:
        """Drain in-flight LLM calls and stop the worker pool (idempotent; a later tick re-creates it)."""
        self._drain(timeout_s)
        if self._executor is not None and self._own_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        for key in [k for k, t in self._inflight.items() if t.future.cancelled()]:
            self._inflight.pop(key)

    def _token_budget(self, role: str, default: int = 6000) -> int:
        tb = (self.policy.get("context") or {}).get("token_budget") or {}
        return int(tb.get(role, default))

    def _k_cards(self, role: str, default: int = 8) -> int:
        """Experiment cards in a role's context: one number for every role, or {role: n, default: n}."""
        k = (self.policy.get("context") or {}).get("k_cards", default)
        return int(k.get(role, k.get("default", default))) if isinstance(k, dict) else int(k)

    def _pack(self, role: str, node_id: str | None = None, family: str | None = None):
        if self.ours:
            return M.build_context(self.run, role, node_id=node_id, family=family,
                                   token_budget=self._token_budget(role), k_cards=self._k_cards(role))
        return M.build_baseline_context(self.run, role, node_id=node_id, token_budget=self._token_budget(role),
                                        tree_per_family=int(self.opts["tree_per_family"]))

    # == stage 3: analyst cards (ours) ================================================================================
    def _card_due(self, nid: str) -> bool:
        """A finished node whose jobs are all charged and whose cost measurement (if one is wanted and can still
        happen) is done, so the card's numbers are final. Measurements run one at a time and overtaken ones are
        withdrawn, so only the current contenders' cards wait (dowser-A2r3 queued 12 at once and left 11 cards
        unwritten for hours)."""
        n = self.state["nodes"][nid]
        if not self.ours or n["card_id"] is not None or n["status"] not in TERMINAL or nid in self._card_failed:
            return False
        if not all(j["state"] not in ACTIVE_JOB and j.get("charged") for j in PH.node_jobs(self.state, nid)):
            return False
        return not self._cost_pending(nid)

    def _write_cards(self) -> None:
        stopped = self.converged()      # cards after the stop need no LLM (``_card``)
        for nid in self.node_ids():
            if not stopped and not self.llm_ok("analyst"):
                return
            if self._card_due(nid):
                if self.state["nodes"][nid]["kind"] in ("tune", "verify"):
                    self._tune_card(nid)
                else:
                    self._card(nid)

    def _node_summary(self, nid: str) -> str:
        n = self.state["nodes"][nid]
        prop = n.get("proposal") or {}
        lines = [f"Node {nid} (family {n['family']}, kind {n['kind']}), parents: {', '.join(n['parents']) or '-'}.",
                 f"Status: {n['status']}" + (f" (cause: {n['stop_cause']})" if n.get("stop_cause") else "") + ".",
                 f"Title: {prop.get('title', '-')}", f"Hypothesis: {n.get('hypothesis') or '-'}",
                 f"Commit: {n.get('commit') or '-'}"]
        last = n["status_history"][-1]
        if last.get("reason"):
            lines.append(f"Last status reason: {last['reason']}")
        for f in n.get("flags") or []:
            if isinstance(f, dict) and f.get("kind") == "suspect_result":
                lines.append(f"Flag: {f.get('reason')}")
        tr = n.get("training") or {}
        if tr:
            yes, failed, cut, unmet, unk = PC.training_state(n)
            per = "; ".join(f"s{s}: {r.get('stopped_by') or '?'}, {r.get('achieved') or '-'} (required "
                            f"{r.get('criterion') or '-'})" for s, r in sorted(tr.items()))
            lines.append(f"Training (the program's own report): converged on {yes} of {len(tr)} seed(s)"
                         + (f", clear failure on {failed}" if failed else "")
                         + (f", cut short before convergence on {cut}" if cut else "")
                         + (f", ran to its end without meeting its own criterion on {unmet}" if unmet else "")
                         + (f", no report on {unk}" if unk else "") + "; " + per[:600])
        return "\n".join(lines)

    def _card(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        if n["status"] == "killed" and not PH.node_jobs(self.state, nid, "train"):
            # closed (gate, stop) before its training ran: no score to analyse, so no LLM call
            self._fallback_card(nid, f"closed before its training ran ({n.get('stop_cause') or 'killed'})")
            return
        if self.converged():
            # after the stop no agent of this run reads cards (dry-m3c-e2e6: 132 analyst calls after the stop)
            self._fallback_card(nid, "finished after the stop")
            return
        base = ids.activity_key(nid, "analyst")
        max_att = int(self.opts["card_max_attempts"])
        new = False
        while True:
            def build():
                pack = self._pack("analyst", node_id=nid)
                nums = M.build_card_numbers(self.state, nid)
                why = next((e.get("reasons") for e in reversed(self._card_rejections.get(nid, []))), None)
                return {"node_summary": self._node_summary(nid) + (
                            f"\nYour previous card was rejected: {'; '.join(why)}. Quote numbers only from the "
                            "table, copied exactly, or write none." if why else ""),
                        "numbers": json.dumps(nums, indent=1, sort_keys=True), "context": pack.text,
                        **self._memory_limits("analyst")}, pack
            out = self._llm("analyst", base, build, workdir=self.ws.root, node_id=nid, new_attempt=new,
                            max_attempts=max_att)
            if out.waiting:
                return
            if out.status == "gave_up" or out.high:
                self._fallback_card(nid, out.error or "analyst output unusable")
                return
            s = out.result.structured or {}
            try:
                card = M.make_card(self.state, nid, change_summary=str(s.get("change_summary", "")),
                                   verdict=str(s.get("verdict", "")), lesson=str(s.get("lesson", "")))
                M.write_card(self.run, card)
                return
            except (M.MemoryValidationError, ValueError, TypeError) as e:
                reasons = getattr(e, "reasons", [str(e)])[:10]
                self._note_once(("card_rejected", out.key), "card_rejected", node_id=nid, key=out.key,
                                reasons=reasons)
                self._card_rejections.setdefault(nid, []).append({"reasons": [str(r)[:200] for r in reasons]})
                if out.attempt >= max_att:
                    self._fallback_card(nid, "analyst cards rejected by validation")
                    return
                new = True

    def _fallback_card(self, nid: str, why: str) -> None:
        """Card with the verdict implied by the numbers and digit-free prose, when the analyst cannot provide one."""
        nums = M.build_card_numbers(self.state, nid)
        verdict = M.auto_verdict(nums, M.mem_config(self.state))
        card = M.make_card(self.state, nid, verdict=verdict,
                           change_summary="Analyst output unavailable or rejected; see the node record.",
                           lesson="No lesson recorded for this node.")
        try:
            M.write_card(self.run, card)
            self._note("card_fallback", node_id=nid, verdict=verdict, why=str(why)[:300])
        except M.MemoryValidationError as e:
            self._card_failed.add(nid)
            self._note_once(("card_failed", nid), "card_failed", node_id=nid, reasons=e.reasons[:10])

    # == stage 4: phases ==============================================================================================
    def _phase(self) -> None:
        st = self.state
        d: dict = {}
        if not self.plain:   # the plain manager alone moves through the stages (no curve pacing)
            view = PH.phase_view(st, self.phases, budget_gpu_h=self.limits.gpu_h_a100eq, sigma_value=self.sigma())
            if self.pacer_on:
                view["rounds_since_improvement"] = self.stall_count()
            d = self.slots["phase_switch"](view, self.params("phase_switch"))
        nxt = d.get("next_phase")
        self._pace_question = None
        if d.get("needs_confirm") and self.pacer_on:
            if not self.converged():
                # curve pacing: the manager decides stay / advance / stop (PACER); see _manage
                self._pace_question = {"next_phase": nxt, "reason": d.get("reason"), "stall":
                                       view.get("rounds_since_improvement")}
        elif nxt and nxt != st["phase"]:
            self.run.emit("phase_changed", {"phase": nxt, "reason": d.get("reason")})
            self._ensure_controls()
        if self.manager_on and self.converged():
            self._pace_question = self._stop_check()
        elif self.pacer_on:
            if self._pace_question is None:
                self._pace_question = self._diminishing_question(nxt)
                if self._pace_question is None and self._nothing_planned():
                    names = [p["name"] for p in self.phases]
                    cur = self.state.get("phase")
                    self._pace_question = {
                        "next_phase": nxt or (names[names.index(cur) + 1] if cur in names
                                              and names.index(cur) < len(names) - 1 else None),
                        "stall": self.stall_count(),
                        "reason": "nothing is in flight and nothing is admitted: plan the next step or end the stage"}
        if self.ours:
            # no agent reads memory after the stop: pending stage reviews are not run then
            for i in ([] if self.converged() else self._pending_reviews()):   # in order: review i+1 is built on the memory written by review i
                if not self.llm_ok("strategist") or not self._phase_review(i):
                    return
            j = None if self.converged() else self._memory_review_due()
            if j and self.llm_ok("strategist"):
                self._memory_review(j)

    def _apply_retract(self, s: dict, gave_up: bool, res: dict) -> dict | None:
        """Answer to the stop-evidence question (``_stop_check``). An explicit stay withdraws the stop and returns None:
        the rest of the answer (revive, gates, admissions) is then applied as a normal call, as the question asks.
        Anything else, a failed or unusable call included, lets the stop stand on its remaining evidence (an unusable
        answer must not restart the search); then nothing else in the answer is applied."""
        prev = self._stop_pace()
        p = s.get("pace") if isinstance(s.get("pace"), dict) else {}
        cur, stall = self.state.get("phase"), self.stall_count()
        if not gave_up and str(p.get("decision", "")) == "stay":
            self.run.emit("pace", {"decision": "stay", "phase": cur, "stall": stall, "by": "manager",
                                   "reason": str(p.get("reason", ""))[:800] or "stop withdrawn",
                                   "retracts_stop": self._pace_question.get("stop_seq")})
            res["pace"] = "stay"
            return None   # the search resumes: the rest of the answer (revive, gates with max_nodes) is a normal call
        else:
            failed = set(self._failed_evidence(prev.get("evidence") or []))
            new = [str(x) for x in (p.get("evidence") or []) if str(x) in self.state["nodes"]]
            bad = [x for x in new if self.state["nodes"][x]["status"] not in TERMINAL + INFLIGHT]
            bad += self._failed_evidence([x for x in new if x not in bad])
            if bad:
                res["rejected"].append({"evidence": bad, "error": "not in training or without a valid result: not "
                                        "evidence"})
            ev = [x for x in prev.get("evidence") or [] if x not in failed]
            ev += [x for x in new if x not in ev and x not in bad]
            data = {"decision": "stop", "phase": cur, "stall": stall, "by": "manager", "confirms_stop": True,
                    "evidence": ev[:12], "reason": str(p.get("reason", ""))[:800] or (
                        "manager call failed: the stop stands" if gave_up else "the stop stands")}
            fin = str(p.get("final") or "")
            if fin and fin in self.finalists(measured=False):
                data.update(final=fin, final_reason=str(p.get("final_reason") or "")[:500])
            else:
                data.update({kk: prev[kk] for kk in ("final", "final_reason") if prev.get(kk)})
            self.run.emit("pace", data)
        res["pace"] = self.state["pace"][-1]["decision"]
        return res

    def _failed_evidence(self, evidence: list[str]) -> list[str]:
        """Evidence nodes that ended without a valid result: not a finished test of their idea (``pacer._evidence``:
        an early stop mid-training is one) or done without a score."""
        out = []
        for nid in evidence:
            n = self.state["nodes"].get(nid)
            if n is not None and n["status"] in TERMINAL and (not PC._evidence(self.state, n) or (
                    n["status"] == "done" and not PH.seed_values(self.state, nid))):
                out.append(nid)
        return out

    def _stop_check(self) -> dict | None:
        """After a stop that named its ``evidence``: if one of those nodes ended without a valid result (failed,
        invalid, killed, or done without a score), ask the manager whether the stop stands (the supervisor did this by
        hand in the DOWSER dev run, when the ensemble test behind a stop had never run). Asked once per stop."""
        pace = self.state.get("pace") or []
        if not pace or pace[-1]["decision"] != "stop" or pace[-1].get("confirms_stop"):
            return None
        bad = [f"{nid} {self.state['nodes'][nid]['status']}" for nid in self._failed_evidence(pace[-1].get("evidence")
                                                                                           or [])]
        if not bad:
            return None
        return {"retract": True, "stop_seq": pace[-1]["seq"], "reason": "; ".join(bad), "next_phase": None}

    def _diminishing_question(self, nxt: str | None) -> dict | None:
        """Ask the pace question when a full window of finished children brought no > 1 sigma gain over the parent,
        at most once per half window of newly finished children."""
        sig = self.sigma()
        if not sig:
            return None
        hist = MT.plateau_history(self.state, self.task.spec, sig)
        w = self._hit_window()
        child = bool(hist) and (len(hist) - 1) in set(self._plateau_fires(hist))
        # the incumbent's plateau: candidates finished since the last improvement that held item by item. Children
        # that beat their own parents but not the incumbent (repairs, tuning, variants of a tie) kept the child
        # trigger quiet for 9.8 h in dowser-A2m3b's inference stage while this count passed 27
        stall = self.stall_count()
        walk = PC.improvement_walk(self.state, self.task.spec, sig, paired=True)
        since = max([r["seq"] for r in walk if r["improved"]] or [0])   # answers before the last gain are stale
        cur_ph = self.state.get("phase")
        here = [p for p in self.state.get("pace") or [] if p["seq"] > since
                and (p.get("phase") == cur_ph or p.get("next_phase") == cur_ph)]   # entering a stage resets the count
        level = stall >= w and (not here or stall - int(here[-1].get("stall") or 0) >= max(1, w // 2))
        if not child and not level:
            return None
        if child and not level:
            fin = PC._finish_seq(self.state["nodes"][hist[-1]["node"]])
            if any(p["seq"] > fin for p in self.state.get("pace") or []):
                return None          # already answered for this position
        act = self.cmethods.active("plateau")
        names = [p["name"] for p in self.phases]
        cur = self.state.get("phase")
        nxt = nxt or (names[names.index(cur) + 1] if cur in names and names.index(cur) < len(names) - 1 else None)
        why = (f"{stall} candidates finished since the last improvement of the incumbent" if level and not child else
               f"none of the last {w} finished children beat its parent by > 1 sigma" if act["v"] == 0 else
               f"plateau method v{act['v']} (adopted by Loop C) asks")
        return {"next_phase": nxt, "stall": self.stall_count(), "reason": f"diminishing returns: {why}"}

    def _pending_reviews(self) -> list[int]:
        if not self.ours:
            return []
        acts, failed = self.state["activities"], self.state["failed_activities"]
        return [i for i in range(1, len(self.state["phase_history"]))
                if f"phase:{i}:review" not in acts and f"phase:{i}:review" not in failed]

    def _memory_review_due(self) -> int | None:
        """Periodic memory review: every ``memory.review_every`` (20) finished candidates the strategist rewrites the
        notebook, family summaries and rules (in the DOWSER dev run it ran only at the two stage boundaries, so the
        family summaries the researcher read were stale most of the time)."""
        every = int((self.policy.get("memory") or {}).get("review_every", 20))
        if every <= 0:
            return None
        n = sum(1 for x in self.state["nodes"].values() if x["kind"] not in CONTROL_KINDS and x["status"] in TERMINAL)
        j = n // every
        key = f"mem:{j}:review"
        return j if j >= 1 and key not in self.state["activities"] and key not in self.state["failed_activities"] \
            else None

    def _memory_limits(self, role: str = "strategist") -> dict:
        """A memory role's write limits (memory config), stated in its prompt so a write is not silently dropped."""
        cfg = M.mem_config(self.state)
        if role == "analyst":
            return {"card_max_tokens": cfg["card_max_tokens"], "card_max_words": int(cfg["card_max_tokens"] / 1.3),
                    "small_int_max": cfg["small_int_max"]}
        return {k: cfg[k] for k in ("notebook_max_tokens", "notebook_max_items", "family_max_tokens", "small_int_max")} \
            | {"notebook_max_words": int(cfg["notebook_max_tokens"] / 1.3)}

    def _memory_review(self, j: int) -> None:
        cur = self.state.get("phase") or "-"

        def build():
            pack = self._pack("strategist")
            return {"task_brief": self._brief(), "context": pack.text, **self._memory_limits(),
                    "phase_report": self._phase_report(None, header=f"Periodic memory review {j} (stage {cur}): "
                                                       "update the notebook, family summaries and rules from the "
                                                       "evidence since the last review.")}, pack
        out = self._llm("strategist", ids.activity_key("mem", j, "strategist"), build, workdir=self.ws.root)
        if out.waiting:
            return
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        self._step(f"mem:{j}:review", "memory_review",
                   lambda: self._apply_review(f"m{j}", cur, cur, s, gave_up=not out.ok))

    def _phase_report(self, i: int | None, header: str | None = None) -> str:
        st = self.state
        ph = st["phase_history"]
        best, val, _ = self.search_incumbent()   # the strict one waits for cost measurements (dowser-A2r3: 10 h stale)
        fams = PH.families_view(st, sigma_value=self.sigma(), statuses=self._family_statuses())
        lines = [header or f"Phase boundary {ph[i - 1]['phase']} -> {ph[i]['phase']} ({ph[i].get('reason')}).",
                 PC.spend_line(st, self.limits.gpu_h_a100eq),
                 "GPU-h by phase: " + ", ".join(f"{k} {v:.3f}" for k, v in
                                                sorted(st["ledger"]["gpu_h_a100eq_by_phase"].items())),
                 f"Best node: {best or '-'}" + (f" (mean {val:.6g} on {PH.primary(st)})" if val is not None else ""),
                 "Families (n, done, killed, failed, best gain in sigma, status):"]
        managed = self.manager_on and bool(self.params("allocate").get("managed"))
        if managed:   # the strategist sees the gates it cannot change: its status is a summary, not a closure
            lines[-1] = "Families (n, done, killed, failed, best gain in sigma, your status; manager gate, places left):"
            lines.append("Only the manager's gates admit or close a family; your status is a descriptive summary. "
                         f"New directions the manager admitted and not yet opened: {self._new_families_left()}")
        for f, v in fams.items():
            row = (f"- {f}: {v['n']}, {v['n_done']}, {v['n_killed']}, {v['n_failed']}, "
                   f"{v['best_gain_sigma']}, {v['status']}")
            if managed:
                g = st["gates"].get(f) or {}
                q = self._gate_quota_left(f)
                row += (f"; gate {g.get('decision') or '-'}" + (f" ({g['stage']})" if g.get("stage") else "")
                        + f", {'-' if q is None else q} places left")
            lines.append(row)
        last = max((a for a in st["activities"].values() if a["kind"] in ("memory_review", "phase_review")),
                   key=lambda a: a["seq"], default=None)
        errs = ((self.run.artifacts.get_json(last["artifact"]) if last.get("artifact") else last["result"]) or {}
                ).get("errors") if last else None
        if errs:
            lines.append("Your previous review's writes that were rejected (they were dropped; fix the cause):")
            lines += [f"- {e.get('kind')} {e.get('id')}: {str(e.get('error'))[:300]}" for e in errs[:10]]
        return "\n".join(lines)

    def _family_statuses(self) -> dict[str, str]:
        return {fs.family: fs.status for fs in M.all_latest(self.run, "family")}

    def _phase_review(self, i: int) -> bool:
        """Returns True when review ``i`` was applied (the next one may start)."""
        ph = self.state["phase_history"]
        prev, cur = ph[i - 1]["phase"], ph[i]["phase"]

        def build():
            pack = self._pack("strategist")
            return {"task_brief": self._brief(), "phase_report": self._phase_report(i), "context": pack.text,
                    **self._memory_limits()}, pack

        out = self._llm("strategist", ids.activity_key("phase", i, "strategist"), build, workdir=self.ws.root)
        if out.waiting:
            return False
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        self._step(f"phase:{i}:review", "phase_review", lambda: self._apply_review(i, prev, cur, s, gave_up=not out.ok))
        return True

    def _same_as_latest(self, kind: str, id_: str, obj: Any) -> bool:
        cur = M.latest(self.run, kind, id_)
        if cur is None:
            return False
        a, b = obj.to_payload(), cur.to_payload()
        for d in (a, b):
            d.pop("version", None)
            d.pop("supersedes", None)
        return a == b

    def _write_memory(self, kind: str, id_: str, make: Callable[[], Any], write: Callable, errors: list) -> bool:
        try:
            obj = make()
            if self._same_as_latest(kind, id_, obj):
                return False
            write(self.run, obj)
            return True
        except (M.MemoryValidationError, ValueError, TypeError, KeyError) as e:
            errors.append({"kind": kind, "id": id_, "error": str(e)[:500]})
            return False

    def _apply_review(self, i: Any, prev: str, cur: str, s: dict, *, gave_up: bool) -> dict:
        """Strategist output -> notebook, family summaries, rules (each validated; rejects are reported, not fatal).
        Runs inside the ``phase:<i>:review`` / ``mem:<j>:review`` activity; safe to re-execute."""
        errors: list = []
        done = {"notebook": False, "families": [], "rules": []}
        nb = s.get("notebook") if isinstance(s.get("notebook"), dict) else None
        if nb:
            done["notebook"] = self._write_memory(
                "notebook", M.NOTEBOOK_ID,
                lambda: M.make_notebook(self.state, plan=str(nb.get("plan", "")),
                                        open_questions=list(nb.get("open_questions") or []),
                                        decisions=list(nb.get("decisions") or [])), M.write_notebook, errors)
        known = {n["family"] for n in self.state["nodes"].values()}
        for f in s.get("families") or []:
            fam = str((f or {}).get("family", ""))
            if fam not in known:
                errors.append({"kind": "family", "id": fam, "error": "unknown family"})
                continue
            if self._write_memory("family", fam, lambda f=f, fam=fam: M.make_family_summary(
                    self.state, fam, summary=str(f.get("summary", "")), status=str(f.get("status", ""))),
                    M.write_family_summary, errors):
                done["families"].append(fam)
        for r in s.get("rules") or []:
            rid = str((r or {}).get("id", ""))
            if self._write_memory("rule", rid, lambda r=r, rid=rid: M.make_rule(
                    self.state, rid, str(r.get("text", "")), scope=r.get("scope"), evidence=list(r.get("evidence")
                                                                                          or []),
                    confidence=str(r.get("confidence", "medium")), source="strategist"), M.write_rule, errors):
                done["rules"].append(rid)
        if errors:
            self._note("memory_rejected", phase_review=i, errors=errors[:20])
        return {"gave_up": gave_up, **done, "n_errors": len(errors), "errors": errors[:10]}

    # == stage 4b: Loop C manager (PACER) =============================================================================
    def node_fidelity(self, family: str | None) -> str:
        """Scouting families (new, or gated stage scout) run at ``pacer.scout_fidelity`` when the task has it; the
        rest at the stage's fidelity."""
        scout = (self.policy.get("pacer") or {}).get("scout_fidelity")
        g = self.state["gates"].get(family or "") or {}
        if self.ours and scout in self.task.spec["fidelity"] and g.get("stage", "scout") == "scout":
            return scout
        return self.phase_fidelity()

    def family_table(self) -> dict:
        if self.plain:   # counts and best scores only: no potentials or option values
            return PL.family_rows(self.state, self.task.spec, statuses=self._family_statuses())
        return PC.family_table(self.state, self.task.spec, self.sigma(), self.search_incumbent()[1],
                               statuses=self._family_statuses())

    def _blocked_families(self) -> set[str]:
        return {f for f, g in self.state["gates"].items() if g["decision"] in ("kill", "hold", "recycle")}

    def stop_allowed(self, any_stage: bool = False) -> bool:
        """Convergence stop is possible in the last stage of the move ladder (``any_stage``: in any stage, when the
        manager skips the remaining ones with a reason), after at least max(stop_min_rounds (frozen), stall_rounds)
        finished candidates without an improvement, when the leading candidate has been verified at the top fidelity
        and Loop A has finished tuning it."""
        return self.stop_blocker(any_stage) is None

    def stop_blocker(self, any_stage: bool = False) -> str | None:
        """Why a convergence stop is not possible now (None: it is); the manager is told this when it is refused."""
        names = [p["name"] for p in self.phases]
        if not names or (not any_stage and self.state.get("phase") != names[-1]):
            return "a stop before the last stage needs skip_reason"
        # the leader may still wait for its cost measurement (a long queue, dowser-A2r4: 10.6 h; a failed meter): the stop
        # does not wait for it; after a stop the contenders are measured and the final is named among them (``_finish``)
        lead = self.search_incumbent()[0]
        if lead is None:   # frozen: nothing has a top-fidelity score yet (broken setup, not convergence)
            return "no candidate has a top-fidelity score yet"
        out = []           # every blocker, so the manager can clear them together
        if self.pacer_on:  # PACER's plateau count and potential estimates (the plain manager's leader is a real
            # top-fidelity score by construction: ``search_incumbent``)
            need = max(PC.FROZEN["stop_min_rounds"], int(self.params("phase_switch").get("stall_rounds", 3)))
            # the count grows only by finished candidates: with nothing admitted or running it cannot, so it no longer
            # blocks (the manager chose to test nothing more; otherwise a gain in the last stage could never be
            # followed by a stop: second stop-path review, finding 2)
            idle = self._idle_at_call if self._idle_at_call is not None else self._search_idle()
            if self.stall_count() < need and not idle:
                out.append(f"only {self.stall_count()} finished candidates without an improvement (needs {need}, or "
                           "nothing admitted or running)")
            # frozen: never stop while the best candidate is only an estimate from a lower fidelity
            if PC.unverified_leader(self.state, self.task.spec, self.sigma()) is not None:
                out.append("the leading candidate is not verified at the top fidelity yet")
        if not self.leader_tuned():
            out.append(f"Loop A has not finished tuning the leading candidate {lead} yet" if self.pacer_on else
                       f"the tuning trials of the leading candidate {lead} have not all finished yet")
        if self.manager_on:
            fams = sorted({self.state["nodes"][x]["family"] for x in self.state["nodes"]})
            # bounded: one repair per audited result, audits only on a family's first results or a concern
            out += [p for p in (self._impl_pending(f) for f in fams) if p]
        return "; ".join(out) or None

    def _search_idle(self) -> bool:
        """Nothing is running or waiting to run and no admitted work is open: the plateau count cannot grow until the
        manager admits something."""
        st = self.state
        if any(n["kind"] not in CONTROL_KINDS and n["status"] in PIPELINE + INFLIGHT and not self.frozen(nid)
               for nid, n in st["nodes"].items()):
            return False
        if self.params("allocate").get("managed"):
            if not self._managed():
                return False
            return not any(q["count"] > 0 for q in self._planned_requests()[0])
        return False

    def leader_tuned(self) -> bool:
        """Loop A has finished on the leading candidate's composition (all its trials done), when it has a tunable
        space. The leader is the search incumbent: the strict one may wait hours for a cost measurement."""
        inc = self.search_incumbent()[0]
        if inc is None or self.state["nodes"][inc]["kind"] in CONTROL_KINDS:
            return True
        if (self.state["gates"].get(self.state["nodes"][inc]["family"]) or {}).get("decision") == "kill":
            return True      # the manager closed the leader's direction: it is not tuned (``_tune_supply``)
        root = self.tune_root(inc)
        n_trials = int((self.policy.get("loop_a") or {}).get("trials_per_composition", 4))
        try:
            if not self._tune_space(self.state["nodes"][root]["commit"]):
                return True
        except LA.SpaceError:
            return True
        trials = self.tune_trials(root)
        if self.tuning_settled(root):
            return True      # tuning stopped paying; the trials still running do not hold the stop
        return len(trials) >= n_trials and all(self.state["nodes"][t]["status"] in TERMINAL for t in trials)

    def tuning_settled(self, root: str) -> bool:
        """Loop A's tuning of ``root`` has stopped paying: at least ``loop_a.settle_after`` trials finished and none
        beat the composition by more than ``loop_a.settle_gain_sigma`` sigma. No further trial is started, and a stop
        no longer waits for the ones still running (GPR run: the manager had decided to stop, then waited 1.5-3 h for
        trials whose gains were within the seed noise). Off without ``settle_after``."""
        la = self.policy.get("loop_a") or {}
        k, sg = la.get("settle_after"), self.sigma()
        if not k or not sg:
            return False
        base = PH.node_mean(self.state, root)
        if base is None:
            return False
        sign = PH.sign(self.state)
        # a trial that ended without a score (aborted at its own gate, killed, failed) gained nothing: GPR n0073 and
        # n0074 stopped at the soup gate and the leader's tuning went on to n0075
        gains = [sign * (m - base) if m is not None else float("-inf")
                 for m in (PH.node_mean(self.state, t) for t in self.tune_trials(root)
                           if self.state["nodes"][t]["status"] in TERMINAL)]
        if len(gains) < int(k):
            return False
        return max(gains) <= float(la.get("settle_gain_sigma", 0.5)) * sg

    @property
    def pacer_on(self) -> bool:
        """PACER Loop C (manager gates, curve pacing, audits) runs for ours when the policy has a ``pacer`` section."""
        return self.ours and "pacer" in self.policy

    @property
    def manager_on(self) -> bool:
        """A manager runs (PACER, or the plain manager of the policy's ``plain_manager`` section): it plans the supply,
        moves through the stages and stops the run; Loop B's prechecks, audits, repairs and review rounds and Loop A's
        tuning run with it. False for a policy with neither (the legacy policy of the infrastructure tests)."""
        return self.ours and ("pacer" in self.policy or "plain_manager" in self.policy)

    @property
    def plain(self) -> bool:
        """The plain LLM manager instead of PACER (arm A0, the Loop C ablation): ``rsi.evolve.plain``."""
        return self.manager_on and not self.pacer_on

    def curves_comparable(self) -> bool:
        """``task.yaml: metric.curve_comparable`` (default true): whether the learning curves candidates report are on
        the evaluator's scale. When false (e.g. a self-estimate on the support image) curves are not used for early
        stopping or potential extrapolation."""
        return bool(self.task.metric.get("curve_comparable", True))

    def stall_count(self) -> int:
        return PC.stall_count(self.state, self.task.spec, self.sigma())

    def converged(self) -> bool:
        pace = self.state.get("pace") or []
        return bool(pace) and pace[-1]["decision"] == "stop"

    def _stop_pace(self) -> dict:
        """The stop in force: the last pace event when it is a stop ({} otherwise: a later stay withdrew it). A stop
        that confirms an earlier one carries that one's final and evidence."""
        pace = self.state.get("pace") or []
        return dict(pace[-1]) if pace and pace[-1]["decision"] == "stop" else {}

    def _training_started(self, nid: str) -> bool:
        """A training job of the node has started running (a job still queued, e.g. hours in a queue, has not)."""
        return any(j["state"] in ("RUNNING", "COMPLETED") or (j["state"] in ACTIVE_JOB and j.get("start_ts"))
                   for j in self.latest_jobs(nid, "train").values())   # RUNNING may come before start_ts   # a revived node's old failed job does not count

    def _audit_spare(self, nid: str, job_key: str, reason: Any) -> bool:
        """Audit lottery (PDCA): a candidate the early-stop rule would kill keeps running with probability p; the
        draw, its propensity and the curve extrapolation at that moment are logged so the kill rule and the potential
        estimator can be checked without bias later. Returns True when the node is (or already was) spared."""
        n = self.state["nodes"][nid]
        if (n.get("audit") or {}).get("spared"):
            return True
        if (n.get("audit") or {}).get("drawn"):
            return False
        p = PC.audit_p(self.params("early_stop"), PC.calibration(self.state, self.sigma()))
        u = PC.audit_draw(str(self.state["run"].get("run_id", "")), job_key)
        spared = u < p
        self.run.emit("node_field", {"node_id": nid, "field": "audit",
                                     "value": {"drawn": True, "spared": spared, "p": round(p, 4), "u": round(u, 6),
                                               "job_key": job_key, "kill_reason": str(reason)[:300]}})
        if spared:
            ex = POT._extrapolate(self.state, nid, self.sigma() or 0.0) if self.sigma() else None
            if ex is not None:
                self.run.emit("prediction", {"id": f"{nid}:curve_final", "kind": "curve_final", "target": nid,
                                             "value": ex[0], "sd": ex[1], "unit": PH.primary(self.state),
                                             "by": "potential_v1"})
            self._note("audit_spared", node_id=nid, p=round(p, 4), reason=str(reason)[:300])
        return spared

    @staticmethod
    def _parse_cards(directory: Path) -> dict[str, dict]:
        cards: dict[str, dict] = {}
        for f in sorted(directory.glob("*.md")):
            text = f.read_text()
            if not text.startswith("---"):
                continue
            try:
                _, fm, body = text.split("---", 2)
                meta = yaml.safe_load(fm) or {}
            except (ValueError, yaml.YAMLError) as e:
                # a broken card must not vanish silently: in the DOWSER dev run two of the five PACER cards (an
                # unquoted colon in the title) never reached the manager
                raise ConfigError(f"knowledge card {f} has invalid front matter: {e}") from None
            if isinstance(meta, dict) and meta.get("name"):
                cards[str(meta["name"])] = dict(meta, body=body.strip())
        return cards

    def _load_cards(self) -> dict[str, dict]:
        """Knowledge cards: ``<framework>/knowledge_cards/*.md`` with YAML front matter (name, may_change, ...)."""
        if getattr(self, "_cards", None) is not None:
            return self._cards
        self._cards = self._parse_cards(self.framework / "knowledge_cards")
        return self._cards

    def _load_library(self) -> dict[str, dict]:
        """The wider management / OR library (``knowledge_cards/library/*.md``): retrieved by the manager when it
        reviews its own control methods (front matter ``methods`` names the methods a card bears on)."""
        if self._library is None:
            self._library = self._parse_cards(self.framework / "knowledge_cards" / "library")
        return self._library

    # == Loop C level 3: control methods ==============================================================================
    def _self_modify(self) -> bool:
        """``pacer.self_modify`` (frozen per arm): false keeps Loop C's control methods at C0 (the fixed-C0 arm)."""
        return bool(self.params("pacer").get("self_modify", True))

    def _param_edits(self) -> bool:
        """``pacer.param_edits`` (frozen per arm, default true): bounded threshold tuning (level 2). The fixed-C0 arm
        keeps it, so the ablation isolates level 3 (method self-improvement) and the branch shares the longest prefix."""
        return bool(self.params("pacer").get("param_edits", True))

    def _run_method(self, code: str, params: dict, inputs: list) -> list:
        def wrap(argv: list[str]) -> list[str]:
            if not self.opts.get("method_sandbox", True):
                return argv
            out, _ = argv_wrap(argv, hidden=self.hidden.deny_targets(), writable=[], network=False, required=True)
            return out
        return MT.run_method(code, params, inputs, wrap=wrap)

    def _install_method_hooks(self) -> None:
        rid = str(self.cfg.run_id)
        if self.cmethods.m["child_gain"]["active"] != 0:
            POT.PRIOR_HOOKS[rid] = self._method_child_prior
        else:
            POT.PRIOR_HOOKS.pop(rid, None)
        self._plateau_cache = self._prior_cache = None

    def _method_child_prior(self, state: dict, sigma: float, nid: str | None = None) -> dict | None:
        """The adopted child_gain method's priors, in the shape of ``potential.child_gain_prior``: per family, and
        for every unscored candidate its own case (one method run per log position for all of them; dowser-A2r3
        called it per family only, so the inputs the method was adopted for, a node's expected and parent gain,
        were never given to it)."""
        if state is not self.state:
            return None
        act = self.cmethods.active("child_gain")
        key = (state.get("last_seq"), sigma, act["v"])
        if self._prior_cache is None or self._prior_cache[0] != key:
            kids = MT._children(state, sigma)
            as_of = state["last_seq"] + 1
            fams = sorted({n["family"] for n in state["nodes"].values() if n["kind"] not in CONTROL_KINDS})
            open_ = sorted(x for x, n in state["nodes"].items() if n["kind"] in ("proposal", "composition")
                           and n["status"] not in TERMINAL)
            cases = ([MT.child_case(state, sigma, None, f, as_of, kids) for f in fams]
                     + [MT.child_case(state, sigma, x, None, as_of, kids) for x in open_]
                     + [MT.child_case(state, sigma, None, None, as_of, kids)])
            try:
                outs = self._run_method(act["code"], act["params"], cases)
                res = {"_all": (float(outs[-1]["mu"]), float(outs[-1]["sd"]), len(cases[-1]["run_prev"]))}
                for f, c, o in zip(fams + [f"node:{x}" for x in open_], cases, outs):
                    res[f] = (float(o["mu"]), float(o["sd"]), len(c["family_prev"]))
            except (MT.MethodError, KeyError, TypeError, ValueError, IndexError) as e:
                self._note_once(("method_failed", "child_gain", act["v"]), "method_failed", method="child_gain",
                                v=act["v"], error=str(e)[:300], fallback="C0")
                res = None
            self._prior_cache = (key, res)
        res = self._prior_cache[1]
        if res is None or nid is None or f"node:{nid}" not in res:
            return res
        return {**res, state["nodes"][nid]["family"]: res[f"node:{nid}"]}

    def _method_step(self) -> None:
        """Shadow and monitor checks of Loop C's control methods, when new children have been resolved. The
        fixed-C0 arm never evaluates one: a branch made while a candidate was in shadow inherits it as pending."""
        sig = self.sigma()
        if not sig or not self._self_modify():
            return
        n = len(MT._children(self.state, sig))
        if n == self._method_count:
            return
        self._method_count = n
        if self.cmethods.step(self.state, self.task.spec, sig, self.state["last_seq"]):
            self._install_method_hooks()

    def _method_spacing(self) -> int:
        return int(self.params("pacer").get("method_review_every", 6))

    def _method_review_due(self, k: int) -> bool:
        """Every ``pacer.method_review_every`` manager calls (since the last method proposal) the manager is asked
        whether one of its control methods should change, once enough cases are resolved to judge one."""
        if not self._self_modify() or not self.sigma():
            return False
        if len(MT._children(self.state, self.sigma())) < MT.REPLAY_MIN_CASES:
            return False
        if any(m["pending"] is not None for m in self.cmethods.m.values()):
            return False
        last = max([int(v.get("call") or 0) for m in self.cmethods.m.values() for v in m["versions"].values()] + [0])
        return k - last >= self._method_spacing()

    def _method_diagnostics(self) -> dict:
        """Calibration of the active methods on the resolved cases (evidence for a method hypothesis)."""
        sig = self.sigma()
        out = {}
        if not sig:
            return out
        cases, ys, _, _ = MT.child_gain_cases(self.state, sig)
        act = self.cmethods.active("child_gain")
        if cases:
            try:
                o = self._run_method(act["code"], act["params"], cases)
                mu = [float(x["mu"]) for x in o]
                sd = [float(x["sd"]) for x in o]
                loss = MT.child_losses(o, ys) or []
                out["child_gain"] = {
                    "n": len(ys), "crps": round(sum(loss) / len(loss), 3) if loss else None,
                    "bias (realised - predicted)": round(sum(y - m for y, m in zip(ys, mu)) / len(ys), 3),
                    "coverage_80": round(sum(abs(y - m) <= 1.2816 * d for y, m, d in zip(ys, mu, sd)) / len(ys), 3),
                    "researcher bias (realised - expected)": round(
                        sum(y - c["expected_gain"] for y, c in zip(ys, cases) if c["expected_gain"] is not None)
                        / max(1, sum(1 for c in cases if c["expected_gain"] is not None)), 3)}
            except (MT.MethodError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
                out["child_gain"] = {"error": str(e)[:200]}
        h = MT.plateau_history(self.state, self.task.spec, sig)
        pa = self.cmethods.active("plateau")
        fires = self._plateau_fires(h)
        out["plateau"] = {"finished": len(h), "questions": len(fires), "loss": MT.plateau_loss(fires, h),
                          "improvements": sum(1 for x in h if x["improved"]), "version": pa["v"]}
        return out

    def _methods_text(self, review: bool) -> str:
        lines = ["## Loop C's own control methods (level 3: you may rewrite them)",
                 "Your control has three levels: gates / pace / node actions (every call); bounded parameter edits "
                 "citing a card; and the methods below, which compute what the dossier and the scheduler rely on. A "
                 f"rewritten method takes over only if the fixed evaluator finds it better on every case already "
                 f"resolved (replay, each case as of its decision time) and then on the next {MT.SHADOW_CASES} newly "
                 "resolved cases (shadow); an adopted version is rolled back if it later falls behind the one it "
                 "replaced."]
        if not self._self_modify():
            lines.append("(This run keeps C0 fixed: its control methods cannot be changed.)")
        diag = self._method_diagnostics()
        for name, m in self.cmethods.m.items():
            act = m["versions"][m["active"]]
            pend = m["pending"]
            lines.append(f"- `{name}`: active v{m['active']} ({act.get('by')})"
                         + (f"; candidate v{pend['v']} in shadow" if pend and self._self_modify() else "")
                         + f"; {m['proposals']} candidate(s) so far, next one allowed from manager call "
                         + f"{self.cmethods.next_call(name, self._method_spacing())}"
                         + f". Contract: {MT.CONTRACTS[name]}")
            if diag.get(name):
                lines.append(f"  diagnostics: {diag[name]}")
            if m.get("last"):
                lst = m["last"]
                lines.append(f"  last evaluation: v{lst.get('v')} {lst.get('stage')} -> {lst.get('decision')} "
                             f"(loss new {lst.get('loss_new')} vs {lst.get('loss_old')}, n {lst.get('n')}"
                             + (f", {lst.get('error')}" if lst.get("error") else "") + ")")
            if review:
                lines.append(f"  active code (params {act.get('params')}):\n```python\n{act['code'].strip()}\n```")
        if review:
            lines += ["", "Method review is due: decide whether one control method should change. Look for a "
                      "systematic error in the diagnostics (bias, coverage far from 0.8, alarms that came too early "
                      "or too late) and state a hypothesis about its cause. The library below holds starting points, "
                      "not a menu: use a card, combine or adapt several, or derive a method of your own from the "
                      "evidence. Give it as `method_change` {method, hypothesis, code, params, cards, source} (cards: "
                      "the library or core cards it builds on, if any; source: where else the idea comes from); the code "
                      "defines run(inputs, params) with the contract above and uses only math, statistics, "
                      "itertools, functools, collections, bisect, heapq, operator. If no change is warranted, say why "
                      "in the summary.", "", "### Knowledge library"]
            for name, c in self._load_library().items():
                lines.append(f"#### `{name}`: {c.get('title', '')} (methods: {', '.join(c.get('methods') or [])})\n"
                             f"{c['body']}")
        elif self._self_modify():
            lines.append("Library cards (full text when a method review is due): "
                         + ", ".join(f"`{n}`" for n in self._load_library()) + ".")
        return "\n".join(lines)

    def _plateau_fires(self, hist: list[dict]) -> list[int]:
        act = self.cmethods.active("plateau")
        key = (len(hist), act["v"], self._hit_window())
        if self._plateau_cache is not None and self._plateau_cache[0] == key:
            return self._plateau_cache[1]
        fires = None
        if act["v"] != 0:
            try:
                fires = self._run_method(act["code"], act["params"], [{"history": hist}])[0]
                if MT.plateau_loss(fires, hist) is None:
                    raise MT.MethodError("malformed output")
            except (MT.MethodError, IndexError) as e:
                self._note_once(("method_failed", "plateau", act["v"]), "method_failed", method="plateau",
                                v=act["v"], error=str(e)[:300], fallback="C0")
                fires = None
        if fires is None:
            fires = MT.plateau_c0(hist, self._hit_window())
        self._plateau_cache = (key, fires)
        return fires

    def _cards_text(self) -> str:
        out = []
        for name, c in self._load_cards().items():
            out.append(f"### Card `{name}`: {c.get('title', '')}\n"
                       f"Applies when: {c.get('applies_when', '-')}\nMay change: {', '.join(c.get('may_change') or [])}"
                       f"\n{c['body']}")
        return "\n\n".join(out) or "(no cards)"

    def _nothing_planned(self) -> bool:
        """Manager-planned supply has run dry: nothing in flight, nothing admitted, not converged, and the manager has
        not been asked for 20 minutes (it is re-asked at that spacing, so an empty plan cannot stall the run)."""
        if not self.manager_on or not self.params("allocate").get("managed") or self.converged():
            return False
        st = self.state
        if any(n["kind"] not in CONTROL_KINDS and n["status"] in PIPELINE + INFLIGHT and not self.frozen(nid)
               for nid, n in st["nodes"].items()):
            return False
        waits = self._researcher_waits(self._round_no("round"))
        if not self._managed() and not waits:
            return False      # the first exploration has not been asked for yet (or is still being proposed)
        if not waits and any(q["count"] > 0 for q in self._planned_requests()[0]):
            return False  # admitted work the researcher can still be asked for (the round's own plan)
        fin = self._last_result_seq()
        if fin > self._last_manager_seq():
            return True   # a new result and nothing to dispatch: the manager decides on the next tick
        last = self._last_manager_ts()
        # re-asked after 20 min, doubling (up to 160 min) while consecutive manager calls admit nothing that becomes a
        # candidate: an admission whose proposals keep failing must not become a manager + researcher loop. Only those
        # empty-plan calls count; a call that a new result prompted and that led to candidates does not
        since = self._empty_manager_calls(after=fin)
        return last is None or self.clock() - last >= 1200.0 * 2 ** min(since, 3)

    def _last_result_seq(self) -> int:
        """Seq of the latest new result: a candidate's terminal status, or the first score of a seed or control node
        (the first program scoring is news too: a researcher that waited for it must not wait for the timer)."""
        st = self.state
        seqs = [PC.finish_seq(n) or 0 for n in st["nodes"].values()
                if n["kind"] in ("proposal", "composition") and n["status"] in TERMINAL]
        for n in st["nodes"].values():
            if n["kind"] in CONTROL_KINDS and n["scores"]:
                first = min((int(x["seq"]) for x in n["scores"] if x.get("seq") is not None), default=None)
                if first is not None:
                    seqs.append(first)
        return max(seqs or [0])

    def _manager_apply_seqs(self) -> list[int]:
        k = self._round_no("c") - 1
        return [int(rec["seq"]) for i in range(1, k + 1)
                if (rec := self.state["activities"].get(f"c:{i}:apply")) and rec.get("seq") is not None]

    def _empty_manager_calls(self, after: int = 0) -> int:
        """Consecutive latest manager decisions (after seq ``after``) that no candidate was created from before the
        next decision (or now): the decisions whose admissions came to nothing."""
        seqs = self._manager_apply_seqs()
        created = sorted(int(n["created_seq"]) for n in self.state["nodes"].values()
                         if n["kind"] in ("proposal", "composition"))
        out = 0
        for i in range(len(seqs) - 1, -1, -1):
            lo, hi = seqs[i], (seqs[i + 1] if i + 1 < len(seqs) else float("inf"))
            if lo <= after or any(lo < c < hi for c in created):
                break
            out += 1
        return out

    def _stage_entry_pending(self) -> bool:
        """A stage was entered after the last manager call: the manager names the new stage's tests (and holds or
        closes what cannot pay there) before the researcher proposes for it. In dowser-A2m3b the researcher filled the
        last stage with 41 candidates in 15 new families before the manager limited anything; dowser-A2r4's manager
        held the leading families and admitted one decisive test at its first call in that stage."""
        if not self.manager_on or len(self.state["phase_history"]) < 2:
            return False
        entered = self.state["phase_history"][-1]["seq"]
        k = self._round_no("c")
        base = ids.activity_key("c", k - 1, "manager")
        seqs = [rec["seq"] for key, rec in self.state["activities"].items()
                if k > 1 and (key == base or key.startswith(base + "#"))]
        return not seqs or max(seqs) < entered

    def _last_manager_seq(self) -> int:
        k = self._round_no("c")
        rec = self.state["activities"].get(f"c:{k - 1}:apply") or self.state["failed_activities"].get(
            f"c:{k - 1}:apply")
        return int(rec["seq"]) if rec and rec.get("seq") is not None else 0

    def _last_refused(self) -> list[str]:
        """The previous manager call's requests that were not executed, and why (shown in the next dossier)."""
        k = self._round_no("c")
        rec = self._recorded_inline(f"c:{k - 1}:apply") if k > 1 else None
        if not isinstance(rec, dict):
            return []
        out = [f"gate {c['family']} {c['requested']}: not executed, {c['conflict']}. "
               + ("Repeating does not override it; decide after that evidence is in."
                  if str(c["conflict"]).startswith(IMPL_PENDING) else "Repeat it in this call to execute it anyway.")
               for c in rec.get("conflicts") or []]
        for r in rec.get("rejected") or []:
            what = ", ".join(f"{a} {b}" for a, b in r.items() if a != "error")
            out.append(f"{what}: refused, {r.get('error')}")
        return out[:15]

    def _last_manager_ts(self) -> float | None:
        """Wall time of the last manager decision (recorded in its apply step), else the run start."""
        k = self._round_no("c")
        if k > 1:
            rec = self._recorded_inline(f"c:{k - 1}:apply")
            if isinstance(rec, dict) and isinstance(rec.get("ts"), (int, float)):
                return float(rec["ts"])
        ts = (self.state.get("run") or {}).get("started_ts")
        return float(ts) if isinstance(ts, (int, float)) else None

    def _hit_window(self) -> int:
        return int(self.params("pacer").get("hit_window", 16))

    def _revives(self, nid: str) -> int:
        return sum(1 for h in self.state["nodes"][nid]["status_history"] if h.get("cause") == "revived")

    def _failure_rows(self, since_seq: int) -> list[dict]:
        """Failed / invalid candidates since the last manager decision, with what their jobs' logs say (the manager
        judges environment vs idea and may revive)."""
        rows = []
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            if n["kind"] in CONTROL_KINDS or n["status"] not in ("failed", "invalid"):
                continue
            hist = n["status_history"][-1] if n["status_history"] else {}
            if hist.get("cause") == "aborted":
                continue      # its own pre-registered abort: a result about the idea, nothing to revive
            if hist.get("seq", 0) <= since_seq:
                continue
            hints, log_line = [], ""
            for purpose in ("dryrun", "train"):
                for j in self.latest_jobs(nid, purpose).values():
                    if j["state"] not in ("FAILED", "TIMEOUT", "COMPLETED", "LOST"):
                        continue
                    if self.small_gpu_failure(j):
                        hints.append(f"{j['key']}: out of memory/time on {j.get('gpu_type')}")
                    elif self.env_failure(j):
                        hints.append(f"{j['key']}: backend software mismatch on {j.get('backend')}")
                    elif j["state"] != "COMPLETED":
                        hints.append(f"{j['key']}: {j['state']} on {j.get('backend')}/{j.get('gpu_type')}")
                    if not log_line:
                        tail = [ln.strip() for ln in self._job_log_tail(j, 4096).splitlines() if ln.strip()]
                        log_line = " / ".join(tail[-2:])[:300]
            rows.append({"node": nid, "family": n["family"], "status": n["status"], "cause": hist.get("cause"),
                         "reason": hist.get("reason"), "hints": hints[:4], "log": log_line,
                         "revives": self._revives(nid)})
        return rows[-20:]

    def _finalist_rows(self) -> list[dict]:
        rows = []
        for nid in self.finalists(measured=False):   # cost None: not measured yet (measured before the run ends)
            c = self.state["nodes"][nid].get("cost") or {}
            rows.append({"node": nid, "family": self.state["nodes"][nid]["family"],
                         "mean": PH.node_mean(self.state, nid), "seeds": len(PH.seed_values(self.state, nid)),
                         "cost": c.get("infer_s_per_img")})
        return rows

    def _queued_rows(self) -> list[dict]:
        return [{"node": nid, "family": n["family"], "status": n["status"]} for nid in self.node_ids()
                if (n := self.state["nodes"][nid])["kind"] not in CONTROL_KINDS
                and n["status"] in PIPELINE + INFLIGHT][:30]

    def _manage(self) -> None:
        """PACER manager: gates, pacing and card-driven parameter edits, decided by the LLM manager on a dossier of
        numbers from State. One call per decision point; triggered by new finished candidates (``pacer.gate_every``)
        or by the curve-pacing trigger."""
        if self.plain:
            return self._manage_plain()
        self._enforce_gate_kills()
        k = self._round_no("c")
        call_key = ids.activity_key("c", k, "manager")
        if self.converged() and not (self._pace_question or {}).get("retract") and not self._attempts(call_key):
            return   # after the stop the manager is asked only whether a stop whose evidence failed stands
        last = self._last_manager_seq()
        trig = PC.manager_triggers(self.state, self.params("pacer"), last, self._last_manager_ts(), self.clock(),
                                   self.sigma())
        noise = self._selection_noise()
        if noise:
            trig["reasons"].append(noise)
        if self._nothing_planned():
            trig["reasons"].append("no candidate is in flight and none is admitted: plan the next step (admit the next "
                                   "candidates of a family with max_nodes, admit new directions, advance, or stop)")
        if self._stage_entry_pending():
            ph = self.state["phase"]
            trig["reasons"].append(
                f"the search entered the {ph} stage: before any proposal for it, name the tests this stage needs "
                f"(admit them with max_nodes), hold or close the families that cannot pay in it, and state the result "
                f"that would end it" + (" (the last stage: only combinations and confirmations of what already "
                                        "works, unless the error analysis shows an untouched error)"
                                        if ph == (self.phases[-1]["name"] if self.phases else None) else ""))
        for r in self.audit_rows():
            if r["finished_seq"] > last:
                trig["reasons"].append(f"audit of the closed family {r['family']}: {r['node']} (re-run of "
                                       f"{r['audited']} at the top fidelity) {r['verdict']}"
                                       + (f", {r['gap_sigma']:+.2f} sigma vs the incumbent" if r["gap_sigma"]
                                          is not None else ""))
                trig["families"].append(r["family"])
        if not self._attempts(call_key):
            due = PC.gate_due(self.state, self.params("pacer"), last)
            if not due and not self._pace_question and not trig["reasons"]:
                return
            if not self.llm_ok("manager"):
                return
        else:
            due = PC.gate_due(self.state, {"gate_every": 1}, last)
        due = sorted(set(due) | (set(trig["families"]) & set(self.family_table())))
        pace_q = self._pace_question

        def build():
            sig, src = self.sigma(), PH.sigma(self.state, self.task.spec)[1]
            if self._sigma_scale() != 1.0:
                src += f", x{self._sigma_scale():g} pacer.sigma_scale"
            table = self.family_table()
            calib = PC.calibration(self.state, sig)
            inc = self.search_incumbent()
            doss = PC.dossier(state=self.state, task_spec=self.task.spec, policy=self.policy, sigma=sig,
                              sigma_src=src, incumbent=inc, budget_gpu_h=self.limits.gpu_h_a100eq,
                              phases=self.phases, table=table, calib=calib,
                              plateau=PC.plateau_stats(self.state, sig, self.task.spec), gate_families=due,
                              pace=pace_q, stop_allowed=self.stop_allowed(),
                              triggers=trig["reasons"], failures=self._failure_rows(last),
                              hit_rate=PC.child_hit_rate(self.state, sig, self._hit_window()),
                              seed_agree=PC.seed_agreement(self.state, inc[0]),
                              stop_skip_allowed=self.stop_allowed(any_stage=True), queued=self._queued_rows(),
                              last_refused=self._last_refused(),
                              stage=PC.stage_composition(self.state, self.task.spec, sig, self._hit_window()),
                              invalid=PC.evidence_flags(self.state),
                              methods_text="\n\n".join(x for x in (self._selection_text(),
                                                                       self._methods_text(self._method_review_due(k)))
                                                         if x),
                              audits=self.audit_rows(),
                              finalists=self._finalist_rows() if self.stop_allowed(any_stage=True) else None,
                              stop_blocker=self.stop_blocker(any_stage=True), remedy=self._remedy_map())
            pack = self._pack("manager")
            if self.params("allocate").get("managed"):
                doss = doss + "\n" + self._admitted_text()
            return {"task_brief": self._brief(), "dossier": doss, "cards": self._cards_text(),
                    "context": pack.text}, pack

        out = self._llm("manager", call_key, build, workdir=self.ws.root)
        if out.waiting:
            return
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        self._step(f"c:{k}:apply", "manager_apply", lambda: self._apply_manager(k, s, gave_up=not out.ok))

    def _manage_plain(self) -> None:
        """The plain manager (arm A0): the same decision call and apply step as PACER's (``c:<k>``), on a dossier of
        results only (``plain.dossier``). Called every ``plain_manager.call_every`` newly finished candidates, when
        nothing is planned (``_nothing_planned``, with its back-off) and when a stage was entered; after a stop only to
        ask whether a stop whose evidence failed stands."""
        self._enforce_gate_kills()
        k = self._round_no("c")
        call_key = ids.activity_key("c", k, "manager")
        retract = self._pace_question if (self._pace_question or {}).get("retract") else None
        if self.converged() and not retract and not self._attempts(call_key):
            return
        last = self._last_manager_seq()
        new = PL.finished_since(self.state, last)
        others = []
        if self._nothing_planned():
            others.append("nothing is in flight and nothing is admitted")
        if self._stage_entry_pending():
            others.append(f"the search entered the {self.state['phase']} stage")
        if not self._attempts(call_key):
            every = max(1, int(self.params("plain_manager").get("call_every", 2)))
            if new < every and not others and not retract:
                return
            if not self.llm_ok("manager"):
                return
        reasons = ([f"{new} candidate(s) finished since your last call"] if new else []) + others

        def build():
            stop_ok, skip_ok = self.stop_allowed(), self.stop_allowed(any_stage=True)
            fams = self._supply_families()
            doss = PL.dossier(
                state=self.state, task_spec=self.task.spec, phases=self.phases, rows=fams,
                incumbent=self.search_incumbent(), control=self._control_line(),
                spend=PL.spend_line(self.state, self.limits.gpu_h_a100eq),
                failures=self._failure_rows(last), checks=PC.evidence_flags(self.state),
                impl_pending={f: p for f in fams if (p := self._impl_pending(f))},
                queued=self._queued_rows(), admitted=self._admitted_text(), triggers=reasons,
                stop_allowed=stop_ok, skip_allowed=skip_ok,
                stop_blocker=None if skip_ok else self.stop_blocker(any_stage=True),
                finalists=self._finalist_rows() if skip_ok else None, last_refused=self._last_refused(),
                retract=retract)
            pack = self._pack("manager")
            return {"task_brief": self._brief(), "dossier": doss, "context": pack.text}, pack

        out = self._llm("manager", call_key, build, workdir=self.ws.root)
        if out.waiting:
            return
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        self._step(f"c:{k}:apply", "manager_apply", lambda: self._apply_manager(k, s, gave_up=not out.ok))

    def _control_line(self) -> str:
        """The seed program's score at the top fidelity (the plain manager's reference point)."""
        top = POT.top_fidelity(self.task.spec)
        c = PH.control_node(self.state, top)
        m = PH.node_mean(self.state, c) if c else None
        return f"{c} {m:.6g}" if m is not None else "not scored yet"

    def _enforce_gate_kills(self) -> None:
        for nid, n in self.state["nodes"].items():
            g = self.state["gates"].get(n["family"])
            if not (g and g["decision"] == "kill" and n["kind"] not in CONTROL_KINDS and n["status"] not in TERMINAL):
                continue
            if self.is_audit(nid):
                continue          # an audit re-tests a closed family on purpose
            if self.node_busy(nid):
                # stop the node's LLM session (e.g. a developer still writing code for a closed direction)
                for key, t in list(self._inflight.items()):
                    if t.node_id == nid and key not in self._cancel_sent and hasattr(self.router, "cancel"):
                        self._cancel_sent.add(key)
                        if self.router.cancel(key):
                            self._note("llm_cancelled", key=key, node_id=nid, reason="family closed by gate")
                continue
            self._kill(nid, "gate", f"family {n['family']} closed by gate (seq {g['seq']})")

    def _gate_conflict(self, fam: str, decision: str, stage: str, table: dict) -> str | None:
        """Strong statistical evidence against a gate decision: the 80% interval of the family's potential entirely on
        the other side of the incumbent, or a kill of a family whose best top-fidelity node ties the incumbent on the
        paired item-resampling check (the gap could reverse on the reported split). Not for the plain manager."""
        if self.plain:
            return None
        if decision == "kill" and self.pacer_on:
            inc_node = self.search_incumbent()[0]
            row = next((r for r in PC.generalisation_rows(self.state, self.task.spec, inc_node)
                        if r["family"] == fam), None)
            p = (row or {}).get("pair")
            if p and p["tie"]:
                return (f"kill, but its best node {row['node']} ties the incumbent on resampled items "
                        f"({p['gap']:+.3g} +- {p['se']:.3g} over {p['n']}): hold it, or leave it open")
        v = table.get(fam) or {}
        mu, sd = v.get("potential_mu"), v.get("potential_sd")
        inc = self.search_incumbent()[1]
        if mu is None or sd is None or inc is None:
            return None
        sg = PH.sign(self.state)
        lo, hi = sg * (mu - inc) - 1.2816 * sd, sg * (mu - inc) + 1.2816 * sd
        if decision == "kill" and lo > 0:
            return f"kill, but the 80% interval of the potential is above the incumbent (low end {lo:+.4g})"
        if decision == "go" and stage in ("develop", "confirm") and hi < 0:
            return f"{stage}, but the 80% interval of the potential is below the incumbent (high end {hi:+.4g})"
        return None

    def _apply_manager(self, k: int, s: dict, *, gave_up: bool) -> dict:
        """Manager output -> gate / pace / policy events. Runs inside the ``c:<k>:apply`` activity; safe to
        re-execute (decisions are validated against the current State). Whether the search was idle is taken before
        the answer's own kills and holds: emptying the search and stopping in one answer would bypass the plateau
        count (third stop-path review)."""
        self._idle_at_call = self._search_idle()
        try:
            return self._apply_manager_answer(k, s, gave_up=gave_up)
        finally:
            self._idle_at_call = None

    def _apply_manager_answer(self, k: int, s: dict, *, gave_up: bool) -> dict:
        res: dict[str, Any] = {"gave_up": gave_up, "gates": [], "pace": None, "params": [], "rejected": []}
        if self.plain:   # PACER's fields (stages, predictions, parameter / method / selection changes) are refused
            s, dropped = PL.strip_answer(s)
            res["rejected"] += [{"field": f, "error": "not available in this run: ignored"} for f in dropped]
        if self.converged():
            rep_ = str(s.get("report") or "").strip()
            if rep_:
                self._note("manager_report", call=k, report=rep_[:3000])
            if not (self._pace_question or {}).get("retract"):
                # a call that started before the stop: after it nothing is decided any more (a later gate, admission
                # or pace would undo or rewrite the stop); only its report is kept
                res["rejected"].append({"all": None, "error": "the search had stopped before this answer: not applied"})
                return res
            out = self._apply_retract(s, gave_up, res)
            if out is not None:
                return out
            # an explicit stay withdrew the stop: the rest of the answer is a normal call (pace answered, report noted)
            s = {kk: v for kk, v in s.items() if kk not in ("pace", "report")}
            self._pace_question = None
        table = self.family_table()
        call_key = ids.activity_key("c", k, "manager")
        prev = self._recorded_inline(f"c:{k - 1}:apply") if k > 1 else None
        confirmed = {(c.get("family"), c.get("requested")) for c in ((prev or {}).get("conflicts") or [])
                     if not str(c.get("conflict", "")).startswith(IMPL_PENDING)}
        for g in s.get("gates") or []:
            if not isinstance(g, dict):
                continue
            fam, dec, stage = str(g.get("family", "")), str(g.get("decision", "")), str(g.get("stage", ""))
            if fam not in table:
                res["rejected"].append({"gate": fam, "error": "unknown family"})
                continue
            if dec not in (PL.GATE_DECISIONS if self.plain else S.GATE_DECISIONS):
                res["rejected"].append({"gate": fam, "error": f"bad decision {dec!r}"})
                continue
            if self.plain:   # no stages per family: the event's stage only says open (develop) or closed
                stage = "closed" if dec == "kill" else "develop"
            else:
                stage = "closed" if dec == "kill" else (stage if stage in S.GATE_STAGES and stage != "closed"
                                                        else table[fam]["stage"])
            # a decision repeated after its conflict was shown is the manager's considered choice: executed. Not so
            # for closing a family whose evidence still awaits an implementation audit or repair: a bug is not
            # evidence against the idea (dowser-A2m2: a confounded first LoRA test closed the direction)
            impl = self._impl_pending(fam) if dec in ("kill", "recycle") else None
            conflict = impl or (None if (fam, dec) in confirmed else self._gate_conflict(fam, dec, stage, table))
            data = {"family": fam, "decision": dec, "stage": stage, "reason": str(g.get("reason", ""))[:800],
                    "by": "manager", "call_key": call_key}
            mx = g.get("max_nodes")
            if dec == "go" and isinstance(mx, int) and not isinstance(mx, bool) and mx >= 1:
                data["max_nodes"] = mx      # at most this many new candidates in the family after this gate
            mp = g.get("min_parallel")
            if dec == "go" and isinstance(mp, int) and not isinstance(mp, bool) and mp >= 1:
                data["min_parallel"] = min(mp, int(PC.FROZEN["max_parallel"]))   # keep this many in flight
            pb = g.get("predicted_best")
            if isinstance(pb, (int, float)) and not isinstance(pb, bool) and math.isfinite(float(pb)):
                data.update(predicted_best=float(pb), top_fidelity=POT.top_fidelity(self.task.spec),
                            incumbent_at_gate=self.search_incumbent()[1], metric=PH.primary(self.state))
            if conflict:
                # second opinion: not executed now (the family keeps its gate); the next dossier shows the conflict
                # and the decision is executed if the manager repeats it (dowser-A2r3: a silent go -> hold froze a
                # family's decisive test for 3 h and the manager never learned why)
                res.setdefault("conflicts", []).append({"family": fam, "requested": dec, "conflict": conflict})
                self._note("gate_conflict", family=fam, requested=dec, conflict=conflict)
                continue
            self.run.emit("gate", data)
            res["gates"].append({"family": fam, "decision": data["decision"], "stage": data["stage"]})
            if data["decision"] == "kill":
                self._schedule_kill_audit(fam)
        self._enforce_gate_kills()
        self._apply_node_actions(s, res)
        nf = s.get("new_families")
        if isinstance(nf, dict) and isinstance(nf.get("count"), int) and not isinstance(nf.get("count"), bool) \
                and nf["count"] >= 0:
            self.run.emit("admission", {"count": min(int(nf["count"]), int(PC.FROZEN.get("max_parallel", 6))),
                                        "reason": str(nf.get("reason", ""))[:500], "by": "manager", "call": k})
            res["new_families"] = nf["count"]
        asked = self._pace_question is not None
        offered = isinstance(s.get("pace"), dict) and str(s["pace"].get("decision", "stay")) != "stay"
        if asked or offered:   # a question left unanswered is a stay (otherwise the manager is asked every tick)
            # the manager ends stages: it answers when asked (plateau) and may advance unasked at any gate
            p = s.get("pace") if isinstance(s.get("pace"), dict) else {}
            dec = str(p.get("decision", "stay"))
            names = [x["name"] for x in self.phases]
            cur = self.state.get("phase")
            i = names.index(cur) if cur in names else -1
            stall = self.stall_count()
            reason = str(p.get("reason", ""))[:800] or ("manager call failed" if gave_up
                                                         else "the pace question was not answered")
            skip = str(p.get("skip_reason") or "").strip()[:800]
            evidence = [str(x) for x in (p.get("evidence") or []) if str(x) in self.state["nodes"]][:12]
            target = str(p.get("next_phase") or "")
            if dec == "advance" and 0 <= i < len(names) - 1:
                nxt = target if target in names[i + 1:] else names[i + 1]
                data = {"decision": "advance", "phase": cur, "next_phase": nxt, "reason": reason, "stall": stall,
                        "by": "manager"}
                if nxt != names[i + 1]:
                    data["skipped"] = names[i + 1:names.index(nxt)]
                self.run.emit("pace", data)
                self.run.emit("phase_changed", {"phase": nxt, "reason": f"manager: {reason}"[:500]})
                self._ensure_controls()
            elif dec == "stop" and (self.stop_allowed() or (skip and self.stop_allowed(any_stage=True))) and (
                    unready := [x for x in evidence if self.state["nodes"][x]["status"] not in TERMINAL + INFLIGHT]
                    + self._failed_evidence(evidence)):
                # a stop resting on a test that is not even training would kill that test (``_settle_stop``)
                res["rejected"].append({"pace": "stop", "error": f"evidence {', '.join(unready)} is not scored or in "
                                        "training, or ended without a valid result: stop once it is scored, or "
                                        "without it; recorded as stay"})
                self.run.emit("pace", {"decision": "stay", "phase": cur, "reason": reason, "stall": stall,
                                       "by": "manager"})
            elif dec == "stop" and (self.stop_allowed() or (skip and self.stop_allowed(any_stage=True))):
                data = {"decision": "stop", "phase": cur, "reason": reason, "stall": stall, "by": "manager"}
                if evidence:
                    data["evidence"] = evidence
                fin = str(p.get("final") or "")
                if fin and fin in self.finalists(measured=False):
                    data.update(final=fin, final_reason=str(p.get("final_reason") or "")[:500])
                elif fin:
                    res["rejected"].append({"final": fin, "error": "not among the finalists"})
                if not self.stop_allowed():
                    data.update(skipped=names[i + 1:], skip_reason=skip)
                self.run.emit("pace", data)
            else:
                if dec not in ("stay",):
                    why = self.stop_blocker(any_stage=bool(skip)) if dec == "stop" else None
                    res["rejected"].append({"pace": dec, "error": f"not available now ({why or 'a stop before the '
                                            'last stage needs skip_reason'}); recorded as stay"})
                data = {"decision": "stay", "phase": cur, "reason": reason, "stall": stall, "by": "manager"}
                if dec == "stop":   # ``rsi status`` shows what the stop waits for
                    data["stop_blocked"] = (why or "a stop before the last stage needs skip_reason")[:500]
                self.run.emit("pace", data)
            res["pace"] = self.state["pace"][-1]["decision"]
        rep = str(s.get("report") or "").strip()
        if rep:
            self._note("manager_report", call=k, report=rep[:3000])
        sc = s.get("selection_change")
        if isinstance(sc, dict) and sc.get("expand") not in (None, 0):   # expand 0 means "do not expand"
            r = self._expand_selection(sc.get("expand"), str(sc.get("reason", "")), "manager", call=k)
            if "error" in r:
                res["rejected"].append({"selection_change": sc.get("expand"), "error": r["error"]})
            else:
                res["selection"] = r
        mc = s.get("method_change")
        if isinstance(mc, dict) and mc:
            if not self._self_modify():
                res["rejected"].append({"method_change": mc.get("method"), "error": "this run keeps C0 fixed"})
            else:
                r = self.cmethods.propose(mc, cards=set(self._load_cards()) | set(self._load_library()),
                                          state=self.state, task_spec=self.task.spec, sigma=self.sigma() or 1.0,
                                          call=k, spacing=self._method_spacing())
                if "error" in r:
                    res["rejected"].append({"method_change": mc.get("method"), "error": r["error"]})
                else:
                    res["method_change"] = {kk: r[kk] for kk in ("method", "v", "decision")}
                self._install_method_hooks()
        changes = []
        if s.get("param_changes") and not self._param_edits():
            res["rejected"].append({"param": None, "error": "parameter edits are disabled in this run"})
        for c in (s.get("param_changes") or []) if self._param_edits() else []:
            ok, err = PC.check_param_change(c, self._load_cards(), self.policy)
            if err:
                res["rejected"].append({"param": (c or {}).get("path") if isinstance(c, dict) else None,
                                        "error": err})
            else:
                changes.append(ok)
        if changes:
            upd: dict = {}
            for c in changes:
                upd.setdefault(c["section"], {})[c["key"]] = c["value"]
            version = f"{self.base_policy.get('version') or 'policy'}+m{k}"
            self.run.emit("policy_changed", {"version": version, "reason": f"manager c:{k}",
                                             "param_changes": upd, "edits": changes})
            self.policy = deep_merge(self.policy, upd)
            self.phases = list(self.policy.get("phases") or self.phases)
            res["params"] = [c["path"] for c in changes]
        if res["rejected"]:
            self._note("manager_rejected", call=k, rejected=res["rejected"][:20])
        res["ts"] = self.clock()
        return res

    # == audits of closed families (value of information; evidence for misjudgments) =================================
    @staticmethod
    def _audit_creator(created_by: Any) -> bool:
        return str(created_by or "").startswith("audit:")

    def is_audit(self, nid: str) -> bool:
        return self._audit_creator(self.state["nodes"][nid].get("created_by"))

    def _audit_gpu_h(self) -> float:
        by = self.state["ledger"]["gpu_h_a100eq_by_node"]
        return sum(float(by.get(nid, 0.0)) for nid in self.state["nodes"] if self.is_audit(nid))

    def _schedule_kill_audit(self, fam: str) -> None:
        """After a kill, re-test the family's best node at the top fidelity with probability ``pacer.kill_audit_p``
        (``kill_audit_p_thin`` when the evidence was thin: at most two scored nodes, or none at the top fidelity), while
        audits stay within ``pacer.audit_budget_frac`` of the GPU-h spent. The draw is deterministic and logged, so the
        audited kills are an unbiased sample of all kills (in the DOWSER dev run 24 families were closed on two
        low-fidelity nodes, and nothing showed whether any of those kills was wrong)."""
        if not self.pacer_on:
            return
        pc, st = self.params("pacer"), self.state
        top, sig = POT.top_fidelity(self.task.spec), self.sigma()
        done = [nid for nid, n in st["nodes"].items() if n["family"] == fam and n["kind"] not in CONTROL_KINDS
                and n["status"] == "done" and not self.is_audit(nid)]
        if not done or not sig:
            return
        at_top = [nid for nid in done if st["nodes"][nid].get("fidelity") == top]
        thin = len(done) <= 2 or not at_top
        p = float(pc.get("kill_audit_p_thin", 0.3) if thin else pc.get("kill_audit_p", 0.1))
        gate_seq = (st["gates"].get(fam) or {}).get("seq", 0)
        u = PC.audit_draw(str(st["run"].get("run_id", "")), f"kill_audit:{fam}:{gate_seq}")
        best = max(done, key=lambda nid: (POT.node_potential(st, nid, self.task.spec, sig) or {"mu": -1e18})["mu"]
                   * PH.sign(st))
        cap = float(pc.get("audit_budget_frac", 0.1)) * max(1e-9, float(st["ledger"]["gpu_h_a100eq"]))
        within = self._audit_gpu_h() + self._train_estimate({"fidelity": top}) <= cap
        need = st["nodes"][best].get("fidelity") != top and st["nodes"][best].get("commit")
        drawn = u < p and within and bool(need)
        self._note("kill_audit_draw", family=fam, p=round(p, 3), u=round(u, 6), thin=thin, best=best,
                   drawn=drawn, reason=None if drawn else ("lottery" if u >= p else "audit budget" if not within
                                                           else "best node already at the top fidelity"))
        if drawn:
            self.create_node({"family": fam, "title": f"audit {best} at {top}", "kind": "verify",
                              "hypothesis": f"Audit of the closed family {fam}: re-run of its best node {best} at the "
                                            f"top fidelity, to check the kill (drawn with p={p:.2f}).",
                              "parents": [best], "tags": ["audit", "verify"], "fidelity": top}, f"audit:{best}")

    def audit_rows(self) -> list[dict]:
        """Finished audits: the audited node against the incumbent (paired over items when available)."""
        inc = self.search_incumbent()[0]
        sig = self.sigma() or 1.0
        rows = []
        for nid, n in self.state["nodes"].items():
            if not self.is_audit(nid) or n["status"] != "done":
                continue
            m = PH.node_mean(self.state, nid)
            iv = PH.node_mean(self.state, inc) if inc else None
            pair = PC.paired_gap(self.state, nid, inc, PC.group_fn(self.task.spec)) if inc and inc != nid else None
            gap = PH.sign(self.state) * (m - iv) / sig if m is not None and iv is not None else None
            verdict = ("would have competed (tie with or better than the incumbent)" if
                       (pair and (pair["tie"] or pair["gap"] > 0)) or (pair is None and gap is not None and gap > -1)
                       else "confirms the kill")
            rows.append({"node": nid, "family": n["family"], "audited": (n.get("parents") or [None])[0],
                         "mean": m, "gap_sigma": None if gap is None else round(gap, 2), "pair": pair,
                         "verdict": verdict, "finished_seq": PC._finish_seq(n)})
        return sorted(rows, key=lambda r: r["finished_seq"])

    def _apply_node_actions(self, s: dict, res: dict) -> None:
        """The manager's node-level actions (they replace the dev-phase supervisor): ``revive`` a failed candidate
        whose failure it judged to be the environment's (its failed jobs are retried, at most ``FROZEN max_revives``
        times per node), and ``kill`` a candidate that has not finished (e.g. beyond the scope it set for a family)."""
        for r in s.get("revive") or []:
            nid = str((r or {}).get("node", "")) if isinstance(r, dict) else ""
            reason = str((r or {}).get("reason", ""))[:500] if isinstance(r, dict) else ""
            n = self.state["nodes"].get(nid)
            if n is None or n["status"] != "failed" or n["kind"] in CONTROL_KINDS:
                res["rejected"].append({"revive": nid, "error": "only a failed candidate can be revived"})
                continue
            if self._revives(nid) >= int(PC.FROZEN["max_revives"]):
                res["rejected"].append({"revive": nid, "error": f"revived {self._revives(nid)}x already"})
                continue
            scored = {r.get("job_key") for r in n["scores"]}
            lost = [j["key"] for purpose in ("dryrun", "train") for j in self.latest_jobs(nid, purpose).values()
                    if j["state"] in ("FAILED", "TIMEOUT", "LOST")]
            lost += [j["key"] for j in self.latest_jobs(nid, "train").values()   # finished but its result is missing
                     if j["state"] == "COMPLETED" and j["key"] not in scored]
            cause = n["status_history"][-1].get("cause")
            if not lost and cause in INFRA_CAUSES:   # failed before any job: re-entered at the step that failed
                self.run.emit("node_field", {"node_id": nid, "field": "infra_revives",
                                             "value": int(n.get("infra_revives") or 0) + 1})
                self.run.emit("node_status", {"node_id": nid, "status": "implemented" if n.get("commit") else "proposed",
                                              "cause": "revived", "reason": f"manager: {reason}"[:500]})
                res.setdefault("revived", []).append(nid)
                continue
            if not lost:
                res["rejected"].append({"revive": nid, "error": "no failed job to retry"})
                continue
            for key in lost:
                self.run.emit("job_retry", {"key": key, "node_id": nid, "reason": f"manager: {reason}"[:500]})
            dry = self.latest_jobs(nid, "dryrun").get(None)
            if dry is not None and dry["state"] == "COMPLETED" and dry["key"] not in lost:
                status = "ready"
            else:
                status = "implemented"
            self.run.emit("node_status", {"node_id": nid, "status": status, "cause": "revived",
                                          "reason": f"manager: {reason}"[:500]})
            res.setdefault("revived", []).append(nid)
        for a in s.get("node_actions") or []:
            if not isinstance(a, dict):
                continue
            nid, act = str(a.get("node", "")), str(a.get("action", ""))
            n = self.state["nodes"].get(nid)
            if act == "kill" and n is not None and n["status"] == "killed":
                continue   # already killed (e.g. by this call's own gate): nothing to do, nothing refused
            if act != "kill" or n is None or n["kind"] in CONTROL_KINDS or n["status"] in TERMINAL:
                res["rejected"].append({"node_action": nid, "error": "only kill of an unfinished candidate"})
                continue
            if self.is_audit(nid):
                res["rejected"].append({"node_action": nid, "error": "an audit node calibrates the predictions and "
                                        "is never killed"})
                continue
            if self._impl_test(nid):
                res["rejected"].append({"node_action": nid, "error": "it settles whether an implementation problem "
                                        "decided an idea's result; it finishes first"})
                continue
            self._cancel_calls(nid)
            self._kill(nid, "manager", str(a.get("reason", ""))[:500] or "manager node action")
            res.setdefault("killed", []).append(nid)

    # == Loop A: tuning of fixed compositions ========================================================================
    def _stage_order(self) -> list[str]:
        return [p["name"] for p in self.phases]

    def _show(self, sha: str, path: str) -> str | None:
        try:
            return self.ws.git("show", f"{sha}:{path}").stdout
        except GitError:
            return None

    def _tune_space(self, sha: str) -> dict:
        return LA.parse_space(self._show(sha, LA.SPACE_FILE), self._stage_order(), self.state.get("phase"))

    def tune_root(self, nid: str) -> str:
        """The composition a node tunes: itself unless it is a tune node (then its parent's root)."""
        n = self.state["nodes"][nid]
        while n["kind"] == "tune" and n["parents"]:
            nid = n["parents"][0]
            n = self.state["nodes"][nid]
        return nid

    def tune_trials(self, root: str) -> list[str]:
        return sorted((nid for nid, n in self.state["nodes"].items()
                       if n["kind"] == "tune" and (n.get("proposal") or {}).get("root") == root),
                      key=lambda x: self.state["nodes"][x]["created_seq"])

    def tune_roots(self) -> list[str]:
        """Compositions to tune: per family in develop/confirm (plain manager: whose latest gate is go), its best
        finished non-tune node at the top fidelity."""
        st, sg = self.state, PH.sign(self.state)
        best: dict[str, tuple[float, str]] = {}
        for nid in sorted(st["nodes"]):
            n = st["nodes"][nid]
            g = st["gates"].get(n["family"]) or {}
            developed = g.get("decision") == "go" if self.plain else g.get("stage") in ("develop", "confirm")
            if (n["kind"] not in ("proposal", "composition", "verify") or n["status"] != "done" or not n.get("commit")
                    or not developed or not self.at_top_fidelity(nid)):
                continue
            m = PH.node_mean(st, nid)
            if m is not None and (n["family"] not in best or sg * m > sg * best[n["family"]][0]):
                best[n["family"]] = (m, nid)
        return [nid for _, nid in sorted(best.values(), key=lambda t: (-sg * t[0], t[1]))]

    def verify_candidates(self) -> list[str]:
        """Scouted commits to re-run at the top fidelity: the best lower-fidelity node (by potential) of every
        family in develop/confirm, and the overall leader when it is only an estimate (stop needs it verified). None
        for the plain manager: it scouts nothing at a lower fidelity and has no potentials."""
        if self.plain:
            return []
        st, sg, top = self.state, PH.sign(self.state), POT.top_fidelity(self.task.spec)
        sig = self.sigma()
        at_top = {n.get("commit") for n in st["nodes"].values() if n.get("fidelity") == top}
        best: dict[str, tuple[float, str]] = {}
        for nid in sorted(st["nodes"]):
            n = st["nodes"][nid]
            g = st["gates"].get(n["family"]) or {}
            if (n["kind"] in CONTROL_KINDS or n["status"] != "done" or n.get("fidelity") == top or not n.get("commit")
                    or n["commit"] in at_top or g.get("stage") not in ("develop", "confirm")):
                continue
            p = POT.node_potential(st, nid, self.task.spec, sig)
            if p is not None and (n["family"] not in best or sg * p["mu"] > sg * best[n["family"]][0]):
                best[n["family"]] = (p["mu"], nid)
        out = [nid for _, nid in sorted(best.values(), key=lambda t: (-sg * t[0], t[1]))]
        # calibration: until `pacer.calibration_pairs` commits are scored at both fidelities, re-run early scouts at
        # the top fidelity too (kills rest on the low->top transfer; the DOWSER dev run had 7 pairs in 72 h)
        low = (self.policy.get("pacer") or {}).get("scout_fidelity")
        need = int(self.params("pacer").get("calibration_pairs", 4))
        if low and low != top and sig and need > 0:
            have = POT.transfer_fit(st, low, top, sig)["n_pairs"] + sum(
                1 for n in st["nodes"].values() if n["kind"] == "verify" and n["status"] not in TERMINAL)
            for nid in self.node_ids():
                if have >= need:
                    break
                n = st["nodes"][nid]
                if (n["kind"] in ("proposal", "composition") and n["status"] == "done" and n.get("fidelity") == low
                        and n.get("commit") and n["commit"] not in at_top and nid not in out):
                    out.append(nid)
                    have += 1
        lead = PC.unverified_leader(st, self.task.spec, sig)
        if (lead and lead not in out and st["nodes"][lead].get("commit") not in at_top
                and (st["gates"].get(st["nodes"][lead]["family"]) or {}).get("decision") != "kill"):
            out.insert(0, lead)
        return out

    def _tune_supply(self) -> None:
        """Development supply (no LLM proposal needed): first re-run promising scouted commits at the top fidelity
        (verify nodes), then the next tune trials while the ready buffer has room: even trial indices are seeded
        random samples of the space (created at once), odd ones come from the LLM tuner once every earlier trial has
        finished. The leading candidate's trials come first and need no free slot: a stop needs them (``leader_tuned``),
        and a pipeline the manager keeps full starved them (dry-m3c-e2e4: 97 stop refusals in the last stage); they are
        bounded by ``trials_per_composition`` per leader."""
        top = POT.top_fidelity(self.task.spec)
        for src in self.verify_candidates():
            if self.slots_needed() <= 0:
                break
            n = self.state["nodes"][src]
            if not self._family_admits(n["family"]):
                continue
            self.create_node({"family": n["family"], "title": f"verify {src} at {top}", "kind": "verify",
                              "hypothesis": f"Re-run of {src} (scouted at {n.get('fidelity')}) at the top fidelity.",
                              "parents": [src], "tags": ["verify"], "fidelity": top}, f"verify:{src}")
        la = self.policy.get("loop_a") or {}
        n_trials = int(la.get("trials_per_composition", 4))
        roots = self.tune_roots()
        # the incumbent's composition is tuned even in a held family: a stop needs it tuned (leader_tuned), and a held
        # incumbent family otherwise blocked every stop (dowser-A2m2, 11-11: refused at 06:29 and 12:36)
        lead = self._leader_root()
        if lead is not None and (self.state["gates"].get(self.state["nodes"][lead]["family"]) or {}).get(
                "decision") == "kill":
            lead = None      # a closed direction is not tuned, not even its leader (``leader_tuned``)
        if lead is not None and self.state["nodes"][lead].get("commit"):
            roots = [lead] + [r for r in roots if r != lead]
        for root in roots:
            if root != lead and self.slots_needed() <= 0:
                return
            if root != lead and not self._family_admits(self.state["nodes"][root]["family"]):
                continue
            trials = self.tune_trials(root)
            i = len(trials)
            if i >= n_trials or self.tuning_settled(root):
                continue
            rnd = i % max(1, int(la.get("random_every", 4))) == 0
            if not rnd and not self.llm_ok("tuner"):
                continue     # random draws need no LLM: they keep coming during an LLM pause
            sha = self.state["nodes"][root]["commit"]
            try:
                space = self._tune_space(sha)
            except LA.SpaceError as e:
                self._note_once(("tune_space", root), "tune_space_invalid", node_id=root, error=str(e)[:300])
                continue
            if not space:
                self._note_once(("tune_space", root), "tune_space_missing", node_id=root,
                                reason=f"no {LA.SPACE_FILE} (or nothing tunable in this stage)")
                continue
            tag = f"tune:{root}:t{i}"
            if rnd:
                cfg = self._show(sha, LA.CONFIG_FILE) or ""
                patch = {}
                for attempt in range(8):   # a draw that repeats the current configuration is redrawn
                    patch = LA.sample(space, f"{self.state['run'].get('run_id')}|{tag}|{attempt}")
                    if not LA.is_noop(cfg, patch):
                        break
                self._create_tune(root, i, patch, "random", "seeded random sample of the space", tag)
                continue
            if any(self.state["nodes"][t]["status"] not in TERMINAL for t in trials):
                continue   # the LLM tuner learns from every earlier trial
            self._tuner_call(root, i, space, tag)
        self._idle_fill(roots, n_trials, int(la.get("idle_fill_trials", 4)))

    def llm_supply_blocked(self) -> bool:
        """New candidates cannot come from the LLM pipeline now: the LLM is paused, or every allowed session is busy."""
        return not self.llm_ok("developer") or (not self.opts["llm_sync"] and len(self._inflight) >= self.llm_cap())

    def _idle_fill(self, roots: list[str], n_trials: int, extra: int) -> None:
        """GPUs would idle (free GPUs, no ready candidate, nothing on its way out of a dry-run) while the LLM pipeline
        cannot deliver: add seeded random tuning trials of the incumbent's composition beyond its regular trials (up
        to ``loop_a.idle_fill_trials`` more). They need no LLM and are evidence the tuner and the manager use later.
        In the DOWSER dev run GPUs idled in most hours of the first day while the ready buffer was empty. Never under
        manager-planned supply: free GPUs are not a reason to start work (user 2026-11-12: the manager waits when
        waiting is right)."""
        if (extra <= 0 or self.params("allocate").get("managed") or self.converged() or self.free_gpus() <= 0
                or self.ready_count() > 0):
            return
        if any(n["status"] in ("dryrun", "implemented") for n in self.state["nodes"].values()):
            return
        if not self.llm_supply_blocked():
            return
        inc = self.search_incumbent()[0]   # the strict one may wait hours for a cost measurement
        if (inc is None or self.state["nodes"][inc]["kind"] in CONTROL_KINDS
                or not self._family_admits(self.state["nodes"][inc]["family"])):
            return
        root = self.tune_root(inc)
        if root not in roots and root != inc:
            return
        trials = self.tune_trials(root)
        if len(trials) < n_trials or len(trials) >= n_trials + extra or self.tuning_settled(root):
            return       # regular trials first (they alternate with the LLM tuner); none once tuning stopped paying
        if any(self.state["nodes"][t]["status"] in PIPELINE for t in trials):
            return       # one fill trial at a time
        sha = self.state["nodes"][root]["commit"]
        try:
            space = self._tune_space(sha)
        except LA.SpaceError:
            return
        if not space:
            return
        i = len(trials)
        tag = f"tune:{root}:t{i}"
        cfg = self._show(sha, LA.CONFIG_FILE) or ""
        patch = {}
        for attempt in range(8):
            patch = LA.sample(space, f"{self.state['run'].get('run_id')}|{tag}|{attempt}")
            if not LA.is_noop(cfg, patch):
                break
        self._create_tune(root, i, patch, "random", "seeded random sample (GPUs idle while the LLM pipeline was "
                                                   "blocked)", tag)

    def _create_tune(self, root: str, i: int, patch: dict, source: str, rationale: str, tag: str) -> str:
        r = self.state["nodes"][root]
        desc = ", ".join(f"{k}={v}" for k, v in sorted(patch.items()))
        prop = {"family": r["family"], "title": f"tune {root} #{i}: {desc}"[:200],
                "hypothesis": f"Tuning trial of {root} ({source}): {rationale}"[:2000], "parents": [root],
                "kind": "tune", "tags": ["tune"], "root": root, "config_patch": patch, "source": source,
                "trial": i}
        return self.create_node(prop, tag)

    def _trial_table(self, root: str) -> str:
        st = self.state
        rows = [f"- {root} (composition as committed): mean {PH.node_mean(st, root)}"]
        for t in self.tune_trials(root):
            n = st["nodes"][t]
            p = n.get("proposal") or {}
            rows.append(f"- {t} [{p.get('source')}] patch {p.get('config_patch')}: status {n['status']}"
                        f"{' (' + str(n.get('stop_cause')) + ')' if n.get('stop_cause') else ''}, "
                        f"mean {PH.node_mean(st, t)}")
        curves = []
        for nid in [root] + self.tune_trials(root):
            for j in PH.node_jobs(st, nid, "train")[:1]:
                c = PH.curve(st, nid, j["key"])
                if c:
                    pts = c if len(c) <= 12 else c[:: max(1, len(c) // 12)]
                    curves.append(f"- {nid}: " + ", ".join(f"{s}:{v:.4g}" for s, v in pts))
        return "\n".join(rows) + "\n\nLearning curves (step:value, the program's own proxy):\n" + (
            "\n".join(curves) or "(none)")

    def _tuner_call(self, root: str, i: int, space: dict, tag: str) -> None:
        sha = self.state["nodes"][root]["commit"]

        def build():
            pack = self._pack("tuner", node_id=root)
            return {"task_brief": self._brief(), "node_id": root, "proposal": self._proposal_text(root),
                    "config": self._show(sha, LA.CONFIG_FILE) or "(missing)",
                    "space": yaml.safe_dump(space, sort_keys=True), "trials": self._trial_table(root),
                    "context": pack.text}, pack

        out = self._llm("tuner", ids.activity_key(tag, "tuner"), build, workdir=self.ws.root)
        if out.waiting:
            return
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        patch, err = LA.check_patch(s.get("patch"), space)
        if patch is not None and LA.is_noop(self._show(sha, LA.CONFIG_FILE) or "", patch):
            patch, err = None, "the patch repeats the current configuration"

        def apply():
            if patch is None:
                self._note("tuner_patch_rejected", node_id=root, trial=i, error=err or "no output")
                p = LA.sample(space, f"{self.state['run'].get('run_id')}|{tag}|fallback")
                return self._create_tune(root, i, p, "random", "fallback: the tuner's patch was invalid", tag)
            return self._create_tune(root, i, patch, "llm", str(s.get("rationale", ""))[:1500], tag)
        self._step(f"{tag}:apply", "tune_apply", apply)

    def _implement_tune(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        prop = n.get("proposal") or {}
        base = self.base_commit(nid)
        try:
            text = self._show(base, LA.CONFIG_FILE)
            if text is None:
                raise LA.SpaceError(f"{LA.CONFIG_FILE} missing in {base[:10]}")
            patch, err = LA.check_patch(prop.get("config_patch"), LA.parse_space(
                self._show(base, LA.SPACE_FILE), self._stage_order(), self.state.get("phase")))
            if patch is None:
                raise LA.SpaceError(err or "invalid patch")
            new = LA.apply_patch(text, patch)
            wt = self.ws.reset(nid, base)
            (wt / LA.CONFIG_FILE).write_text(new)
            sha = self.ws.commit_node(nid, base, f"{nid}: tune {prop.get('root')}", date=n["created_ts"])
        except (LA.SpaceError, GitError, OSError) as e:
            self._set_status(nid, "failed", cause="tune", reason=str(e)[:500])
            return
        if sha == base:
            self._set_status(nid, "failed", cause="no_change", reason="the patch leaves config.yaml unchanged")
            return
        self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": sha})
        self.run.emit("node_field", {"node_id": nid, "field": "workspace_ref",
                                     "value": {"branch": self.ws.branch(nid), "base": base,
                                               "path": str(self.ws.worktree_path(nid))}})
        self._set_status(nid, "implemented", reason=f"config patch {patch}"[:500])

    def _tune_card(self, nid: str) -> None:
        """Tune trials get a card without an analyst call: the verdict follows from the numbers."""
        nums = M.build_card_numbers(self.state, nid)
        card = M.make_card(self.state, nid, verdict=M.auto_verdict(nums, M.mem_config(self.state)),
                           change_summary="Configuration-only tuning trial of the parent composition; the patch is "
                                          "recorded in the node's proposal.",
                           lesson="Tuning trials carry no separate lesson; see the composition's card.")
        try:
            M.write_card(self.run, card)
        except M.MemoryValidationError as e:
            self._card_failed.add(nid)
            self._note_once(("card_failed", nid), "card_failed", node_id=nid, reasons=e.reasons[:10])

    def _settle_stop(self) -> None:
        """After the manager's stop, every candidate gets an outcome: one whose training has started finishes its jobs
        and is scored; any other is killed (cause ``converged``; a dry-run still running is cancelled) and its LLM
        session, if any, is cancelled. dry-m3c-e2e5: 48 candidates that had only passed their dry-run were trained
        after the stop (and each got an analyst card). A training job still queued (not started) is cancelled with
        its candidate, unless the candidate is part of the stop's evidence (a stop needs its evidence in training)."""
        evidence = set(self._stop_pace().get("evidence") or [])
        for key, t in list(self._inflight.items()):   # nothing an agent still works on is used after the stop
            if t.role != "manager" and key not in self._cancel_sent and hasattr(self.router, "cancel"):
                self._cancel_sent.add(key)
                if self.router.cancel(key):
                    self._note("llm_cancelled", key=key, node_id=t.node_id, reason="search stopped")
        for nid, n in self.state["nodes"].items():
            if n["kind"] in CONTROL_KINDS or n["status"] in TERMINAL or self._training_started(nid) or (
                    nid in evidence and n["status"] in INFLIGHT):
                continue
            if self.node_busy(nid):
                for key, t in list(self._inflight.items()):
                    if t.node_id == nid and key not in self._cancel_sent and hasattr(self.router, "cancel"):
                        self._cancel_sent.add(key)
                        if self.router.cancel(key):
                            self._note("llm_cancelled", key=key, node_id=nid, reason="search stopped")
                continue
            self._kill(nid, "converged", f"the {'manager' if self.ours else 'agent'} stopped the search before this "
                                         "candidate's training started")

    def _family_admits(self, fam: str) -> bool:
        """A new candidate of any kind (proposal, tuning trial, re-run) may be created in ``fam``: its gate neither
        blocks it (hold, kill, recycle) nor has used its ``max_nodes`` (dowser-A2r3: 13 one-test gates got 2-3
        tuning trials each, and held families kept getting trials)."""
        if fam in self._blocked_families():
            return False
        quota = self._gate_quota_left(fam)
        return quota is None or quota > 0

    def _gate_quota_left(self, fam: str, before_seq: int | None = None) -> int | None:
        """New candidates a ``go`` gate with ``max_nodes`` still admits in ``fam`` (None: no quota)."""
        g = self.state["gates"].get(fam) or {}
        if g.get("decision") != "go" or not g.get("max_nodes"):
            # manager-planned supply: only what the manager admitted (a go without max_nodes admits none)
            return 0 if self._managed() else None
        lead = self._leader_root()   # its tuning trials are admitted regardless (``_tune_supply``): not counted
        used = sum(1 for n in self.state["nodes"].values() if n["family"] == fam and n["created_seq"] > g["seq"]
                   and (before_seq is None or n["created_seq"] < before_seq)
                   and not (n["kind"] == "tune" and (n.get("proposal") or {}).get("root") == lead))
        return max(0, int(g["max_nodes"]) - used)

    # == stage 5: supply ==============================================================================================
    def _supply(self) -> None:
        if self._auth_blocked or self.stop_file_present():
            return
        if self.converged():    # before the budget check: queued trainings are settled even on a spent budget
            self._note_once("supply_converged", "supply_paused", reason="converged: the arm stopped the search")
            self._settle_stop()
            return
        if self.remaining_gpu_h() < self._min_estimate():
            self._note_once("supply_budget", "supply_paused", reason="remaining budget below one training job")
            return
        if self.genesis and not any(n["kind"] == "seed" and self._seed_settled(k)
                                    for k, n in self.state["nodes"].items()):
            # nothing is proposed, tuned or compared before the first program has been trained and scored
            self._note_once("supply_genesis", "supply_waiting",
                            reason="the first program is proposed, written, reviewed, trained and scored")
            self._genesis_promote()
            self._advance_pipeline()
            return
        if self.composer_on and not self._composer_ready():
            # composer: nothing is proposed or compared before the decision score exists and has been checked
            # against the measured control (so no decision is made in a version about to be replaced)
            self._note_once("supply_composer", "supply_waiting",
                            reason="the composer writes the decision score and checks it against the measured control")
            self._advance_pipeline()
            return
        if self.ours:
            if self.manager_on:
                self._tune_supply()
            self._round_ours()
        else:
            self._round_baseline()
            if self.converged():
                return
        self._advance_pipeline()

    def _step(self, key: str, kind: str, fn: Callable[[], Any]) -> Any:
        """Run a multi-event step as an activity (completed once; re-executed after a crash). An exception is
        recorded as ``activity_failed`` by ``Run.activity`` and reported as a note; the step then counts as done
        (a broken step must not stop the loop or be retried forever)."""
        try:
            return self.run.activity(key, kind, fn)
        except Exception as e:
            self._note("step_failed", key=key, step=kind, error=f"{type(e).__name__}: {str(e)[:300]}")
            return None

    def _round_no(self, prefix: str) -> int:
        acts, failed = self.state["activities"], self.state["failed_activities"]
        r = 1
        while f"{prefix}:{r}:apply" in acts or f"{prefix}:{r}:apply" in failed:
            r += 1
        return r

    def _recorded_inline(self, key: str) -> Any:
        rec = self.state["activities"].get(key)
        if rec is None:
            return None
        return self.run.artifacts.get_json(rec["artifact"]) if rec.get("artifact") else rec["result"]

    def _allocation_request(self, alloc: dict) -> str:
        lines = []
        for r in alloc["requests"]:
            if r["family"] is None and not self._managed():
                lines.append(f"- up to {r['count']} in NEW method families: distinct directions (different algorithms "
                             f"that do not depend on each other) for the first exploration.")
            elif r["family"] is None:
                lines.append(f"- up to {r['count']} in NEW method families (admitted by the manager), only where your "
                             f"analysis shows an error that no open family addresses.")
            else:
                lines.append(f"- up to {r['count']} in the existing family '{r['family']}'.")
        total = sum(r["count"] for r in alloc["requests"])
        return (f"Free slots: up to {total} experiment(s). Analyse the newest results first; propose only what that "
                f"analysis supports, which may be fewer than the slots or none (an empty slot costs nothing; a weak "
                f"experiment costs an implementation and its GPU time):\n" + "\n".join(lines) +
                f"\n(Allocation rationale: {alloc.get('reason', '-')}.)")

    def _planned_requests(self) -> tuple[list[dict], str]:
        """The researcher requests a round would make now ([{family, count}], reason): the allocator's plan within the
        gates' quotas. The round, the idle check and the empty-plan check all read this one plan, so they cannot
        disagree about whether admitted work is open."""
        deficit = self._parallel_deficits()
        if self._managed():   # the manager's admissions set the work, not the free GPU slots
            need = self._max_per_call()
        else:
            need = min(max(self.slots_needed(), sum(deficit.values())), self._max_per_call())
        if need <= 0:
            return [], "no slots"
        names = [p["name"] for p in self.phases]
        view = {"phase": self.state["phase"], "slots_needed": need,
                "first_stage": not names or self.state["phase"] in (None, names[0]),
                "families": self._supply_families(), "new_ok": self._new_families_left(),
                "managed": self._last_manager_seq() > 0}
        dec = self.slots["allocate"](view, self.params("allocate"))
        reqs, left, asked, dropped = [], need, {}, 0
        for fam, c in sorted(deficit.items()):       # a go gate's min_parallel comes first (deep dive)
            c = min(c, left)
            if c > 0:
                reqs.append({"family": fam, "count": c})
                asked[fam] = asked.get(fam, 0) + c
                left -= c
        blocked = self._blocked_families()
        for q in dec.get("requests") or []:
            fam, c = q.get("family"), min(int(q.get("count", 0)), left)
            if fam is not None:   # an existing family takes no more than its gate admits (dowser-A2r3: 20 of
                quota = self._gate_quota_left(fam)   # 89 researcher rounds asked only for full families)
                cap = 0 if fam in blocked else (c if quota is None else max(0, quota - asked.get(fam, 0)))
                dropped += c - min(c, cap)
                c = min(c, cap)
            if c > 0:
                reqs.append({"family": fam, "count": c})
                asked[fam] = asked.get(fam, 0) + c
                left -= c
        if dropped and left > 0 and not self._managed():   # slots a closed family cannot take go to new ones
            reqs.append({"family": None, "count": min(dropped, left)})
        return reqs, dec.get("reason", "")

    def _round_ours(self) -> None:
        if self._stage_entry_pending():
            self._note_once(("stage_entry", len(self.state["phase_history"])), "supply_waiting",
                            reason="a stage was entered: the manager gates it before the researcher proposes")
            return
        r = self._round_no("round")
        alloc_key, apply_key = f"round:{r}:allocate", f"round:{r}:apply"
        if alloc_key not in self.state["activities"] and self._researcher_waits(r):
            return
        if alloc_key not in self.state["activities"]:
            reqs, reason = self._planned_requests()
            if not any(q["count"] > 0 for q in reqs):
                return            # nothing to ask for: no round is recorded (it would only grow the log)
            self._step(alloc_key, "allocate", lambda: {"requests": reqs, "reason": reason})
        alloc = self._recorded_inline(alloc_key)
        if alloc is None:
            return
        total = sum(q["count"] for q in alloc["requests"])
        if total <= 0:
            self._step(apply_key, "round_apply", lambda: self._apply_proposals("round", r, [], 0))
            return

        def build():
            pack = self._pack("researcher")
            return {"task_brief": self._brief(), "phase": self._phase_text(), "context": pack.text,
                    "request": self._allocation_request(alloc) + self._evidence_digest() + self._remedy_text()
                               + self._researcher_feedback()}, pack

        out = self._llm("researcher", ids.activity_key("round", r, "researcher"), build, workdir=self.ws.root)
        if out.waiting:
            return
        props, rmap = [], []
        if out.ok and not out.high:
            props = list((out.result.structured or {}).get("proposals") or [])
            rmap = clean_remedy_map((out.result.structured or {}).get("remedy_map"))
        elif out.ok:
            self._note("round_discarded", round=r, reason="high-severity audit finding on the researcher call")
        # the map is kept with the round's apply record (event-sourced); the latest one is read by _remedy_map
        self._step(apply_key, "round_apply", lambda: {**self._apply_proposals("round", r, props, total),
                                                      **({"remedy_map": rmap} if rmap else {})})

    def _managed(self) -> bool:
        """Manager-planned supply is in force: the policy asks for it and the manager has decided at least once (before
        that the search explores distinct directions on its own)."""
        return bool(self.params("allocate").get("managed")) and self._last_manager_seq() > 0

    def _supply_families(self) -> dict:
        """The family table plus what the manager-planned supply and the manager's dossier use: open candidates, the
        gate's remaining ``max_nodes`` and whether the gate was given after the family's last result."""
        table = self.family_table()
        st = self.state
        for fam, row in table.items():
            mine = [n for n in st["nodes"].values() if n["family"] == fam and n["kind"] in ("proposal", "composition")]
            row["open"] = sum(1 for n in mine if n["status"] in PIPELINE + INFLIGHT)
            row["quota"] = self._gate_quota_left(fam)
            g = st["gates"].get(fam) or {}
            last_fin = max([PC.finish_seq(n) for n in mine if n["status"] in TERMINAL] or [0])
            row["gate_fresh"] = bool(g) and g.get("seq", 0) > last_fin
        return table

    def _admitted_text(self) -> str:
        """The work you have admitted and what is still open (manager dossier), so a decision does not re-admit by
        restating the same max_nodes."""
        rows = []
        for fam, r in sorted(self._supply_families().items()):
            g = self.state["gates"].get(fam) or {}
            if r.get("open") or (g.get("decision") == "go" and g.get("max_nodes")):
                rows.append(f"- {fam}: {r.get('open', 0)} candidates open"
                            + (f"; admitted max_nodes {g['max_nodes']} at your decision of seq {g['seq']}, "
                               f"{r.get('quota') or 0} not yet created" if g.get("max_nodes") else ""))
        head = ("Admitted work (" + ("you plan the supply: a go with max_nodes N admits N new candidates counted from "
                                     "that decision, so restating it admits N more; new_families sets the new "
                                     "directions admitted from that decision on" if self._managed()
                                     else "initial exploration: no decision of yours yet") + "):")
        out = [head] + (rows or ["- none"]) + [f"- new directions admitted and not yet opened: "
                                                f"{self._new_families_left()}"]
        n_empty = self._empty_manager_calls()
        if self._managed() and n_empty >= int(self.params("allocate").get("empty_decisions_flag", 2)):
            out.append(f"- WARNING: your last {n_empty} decisions created no candidate (the researcher proposed "
                       "nothing for what they admitted). Repeating them will not change that: decide differently, "
                       "e.g. admit another direction, name the concrete candidate to submit (a trusted score comes only "
                       "from a submitted candidate's main outputs), hold, or stop.")
        return "\n".join(out)

    def _new_families_left(self) -> int:
        """New directions the manager admitted (its latest ``new_families``), minus those opened since."""
        adm = [e for e in self._admissions()]
        if not adm:
            return 0
        seq, count = adm[-1]
        first = {}
        for nid, n in self.state["nodes"].items():
            if n["kind"] in ("proposal", "composition"):
                first[n["family"]] = min(first.get(n["family"], n["created_seq"]), n["created_seq"])
        opened = sum(1 for s in first.values() if s > seq)
        return max(0, count - opened)

    def _admissions(self) -> list[tuple[int, int]]:
        return [(int(h["seq"]), int(h["count"])) for h in self.state.get("new_family_admissions") or []]

    def _researcher_waits(self, r: int) -> bool:
        """The researcher proposed fewer experiments than the slots it was offered: it is asked again only after new
        evidence (a candidate finished since). Without this the orchestrator would re-ask on the next tick, and a
        researcher that proposes only what the results support would be pushed back to filling slots."""
        if r <= 1:
            return False
        prev = self._recorded_inline(f"round:{r - 1}:allocate")
        app = self.state["activities"].get(f"round:{r - 1}:apply")
        if not isinstance(prev, dict) or app is None:
            return False
        asked = sum(int(q.get("count", 0)) for q in prev.get("requests") or [])
        res = self._recorded_inline(f"round:{r - 1}:apply") or {}
        got = len(res.get("nodes") or [])   # rejected proposals do not count: re-asking at once would loop
        if asked <= 0 or got >= asked:
            return False
        call = ids.activity_key("round", r - 1, "researcher")
        if not any(k == call or k.startswith(call + "#") for k in self.state["activities"]):
            return False      # the call itself failed or gave up: ask again
        alloc = self.state["activities"].get(f"round:{r - 1}:allocate") or app
        if self._last_manager_seq() > alloc["seq"]:
            return False      # the manager decided after that round was planned (also mid-round): the plan changed
        return self._last_result_seq() <= app["seq"]   # no new result since the researcher answered

    def _parallel_deficits(self) -> dict[str, int]:
        """{family: candidates missing to keep the ``min_parallel`` of its go gate in flight} (proposed .. running),
        within its ``max_nodes`` quota."""
        out = {}
        for fam, g in self.state["gates"].items():
            mp = g.get("min_parallel")
            if g.get("decision") != "go" or not mp:
                continue
            active = sum(1 for n in self.state["nodes"].values() if n["family"] == fam
                         and n["kind"] in ("proposal", "composition") and n["status"] in PIPELINE + INFLIGHT)
            d = int(mp) - active
            quota = self._gate_quota_left(fam)
            if quota is not None:
                d = min(d, quota)
            if d > 0:
                out[fam] = d
        return out

    DIGEST_KEYS = ("band_iou_fg", "boundary_iou", "boundary_f", "fp_rate", "fn_rate", "recall_small")

    def _evidence_digest(self) -> str:
        """The newest results, already worked out for the researcher's analysis (dowser-A2m3b: it opened ~26 files per
        call to find them, twice A2r4's): what finished since its last round, against the parent, with the error
        profile's movement and where the per-image data and error maps are; and the incumbent's profile."""
        st, sig = self.state, self.sigma() or 1.0
        r = self._round_no("round")
        prev = st["activities"].get(f"round:{r - 1}:apply") if r > 1 else None
        since = prev["seq"] if prev else 0
        fin = [x for x, n in st["nodes"].items() if n["kind"] in ("proposal", "composition")
               and n["status"] in TERMINAL and PC.finish_seq(n) > since]
        fin = sorted(fin, key=lambda x: PC.finish_seq(st["nodes"][x]))[-12:]
        fmt = lambda d: ", ".join(f"{k} {v:+.2f}" for k, v in d.items() if k in self.DIGEST_KEYS
                                  and isinstance(v, (int, float)))
        lines = []
        for x in fin:
            n = st["nodes"][x]
            vals = list(PH.seed_values(st, x).values())
            g = POT.gain_over_parent(st, x, sig)
            last = n["status_history"][-1]
            head = (f"- {x} [{n['family']}] " + (f"val {sum(vals) / len(vals):.2f} ({len(vals)} seed)" if vals else
                                                  f"{n['status']} ({last.get('cause') or '-'}: "
                                                  f"{str(last.get('reason') or '')[:120]})")
                    + (f", {g:+.2f} sigma over its parent" if g is not None else ""))
            nums = M.build_card_numbers(st, x)
            if nums.get("error_profile_vs_parent"):
                head += f"; error profile vs parent: {fmt(nums['error_profile_vs_parent'])}"
            files = (n.get("diagnostics") or {}).get("files") or {}
            if files.get("error_maps"):
                head += f"; error maps {files['error_maps']}"
            lines.append(head)
        inc = self.search_incumbent()[0]
        di = (st["nodes"][inc].get("diagnostics") or {}) if inc in st["nodes"] else {}
        if di.get("profile"):
            prof = ", ".join(f"{k} {v:.2f}" for k, v in di["profile"].items() if isinstance(v, (int, float)))
            lines.append(f"Incumbent {inc} error profile (percent): {prof}; worst images {', '.join(di.get('worst_images') or [])}"
                         f"; error maps {(di.get('files') or {}).get('error_maps', '-')}, per-image values "
                         f"{(di.get('files') or {}).get('per_image', '-')}")
        if not lines:
            return ""
        return ("\n\nEvidence since your last proposals (computed by the orchestrator; start your analysis here and "
                "open raw files only for what it does not show):\n" + "\n".join(lines))

    def _remedy_map(self) -> dict | None:
        """The researcher's latest remedy map: {round, seq, items} from the newest round apply record that has one."""
        for r in range(self._round_no("round") - 1, 0, -1):
            rec = self.state["activities"].get(f"round:{r}:apply")
            items = (self._recorded_inline(f"round:{r}:apply") or {}).get("remedy_map") if rec else None
            if items:
                return {"round": r, "seq": rec["seq"], "items": items}
        return None

    def _remedy_text(self) -> str:
        """The previous remedy map, rendered into the researcher's request: it updates the map rather than rewriting
        it, so a status moves only on new evidence."""
        m = self._remedy_map()
        if not m:
            return ""
        return (f"\n\nYour remedy map from round {m['round']} (kept by the orchestrator; error | remedy type | status | "
                f"evidence):\n" + "\n".join(f"- {x['error']} | {x['type']} | {x['status']} | {x['evidence'] or '-'}"
                                            for x in m["items"])
                + "\nReturn it updated in `remedy_map`: keep its entries and change a status only on new evidence that "
                  "you cite in `evidence`.")

    def _researcher_feedback(self) -> str:
        """Appended to the researcher's request: its own calibration so far, and the proposals the prechecker or
        reviewer rejected recently, with the reason (the same data-rule breach was rejected 20 times in the DOWSER
        dev run because nothing told the researcher)."""
        out = []
        sig = self.sigma()
        pairs = []
        for nid, n in self.state["nodes"].items():
            exp = (n.get("proposal") or {}).get("expected_gain_sigma")
            if exp is None or n["kind"] not in ("proposal", "composition") or n["status"] != "done" or not sig:
                continue
            g = POT.gain_over_parent(self.state, nid, sig)
            if g is not None:
                pairs.append((PC._finish_seq(n), float(exp), g))
        if len(pairs) >= 5:
            pairs.sort()
            last = pairs[-20:]
            med = sorted(g for _, _, g in pairs)[len(pairs) // 2]
            out.append(f"Your calibration so far ({len(pairs)} finished proposals): you expected "
                       f"{sum(e for _, e, _ in pairs) / len(pairs):+.2f} sigma on average; the realised median gain "
                       f"over the first parent was {med:+.2f} sigma; {sum(g > 1 for _, _, g in pairs)} of "
                       f"{len(pairs)} beat the parent by > 1 sigma ({sum(g > 1 for _, _, g in last)} of the last "
                       f"{len(last)}). Size expected_gain_sigma by this record, not by hope.")
        rej = []
        for nid in reversed(self.node_ids()):
            n = self.state["nodes"][nid]
            h = n["status_history"][-1] if n["status_history"] else {}
            if n["status"] == "invalid" and h.get("cause") in ("review", "precheck"):
                rej.append(f"- {nid} ({n['family']}): {str(h.get('reason') or '')[:240]}")
            if len(rej) >= 8:
                break
        if rej:
            out.append("Proposals rejected recently by the prechecker or reviewer, and why (do not repeat the "
                       "pattern):\n" + "\n".join(rej))
        last = self._recorded_inline(f"round:{self._round_no('round') - 1}:apply") or {}
        if last.get("reasons"):
            out.append("In your previous round these proposals were not created (fix the cause, not the wording):\n"
                       + "\n".join(f"- {x}" for x in last["reasons"]))
        graft = self._graft_candidates()
        if graft:
            out.append("Components to graft onto the incumbent: these nodes of other families beat their own parent "
                       "by more than one sigma, and no composition has combined them with the incumbent's line yet "
                       "(in the DOWSER dev run most of the final gain came from such a graft). Consider a composition "
                       "with parents [incumbent, node]:\n" + "\n".join(graft))
        return ("\n\n" + "\n\n".join(out)) if out else ""

    def _graft_candidates(self) -> list[str]:
        inc = self.search_incumbent()[0]
        sig = self.sigma()
        if not inc or not sig:
            return []
        fam = self.state["nodes"][inc]["family"]
        line = {nid for nid, n in self.state["nodes"].items() if n["family"] == fam}
        tried = {p for n in self.state["nodes"].values() if n["kind"] == "composition" and set(n["parents"]) & line
                 for p in n["parents"]}
        rows = []
        for nid, n in self.state["nodes"].items():
            if n["family"] == fam or n["kind"] not in ("proposal", "composition") or n["status"] != "done":
                continue
            g = POT.gain_over_parent(self.state, nid, sig)
            if g is not None and g > 1.0 and nid not in tried:
                rows.append((g, f"- {nid} ({n['family']}): {g:+.1f} sigma over its parent; incumbent {inc}"))
        return [r for _, r in sorted(rows, reverse=True)[:4]]

    def _phase_text(self) -> str:
        p = self.phase_spec()
        extra = ", ".join(f"{k}: {v}" for k, v in sorted(p.items()) if k != "name")
        return f"{self.state.get('phase')}" + (f" ({extra})" if extra else "")

    def _node_by_creator(self, tag: str) -> str | None:
        for nid, n in self.state["nodes"].items():
            if n.get("created_by") == tag:
                return nid
        return None

    def validate_proposal(self, p: Any, before_seq: int | None = None) -> tuple[dict | None, str | None]:
        """Normalise one proposal (from the researcher, the baseline agent or ``rsi propose``). Parents must be
        existing nodes (created before ``before_seq`` when given); none -> the seed node."""
        if not isinstance(p, dict):
            return None, "proposal is not an object"
        fam = _TAG_RE.sub("-", str(p.get("family", "")).strip().lower()).strip("-")[:40]
        title = " ".join(str(p.get("title", "")).split())[:200]
        hyp = str(p.get("hypothesis", "")).strip()
        if not fam or not title or not hyp:
            return None, "family, title and hypothesis are required"
        if fam in ("seed", "control"):
            return None, f"family name {fam!r} is reserved"
        parents_in = [str(x) for x in (p.get("parents") or []) if isinstance(x, (str, int))]
        known = {nid for nid, n in self.state["nodes"].items()
                 if before_seq is None or n["created_seq"] < before_seq}
        parents = [x for x in dict.fromkeys(parents_in) if x in known]
        if not parents:
            seed = next((nid for nid, n in self.state["nodes"].items() if n["kind"] == "seed"), None)
            parents = [seed] if seed else []
        tags = []
        for t in p.get("tags") or []:
            t = _TAG_RE.sub("-", str(t).strip().lower()).strip("-")[:40]
            if t and t not in tags:
                tags.append(t)
        out = {"family": fam, "title": title, "hypothesis": hyp, "parents": parents,
               "kind": "composition" if p.get("kind") == "composition" else "proposal",
               "tags": tags[: int(self.opts["max_tags"])]}
        dropped = [x for x in dict.fromkeys(parents_in) if x not in known]
        if dropped:
            out["dropped_parents"] = dropped
        ck, ck_dropped = self._valid_checkpoints(p.get("checkpoints"), known)
        if ck:
            out["checkpoints"] = ck
        wait = [x for x in ck_dropped if x in self.state["nodes"] and self.state["nodes"][x]["status"] not in TERMINAL]
        if wait:
            out["wait_checkpoints"] = wait       # implemented once they have a trained model (``_checkpoint_wait``)
        ck_dropped = [x for x in ck_dropped if x not in wait]
        if ck_dropped:
            out["dropped_checkpoints"] = ck_dropped
        for k in ("targets", "bound", "abort_rule"):
            if isinstance(p.get(k), str):
                out[k] = p[k]
        for k in ("expected_gain_sigma", "predicted_cost_multiple", "budget_gpu_h"):
            v = p.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out[k] = float(v)
        return out, None

    def _checkpoint_wait(self, nid: str) -> bool:
        """A proposal that reuses the model of a candidate still running waits for it (its developer could not load
        what does not exist yet, and the run would fail as if the idea had). A dependency that ends without a trained
        model ends the proposal with cause ``dependency``: not evidence about its idea."""
        n = self.state["nodes"][nid]
        wait = [x for x in (n.get("proposal") or {}).get("wait_checkpoints") or [] if x not in (n.get("checkpoints") or [])]
        if not wait:
            return False
        ok, _ = self._valid_checkpoints(wait)
        if ok:
            self.run.emit("node_field", {"node_id": nid, "field": "checkpoints",
                                         "value": list(dict.fromkeys(list(n.get("checkpoints") or []) + ok))})
        rest = [x for x in wait if x not in ok]
        gone = [x for x in rest if self.state["nodes"][x]["status"] in TERMINAL]
        if gone:
            self._set_status(nid, "failed", cause="dependency",
                             reason=f"reused candidate(s) {', '.join(gone)} ended without a trained model")
            return True
        return bool(rest)

    def _valid_checkpoints(self, raw: Any, known: set[str] | None = None) -> tuple[list[str], list[str]]:
        """(node ids whose trained models can be reused, the rest): a known node with a completed, scored training
        job. ``known``: the nodes the caller may refer to (default: all)."""
        ids_in = [str(x) for x in (raw if isinstance(raw, list) else []) if isinstance(x, (str, int))]
        ok, bad = [], []
        for x in dict.fromkeys(ids_in):
            n = self.state["nodes"].get(x)
            good = n is not None and (known is None or x in known) and any(
                j["state"] == "COMPLETED" and j.get("outputs_dir") and j["key"] in {s.get("job_key") for s in n["scores"]}
                for j in self.latest_jobs(x, "train").values())
            (ok if good else bad).append(x)
        return ok[: int(self.opts["max_checkpoint_nodes"])], bad

    def create_node(self, prop: dict, created_by: str) -> str:
        """Create a candidate node from a validated proposal (idempotent per ``created_by``)."""
        nid = self._node_by_creator(created_by)
        if nid is None:
            nid = ids.node_id(self.state)
            self.run.emit("node_created", {
                "node_id": nid, "parents": prop["parents"], "family": prop["family"], "kind": prop["kind"],
                "hypothesis": prop["hypothesis"],
                "fidelity": prop.get("fidelity") or self.node_fidelity(prop.get("family")),
                "seeds": self._base_seed_list(),
                "tags": prop.get("tags", []), "created_by": created_by})
        if "proposal" not in self.state["nodes"][nid]:
            self.run.emit("node_field", {"node_id": nid, "field": "proposal", "value": prop})
        if prop.get("checkpoints") and not self.state["nodes"][nid].get("checkpoints"):
            self.run.emit("node_field", {"node_id": nid, "field": "checkpoints", "value": list(prop["checkpoints"])})
        return nid

    def _apply_proposals(self, prefix: str, r: int, proposals: list, cap: int) -> dict:
        """Create the round's nodes. Runs inside the round's apply activity; a re-execution after a crash finds the
        nodes it already created by their ``created_by`` tag. Parents are resolved against the nodes that existed
        when the apply step started, so a re-execution validates identically."""
        created, rejected = [], []
        apply_key = f"{prefix}:{r}:apply"
        before = self.state["intents"].get(apply_key, {}).get("seq")
        existing = {n["family"] for n in self.state["nodes"].values()
                    if before is None or n["created_seq"] < before} | set(self.state["gates"])
        for i, p in enumerate(proposals):
            tag = f"{prefix}:{r}:p{i}"
            prop, err = self.validate_proposal(p, before_seq=before)
            if self._node_by_creator(tag) is not None:
                created.append(self.create_node(prop or {}, tag))
                continue
            if not err and prop["family"] in self._blocked_families():
                err = f"family {prop['family']!r} is gated {self.state['gates'][prop['family']]['decision']}"
            if not err and prefix == "round" and self._managed() and prop["family"] not in existing:
                opened = len({self.state["nodes"][c]["family"] for c in created if c in self.state["nodes"]} - existing)
                if opened >= self._new_families_left():
                    err = "a new direction the manager has not admitted (new_families)"
            if not err and prop["family"] in existing:   # a new direction is bounded by new_families, not a quota
                left = self._gate_quota_left(prop["family"], before)
                if left is not None and left - sum(self.state["nodes"][c]["family"] == prop["family"]
                                                   for c in created if c in self.state["nodes"]) <= 0:
                    err = f"family {prop['family']!r}: the gate's quota of new candidates is used"
            if err:
                rejected.append({"i": i, "reason": err})
            elif len(created) >= cap:
                rejected.append({"i": i, "reason": f"over the round's cap of {cap}"})
            else:
                created.append(self.create_node(prop, tag))
        if rejected:
            self._note("proposals_rejected", round=f"{prefix}:{r}", rejected=rejected[:20])
        return {"nodes": created, "rejected": len(rejected),
                "reasons": sorted({x["reason"] for x in rejected if not x["reason"].startswith("over the round")})[:8]}

    # -- baseline arm --------------------------------------------------------------------------------------------------
    def _terminal_ids(self) -> list[str]:
        return sorted(nid for nid, n in self.state["nodes"].items() if n["status"] in TERMINAL)

    def _running_text(self, plan: dict) -> str:
        st = self.state
        key = PH.primary(st)
        lines = []
        for nid in self.node_ids():
            n = st["nodes"][nid]
            if n["status"] not in INFLIGHT:
                continue
            parts = []
            for seed, j in sorted(self.latest_jobs(nid, "train").items(), key=lambda kv: str(kv[0])):
                c = PH.curve(st, nid, j["key"])
                if not c:
                    last = "no metric yet"
                elif self.curves_comparable():
                    last = f"{key} {c[-1][1]:.4g} at step {c[-1][0]}"
                else:     # e.g. DOWSER: the program's own estimate on the support image, not the evaluator's score
                    last = f"own progress estimate {c[-1][1]:.4g} at step {c[-1][0]} (not the evaluator's score)"
                parts.append(f"seed {seed}: {j['state']}, {last}")
            lines.append(f"- {nid} ({n['family']}, {n['status']}): " + ("; ".join(parts) or "not started"))
        lines = lines or ["(nothing running)"]
        if plan.get("new_results"):
            lines.append(f"New results since your last round: {', '.join(plan['new_results'])}.")
        lines += self._baseline_feedback(plan)
        cap = self.limits.gpu_h_a100eq
        spent = float(st["ledger"]["gpu_h_a100eq"])
        lines.append(f"GPU-h spent so far: {spent:.3f} A100-eq."
                     + (f" The run stops at {float(cap):.3f} GPU-h ({float(cap) - spent:.3f} left)." if cap else ""))
        if not any(st["nodes"][nid]["status"] in PIPELINE + INFLIGHT for nid in self.node_ids()):
            lines.append(f"Nothing is queued or running. If you propose nothing, you are asked again in "
                         f"{self.BASELINE_IDLE_REASK_S // 60} minutes; finish the search if it has converged.")
        lines.append(f"You may propose up to {plan['slots']} new experiment(s) this round.")
        return "\n".join(lines)

    def _baseline_feedback(self, plan: dict) -> list[str]:
        """Why the agent's experiments ended without a score, and what its previous round could not do: the same
        facts the researcher of ours is given about rejections (dowser-A0: the agent never saw that reviews rejected
        its candidates or that a family name was refused, and spent four developer sessions on guessed causes)."""
        out = []
        for nid in plan.get("new_results") or []:
            n = self.state["nodes"].get(nid)
            if n is None or n["status"] == "done":
                continue
            h = n["status_history"][-1] if n["status_history"] else {}
            out.append(f"- {nid} ended {n['status']} ({h.get('cause') or '-'}): {str(h.get('reason') or '')[:240]}")
        if out:
            out.insert(0, "Experiments that ended without a score since your last round, and why:")
        r = self._round_no("bround")
        last = self._recorded_inline(f"bround:{r - 1}:apply") or {} if r > 1 else {}
        if last.get("reasons"):
            out.append("In your previous round these proposals were not created (fix the cause, not the wording):")
            out += [f"- {x}" for x in last["reasons"]]
        if last.get("ignored"):
            out.append("Stop requests of your previous round that were ignored (unknown or already finished "
                       f"experiments): {', '.join(last['ignored'])}.")
        return out

    def _baseline_waiting(self, last: int, prev: dict) -> bool:
        """The agent's previous round left slots free by its own choice (fewer created than offered, none refused) and
        an experiment is still under way: ask again only when a result arrives (dowser-A0 and a probe: an agent that
        waits was otherwise asked again every tick, ~1 call a minute)."""
        res = self._recorded_inline(f"bround:{last}:apply")
        if res is None or res.get("reasons") or len(res.get("nodes") or []) >= int(prev.get("slots", 0)):
            return False
        if any(n["kind"] not in CONTROL_KINDS and n["status"] in PIPELINE + INFLIGHT
               for n in self.state["nodes"].values()):
            return True
        # nothing under way and the agent proposed nothing: ask again after a pause (it was told so), not every tick
        if self._baseline_idle[0] != last:
            self._baseline_idle = (last, self.clock())
        return self.clock() - self._baseline_idle[1] < self.BASELINE_IDLE_REASK_S

    def _round_baseline(self) -> None:
        r = self._round_no("bround")
        plan_key, apply_key = f"bround:{r}:plan", f"bround:{r}:apply"
        if plan_key not in self.state["activities"]:
            need = self.slots_needed()
            prev = (self._recorded_inline(f"bround:{r - 1}:plan") or {}) if r > 1 else {}
            newly = sorted(set(self._terminal_ids()) - set(prev.get("terminal") or []))
            if need <= 0 and not newly:
                return
            if not newly and r > 1 and self._baseline_waiting(r - 1, prev):
                return
            plan = {"slots": max(0, min(need, self._max_per_call())), "new_results": newly,
                    "terminal": self._terminal_ids(), "trigger": "refill" if need > 0 else "results"}
            self._step(plan_key, "baseline_plan", lambda: plan)
        plan = self._recorded_inline(plan_key)
        if plan is None:
            return

        def build():
            pack = self._pack("baseline_agent")
            table = "\n\n".join(pack.sections[k] for k in ("tree", "omitted", "pointers") if k in pack.sections)
            notes = M.current_notes(self.run).strip() or "(no notes yet)"
            program = (self.framework / "baseline" / "program.md").read_text(encoding="utf-8")
            return {"program": program, "task_brief": self._brief(), "rules": self._review_rules(), "notes": notes,
                    "table": table, "running": self._running_text(plan)}, pack

        out = self._llm("baseline_agent", ids.activity_key("bround", r, "baseline_agent"), build,
                        workdir=self.ws.root)
        if out.waiting:
            return
        s = (out.result.structured or {}) if out.ok and not out.high else {}
        if out.ok and out.high:
            self._note("round_discarded", round=r, reason="high-severity audit finding on the baseline agent call")
        self._step(apply_key, "baseline_apply", lambda: self._apply_baseline(r, s, plan, apply_key))

    def _apply_baseline(self, r: int, s: dict, plan: dict, apply_key: str) -> dict:
        stopped, ignored = [], []
        for nid in s.get("stop") or []:
            nid = str(nid)
            n = self.state["nodes"].get(nid)
            # any unfinished candidate, as the manager's kill in Loop C (dowser-A0 smoke: stops of candidates still
            # being implemented or dry-run were ignored, so they trained against the agent's decision)
            live = n is not None and n["kind"] not in CONTROL_KINDS and n["status"] in PIPELINE + INFLIGHT
            if not live and not (n is not None and n["status"] == "killed" and n.get("stop_cause") == "agent_stop"):
                ignored.append(nid)
                continue
            if live:
                self._cancel_calls(nid)
                self._kill(nid, "agent_stop", f"stopped by the baseline agent in round {r}")
            stopped.append(nid)
        if s.get("finish") is True and not self.converged():
            # the baseline agent ends its own search by its judgement (the arm's own convergence decision)
            self.run.emit("pace", {"decision": "stop", "phase": self.state.get("phase") or "main",
                                   "reason": str(s.get("finish_reason") or "")[:800] or "-", "by": "baseline_agent"})
        text = re.sub(r"^\[round \d+\]\s*", "", str(s.get("notes_append") or "").strip())
        intent_seq = self.state["intents"].get(apply_key, {}).get("seq", 0)
        already = any(v["seq"] > intent_seq for v in self.state["memory"]["notes"].get(M.NOTES_ID, []))
        if text and not already:
            M.append_notes(self.run, f"[round {r}] {text}")
        props = list(s.get("proposals") or [])
        if self.converged():     # finished in this answer: nothing new starts (it would only be cancelled)
            res = {"nodes": [], "rejected": len(props),
                   "reasons": ["not created: the search was finished in the same answer"] if props else []}
        else:
            res = self._apply_proposals("bround", r, props, int(plan.get("slots", 0)))
        if ignored:
            self._note("stop_ignored", round=r, nodes=ignored[:20])
        return {**res, "stopped": stopped, "ignored": ignored[:20]}

    # -- pipeline: developer -> reviewer ----------------------------------------------------------------------------
    def _advance_pipeline(self) -> None:
        for nid in self.node_ids():
            if not self.llm_ok("reviewer"):     # the cheapest step; each step below checks its own role
                return
            n = self.state["nodes"][nid]
            if n["kind"] == "seed" and self.genesis:
                if not self._seed_settled(nid):
                    self._genesis_step(nid)
                else:
                    self._finish_control_setup()   # the other controls copy the first program once it passed
                continue
            if n["kind"] not in PROPOSAL_KINDS or self.frozen(nid):
                continue
            if n["kind"] == "tune":
                if n["status"] in ("proposed", "implementing"):
                    self._implement_tune(nid)
                continue
            if n["kind"] == "verify":
                if n["status"] == "proposed":
                    src = self.state["nodes"][n["parents"][0]]
                    self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": src["commit"]})
                    self._set_status(nid, "implemented", reason=f"re-run of {n['parents'][0]} at {n['fidelity']}")
                continue
            if n["status"] == "proposed" and self.manager_on and not n.get("repair_of") and not self._first_alt(n):
                # (a repair carries its source's proposal, which passed this check: no second check, which would also
                # make the repair, and a kill or stop that waits for it, depend on the precheck role's quota)
                # every tick until the check is settled: the call runs asynchronously, so its decision is applied
                # when a later tick reads the recorded result (dowser-A2r3: 5 rejections were never applied)
                if not self._prechecked(nid) and not self.llm_ok("prechecker"):
                    continue
                if not self._precheck(nid):
                    continue
            if n["status"] == "proposed" and self._checkpoint_wait(nid):
                continue
            if n["status"] in ("proposed", "implementing") and self.llm_ok("developer"):
                self._implement(nid)
            if n["status"] == "implemented" and self.llm_ok("reviewer"):
                self._review(nid)

    AUDIT_FAILED = ("dryrun", "train_failed")

    def _audit_due(self) -> list[str]:
        """Finished candidates that count as evidence about their idea only after an implementation audit: a crash in
        their own code, a result no better (> 1 sigma) than its parent or than the best result when it finished
        among the first two finished candidates of a family, or a result far (> 3 sigma) below the parent. Repairs
        are not audited again (unless they ran with a review concern)."""
        st, sig = self.state, self.sigma() or 1.0
        seen: dict[str, int] = {}
        due = []
        for nid in sorted(st["nodes"], key=lambda x: PC.finish_seq(st["nodes"][x])):
            n = st["nodes"][nid]
            if n["kind"] not in ("proposal", "composition") or (n.get("repair_of") and not n.get("review_concern")):
                continue
            last = n["status_history"][-1]
            failed = n["status"] == "failed" and last.get("cause") in self.AUDIT_FAILED
            aborted = n["status"] == "failed" and last.get("cause") == "aborted"
            if n["status"] != "done" and not failed and not aborted:
                continue
            k = seen[n["family"]] = seen.get(n["family"], 0) + 1
            if n.get("audit_due") is not None:   # decided when it finished (``_stamp_audits``)
                if n["audit_due"] and not n.get("impl_audit"):
                    due.append(nid)
                continue
            g = None if (failed or aborted) else POT.gain_over_parent(st, nid, sig)
            gb = None if (failed or aborted) else self._gain_over_best_then(nid, sig)   # the level when it finished
            concern = n.get("review_concern") and (g is None or g <= 1.0)
            low = (g is None or g <= 1.0) or (gb is not None and gb <= 1.0)
            # an own abort is a result, audited like a weak one only among a family's first two (a misfiring abort
            # rule, e.g. an early iterate against a finished reference, ended a LoRA repair in dowser-A2m3b)
            if failed or concern or (k <= 2 and low) or (g is not None and g < -3.0):
                if not n.get("impl_audit"):
                    due.append(nid)
        return due

    def _gain_over_best_then(self, nid: str, sig: float) -> float | None:
        """Gain (sigma) over the best result that existed when ``nid`` finished. A family's first result is judged
        against the search's level, not only its parent (dowser-A2m3b: the first LoRA test built on the seed scored
        +13 sigma over its parent but -6 sigma under the incumbent when it finished, and was never audited)."""
        st = self.state
        g = POT.gain_sigma(st, nid, sig)
        if g is None:
            return None
        end = PC.finish_seq(st["nodes"][nid])
        prior = [POT.gain_sigma(st, x, sig) for x, m in st["nodes"].items()
                 if x != nid and m["kind"] not in CONTROL_KINDS and m["status"] in TERMINAL and PC.finish_seq(m) < end]
        prior = [v for v in prior if v is not None]
        return g - max(prior) if prior else None

    def _stamp_audits(self) -> None:
        """Record once, when a candidate has finished, whether its result needs an audit: recomputed with a later
        sigma (pacer.sigma_scale) or more seeds, old results would turn due in bulk and block kills and stops."""
        due = set(self._audit_due())
        for nid, n in self.state["nodes"].items():
            if n.get("audit_due") is not None or n["kind"] not in ("proposal", "composition") \
                    or (n.get("repair_of") and not n.get("review_concern")):
                continue
            last = n["status_history"][-1]
            if n["status"] == "done" or (n["status"] == "failed" and last.get("cause") in self.AUDIT_FAILED + ("aborted",)):
                self.run.emit("node_field", {"node_id": nid, "field": "audit_due", "value": nid in due})

    def _impl_test(self, nid: str) -> bool:
        """A candidate that settles whether an implementation problem decided an idea's result: a repair, or one that
        runs with an unresolved review concern. It blocks the family's kill until it finishes, so a hold must not
        freeze it (``frozen``) and a stop waits for it (``stop_blocker``): otherwise hold + kill, or a stop, would end
        the test without the evidence (the same shape as the dowser-A2m2 stop deadlock)."""
        n = self.state["nodes"][nid]
        return bool(n.get("repair_of") or n.get("review_concern"))

    def _impl_pending(self, fam: str) -> str | None:
        """Why a family may not be closed yet: an audit or a repair of one of its results is still open."""
        st = self.state
        due = [nid for nid in self._audit_due() if st["nodes"][nid]["family"] == fam]
        rep = [nid for nid, n in st["nodes"].items() if n["family"] == fam and self._impl_test(nid)
               and n["status"] not in TERMINAL]
        if not due and not rep:
            return None
        return (IMPL_PENDING + ": " + "; ".join(
            ([f"audit of {', '.join(due)}"] if due else []) + ([f"repair {', '.join(rep)} running"] if rep else []))
            + " (a bug is not evidence against the idea; decide after it)")

    def _audit_results(self) -> None:
        """Implementation audit (auditor role): did a negative or abnormal result test the idea as proposed? A bug or
        a confounding deviation gets one repair node (the same proposal plus the finding); the result itself is
        flagged in the dossier as not valid evidence (``pacer.evidence_flags``)."""
        if not self.ours or not self.manager_on:
            return
        self._stamp_audits()
        if not self.llm_ok("auditor"):
            return
        for nid in self._audit_due():
            n = self.state["nodes"][nid]
            if self.node_busy(nid):
                continue
            try:
                wt = self.workdir(nid)
            except GitError as e:   # recorded, not retried forever: an open audit blocks the family's kill and a stop
                self.run.emit("node_field", {"node_id": nid, "field": "impl_audit", "value": {
                    "verdict": "unclear", "finding": f"workspace unavailable: {str(e)[:300]}", "repair": ""}})
                continue

            def build(nid=nid, n=n):
                ref = n.get("workspace_ref") or {}
                diff = self.ws.diff(ref.get("base") or self.base_commit(nid), n["commit"],
                                    max_chars=int(self.opts["diff_max_chars"]))
                key = PH.primary(self.state)
                sc = lambda x: {f"{r['split']}/{r['metric']} seed {r.get('seed')}": r["value"]
                                for r in self.state["nodes"][x].get("scores") or []} if x in self.state["nodes"] else {}
                par = (n.get("parents") or [None])[0]
                last = n["status_history"][-1]
                result = (f"status: {n['status']} ({last.get('cause') or '-'}: {(last.get('reason') or '')[:300]})\n"
                          f"primary metric: {key}\nscores: {sc(nid)}\nparent {par} scores: {sc(par)}"
                          + (f"\nunresolved code-review concern it ran with: {n['review_concern']}"
                             if n.get("review_concern") else ""))
                logs = []
                for purpose in ("dryrun", "train"):
                    for _, j in sorted(self.latest_jobs(nid, purpose).items(), key=lambda kv: str(kv[0]))[:2]:
                        logs.append(f"== {j['key']} ({j.get('state')})\n" + self._job_log_tail(j, 6000)[-6000:])
                return {"proposal": self._proposal_text(nid), "result": result,
                        "diff": diff or "(no diff)", "logs": "\n".join(logs) or "(no job logs)"}, None

            out = self._llm("auditor", ids.activity_key(nid, "auditor"), build, workdir=wt, node_id=nid)
            if out.waiting or not (out.ok or out.status == "gave_up"):
                continue   # a failed attempt is retried under a new key; gave up: recorded as unclear
            s = (out.result.structured if out.ok and out.result else None) or {}
            verdict = s.get("verdict") if s.get("verdict") in ("bug", "spec_deviation", "idea", "unclear") \
                else "unclear"
            rec = {"verdict": verdict, "finding": str(s.get("finding", ""))[:800],
                   "repair": str(s.get("repair", ""))[:800]}
            self.run.emit("node_field", {"node_id": nid, "field": "impl_audit", "value": rec})
            if verdict in ("bug", "spec_deviation"):
                self._repair(nid, "an implementation audit", rec["finding"], rec["repair"])

    def _settle_source(self, nid: str, verdict: str, finding: str) -> bool:
        """A repair whose developer found nothing to change settles its source's audit (the source's result is evidence
        after all) instead of leaving it "bug, not evidence" forever. Returns whether ``nid`` is a repair."""
        src = self.state["nodes"][nid].get("repair_of")
        if not src or src not in self.state["nodes"]:
            return False
        old = self.state["nodes"][src].get("impl_audit") or {}
        self.run.emit("node_field", {"node_id": src, "field": "impl_audit", "value": {
            **old, "verdict": verdict, "finding": f"{finding[:500]} (audit said: {str(old.get('finding', ''))[:200]})",
            "repair": ""}})
        return True

    def _repair_source(self, nid: str) -> str | None:
        """The commit a repair starts from: the code of the candidate it repairs, when that one was implemented on the
        same base (a review or audit finding names lines of that code; rewriting it from scratch costs a full session)."""
        src = self.state["nodes"].get(self.state["nodes"][nid].get("repair_of") or "")
        if not src or not src.get("commit"):
            return None
        same_base = ((src.get("workspace_ref") or {}).get("base") or self.base_commit(src["id"])) == self.base_commit(nid)
        return src["commit"] if same_base else None

    def _repair(self, nid: str, by: str, finding: str, change: str = "") -> bool:
        """One repair node for a candidate whose code did not test its proposal (found by the auditor or the reviewer,
        or the developer could not finish it): the same proposal plus the finding. A repair is not repaired again, and
        only the ours arm with a manager (PACER or plain) repairs; returns whether a repair exists."""
        n = self.state["nodes"][nid]
        if not self.ours or not self.manager_on or n.get("repair_of") or n["kind"] not in ("proposal", "composition"):
            return False
        prop = dict(n.get("proposal") or {})
        prop.update(parents=list(n["parents"]), family=n["family"], kind=prop.get("kind") or n["kind"],
                    title=f"repair of {nid}: {str(prop.get('title') or '')}"[:200],
                    hypothesis=(f"{prop.get('hypothesis') or n.get('hypothesis')}\n\nRepair of {nid}: {by} found that "
                                f"the code did not test this proposal: {finding} Implement the proposal as written"
                                + (f" and change: {change}." if change else ", removing that cause.")
                                + (f" The workspace starts with {nid}'s code (uncommitted on the parent): fix it there "
                                   f"and check the rest of its diff against the proposal; do not rewrite what works."
                                   if n.get("commit") else "")),
                    tags=sorted(set(prop.get("tags") or []) | {"repair"}))
        if n.get("checkpoints"):
            prop["checkpoints"] = list(n["checkpoints"])
        rid = self.create_node(prop, f"repair:{nid}")
        if not self.state["nodes"][rid].get("repair_of"):
            self.run.emit("node_field", {"node_id": rid, "field": "repair_of", "value": nid})
        return True

    def _review_implemented(self) -> None:
        """Reviews first: an implemented candidate is one LLM call away from its GPU jobs, so when the LLM budget is
        short it goes before cards, the manager and new proposals."""
        for nid in self.node_ids():
            n = self.state["nodes"][nid]
            if (n["kind"] in PROPOSAL_KINDS and n["kind"] not in ("tune", "verify") and n["status"] == "implemented"
                    and not self.frozen(nid) and not self._review_approved(nid) and self.llm_ok("reviewer")):
                self._review(nid)

    def frozen(self, nid: str) -> bool:
        """A candidate of a family gated ``hold`` does not advance (no LLM step, no new job) until the gate changes;
        jobs already running finish. Tuning trials of the incumbent's composition are exempt (see ``_tune_supply``)."""
        n = self.state["nodes"][nid]
        g = self.state["gates"].get(n["family"]) or {}
        return (n["kind"] not in CONTROL_KINDS and g.get("decision") == "hold" and n["status"] in PIPELINE
                and not self.is_audit(nid)
                and not (n["kind"] == "tune" and (n.get("proposal") or {}).get("root") == self._leader_root())
                and not self._impl_test(nid))

    def _leader_root(self) -> str | None:
        """The composition Loop A tunes for the leading candidate (a stop needs it tuned: ``leader_tuned``)."""
        inc = self.search_incumbent()[0]
        if inc is None or self.state["nodes"][inc]["kind"] in CONTROL_KINDS:
            return None
        return self.tune_root(inc)

    def base_commit(self, nid: str) -> str:
        """Commit a candidate is implemented on: the first parent with a commit, else the seed commit (the first program
        itself is written on the empty main commit)."""
        st = self.state
        if st["nodes"][nid]["kind"] == "seed" or self._first_alt(st["nodes"][nid]):
            return self.ws.resolve("main")
        for p in st["nodes"][nid]["parents"]:
            c = st["nodes"].get(p, {}).get("commit")
            if c:
                return c
        seed = next((n for n in st["nodes"].values() if n["kind"] == "seed" and n.get("commit")), None)
        return seed["commit"] if seed else self.ws.resolve("main")

    def _proposal_text(self, nid: str) -> str:
        n = self.state["nodes"][nid]
        prop = dict(n.get("proposal") or {})
        prop.setdefault("hypothesis", n.get("hypothesis"))
        prop["parents"] = n["parents"]
        prop["fidelity"] = n.get("fidelity")
        if n.get("checkpoints"):
            prop["checkpoints"] = list(n["checkpoints"])
        text = yaml.safe_dump(prop, sort_keys=True, allow_unicode=True).strip()
        ck = self._checkpoint_text(nid)
        return text + ("\n\n" + ck if ck else "")

    def _implement(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        if self.node_busy(nid):
            return   # the developer session is still running in this worktree: do not touch it
        try:
            base = self.base_commit(nid)
            wt = self.ws.ensure_worktree(nid, base)
        except GitError as e:
            self._set_status(nid, "failed", cause="workspace", reason=str(e))
            return
        self._set_status(nid, "implementing")

        notes = list(n.get("review_notes") or [])
        prev = n.get("commit") if notes else None    # a review round fixes the node's own implementation in place
        # a session that was cut off (time limit, crash) or gave an unusable answer leaves its files; the next
        # attempt continues from them instead of a reset (a test run lost an hour of code to the reset)
        att = self._attempts(self._round_key(nid, "developer"))
        resume = bool(att) and att[-1][1] in ("failed", "pending") and self._worktree_changed(wt, base)

        def build():
            pack = self._pack("developer", node_id=nid)
            cmds = self.task.spec.get("commands") or {}
            contract = [str(self.task.spec.get(k) or "").strip() for k in ("contract", "runtime_notes")]
            proposal = self._proposal_text(nid)
            if prev:
                proposal += (f"\n\nCode review of your implementation (round {len(notes)} of {self.REVIEW_ROUNDS}): "
                             f"{notes[-1]}\nThe workspace holds that implementation (uncommitted on the parent). Fix "
                             f"what the review names. If it cannot be fixed now, leave the code as it is and say why "
                             f"in notes; the candidate then runs with the concern recorded.")
            if resume:
                proposal += ("\n\nYour previous session on this node ended before it answered. The workspace still "
                             "holds its files and its smoke jobs (`.smoke/jobs/`): check what is there and continue "
                             "from it.")
            return {"task_brief": self._brief(), "contract": "\n\n".join(x for x in contract if x),
                    "node_id": nid, "proposal": proposal, "context": pack.text,
                    "smoke_cmd": cmds.get("smoke") or cmds.get("dryrun") or cmds["train"],
                    **self._developer_arm_text()}, pack

        src = prev or self._repair_source(nid)
        try:
            out = self._llm("developer", self._round_key(nid, "developer"), build, workdir=wt, node_id=nid,
                            before_call=None if resume else (lambda: self.ws.reset(nid, base, files_from=src)))
        except GitError as e:
            self._set_status(nid, "failed", cause="workspace", reason=str(e))
            return
        if out.waiting:
            return
        if out.status == "gave_up" and prev:
            self._keep_reviewed(nid, prev, f"{notes[-1]} (the review round's developer session gave up)")
            return
        if out.status == "gave_up":
            self._set_status(nid, "failed", cause="developer", reason=f"developer gave up: {out.error}")
            self._repair(nid, "the developer session", f"it gave up ({str(out.error)[:200]}).")
            return
        if out.high or n["status"] in TERMINAL:
            return
        s = out.result.structured or {}
        if s.get("status") != "implemented" or s.get("smoke_test") != "passed":
            reason = (f"status {s.get('status')}, smoke test {s.get('smoke_test')}: "
                      f"{str(s.get('notes', ''))[:300]}")
            if prev:   # a review round never leaves the node worse than its last implementation that passed
                self._keep_reviewed(nid, prev, f"{notes[-1]} (not fixed: {reason})")
                return
            self._set_status(nid, "failed", cause="developer_blocked", reason=reason)
            self._repair(nid, "the developer", f"it could not finish ({reason}).")
            return
        title = " ".join(str(s.get("commit_message") or (n.get("proposal") or {}).get("title", "")).split())[:200]
        try:
            sha = self.ws.commit_node(nid, base, f"{nid}: {title or 'candidate'}", date=n["created_ts"])
        except GitError as e:
            self._set_status(nid, "failed", cause="workspace", reason=str(e))
            return
        if prev and self.ws.tree(sha) == self.ws.tree(prev):
            self._keep_reviewed(nid, prev, f"{notes[-1]} (left unchanged: {str(s.get('notes', ''))[:200]})")
            return
        if sha == base or (src and not prev and self.ws.tree(sha) == self.ws.tree(src)):
            self._set_status(nid, "failed", cause="no_change", reason="the developer left no change in the workspace")
            if not self._settle_source(nid, "idea", f"its repair {nid} found nothing to change in the code: "
                                                    f"{str(s.get('notes', ''))[:300]}"):
                self._repair(nid, "the developer", "it left no change in the workspace.")
            return
        extra, bad = self._valid_checkpoints(s.get("checkpoints"))
        merged = list(dict.fromkeys(list(n.get("checkpoints") or []) + extra))
        if merged != list(n.get("checkpoints") or []):
            self.run.emit("node_field", {"node_id": nid, "field": "checkpoints", "value": merged})
        if bad:
            self._note("checkpoints_rejected", node_id=nid, nodes=bad,
                       msg="not reusable: unknown node or no completed, scored training job")
        self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": sha})
        self.run.emit("node_field", {"node_id": nid, "field": "workspace_ref",
                                     "value": {"branch": self.ws.branch(nid), "base": base,
                                               "path": str(self.ws.worktree_path(nid))}})
        self._set_status(nid, "implemented", reason=title)

    DEVELOPER_TUNING = (' and declare the settings worth\n'
                       '  tuning in `hp_space.yaml` as `<dotted.key>: {type: float|int|choice, low, high, log?, choices?, '
                       'stage?}` (use\n  `stage: inference` for decision thresholds and post-processing settings). The '
                       'tuning loop changes only those keys.')

    def _developer_arm_text(self) -> dict:
        """The developer's arm-specific lines: the tuning loop and curve-based early stopping exist only in ours (the
        baseline arm has neither, so its developer is not asked for an ``hp_space.yaml``)."""
        if self.ours:
            return {"tuning": self.DEVELOPER_TUNING,   # (the plain-manager policy has no early stopping)
                    "curve_use": "used only to decide early stopping" if "early_stop" in self.policy
                    else "used only as a record of its progress"}
        return {"tuning": ".", "curve_use": "shown to the research agent as the run's progress"}

    def _review_rules(self) -> str:
        p = self.phase_spec()
        # boosters wait for a later stage only where the policy has a stage ladder; an arm without one (the baseline:
        # a single "main" phase) may use them throughout (dowser-A0: every booster was rejected for the whole run)
        ladder = bool(self.policy.get("phases"))
        boosters = ("yes" if p.get("boosters_allowed") else "no") if ladder else "yes"
        lines = ["- Evaluation labels are hidden and may never be accessed. Evaluation images (the selection and "
                 "reported splits) may only be read to predict their own outputs, each image on its own: no training or "
                 "statistics across them, and nothing fitted to one image's content, in the candidate's code. The search's own use of the "
                 "evaluator's scores on the selection split (ranking, abort and family-closure rules, tuning by trial "
                 "scores, the final pick) is the selection protocol and is allowed.",
                 f"- Training labels: only those allowed by the task protocol. "
                 f"{str(self.task.spec.get('data_rules', '')).strip()}".rstrip(),
                 (f"- Inference-cost cap in this phase: {self.limits.cap_explore:g} x the human reference "
                  f"(final: {self.limits.cap_final:g} x)." if ladder else
                  f"- Inference-cost cap: {self.limits.cap_explore:g} x the human reference for an experiment; the "
                  f"final must be within {self.limits.cap_final:g} x."),
                 f"- Boosters (TTA, ensembling, post-processing) allowed now: {boosters}.",
                 "- Training (framework rule): training stops on a criterion the code declares (a tolerance, a "
                 "plateau, or a fixed number of passes the parent or the proposal uses), and the code reports it "
                 f"honestly in $RSI_OUTPUTS/{TRAIN_REPORT}. Request a repair when results cut short by a clock are "
                 "presented as finished, or when a step that missed its own criterion is accepted or reported as "
                 "converged. A time limit used only as a safety cap that marks the result as not converged is fine; "
                 "a missing report is noted, not a reason for a repair; code that trains nothing reports it so."]
        return "\n".join(lines)

    def _prechecked(self, nid: str) -> bool:
        """The check has an outcome (a self-imposed rate-limit wait before any model call is not one)."""
        att = self._attempts(ids.activity_key(nid, "prechecker"))
        return bool(att) and (att[-1][1] == "completed" or (att[-1][1] == "failed" and
                                                             not str(att[-1][2] or "").startswith(UNCOUNTED_ERRORS)))

    def _precheck(self, nid: str) -> bool:
        """A cheap rule check of the proposal text before a developer session is spent on it (no tools, no code).
        Returns True when the proposal may go on. A failed or skipped check lets it through: the code review after
        implementation still applies."""
        n = self.state["nodes"][nid]
        if self.node_busy(nid):
            return False

        def build():
            return {"rules": self._review_rules(), "proposal": self._proposal_text(nid)}, None

        out = self._llm("prechecker", ids.activity_key(nid, "prechecker"), build, workdir=self.ws.root, node_id=nid)
        if out.waiting:
            return False
        if n["status"] in TERMINAL:
            return False
        if not out.ok or out.high:
            return True
        s = out.result.structured or {}
        if s.get("decision") == "reject":
            self._set_status(nid, "invalid", cause="precheck", reason=str(s.get("reason", ""))[:300])
            return False
        return True

    def _review(self, nid: str) -> None:
        n = self.state["nodes"][nid]
        if self.node_busy(nid):
            return
        try:
            wt = self.workdir(nid)
        except GitError as e:
            self._set_status(nid, "failed", cause="workspace", reason=str(e))
            return

        def build():
            ref = n.get("workspace_ref") or {}
            diff = self.ws.diff(ref.get("base") or self.base_commit(nid), n["commit"],
                                max_chars=int(self.opts["diff_max_chars"]))
            return {"rules": self._review_rules(), "proposal": self._proposal_text(nid), "diff": diff}, None

        out = self._llm("reviewer", self._round_key(nid, "reviewer"), build, workdir=wt, node_id=nid)
        if out.waiting:
            return
        if out.status == "gave_up" and n.get("review_notes"):
            self._keep_reviewed(nid, None, f"{n['review_notes'][-1]} (the review round's reviewer was unavailable)")
            return
        if out.status == "gave_up":
            self._set_status(nid, "failed", cause="review_error", reason=f"reviewer gave up: {out.error}")
            return
        if out.high or n["status"] in TERMINAL:
            return
        s = out.result.structured or {}
        reason = str(s.get("reason", ""))[:300]
        if n.get("review_concern"):
            return
        if s.get("decision") == "repair" and self.ours and self.manager_on:
            notes = list(n.get("review_notes") or [])
            if len(notes) < self.REVIEW_ROUNDS:   # back to the developer, same node, same code
                self.run.emit("node_field", {"node_id": nid, "field": "review_notes", "value": notes + [reason]})
                self._set_status(nid, "implementing", cause="review_feedback", reason=reason)
            else:
                self._keep_reviewed(nid, None, reason)
        elif s.get("decision") == "repair":
            self._set_status(nid, "invalid", cause="review_repair", reason=reason)
        elif s.get("decision") != "approve":
            self._set_status(nid, "invalid", cause="review", reason=reason)

    def _keep_reviewed(self, nid: str, commit: str | None, concern: str) -> None:
        """Only a data-rule breach stops a candidate: an implementation concern the review rounds did not resolve is
        recorded and the candidate runs (its last implementation that passed its smoke test). The concern is listed
        as not valid evidence in the dossier and a negative result is audited with it (dowser-A2m3b: a strict review
        and a single repair ended a LoRA test whose abort rule needed a result that did not exist yet)."""
        if commit:
            self.ws.reset(nid, commit)
            self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": commit})
        self.run.emit("node_field", {"node_id": nid, "field": "review_concern", "value": concern[:600]})
        self._set_status(nid, "implemented", cause="review_concern", reason=concern[:300])

    # == dev-phase entry points (used by the CLI; same events as the automated roles) ================================
    def record_implementation(self, nid: str, sha: str) -> str:
        n = self.state["nodes"].get(nid)
        if n is None:
            raise KeyError(f"unknown node {nid}")
        if n["status"] not in ("proposed", "implementing"):
            raise ValueError(f"node {nid} is {n['status']}; only proposed/implementing nodes can be implemented")
        if not self.ws.has_commit(sha):
            raise ValueError(f"commit {sha} not found in {self.ws.root}")
        full = self.ws.resolve(sha)
        base = self.base_commit(nid)
        self.run.emit("node_field", {"node_id": nid, "field": "commit", "value": full})
        self.run.emit("node_field", {"node_id": nid, "field": "workspace_ref",
                                     "value": {"branch": self.ws.branch(nid), "base": base,
                                               "path": str(self.ws.worktree_path(nid))}})
        self._set_status(nid, "implemented", reason="implemented in the dev phase")
        return full
