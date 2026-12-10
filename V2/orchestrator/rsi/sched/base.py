"""Scheduler interfaces: JobSpec, JobState, the Backend ABC and the job-script renderer.

Contract shared by all backends (see ARCHITECTURE.md §4):

* ``submit`` returns a backend job id and gives the cluster job a name that embeds the job key
  (``ids.job_name(run_id, spec.key)``) so ``reconcile`` can find it again after an orchestrator crash.
* ``poll`` never raises on transient cluster errors. It returns states only for the job ids it has information about;
  a job missing from the result means "no new information" (the caller keeps the previous state). ``LOST`` is
  returned only after the job was repeatedly absent from every source of truth.
* ``reconcile`` is the resume path. Because the caller may resubmit when nothing is found, it must be authoritative:
  when it cannot answer (cluster unreachable) it raises :class:`TransientBackendError` instead of returning ``{}``.
"""
from __future__ import annotations

import abc
import shlex
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

GPU_KINDS = ("a100", "any", "large", "none", "v100", "gh200")   # v100/gh200: GPUs pinned by label (cost jobs)
PURPOSES = ("train", "dryrun", "cost", "costcal", "eval", "smoke")
ACTIVE_STATES = ("PENDING", "RUNNING")
SANDBOX_KEYS = ("hidden", "visible", "writable", "network", "required", "engines", "keep_env")


class SchedError(RuntimeError):
    """Base class for scheduler errors."""


class TransientBackendError(SchedError):
    """The backend cannot answer right now (cluster unreachable). Retry later; never treat as 'not found'."""


class SubmitError(SchedError):
    """A submission failed (after the backend's own retries and duplicate checks)."""


@dataclass
class JobSpec:
    key: str                      # idempotency key of the job (unique within a run)
    node_id: str | None           # experiment node the job belongs to (None for service jobs)
    command: str                  # bash script text, run inside ``workdir``
    workdir: str
    outputs_dir: str              # job writes metrics.jsonl / result.json here
    gpu: str = "any"              # "a100" | "any" | "large" | "none" | a pinned label ("v100", "gh200")
    cpus: int = 4
    mem_gb: int = 28
    time_limit_min: int = 120
    purpose: str = "train"        # "train" | "dryrun" | "cost" | "costcal" (cost meter on alternate hardware) | "eval"
    #                               | "smoke" (a developer session's smoke test)
    seed: int | None = None       # optional; recorded in job_submitted
    # Untrusted phase: when set, render_script runs this bash text FIRST, inside the OS sandbox
    # (rsi.supervise.sandbox), and ``command`` afterwards as the trusted phase (evaluator) outside it.
    candidate_command: str | None = None
    # Sandbox options for candidate_command (JSON-serialisable): hidden / visible / writable (extra; outputs_dir and
    # workdir are always writable) path lists, network (default False), required (default True), engines, keep_env.
    sandbox: dict[str, Any] | None = None
    # backends this job must not go to (e.g. after it failed there for an environment reason)
    avoid_backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("JobSpec.key must be non-empty")
        if self.gpu not in GPU_KINDS:
            raise ValueError(f"JobSpec.gpu must be one of {GPU_KINDS}, got {self.gpu!r}")
        if self.purpose not in PURPOSES:
            raise ValueError(f"JobSpec.purpose must be one of {PURPOSES}, got {self.purpose!r}")
        if int(self.time_limit_min) <= 0 or int(self.cpus) <= 0 or int(self.mem_gb) <= 0:
            raise ValueError("JobSpec time_limit_min, cpus and mem_gb must be positive")
        if self.sandbox is not None:
            unknown = set(self.sandbox) - set(SANDBOX_KEYS)
            if unknown:
                raise ValueError(f"JobSpec.sandbox has unknown keys {sorted(unknown)}")

    @property
    def n_gpu(self) -> int:
        return 0 if self.gpu == "none" else 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JobState:
    key: str
    backend: str
    job_id: str
    state: str                    # PENDING | RUNNING | COMPLETED | FAILED | CANCELLED | TIMEOUT | LOST
    gpu_type: str | None = None
    start_ts: float | None = None
    end_ts: float | None = None
    exit_code: int | None = None
    info: dict[str, Any] = field(default_factory=dict)  # backend diagnostics (not stored in State)

    @property
    def terminal(self) -> bool:
        return self.state not in ACTIVE_STATES


@dataclass
class Availability:
    """What a backend can offer a job right now (``Backend.availability``), used by the pool to choose where to run.

    ``free``: GPU label -> GPUs on which a job like the spec could start now (idle GPUs on usable nodes, limited by
    idle CPUs / free memory). ``backlog``: GPU label -> other users' pending jobs competing for those GPUs.
    ``queued``: our own GPU jobs still pending on this backend (they will take the next free GPUs first).
    ``ts``: when the cluster was observed.
    """
    free: dict[str, int]
    backlog: dict[str, int] = field(default_factory=dict)
    queued: int = 0
    ts: float = 0.0
    # our pending jobs per GPU label when the backend knows each job's type (a job waiting for an A100 does not
    # take a free Turing); None: unknown, every pending job counts against every label
    queued_by: dict[str, int] | None = None

    def startable(self, label: str) -> int:
        """GPUs of ``label`` still free after our own pending jobs (assumed to start first) took theirs."""
        if self.queued_by is not None:
            return self.free.get(label, 0) - int(self.queued_by.get(label, 0))
        return self.free.get(label, 0) - self.queued


def choose_label(labels: list[str], avail: "Availability | None", speed: dict[str, float]) -> str:
    """Pick the GPU label for a job among ``labels`` (preference order): the fastest label with a startable GPU;
    otherwise the label with the smallest backlog per free+1 GPU (ties: preference order). No information -> first."""
    if avail is None or not labels:
        return labels[0]
    now = [t for t in labels if avail.startable(t) > 0]
    if now:
        return max(now, key=lambda t: (speed.get(t, 0.0), -labels.index(t)))
    return min(labels, key=lambda t: (avail.backlog.get(t, 0) / (avail.free.get(t, 0) + 1), labels.index(t)))


class Backend(abc.ABC):
    name: str = "backend"
    #: True when outputs live on a remote cluster and must be copied back with ``sync_outputs``.
    remote_outputs: bool = False
    #: GPUs beyond ``max_gpus`` that short smoke jobs (purpose "smoke", minutes long) may use, so that a developer's
    #: smoke test never waits behind hours of training (infrastructure, V2; settable per backend in the run config)
    smoke_extra_gpus: int = 1

    def __init__(self) -> None:
        # job_id -> {"key", "outputs_dir"}: hints used for file-based liveness checks and key lookups.
        self._hints: dict[str, dict[str, Any]] = {}
        # GPU label -> relative speed (the pool sets it from the A100-equivalent factors); used to choose a GPU type.
        self.speed: dict[str, float] = {}

    # -- required interface ------------------------------------------------------------------------------------------
    @abc.abstractmethod
    def capacity(self) -> int:
        """Free GPU slots we may use now (respecting per-user limits). Never raises; 0 when unsure."""

    @abc.abstractmethod
    def submit(self, spec: JobSpec) -> str:
        """Submit and return the backend job id. Raises SubmitError on failure."""

    @abc.abstractmethod
    def poll(self, job_ids: list[str]) -> dict[str, JobState]:
        """States of the given jobs we have information about. Never raises on transient errors."""

    @abc.abstractmethod
    def cancel(self, job_id: str) -> None:
        """Best-effort cancel; the new state is observed by a later poll."""

    @abc.abstractmethod
    def reconcile(self, keys: list[str]) -> dict[str, JobState]:
        """Find jobs by key (resume path). Raises TransientBackendError when it cannot answer."""

    @abc.abstractmethod
    def sync_outputs(self, spec: JobSpec) -> None:
        """Bring outputs_dir up to date on the orchestrator side (no-op for shared filesystems)."""

    # -- optional helpers --------------------------------------------------------------------------------------------
    def accepts(self, spec: JobSpec) -> bool:
        """Whether this backend can run this kind of job at all (hardware/partition)."""
        return True

    def can_run(self, spec: JobSpec) -> bool:
        """Whether the job could be submitted *now* (accepted and capacity available)."""
        if not self.accepts(spec):
            return False
        return spec.gpu == "none" or self.capacity() > 0

    def gpu_labels(self, spec: JobSpec) -> list[str]:
        """GPU labels this backend may put the job on, in preference order ([] when unknown / not applicable)."""
        return []

    def availability(self, spec: JobSpec) -> Availability | None:
        """Free GPUs for a job like ``spec`` now (cached; never raises). None when unknown."""
        return None

    def remember(self, job_id: str, key: str, outputs_dir: str | None, gpu: str | None = None) -> None:
        """Record job_id -> key/outputs_dir/gpu (the pool calls this on resume so polls can use file fallbacks)."""
        self._hints[str(job_id)] = {"key": key, "outputs_dir": outputs_dir, "gpu": gpu}


# -- job script --------------------------------------------------------------------------------------------------------
STARTED_FILE = "_started"
EXIT_CODE_FILE = "_exit_code"
SANDBOX_REPORT_FILE = "_sandbox.json"     # launcher report of the candidate phase (copied by the trusted script)
STAGED_INPUTS_DIR = "_checkpoints"        # models of earlier nodes staged into a job (inputs: never synced back)
_LAUNCHER_MARK = "RSI_SANDBOX_LAUNCHER"

# Best effort: kill whatever the candidate phase left behind in this Slurm job's cgroup (cgroup v2, then v1
# freezer), except this shell; a no-op outside a Slurm job cgroup. The launcher already kills all its descendants; this covers a launcher that was itself killed.
_KILL_LEFTOVERS = r"""_rsi_kill_leftovers() {
  local cg f p
  cg=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)
  f="/sys/fs/cgroup${cg}/cgroup.procs"
  if [ -z "$cg" ] || [ ! -r "$f" ]; then
    cg=$(sed -n 's/^[0-9]*:freezer://p' /proc/self/cgroup 2>/dev/null); f="/sys/fs/cgroup/freezer${cg}/cgroup.procs"
  fi
  # only inside the batch step of this Slurm job (never a login session, an srun step or a shared scope)
  [ -n "${SLURM_JOB_ID:-}" ] && [ -r "$f" ] || return 0
  case "$cg/" in */job_"${SLURM_JOB_ID}"/step_batch/*) ;; *) return 0 ;; esac
  for p in $(cat "$f" 2>/dev/null); do
    [ "$p" = "$$" ] || [ "$p" = "${BASHPID:-$$}" ] || kill -9 "$p" 2>/dev/null || true
  done
}"""


def _launcher_block() -> list[str]:
    from rsi.supervise import sandbox as SB  # local import: keeps rsi.sched importable without rsi.supervise

    src = SB.launcher_source()
    import hashlib

    eof = f"RSI_SANDBOX_LAUNCHER_EOF_{hashlib.sha256(src.encode()).hexdigest()[:8]}"
    return [
        "# ---- sandbox launcher: embedded copy of rsi/supervise/sandbox_launch.py (works without the orchestrator) ----",
        'RSI_SBX_DIR=$(mktemp -d "${TMPDIR:-/tmp}/rsi-sbx.XXXXXXXX")',
        f'export RSI_SBX_DIR {_LAUNCHER_MARK}="$RSI_SBX_DIR/sandbox_launch.py" RSI_SANDBOX_TMP="$RSI_SBX_DIR/tmp"',
        'mkdir -p "$RSI_SANDBOX_TMP" "$RSI_SBX_DIR/trusted"',
        f"cat > \"${_LAUNCHER_MARK}\" <<'{eof}'",
        src.rstrip("\n"),
        eof,
    ]


def render_script(spec: JobSpec, run_id: str, *, preamble: str = "", header: str = "",
                  sandbox_hidden: Iterable[str] = ()) -> str:
    """Wrap ``spec.command`` in a bash job script.

    The script runs with ``set -euo pipefail`` in ``spec.workdir`` and leaves two marker files in ``outputs_dir``:
    ``_started`` (epoch seconds, host, Slurm job id) and ``_exit_code`` (written by an EXIT trap, also on SIGTERM from
    ``scancel``/time limit), so job liveness and exit status can be confirmed from files when sacct is unavailable.
    ``preamble`` (e.g. ``source env.sh``) runs with ``set +u`` because activation scripts often use unset variables.

    Two-phase jobs (preferred for candidate code): with ``spec.candidate_command`` set, the script first runs it
    inside the OS sandbox (``rsi.supervise.sandbox.wrap_command``; writable: ``$RSI_OUTPUTS_DIR``, ``$RSI_WORKDIR``,
    a private TMPDIR and ``spec.sandbox["writable"]``; hidden: ``spec.sandbox["hidden"]`` + ``sandbox_hidden`` (the
    backend's cluster-specific secrets) + the launcher defaults; GPU devices iff ``spec.gpu != "none"``; network off
    unless ``spec.sandbox["network"]``), copies the launcher report to ``outputs_dir/_sandbox.json``, kills
    leftovers, and on success runs ``spec.command`` (the trusted phase, e.g. the evaluator) OUTSIDE the sandbox, in a
    clean scratch directory (not the candidate's workdir, which the candidate could have seeded with modules).
    The launcher is embedded in the script, so this works on clusters without the orchestrator.
    A ``spec.command`` that itself contains ``wrap_command`` output (it references ``$RSI_SANDBOX_LAUNCHER``) also
    gets the embedded launcher; that form must use ``$RSI_OUTPUTS_DIR`` / ``$RSI_WORKDIR`` rather than absolute
    paths to stay portable to other clusters. In both forms ``sandbox_hidden`` reaches the launcher through
    ``RSI_SANDBOX_HIDDEN``.
    """
    q = shlex.quote
    out, wd = spec.outputs_dir, spec.workdir
    two_phase = spec.candidate_command is not None
    needs_launcher = two_phase or _LAUNCHER_MARK in (spec.command or "")
    lines = [
        "#!/bin/bash",
        f"# RSI job script: run={run_id} key={spec.key} purpose={spec.purpose}",
    ]
    if header:
        lines += [header.rstrip("\n")]
    lines += [
        "set -euo pipefail",
        f"export RSI_RUN_ID={q(run_id)}",
        f"export RSI_JOB_KEY={q(spec.key)}",
        f"export RSI_NODE_ID={q(spec.node_id or '')}",
        f"export RSI_OUTPUTS_DIR={q(out)}",
        f"export RSI_WORKDIR={q(wd)}",
        'mkdir -p "$RSI_OUTPUTS_DIR"',
        f'rm -f "$RSI_OUTPUTS_DIR/{EXIT_CODE_FILE}"',
        "_rsi_exit() {",
        "  local rc=$?",
        f'  echo "$rc" > "$RSI_OUTPUTS_DIR/{EXIT_CODE_FILE}.tmp" && '
        f'mv -f "$RSI_OUTPUTS_DIR/{EXIT_CODE_FILE}.tmp" "$RSI_OUTPUTS_DIR/{EXIT_CODE_FILE}" || true',
    ]
    if needs_launcher:
        lines += ['  if [ -n "${RSI_SBX_DIR:-}" ]; then rm -rf "$RSI_SBX_DIR" || true; fi']
    lines += [
        "}",
        "trap _rsi_exit EXIT",
        "trap 'exit 143' TERM",
        "trap 'exit 130' INT",
        f'echo "$(date +%s) $(hostname) ${{SLURM_JOB_ID:-none}}" > "$RSI_OUTPUTS_DIR/{STARTED_FILE}"',
    ]
    if preamble.strip():
        lines += ["set +u", preamble.rstrip("\n"), "set -u"]
    if needs_launcher:
        lines += _launcher_block()
        # Cluster-specific hidden paths for EVERY sandboxed command of this script, including wrap_command output
        # that a caller embedded in spec.command (the launcher reads this variable; ~ and $VARS expand there).
        extra = [str(p) for p in sandbox_hidden if ":" not in str(p)] + ["$RSI_SBX_DIR"]
        lines += [f"export RSI_SANDBOX_HIDDEN={q(':'.join(extra))}"]
    if not two_phase:
        lines += [
            'cd "$RSI_WORKDIR"',
            "# ---- user command ----",
            spec.command.rstrip("\n"),
            "",
        ]
        return "\n".join(lines)

    from rsi.supervise.sandbox import DEFAULT_ENGINES, wrap_command

    sb = dict(spec.sandbox or {})
    hidden = [*(sb.get("hidden") or []), *sandbox_hidden, "$RSI_SBX_DIR"]
    writable = ["$RSI_OUTPUTS_DIR", "$RSI_WORKDIR", *(sb.get("writable") or [])]
    wrapped, _info = wrap_command(spec.candidate_command, hidden=hidden, visible=sb.get("visible") or [],
                                  writable=writable, gpu=spec.gpu != "none", network=bool(sb.get("network", False)),
                                  keep_env=sb.get("keep_env") or (), tmp_dir="$RSI_SANDBOX_TMP",
                                  engines=sb.get("engines") or DEFAULT_ENGINES, required=sb.get("required", True),
                                  report="$RSI_SBX_DIR/report.json", launcher=f"${_LAUNCHER_MARK}")
    lines += [
        _KILL_LEFTOVERS,
        'cd "$RSI_WORKDIR"',
        "# ---- candidate phase (untrusted; OS sandbox) ----",
        "set +e",
        wrapped,
        "rsi_cand_rc=$?",
        "set -e",
        "_rsi_kill_leftovers",
        f'cp -f "$RSI_SBX_DIR/report.json" "$RSI_OUTPUTS_DIR/{SANDBOX_REPORT_FILE}" 2>/dev/null || '
        f'echo \'{{"engine": null, "error": "no launcher report"}}\' > "$RSI_OUTPUTS_DIR/{SANDBOX_REPORT_FILE}"',
        'if [ "$rsi_cand_rc" -ne 0 ]; then echo "rsi: candidate phase failed (exit $rsi_cand_rc)" >&2; '
        'exit "$rsi_cand_rc"; fi',
        "# ---- trusted phase (outside the sandbox, clean cwd) ----",
        'cd "$RSI_SBX_DIR/trusted"',
        (spec.command or "true").rstrip("\n"),
        "",
    ]
    return "\n".join(lines)


def read_marker_files(outputs_dir: str | None) -> dict[str, Any]:
    """Parse ``_started`` / ``_exit_code`` in outputs_dir. Returns {} or {"started_ts", "host", "exit_code"}."""
    import os

    res: dict[str, Any] = {}
    if not outputs_dir:
        return res
    try:
        with open(os.path.join(outputs_dir, STARTED_FILE)) as f:
            parts = f.read().split()
        if parts:
            res["started_ts"] = float(parts[0])
            if len(parts) > 1:
                res["host"] = parts[1]
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(outputs_dir, EXIT_CODE_FILE)) as f:
            res["exit_code"] = int(f.read().strip())
    except (OSError, ValueError):
        pass
    return res
