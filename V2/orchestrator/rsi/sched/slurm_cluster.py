"""Slurm backend (sbatch / squeue / sacct / scancel through subprocess) for a cluster the orchestrator runs on.

Reliability rules:
* every Slurm command has a timeout and is retried; failures are logged, never raised from ``poll``/``capacity``;
* a job is declared LOST only after it was absent from both squeue and sacct in ``lost_after`` consecutive polls
  spanning at least ``lost_grace_s`` seconds, and only when both queries succeeded (an absent marker file
  ``_exit_code`` is the last check; if it exists we report COMPLETED/FAILED from it instead);
* ``submit`` checks by job name (squeue + sacct) before every retry, so an sbatch that timed out after actually
  submitting never produces a duplicate job;
* ``reconcile`` raises ``TransientBackendError`` when Slurm cannot be queried, so the pool never resubmits blindly.

Site settings are constructor arguments (the run config's ``backends`` entry): the GPU and CPU partitions, optional
QOS by time limit (``gpu_qos`` / ``cpu_qos``: ``[[max_minutes, qos], ...]``, empty: no ``--qos``), the gres requested
for ``gpu="a100"`` (``a100_gres``) and the typed or untyped gres options for ``gpu="any"`` (``any_gres``, in order of
preference). With several options the one used is chosen at submit time from ``availability``: the fastest type
(``self.speed``) with a GPU free now, else the type with the shortest competing queue. ``availability`` reads
``sinfo`` (idle GPUs on usable nodes with enough idle CPUs and memory) and pending jobs of all users, cached for
``avail_ttl_s``. ``gres_type_map`` maps Slurm gres types to the GPU labels of the A100-equivalent factors, and
``node_map`` gives a node's GPU label when the allocation carries no type.

Two-phase jobs (``JobSpec.candidate_command``) run the candidate in the OS sandbox (see ``render_script``);
``sandbox_hidden`` adds site paths to hide from it.
"""
from __future__ import annotations

import getpass
import logging
import os
import subprocess
import time
from typing import Callable, Sequence

from rsi.core import ids

from . import slurm as SL
from .base import (Availability, Backend, JobSpec, JobState, SubmitError, TransientBackendError, choose_label,
                   read_marker_files, render_script)

log = logging.getLogger("rsi.sched.slurm_cluster")

Runner = Callable[[Sequence[str], float], "tuple[int, str, str]"]


def subprocess_runner(cmd: Sequence[str], timeout: float) -> tuple[int, str, str]:
    """Run a command; returns (rc, stdout, stderr). Timeouts and OS errors become rc=-1 with a message."""
    try:
        p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"timeout after {timeout}s"
    except OSError as e:
        return -1, "", f"{type(e).__name__}: {e}"


class SlurmBackend(Backend):
    name = "slurm"
    remote_outputs = False

    def __init__(self, run_id: str, *, name: str = "slurm", max_gpus: int = 4, max_cpu_jobs: int = 4,
                 gpu_partition: str = "gpu", cpu_partition: str = "cpu",
                 gpu_qos: Sequence[Sequence] = (), cpu_qos: Sequence[Sequence] = (), a100_gres: str = "gpu:a100:1",
                 gres_type_map: dict[str, str] | None = None, node_map: dict[str, str] | None = None,
                 preamble: str = "", extra_sbatch_args: Sequence[str] = (), user: str | None = None,
                 runner: Runner | None = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time, cmd_timeout_s: float = 60.0, retries: int = 3,
                 retry_wait_s: float = 5.0, lost_after: int = 3, lost_grace_s: float = 600.0,
                 submit_grace_s: float = 120.0, sacct_window: str = "now-30days", capacity_ttl_s: float = 10.0,
                 any_gres: str | Sequence[str] = ("gpu:1",), avail_ttl_s: float = 60.0,
                 sandbox_hidden: Sequence[str] = (), small_types: Sequence[str] = (),
                 smoke_extra_gpus: int = 1):
        super().__init__()
        self.smoke_extra_gpus = int(smoke_extra_gpus)
        self.small_types = tuple(small_types)   # GPU types excluded for gpu="large" (little memory or slow)
        opts = [any_gres] if isinstance(any_gres, str) else list(any_gres)
        for g in opts:
            if not isinstance(g, str) or not g.startswith("gpu:") or g.count(":") not in (1, 2) or not g.endswith(":1"):
                raise ValueError(f"any_gres entries must be single GPUs, e.g. 'gpu:1' or 'gpu:a100:1', got {g!r}")
        if not opts:
            raise ValueError("any_gres must not be empty")
        self.any_gres_options = opts
        self.any_gres = opts[0]
        self.avail_ttl_s = avail_ttl_s
        self._avail_cache: dict[tuple[int, int], tuple[float, Availability | None]] = {}
        self.sandbox_hidden = list(sandbox_hidden)
        self.run_id = run_id
        self.name = name
        self.max_gpus = max_gpus
        self.max_cpu_jobs = max_cpu_jobs
        self.gpu_partition = gpu_partition
        self.cpu_partition = cpu_partition
        self.gpu_qos = sorted((int(m), str(q)) for m, q in gpu_qos)
        self.cpu_qos = sorted((int(m), str(q)) for m, q in cpu_qos)
        self.a100_gres = a100_gres
        self.gres_type_map = dict(gres_type_map or {})
        self.node_map = dict(node_map or {})
        self.preamble = preamble
        self.extra_sbatch_args = list(extra_sbatch_args)
        self.user = user or os.environ.get("USER") or getpass.getuser()
        self.runner = runner or subprocess_runner
        self.sleep = sleep
        self.clock = clock
        self.cmd_timeout_s = cmd_timeout_s
        self.retries = max(1, retries)
        self.retry_wait_s = retry_wait_s
        self.lost_after = lost_after
        self.lost_grace_s = lost_grace_s
        self.submit_grace_s = submit_grace_s
        self.sacct_window = sacct_window
        self.capacity_ttl_s = capacity_ttl_s
        self._misses: dict[str, tuple[int, float]] = {}   # job_id -> (consecutive misses, first miss ts)
        self._submitted_ts: dict[str, float] = {}
        self._queue_cache: tuple[float, dict[str, SL.SqueueRecord] | None] = (-1e18, None)

    # -- command plumbing --------------------------------------------------------------------------------------------
    def _run(self, cmd: Sequence[str], *, retries: int | None = None) -> tuple[bool, str, str]:
        """Run with retries. Returns (ok, stdout, last_stderr)."""
        err = ""
        n = self.retries if retries is None else max(1, retries)
        for attempt in range(n):
            rc, out, err = self.runner(cmd, self.cmd_timeout_s)
            if rc == 0:
                return True, out, err
            log.warning("%s failed (rc=%s, attempt %d/%d): %s", cmd[0], rc, attempt + 1, n, (err or "").strip()[:300])
            if attempt + 1 < n:
                self.sleep(self.retry_wait_s * (attempt + 1))
        return False, "", err

    def _squeue(self) -> dict[str, SL.SqueueRecord] | None:
        ok, out, _ = self._run(["squeue", "-h", "-u", self.user, "-o", SL.SQUEUE_FORMAT])
        recs = SL.parse_squeue(out) if ok else None
        self._queue_cache = (self.clock(), recs)
        return recs

    def _sacct_ids(self, job_ids: list[str]) -> dict[str, SL.SacctRecord] | None:
        recs: dict[str, SL.SacctRecord] = {}
        for chunk in SL.chunks(job_ids, 200):
            ok, out, _ = self._run(["sacct", "-X", "-n", "-P", "-j", ",".join(chunk), "-o", SL.SACCT_FORMAT])
            if not ok:
                return None
            recs.update(SL.parse_sacct(out))
        return recs

    def _sacct_names(self, names: list[str]) -> dict[str, SL.SacctRecord] | None:
        recs: dict[str, SL.SacctRecord] = {}
        for chunk in SL.chunks(names, 100):
            ok, out, _ = self._run(["sacct", "-X", "-n", "-P", "-u", self.user, "-S", self.sacct_window,
                                    "--name=" + ",".join(chunk), "-o", SL.SACCT_FORMAT])
            if not ok:
                return None
            recs.update(SL.parse_sacct(out))
        return recs

    # -- capacity ----------------------------------------------------------------------------------------------------
    def _queue_view(self) -> dict[str, SL.SqueueRecord] | None:
        ts, recs = self._queue_cache
        if recs is not None and self.clock() - ts < self.capacity_ttl_s:
            return recs
        return self._squeue()

    def capacity(self) -> int:
        recs = self._queue_view()
        if recs is None:
            return 0
        used = sum(r.n_gpu for r in recs.values() if r.state in ("PENDING", "RUNNING"))
        return max(0, self.max_gpus - used)

    def cpu_capacity(self) -> int:
        recs = self._queue_view()
        if recs is None:
            return 0
        used = sum(1 for r in recs.values() if r.state in ("PENDING", "RUNNING") and r.n_gpu == 0
                   and r.partition == self.cpu_partition)
        return max(0, self.max_cpu_jobs - used)

    def can_run(self, spec: JobSpec) -> bool:
        if not self.accepts(spec):
            return False
        if spec.gpu != "none" and spec.purpose == "smoke":
            recs = self._queue_view()
            used = None if recs is None else sum(r.n_gpu for r in recs.values() if r.state in ("PENDING", "RUNNING"))
            return used is not None and used < self.max_gpus + int(self.smoke_extra_gpus)
        return (self.cpu_capacity() if spec.gpu == "none" else self.capacity()) > 0

    # -- availability ------------------------------------------------------------------------------------------------
    def _label(self, gres: str) -> str:
        parts = gres.split(":")
        raw = parts[1] if len(parts) == 3 else "any"   # an untyped gres may land on any GPU type
        return self.gres_type_map.get(raw, raw)

    def gpu_labels(self, spec: JobSpec) -> list[str]:
        if spec.gpu == "none":
            return []
        if spec.gpu == "a100":
            return ["a100"]
        return [self._label(g) for g in self._options(spec)]

    def _options(self, spec: JobSpec) -> list[str]:
        """``any_gres`` options usable for this job (``gpu="large"`` drops the small types)."""
        if spec.gpu == "large":
            return [g for g in self.any_gres_options if self._label(g) not in self.small_types]
        return list(self.any_gres_options)

    def availability(self, spec: JobSpec) -> Availability | None:
        if spec.gpu == "none":
            return None
        ck = (int(spec.cpus), int(spec.mem_gb))
        ts, cached = self._avail_cache.get(ck, (-1e18, None))
        if self.clock() - ts < self.avail_ttl_s:
            return cached
        av = None
        ok, out, _ = self._run(["sinfo", "-h", "-N", "-p", self.gpu_partition, "-O", SL.SINFO_NODE_FORMAT],
                               retries=1)
        recs = self._queue_view()
        if ok and recs is not None:
            type_of = {raw: label for raw, label in self.gres_type_map.items()}
            free = SL.free_gpus(SL.parse_sinfo_nodes(out), partition=self.gpu_partition, type_of=type_of,
                                cpus=int(spec.cpus), mem_gb=float(spec.mem_gb))
            okq, outq, _ = self._run(["squeue", "-h", "-t", "PD", "-p", self.gpu_partition, "-o",
                                      SL.SQUEUE_PENDING_FORMAT], retries=1)
            backlog = {label: n for (part, label), n in
                       SL.parse_pending_backlog(outq if okq else "", type_of=type_of).items()
                       if part == self.gpu_partition}
            pend = [r for r in recs.values() if r.state == "PENDING" and r.n_gpu > 0]
            mine = len(pend)
            by: dict[str, int] | None = {}
            for r in pend:
                raw = SL.gres_type_from_tres(r.tres)
                if raw is None:          # an untyped request could take any type: fall back to the global count
                    by = None
                    break
                lab = self.gres_type_map.get(raw, raw)
                by[lab] = by.get(lab, 0) + r.n_gpu
            # our own pending jobs are also in the all-users backlog
            av = Availability(free=free, backlog=backlog, queued=mine, ts=self.clock(), queued_by=by)
        self._avail_cache[ck] = (self.clock(), av)
        return av

    def choose_gres(self, spec: JobSpec) -> str:
        """Gres for a GPU job: ``a100_gres`` for ``gpu="a100"``, else the best ``any_gres`` option now."""
        if spec.gpu == "a100":
            return self.a100_gres
        options = self._options(spec)
        if not options:
            raise SubmitError(f"{self.name}: no GPU type in any_gres satisfies gpu={spec.gpu}")
        if len(options) == 1:
            return options[0]
        labels = [self._label(g) for g in options]
        try:
            av = self.availability(spec)
        except Exception as e:  # never fail a submission because of the availability probe
            log.warning("availability probe failed: %s", e)
            av = None
        return options[labels.index(choose_label(labels, av, self.speed))]

    def accepts(self, spec: JobSpec) -> bool:
        if spec.gpu not in ("a100", "any", "large", "none"):   # GPUs pinned by a label this cluster does not serve
            return False
        try:
            self.partition_qos(spec)
        except ValueError:
            return False
        return True

    # -- submit ------------------------------------------------------------------------------------------------------
    def partition_qos(self, spec: JobSpec) -> tuple[str, str | None, list[str]]:
        """(partition, qos or None, gres args) for a spec. Raises ValueError if the time limit is not allowed (the
        longest ``gpu_qos`` / ``cpu_qos`` entry bounds it when QOS levels are configured)."""
        t = int(spec.time_limit_min)
        levels = self.cpu_qos if spec.gpu == "none" else self.gpu_qos
        qos = None
        if levels:
            qos = next((q for m, q in levels if t <= m), None)
            if qos is None:
                raise ValueError(f"time limit {t} min exceeds the longest QOS ({levels[-1][0]} min)")
        if spec.gpu == "none":
            return self.cpu_partition, qos, []
        gres = self.a100_gres if spec.gpu == "a100" else self.any_gres
        return self.gpu_partition, qos, [f"--gres={gres}"]

    def sbatch_args(self, spec: JobSpec, script_path: str) -> list[str]:
        part, qos, gres = self.partition_qos(spec)
        if spec.gpu != "none":
            gres = [f"--gres={self.choose_gres(spec)}"]
        return ["sbatch", "--parsable", f"--job-name={ids.job_name(self.run_id, spec.key)}",
                f"--partition={part}", *([f"--qos={qos}"] if qos else []), *gres, "--nodes=1", "--ntasks=1",
                f"--cpus-per-task={int(spec.cpus)}", f"--mem={int(spec.mem_gb)}G",
                f"--time={SL.fmt_time_limit(spec.time_limit_min)}",
                f"--output={os.path.join(spec.outputs_dir, 'slurm-%j.out')}", f"--chdir={spec.workdir}",
                *self.extra_sbatch_args, script_path]

    def write_script(self, spec: JobSpec) -> str:
        os.makedirs(spec.outputs_dir, exist_ok=True)
        path = os.path.join(spec.outputs_dir, "job.sh")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(render_script(spec, self.run_id, preamble=self.preamble, sandbox_hidden=self.sandbox_hidden))
        os.chmod(tmp, 0o755)
        os.replace(tmp, path)
        for stale in ("_started", "_exit_code"):  # markers from an earlier attempt in the same dir
            try:
                os.unlink(os.path.join(spec.outputs_dir, stale))
            except FileNotFoundError:
                pass
        return path

    def _find_by_name(self, key: str) -> JobState | None:
        """Existing job for a key (squeue + sacct). Raises TransientBackendError if Slurm cannot be queried."""
        found = self.reconcile([key])
        return found.get(key)

    def submit(self, spec: JobSpec) -> str:
        args = self.sbatch_args(spec, os.path.join(spec.outputs_dir, "job.sh"))  # validates partition/QOS first
        script = self.write_script(spec)
        assert args[-1] == script
        last_err = ""
        for attempt in range(self.retries):
            if attempt > 0:
                # A previous sbatch may have succeeded despite the error/timeout: look before resubmitting.
                self.sleep(self.retry_wait_s * attempt)
                try:
                    existing = self._find_by_name(spec.key)
                except TransientBackendError as e:
                    raise SubmitError(f"sbatch failed and duplicate check impossible: {e}; last error: {last_err}")
                if existing is not None:
                    log.warning("sbatch for %s had failed but job %s exists; adopting it", spec.key, existing.job_id)
                    return self._record_submit(existing.job_id, spec)
            rc, out, err = self.runner(args, self.cmd_timeout_s)
            jid = SL.parse_submitted_id(out) if rc == 0 else None
            if jid:
                return self._record_submit(jid, spec)
            last_err = f"rc={rc} out={out.strip()[:200]!r} err={err.strip()[:300]!r}"
            log.warning("sbatch failed for %s (attempt %d/%d): %s", spec.key, attempt + 1, self.retries, last_err)
        # Final duplicate check: the last attempt may have gone through.
        try:
            existing = self._find_by_name(spec.key)
        except TransientBackendError:
            existing = None
        if existing is not None:
            return self._record_submit(existing.job_id, spec)
        raise SubmitError(f"sbatch failed for {spec.key}: {last_err}")

    def _record_submit(self, job_id: str, spec: JobSpec) -> str:
        self.remember(job_id, spec.key, spec.outputs_dir, spec.gpu)
        self._submitted_ts[job_id] = self.clock()
        self._queue_cache = (-1e18, None)  # capacity changed
        self._avail_cache.clear()
        return job_id

    # -- poll --------------------------------------------------------------------------------------------------------
    def _gpu_type(self, job_id: str, alloc_tres: str, nodelist: str, partition: str) -> str | None:
        req = self._hints.get(job_id, {}).get("gpu")
        if req is None and partition == self.cpu_partition:
            req = "none"
        return SL.resolve_gpu_type(alloc_tres=alloc_tres, nodelist=nodelist, gres_type_map=self.gres_type_map,
                                   node_map=self.node_map, requested=req)

    def _from_records(self, job_id: str, key: str, sq: SL.SqueueRecord | None,
                      sa: SL.SacctRecord | None) -> JobState | None:
        state = None
        start = end = exit_code = None
        gpu_type = None
        if sa is not None and sa.state is not None:
            state, start, end, exit_code = sa.state, sa.start_ts, sa.end_ts, sa.exit_code
            gpu_type = self._gpu_type(job_id, sa.alloc_tres, sa.nodelist, sa.partition)
            if state not in ("PENDING", "RUNNING"):
                if end is None and start is not None and sa.elapsed_s is not None:
                    end = start + sa.elapsed_s
            else:
                end = None
                exit_code = None
        requeued = (sa is not None and str(sa.raw_state or "").split()[0] in SL.REQUEUE_RAW and sq is not None
                    and sq.state in ("PENDING", "RUNNING"))
        if sq is not None and sq.state is not None and (state is None or state == "PENDING" or requeued):
            # squeue is fresher than the accounting DB for pending/running jobs; a job it still lists is not over
            # even when sacct shows a terminal record of an earlier attempt (Slurm requeued it after NODE_FAIL)
            if state not in (None, "PENDING", "RUNNING"):
                start = end = exit_code = None
            state = sq.state
            start = start or sq.start_ts
            if gpu_type is None:
                gpu_type = self._gpu_type(job_id, sq.tres if ":" in sq.tres and "gpu" in sq.tres else "",
                                          sq.nodelist if sq.state == "RUNNING" else "", sq.partition)
        if state is None:
            return None
        if state == "PENDING":
            gpu_type, start = None, None
        return JobState(key=key, backend=self.name, job_id=job_id, state=state, gpu_type=gpu_type, start_ts=start,
                        end_ts=end, exit_code=exit_code,
                        info={"raw_state": (sa.raw_state if sa else sq.raw_state if sq else None)})

    def poll(self, job_ids: list[str]) -> dict[str, JobState]:
        job_ids = [str(j) for j in job_ids]
        if not job_ids:
            return {}
        sq = self._squeue()
        sa = self._sacct_ids(job_ids)
        now = self.clock()
        out: dict[str, JobState] = {}
        for jid in job_ids:
            key = self._hints.get(jid, {}).get("key") or ""
            js = self._from_records(jid, key, (sq or {}).get(jid), (sa or {}).get(jid))
            if js is not None:
                self._misses.pop(jid, None)
                out[jid] = js
                continue
            if sq is None or sa is None:
                continue  # a query failed: no information, do not count as a miss
            if now - self._submitted_ts.get(jid, -1e18) < self.submit_grace_s:
                continue
            n, first = self._misses.get(jid, (0, now))
            n += 1
            self._misses[jid] = (n, first)
            if n < self.lost_after or now - first < self.lost_grace_s:
                continue
            out[jid] = self._absent_verdict(jid, key, now)
        return out

    def _absent_verdict(self, jid: str, key: str, now: float) -> JobState:
        """Job unknown to both squeue and sacct for long enough: trust the marker files, else LOST."""
        marks = read_marker_files(self._hints.get(jid, {}).get("outputs_dir"))
        started = marks.get("started_ts")
        gpu_type = None
        if started is not None:
            gpu_type = "none" if self._hints.get(jid, {}).get("gpu") == "none" else "unknown"
        if "exit_code" in marks:
            rc = marks["exit_code"]
            # Without sacct we cannot tell TIMEOUT/CANCELLED (both SIGTERM) from a failure: report FAILED.
            return JobState(key, self.name, jid, "COMPLETED" if rc == 0 else "FAILED", gpu_type=gpu_type,
                            start_ts=started, end_ts=now, exit_code=rc, info={"source": "marker_files"})
        log.warning("job %s (%s) absent from squeue and sacct for %d polls: LOST", jid, key, self.lost_after)
        return JobState(key, self.name, jid, "LOST", gpu_type=gpu_type, start_ts=started,
                        end_ts=now if started is not None else None, info={"source": "absent"})

    # -- cancel / reconcile ------------------------------------------------------------------------------------------
    def cancel(self, job_id: str) -> None:
        ok, _, err = self._run(["scancel", str(job_id)])
        if not ok:
            log.warning("scancel %s failed: %s", job_id, err.strip()[:300])
        self._queue_cache = (-1e18, None)

    def reconcile(self, keys: list[str]) -> dict[str, JobState]:
        if not keys:
            return {}
        names = {ids.job_name(self.run_id, k): k for k in keys}
        sq = self._squeue()
        sa = self._sacct_names(list(names))
        if sq is None or sa is None:
            raise TransientBackendError("squeue/sacct unavailable; cannot reconcile")
        candidates: dict[str, list[tuple[str, SL.SqueueRecord | None, SL.SacctRecord | None]]] = {}
        for jid in set(sq) | set(sa):
            name = sq[jid].name if jid in sq else sa[jid].name
            if name in names:
                candidates.setdefault(names[name], []).append((jid, sq.get(jid), sa.get(jid)))
        out: dict[str, JobState] = {}
        for key, cands in candidates.items():
            states = []
            for jid, q, a in cands:
                js = self._from_records(jid, key, q, a)
                if js is not None:
                    states.append(js)
            if not states:
                continue
            if len(states) > 1:
                log.warning("key %s has %d cluster jobs: %s", key, len(states), [s.job_id for s in states])
            active = [s for s in states if not s.terminal]
            pick = max(active or states, key=lambda s: int(s.job_id.split("_")[0]))
            pick.info["duplicates"] = sorted(s.job_id for s in states if s.job_id != pick.job_id)
            out[key] = pick
            self._hints.setdefault(pick.job_id, {"key": key, "outputs_dir": None, "gpu": None})["key"] = key
        return out

    def sync_outputs(self, spec: JobSpec) -> None:
        return None  # shared filesystem
