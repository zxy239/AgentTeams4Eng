"""Slurm output parsing for the Slurm backend (pure functions, unit-tested on captured outputs)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

# Fields we request from sacct, in order (always with -X -n -P so lines are '|'-separated and untruncated).
SACCT_FIELDS = ("JobID", "JobName", "State", "ExitCode", "Start", "End", "ElapsedRaw", "NodeList", "AllocTRES",
                "Partition")
SACCT_FORMAT = ",".join(SACCT_FIELDS)
# squeue format for one line per job: id|name|state|tres_per_node|nodes|nodelist|start|partition
SQUEUE_FORMAT = "%i|%j|%T|%b|%D|%N|%S|%P"

_STATE_MAP = {
    "PENDING": "PENDING", "REQUEUED": "PENDING", "REQUEUE_HOLD": "PENDING", "REQUEUE_FED": "PENDING",
    "RESV_DEL_HOLD": "PENDING", "SPECIAL_EXIT": "PENDING",
    "RUNNING": "RUNNING", "COMPLETING": "RUNNING", "CONFIGURING": "RUNNING", "SUSPENDED": "RUNNING",
    "STOPPED": "RUNNING", "SIGNALING": "RUNNING", "STAGE_OUT": "RUNNING", "RESIZING": "RUNNING",
    "COMPLETED": "COMPLETED",
    "FAILED": "FAILED", "OUT_OF_MEMORY": "FAILED", "NODE_FAIL": "FAILED", "BOOT_FAIL": "FAILED",
    "PREEMPTED": "FAILED", "REVOKED": "FAILED",
    "CANCELLED": "CANCELLED",
    "TIMEOUT": "TIMEOUT", "DEADLINE": "TIMEOUT",
}
# raw sacct states after which Slurm may requeue the job (it then shows up in squeue again under the same id)
REQUEUE_RAW = ("NODE_FAIL", "PREEMPTED", "REQUEUED", "NF", "PR", "RQ")


def map_state(raw: str) -> str | None:
    """Slurm state string ("CANCELLED by 5174", "RUNNING", "CD") -> our JobState.state, None if unknown."""
    raw = (raw or "").strip().upper()
    if not raw:
        return None
    word = raw.split()[0].rstrip("+")
    short = {"PD": "PENDING", "R": "RUNNING", "CG": "COMPLETING", "CF": "CONFIGURING", "CD": "COMPLETED",
             "F": "FAILED", "CA": "CANCELLED", "TO": "TIMEOUT", "OOM": "OUT_OF_MEMORY", "NF": "NODE_FAIL",
             "S": "SUSPENDED", "PR": "PREEMPTED", "BF": "BOOT_FAIL", "DL": "DEADLINE", "RQ": "REQUEUED"}
    word = short.get(word, word)
    return _STATE_MAP.get(word)


def parse_exit_code(raw: str) -> int | None:
    """sacct ExitCode "rc:signal" -> rc, or 128+signal when killed by a signal with rc 0."""
    m = re.fullmatch(r"\s*(\d+):(\d+)\s*", raw or "")
    if not m:
        return None
    rc, sig = int(m.group(1)), int(m.group(2))
    return rc if rc or not sig else 128 + sig


def parse_time(raw: str) -> float | None:
    """Slurm timestamp "2026-10-29T02:55:30" (cluster local time) -> epoch seconds; None for Unknown/None/empty."""
    raw = (raw or "").strip()
    if not raw or raw in ("Unknown", "None", "N/A", "(null)"):
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        return None


def gres_type_from_tres(tres: str) -> str | None:
    """'...,gres/gpu:ampere=1,gres/gpu=1,...' or 'gres/gpu:1g.10gb:1' -> 'ampere' / '1g.10gb'; None if untyped."""
    for part in re.split(r"[,\s]+", tres or ""):
        m = re.match(r"(?:gres[/:])?gpu:([^:=]+)[:=]\d+$", part)
        if m and not m.group(1).isdigit():
            return m.group(1)
    return None


def gpu_count_from_tres(tres: str, nodes: int = 1) -> int:
    """Count GPUs in a sacct AllocTRES or squeue %b string. 0 when no GPU gres is present."""
    tres = tres or ""
    m = re.search(r"gres/gpu=(\d+)", tres)
    if m:                                   # sacct AllocTRES: untyped job total
        return int(m.group(1))
    per_node = 0
    alloc_style = False
    for part in re.split(r"[,\s]+", tres):
        m = re.fullmatch(r"(?:gres[/:])?gpu(?::([^:=]+))?(?:([:=])(\d+))?", part)
        if not m:
            continue
        typ, sep, n = m.group(1), m.group(2), m.group(3)
        if typ is not None and typ.isdigit() and n is None:   # 'gres/gpu:2' (count without type)
            n = typ
        per_node += int(n) if n is not None else 1
        alloc_style = alloc_style or sep == "="
    # squeue %b is per node; sacct AllocTRES ('=' form) is already a job total.
    return per_node if alloc_style else per_node * max(1, nodes)


def expand_first_node(nodelist: str) -> str | None:
    """'gpu[10-11]' -> 'gpu10'; 'gpu12' -> 'gpu12'; 'None assigned'/'' -> None."""
    s = (nodelist or "").strip()
    if not s or s.startswith("None") or s.startswith("("):
        return None
    m = re.match(r"([A-Za-z_-]+)\[(\d+)", s)
    if m:
        return m.group(1) + m.group(2)
    return s.split(",")[0]


@dataclass
class SacctRecord:
    job_id: str
    name: str
    raw_state: str
    state: str | None
    exit_code: int | None
    start_ts: float | None
    end_ts: float | None
    elapsed_s: int | None
    nodelist: str
    alloc_tres: str
    partition: str


def parse_sacct(text: str) -> dict[str, SacctRecord]:
    """Parse ``sacct -X -n -P -o SACCT_FORMAT`` output. Later lines win (requeued jobs repeat the id)."""
    out: dict[str, SacctRecord] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("RSI_SACCT|"):
            line = line[len("RSI_SACCT|"):]
        parts = line.split("|")
        if len(parts) < len(SACCT_FIELDS) or not re.fullmatch(r"\d+(_\d+)?", parts[0]):
            continue
        jid, name, st, ec, start, end, el, nl, tres, part = parts[:len(SACCT_FIELDS)]
        try:
            elapsed = int(el)
        except ValueError:
            elapsed = None
        out[jid] = SacctRecord(jid, name, st, map_state(st), parse_exit_code(ec), parse_time(start), parse_time(end),
                               elapsed, nl, tres, part)
    return out


@dataclass
class SqueueRecord:
    job_id: str
    name: str
    raw_state: str
    state: str | None
    tres: str
    nodes: int
    nodelist: str
    start_ts: float | None
    partition: str

    @property
    def n_gpu(self) -> int:
        return gpu_count_from_tres(self.tres, self.nodes)


def parse_squeue(text: str) -> dict[str, SqueueRecord]:
    """Parse ``squeue -h -o SQUEUE_FORMAT`` output."""
    out: dict[str, SqueueRecord] = {}
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 8 or not re.fullmatch(r"\d+(_\d+)?", parts[0]):
            continue
        jid, name, st, tres, nodes, nl, start, part = parts[:8]
        try:
            n = int(nodes)
        except ValueError:
            n = 1
        state = map_state(st)
        out[jid] = SqueueRecord(jid, name, st, state, tres, n, nl,
                                parse_time(start) if state == "RUNNING" else None, part)
    return out


def parse_submitted_id(text: str) -> str | None:
    """Job id from sbatch output: 'Submitted batch job 123', or --parsable '123' / '123;cluster'."""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        m = re.search(r"Submitted batch job (\d+)", line) or re.fullmatch(r"(\d+)(?:;\S+)?", line)
        if m:
            return m.group(1)
    return None


def fmt_time_limit(minutes: int) -> str:
    """Minutes -> Slurm D-HH:MM:SS."""
    minutes = int(minutes)
    d, rem = divmod(minutes, 1440)
    h, m = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:00"


def resolve_gpu_type(*, alloc_tres: str = "", nodelist: str = "", gres_type_map: dict[str, str],
                     node_map: dict[str, str], requested: str | None = None) -> str | None:
    """GPU model of a job: typed gres in AllocTRES first, then the node map, else 'unknown'.

    Returns 'none' for CPU jobs (requested == 'none') and None when nothing is allocated yet.
    """
    if requested == "none":
        return "none"
    typ = gres_type_from_tres(alloc_tres)
    if typ is not None:
        return gres_type_map.get(typ, gres_type_map.get(typ.lower(), f"unknown:{typ}"))
    node = expand_first_node(nodelist)
    if node is None:
        return None
    return node_map.get(node, "unknown")


def now() -> float:
    return time.time()


def chunks(items: Iterable[str], n: int) -> list[list[str]]:
    items = list(items)
    return [items[i:i + n] for i in range(0, len(items), n)]


# -- free GPUs (sinfo per node) ----------------------------------------------------------------------------------------
# ``sinfo -h -N -O SINFO_NODE_FORMAT``: one '|'-separated, untruncated line per (node, partition).
SINFO_NODE_FIELDS = ("NodeList", "StateCompact", "Gres", "GresUsed", "CPUsState", "AllocMem", "Memory", "Partition")
SINFO_NODE_FORMAT = ",".join(f"{f}:|" for f in SINFO_NODE_FIELDS[:-1]) + f",{SINFO_NODE_FIELDS[-1]}:"
# ``squeue -h -t PD -o SQUEUE_PENDING_FORMAT``: partition|tres_per_node|reason of every pending job (all users).
SQUEUE_PENDING_FORMAT = "%P|%b|%r"
# Pending jobs that compete for the next free GPU (not those blocked by a dependency, a limit or a permission).
COMPETING_REASONS = frozenset({"Resources", "Priority"})
# Node states that can start a job now; anything else (drain, down, maint, reserved, flagged with *~#!%$@^-) cannot.
USABLE_NODE_STATES = frozenset({"idle", "mix", "mixed", "alloc", "allocated"})
_GRES_ITEM = re.compile(r"(?:^|,)gpu(?::([A-Za-z0-9_.+-]+))?:(\d+)")


def parse_gres(gres: str) -> dict[str, int]:
    """'gpu:ampere:3(IDX:0,2,5),gpu:1g.10gb:3(IDX:6-7,11)' -> {'ampere': 3, '1g.10gb': 3}; untyped 'gpu:4' ->
    {'': 4}. Socket/index annotations in parentheses are ignored."""
    out: dict[str, int] = {}
    for typ, n in _GRES_ITEM.findall(re.sub(r"\([^)]*\)", "", gres or "")):
        out[typ] = out.get(typ, 0) + int(n)
    return out


@dataclass
class NodeGPUs:
    node: str
    state: str
    partition: str
    total: dict[str, int]           # raw gres type -> GPUs on the node
    used: dict[str, int]            # raw gres type -> GPUs allocated
    cpus_idle: int | None
    mem_free_mb: int | None

    @property
    def usable(self) -> bool:
        return self.state in USABLE_NODE_STATES

    def free(self, typ: str) -> int:
        return max(0, self.total.get(typ, 0) - self.used.get(typ, 0))


def _int(s: str) -> int | None:
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def parse_sinfo_nodes(text: str) -> list[NodeGPUs]:
    """Parse ``sinfo -h -N -O SINFO_NODE_FORMAT`` output (malformed lines are skipped)."""
    out = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < len(SINFO_NODE_FIELDS) or not parts[0]:
            continue
        node, state, gres, used, cpus, alloc_mem, mem, part = parts[:8]
        cs = cpus.split("/")
        idle = _int(cs[1]) if len(cs) == 4 else None
        am, m = _int(alloc_mem), _int(mem)
        out.append(NodeGPUs(node, state.lower(), part.rstrip("*"), parse_gres(gres), parse_gres(used), idle,
                            m - am if am is not None and m is not None else None))
    return out


def free_gpus(nodes: Iterable[NodeGPUs], *, partition: str, type_of: dict[str, str], cpus: int = 0,
              mem_gb: float = 0) -> dict[str, int]:
    """GPU label -> number of single-GPU jobs needing ``cpus`` cores and ``mem_gb`` GB that could start right now
    in ``partition``. ``type_of`` maps raw gres types to labels; types it does not map are ignored. A node whose
    idle CPUs or free memory are unknown is not limited by them."""
    out: dict[str, int] = {}
    for n in nodes:
        if n.partition != partition or not n.usable:
            continue
        cap = None
        if cpus > 0 and n.cpus_idle is not None:
            cap = n.cpus_idle // cpus
        if mem_gb > 0 and n.mem_free_mb is not None:
            by_mem = int(n.mem_free_mb // (mem_gb * 1024))
            cap = by_mem if cap is None else min(cap, by_mem)
        for raw in n.total:
            label = type_of.get(raw)
            if label is None:
                continue
            k = n.free(raw) if cap is None else min(n.free(raw), cap)
            out[label] = out.get(label, 0) + k
    return out


def parse_pending_backlog(text: str, *, type_of: dict[str, str], untyped: str | None = None) -> dict[tuple[str, str], int]:
    """(partition, GPU label) -> pending GPU jobs of all users that compete for the next free GPU
    (``COMPETING_REASONS``). Untyped requests count for ``untyped`` (if given)."""
    out: dict[tuple[str, str], int] = {}
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3 or parts[2].strip() not in COMPETING_REASONS:
            continue
        part, tres = parts[0].strip(), parts[1]
        if not re.search(r"gpu", tres):
            continue
        typ = gres_type_from_tres(tres)
        label = type_of.get(typ) if typ is not None else untyped
        if label is None:
            continue
        out[(part, label)] = out.get((part, label), 0) + 1
    return out
