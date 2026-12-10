"""Branch a run at an event: the new run shares the history up to that point and continues on its own (``rsi fork``).

Use: the fixed-C0 arm of the main case is a branch of the self-evolving-C run at the moment Loop C first adopts a
method of its own (``--at first_adoption``). Until then the two arms are the same process, so the shared prefix is
paid once (GPU-h and LLM tokens) and both arms start from identical evidence (common random numbers for the part
that matters: what each control method does with the same situation).

What is copied: the events up to the fork point (``run_started`` re-labelled with the new run id, config sha and a
``forked_from`` record), the artifact store (hard links), the workspace repository (worktree registrations dropped;
the fork creates its own worktrees), and the frozen new config. Jobs that had not ended at the fork point are marked
LOST in the fork, so it resubmits its own copies under its own job directory and never touches the source run's jobs
(the cost of those few duplicated jobs is charged to the fork). LLM calls in flight at the fork point are pending
intents and are re-launched by the fork.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from rsi.config import ConfigError, RunConfig, freeze
from rsi.core.state import TERMINAL_JOB_STATES


def fork_point(events: list[dict], at: str | int | None) -> int:
    if at is None or at == "end":
        return events[-1]["seq"]
    if at == "first_adoption":
        # just before the shadow evaluation that adopted it (its "adopted" verdict belongs to the source arm)
        seq = next((e["seq"] for e in events if e["type"] == "note" and e["data"].get("kind") == "method_evaluated"
                    and e["data"].get("decision") == "adopted"), None)
        if seq is None:
            raise ConfigError("the source run has adopted no method of its own: nothing to branch at")
        return seq - 1
    return int(at)


def fork(src_dir: str | Path, cfg: RunConfig, at: str | int | None = "first_adoption") -> dict:
    src = Path(src_dir)
    dst = cfg.run_dir
    if (dst / "events.jsonl").exists():
        raise ConfigError(f"{dst} already holds a run")
    events = [json.loads(line) for line in (src / "events.jsonl").read_text().splitlines() if line.strip()]
    if not events or events[0]["type"] != "run_started":
        raise ConfigError(f"{src} has no run_started event")
    old = events[0]["data"]
    if old.get("arm") != cfg.arm or old.get("task") is None:
        raise ConfigError("a fork keeps the arm and the task of its source")
    seq = fork_point(events, at)
    keep = [e for e in events if e["seq"] <= seq]
    keep[0] = dict(keep[0], data=dict(old, run_id=cfg.run_id, config_sha=cfg.sha(),
                                      forked_from={"run_id": old.get("run_id"), "seq": seq}))
    jobs: dict[str, str] = {}
    for e in keep:
        if e["type"] == "job_submitted":
            jobs[e["data"]["key"]] = "PENDING"
        elif e["type"] == "job_state":
            jobs[e["data"]["key"]] = e["data"]["state"]
    open_jobs = sorted(k for k, s in jobs.items() if s not in TERMINAL_JOB_STATES)
    dst.mkdir(parents=True, exist_ok=True)
    freeze(cfg)
    ts = keep[-1]["ts"]
    # end_ts = the fork point: without it the fork's first charge of a job that was running there counted every hour
    # until the fork was launched (in one forked seepage run, a single job was charged 21.9 A100-eq GPU-h)
    tail = [{"seq": seq + i + 1, "ts": ts, "type": "job_state", "data": {"key": k, "state": "LOST", "end_ts": ts}}
            for i, k in enumerate(open_jobs)]
    tail.append({"seq": seq + len(open_jobs) + 1, "ts": ts, "type": "note",
                 "data": {"kind": "forked", "from_run": old.get("run_id"), "at_seq": seq, "lost_jobs": open_jobs,
                          "shared_jobs": sorted(jobs)}})
    with open(dst / "events.jsonl", "w") as f:
        for e in keep + tail:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    if (src / "artifacts").exists():
        shutil.copytree(src / "artifacts", dst / "artifacts", copy_function=os.link, dirs_exist_ok=True)
    if (src / "workspace").exists():
        shutil.copytree(src / "workspace", dst / "workspace", symlinks=True)
        wt = dst / "workspace" / ".git" / "worktrees"
        if wt.exists():
            shutil.rmtree(wt)
        subprocess.run(["git", "worktree", "prune"], cwd=dst / "workspace", capture_output=True)
    return {"from": str(src), "to": str(dst), "at_seq": seq, "events": len(keep) + len(tail), "lost_jobs": open_jobs}
