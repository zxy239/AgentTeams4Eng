"""Pure reducer: State = fold(reduce, events).

State is a JSON-serialisable dict so snapshots and equality checks are trivial. The reducer never raises on an
unknown event type (it is counted instead), but it does raise on malformed data of a known type, because that means a
writer bug that must not be silently absorbed.

Event data schemas (the ``data`` field) are documented at each branch below.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

NODE_STATUSES = (
    "proposed", "implementing", "implemented", "dryrun", "ready", "queued", "running",
    "done", "killed", "failed", "invalid",
)
TERMINAL_NODE_STATUSES = ("done", "killed", "failed", "invalid")
JOB_STATES = ("PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "LOST")
TERMINAL_JOB_STATES = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "LOST")
GATE_DECISIONS = ("go", "kill", "hold", "recycle")
GATE_STAGES = ("scout", "develop", "confirm", "closed")
PACE_DECISIONS = ("stay", "advance", "stop")
NODE_FIELDS = ("commit", "config", "card_id", "family", "hypothesis", "fidelity", "seeds", "flags", "parents",
               "proposal", "workspace_ref", "notes", "tags", "audit", "checkpoints", "impl_audit", "repair_of",
               "review_notes", "review_concern", "audit_due", "infra_revives", "diagnostics", "training", "kind")


def empty() -> dict[str, Any]:
    return {
        "last_seq": 0,
        "run": {},
        "phase": None,
        "phase_history": [],
        "nodes": {},
        "jobs": {},
        "intents": {},
        "activities": {},
        "failed_activities": {},
        "ledger": {
            "gpu_h": 0.0, "gpu_h_a100eq": 0.0, "gpu_h_a100eq_by_phase": {}, "gpu_h_a100eq_by_node": {},
            "llm": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read": 0, "cache_write": 0,
                    "cost_usd": 0.0, "by_role": {}, "by_backend": {}},
            "api_usd": 0.0,
        },
        "memory": {"card": {}, "rule": {}, "family": {}, "notebook": {}, "notes": {}},
        "policy": {"version": None, "slot_commit": None, "history": []},
        "budget": {},
        "audit": [],
        "interventions": [],
        "metric_offsets": {},
        "gates": {},          # family -> latest gate decision (PACER appraisal)
        "gate_history": [],
        "pace": [],           # pacing decisions (stage switches, stay, stop)
        "predictions": [],    # predictions logged for the review (PDCA) calibration
        "cost_calibration": [],   # cost meter runs on alternate hardware of nodes measured on the reference
        "unknown_events": {},
    }


def _req(d: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError(f"event data missing keys {missing}: {d}")


def _node(state: dict, node_id: str) -> dict:
    if node_id not in state["nodes"]:
        raise ValueError(f"unknown node {node_id}")
    return state["nodes"][node_id]


def reduce(state: dict[str, Any], ev: dict[str, Any]) -> dict[str, Any]:
    """Apply one event in place and return the state."""
    t, d, seq = ev["type"], ev["data"], ev["seq"]
    if seq != state["last_seq"] + 1:
        raise ValueError(f"event seq {seq} does not follow {state['last_seq']}")
    state["last_seq"] = seq

    if t == "run_started":
        # {run_id, arm, task, config_sha?, budget{...}?, a100eq_factors{...}?,
        #  primary_metric? ("split/metric"), metric_directions? {"split/metric": "max"|"min"}, memory? {caps...}}
        _req(d, "run_id", "arm", "task")
        state["run"] = dict(d, started_ts=ev["ts"])
        state["budget"] = dict(d.get("budget") or {})

    elif t == "metric_composed":
        # {version, rule, primary_metric, reason?, basis?}  optional metric composer (rsi.evolve.composer): the
        # decision score becomes ``primary_metric`` (higher is better); earlier jobs were re-scored before this event
        _req(d, "version", "rule", "primary_metric")
        run = state["run"]
        run["primary_metric"] = d["primary_metric"]
        run.setdefault("metric_directions", {})[d["primary_metric"]] = "max"
        comp = run.setdefault("composer", {"history": []})
        comp.update(version=d["version"], rule=d["rule"])
        comp["history"].append({"version": d["version"], "seq": seq, "reason": d.get("reason"),
                                "basis": d.get("basis")})

    elif t == "phase_changed":
        # {phase, reason}
        _req(d, "phase")
        state["phase"] = d["phase"]
        state["phase_history"].append({"phase": d["phase"], "seq": seq, "ts": ev["ts"], "reason": d.get("reason")})

    elif t == "node_created":
        # {node_id, parents[], family, kind, hypothesis, fidelity?, config?, created_by}
        _req(d, "node_id", "family", "kind")
        if d["node_id"] in state["nodes"]:
            raise ValueError(f"duplicate node {d['node_id']}")
        state["nodes"][d["node_id"]] = {
            "id": d["node_id"], "parents": list(d.get("parents", [])), "family": d["family"], "kind": d["kind"],
            "hypothesis": d.get("hypothesis", ""), "fidelity": d.get("fidelity"), "config": d.get("config", {}),
            "created_by": d.get("created_by"), "created_seq": seq, "created_ts": ev["ts"], "status": "proposed",
            "status_history": [{"status": "proposed", "seq": seq}], "commit": None, "seeds": d.get("seeds", []),
            "seeds_created": list(d.get("seeds", [])),   # the seeds it was created with (added seeds come later)
            "jobs": [], "metrics": {}, "scores": [], "items": {}, "cost": {}, "tokens": {"input": 0, "output": 0, "cost_usd": 0.0},
            "flags": [], "card_id": None, "tags": list(d.get("tags", [])), "stop_cause": None,
        }

    elif t == "node_status":
        # {node_id, status, reason?, cause?}  cause: structured reason, e.g. "early_stop", "budget", "audit", "user"
        _req(d, "node_id", "status")
        if d["status"] not in NODE_STATUSES:
            raise ValueError(f"bad node status {d['status']}")
        n = _node(state, d["node_id"])
        n["status"] = d["status"]
        n["status_history"].append({"status": d["status"], "seq": seq, "reason": d.get("reason"),
                                    "cause": d.get("cause")})
        if d["status"] in ("killed", "failed", "invalid"):
            n["stop_cause"] = d.get("cause")

    elif t == "node_field":
        # {node_id, field, value}
        _req(d, "node_id", "field", "value")
        if d["field"] not in NODE_FIELDS:
            raise ValueError(f"node field {d['field']} is not settable")
        _node(state, d["node_id"])[d["field"]] = copy.deepcopy(d["value"])

    elif t == "intent":
        # {key, kind, info?}
        _req(d, "key", "kind")
        state["intents"][d["key"]] = {"kind": d["kind"], "seq": seq, "info": d.get("info")}

    elif t == "activity_completed":
        # {key, kind, result? | artifact?}
        _req(d, "key", "kind")
        state["activities"][d["key"]] = {"kind": d["kind"], "seq": seq, "result": d.get("result"),
                                         "artifact": d.get("artifact")}
        state["intents"].pop(d["key"], None)

    elif t == "activity_failed":
        # {key, kind, error}
        _req(d, "key", "kind", "error")
        state["failed_activities"][d["key"]] = {"kind": d["kind"], "seq": seq, "error": d["error"]}
        state["intents"].pop(d["key"], None)

    elif t == "job_submitted":
        # {key, node_id?, backend, job_id, gpu, purpose, seed?, outputs_dir}
        _req(d, "key", "backend", "job_id", "purpose")
        state["jobs"][d["key"]] = {
            "key": d["key"], "node_id": d.get("node_id"), "backend": d["backend"], "job_id": d["job_id"],
            "gpu": d.get("gpu"), "purpose": d["purpose"], "seed": d.get("seed"), "outputs_dir": d.get("outputs_dir"),
            "state": "PENDING", "submitted_ts": ev["ts"], "start_ts": None, "end_ts": None, "gpu_type": None,
            "exit_code": None, "charged": False,
            "backend_key": d["key"],    # the key the backend knows this job by
        }
        if d.get("node_id"):
            _node(state, d["node_id"])["jobs"].append(d["key"])

    elif t == "job_state":
        # {key, state, gpu_type?, start_ts?, end_ts?, exit_code?}
        _req(d, "key", "state")
        if d["state"] not in JOB_STATES:
            raise ValueError(f"bad job state {d['state']}")
        if d["key"] not in state["jobs"]:
            raise ValueError(f"job_state for unknown job {d['key']}")
        j = state["jobs"][d["key"]]
        if j["state"] in TERMINAL_JOB_STATES and d["state"] != j["state"]:
            raise ValueError(f"job {d['key']} cannot leave terminal state {j['state']} for {d['state']}")
        j["state"] = d["state"]
        for k in ("gpu_type", "start_ts", "end_ts", "exit_code"):
            if d.get(k) is not None:
                j[k] = d[k]

    elif t == "job_retry":
        # {key, node_id?, reason}: a human marks a terminal job as an infrastructure failure to be resubmitted
        _req(d, "key")
        if d["key"] not in state["jobs"]:
            raise ValueError(f"job_retry for unknown job {d['key']}")
        state["jobs"][d["key"]]["retry_requested"] = {"seq": seq, "reason": d.get("reason")}

    elif t == "metric":
        # {job_key, node_id?, step, split, metric, value, offset}  (node_id may be None for service/cost jobs)
        _req(d, "job_key", "metric", "value")
        if d.get("node_id") is not None:
            holder = _node(state, d["node_id"])["metrics"]
        else:
            if d["job_key"] not in state["jobs"]:
                raise ValueError(f"metric for unknown job {d['job_key']}")
            holder = state["jobs"][d["job_key"]].setdefault("metrics", {})
            holder = {d["job_key"]: holder}
        series = holder.setdefault(d["job_key"], {}).setdefault(f"{d.get('split', 'val')}/{d['metric']}", [])
        series.append([d.get("step"), d["value"]])
        if d.get("offset") is not None:
            state["metric_offsets"][d["job_key"]] = d["offset"]

    elif t == "score":
        # {node_id, split, metric, value, seed?, job_key?}
        _req(d, "node_id", "split", "metric", "value")
        _node(state, d["node_id"])["scores"].append({k: d.get(k) for k in ("split", "metric", "value", "seed",
                                                                             "job_key")} | {"seq": seq})

    elif t == "item_scores":
        # {node_id, job_key, split, metric, values: {item id: value}, seed?}  per-item values of the selection metric
        # (e.g. per-image mIoU), for the paired image-resampling check; the latest event of a job wins
        _req(d, "node_id", "job_key", "split", "metric", "values")
        _node(state, d["node_id"]).setdefault("items", {})[d["job_key"]] = {
            "split": d["split"], "metric": d["metric"], "seed": d.get("seed"), "values": dict(d["values"]), "seq": seq}

    elif t == "cost_calibration":
        # {node_id, device, infer_s_per_img, reference_s_per_img, reference_device, job_key}
        _req(d, "node_id", "device", "infer_s_per_img", "reference_s_per_img")
        state.setdefault("cost_calibration", []).append(dict(d, seq=seq))

    elif t == "cost_measured":
        # {node_id, infer_s_per_img, peak_mem_gb?, device, job_key?}
        _req(d, "node_id", "infer_s_per_img", "device")
        _node(state, d["node_id"])["cost"] = dict(d, seq=seq)

    elif t == "llm_call":
        # {key, role, backend, input_tokens, output_tokens, cache_read, cache_write, cost_usd, is_error, error_kind?,
        #  context_sha?, output_sha?, node_id?}
        _req(d, "key", "role", "backend")
        L = state["ledger"]["llm"]
        L["calls"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read", "cache_write"):
            L[k] += int(d.get(k, 0) or 0)
        cost = float(d.get("cost_usd", 0.0) or 0.0)
        L["cost_usd"] += cost
        for group, name in (("by_role", d["role"]), ("by_backend", d["backend"])):
            g = L[group].setdefault(name, {"calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                                           "cache_read": 0, "cache_write": 0})
            g["calls"] += 1
            g["cost_usd"] += cost
            for k in ("input_tokens", "output_tokens", "cache_read", "cache_write"):
                g[k] += int(d.get(k, 0) or 0)
        if str(d["backend"]).startswith("api"):   # "api" or a named API backend ("api:official")
            state["ledger"]["api_usd"] += cost
        if d.get("node_id") and d["node_id"] in state["nodes"]:
            tk = state["nodes"][d["node_id"]]["tokens"]
            tk["input"] += int(d.get("input_tokens", 0) or 0)
            tk["output"] += int(d.get("output_tokens", 0) or 0)
            tk["cost_usd"] += cost

    elif t == "memory_written":
        # {kind, id, sha, supersedes?, node_id?, family?}
        _req(d, "kind", "id", "sha")
        if d["kind"] not in state["memory"]:
            raise ValueError(f"bad memory kind {d['kind']}")
        bucket = state["memory"][d["kind"]]
        versions = bucket.setdefault(d["id"], [])
        expected = versions[-1]["sha"] if versions else None
        if d.get("supersedes") != expected:
            raise ValueError(f"memory {d['kind']}/{d['id']}: supersedes {d.get('supersedes')} != latest {expected}")
        versions.append({"sha": d["sha"], "seq": seq, "supersedes": d.get("supersedes"), "node_id": d.get("node_id"),
                         "family": d.get("family")})
        if d["kind"] == "card" and d.get("node_id") in state["nodes"]:
            state["nodes"][d["node_id"]]["card_id"] = d["id"]

    elif t == "policy_changed":
        # {version, slot_commit?, reason}
        _req(d, "version")
        state["policy"]["version"] = d["version"]
        state["policy"]["slot_commit"] = d.get("slot_commit")
        state["policy"]["history"].append({"version": d["version"], "seq": seq, "reason": d.get("reason"),
                                           **({"param_changes": copy.deepcopy(d["param_changes"])}
                                              if d.get("param_changes") else {})})

    elif t == "budget_charged":
        # {job_key, gpu_h, gpu_h_a100eq, gpu_type, phase?}
        _req(d, "job_key", "gpu_h", "gpu_h_a100eq")
        j = state["jobs"].get(d["job_key"])
        if j is None:
            raise ValueError(f"budget_charged for unknown job {d['job_key']}")
        if j["charged"]:
            raise ValueError(f"job {d['job_key']} charged twice")
        j["charged"] = True
        led = state["ledger"]
        led["gpu_h"] += float(d["gpu_h"])
        led["gpu_h_a100eq"] += float(d["gpu_h_a100eq"])
        ph = d.get("phase") or state["phase"] or "none"
        led["gpu_h_a100eq_by_phase"][ph] = led["gpu_h_a100eq_by_phase"].get(ph, 0.0) + float(d["gpu_h_a100eq"])
        nid = j.get("node_id")
        if nid:
            led["gpu_h_a100eq_by_node"][nid] = led["gpu_h_a100eq_by_node"].get(nid, 0.0) + float(d["gpu_h_a100eq"])

    elif t == "budget_refunded":
        # {job_key, gpu_h, gpu_h_a100eq, phase, reason, by}: a charged job's GPU-h taken back because it was lost to an
        # infrastructure failure (the amounts are those of its budget_charged event)
        _req(d, "job_key", "gpu_h", "gpu_h_a100eq", "reason")
        j = state["jobs"].get(d["job_key"])
        if j is None or not j["charged"]:
            raise ValueError(f"budget_refunded for a job that was not charged: {d['job_key']}")
        if j.get("refunded"):
            raise ValueError(f"job {d['job_key']} refunded twice")
        j["refunded"] = {"seq": seq, "reason": d["reason"]}
        led = state["ledger"]
        led["gpu_h"] -= float(d["gpu_h"])
        led["gpu_h_a100eq"] -= float(d["gpu_h_a100eq"])
        led["gpu_h_a100eq_refunded"] = led.get("gpu_h_a100eq_refunded", 0.0) + float(d["gpu_h_a100eq"])
        ph = d.get("phase") or "none"
        led["gpu_h_a100eq_by_phase"][ph] = led["gpu_h_a100eq_by_phase"].get(ph, 0.0) - float(d["gpu_h_a100eq"])
        nid = j.get("node_id")
        if nid:
            led["gpu_h_a100eq_by_node"][nid] = led["gpu_h_a100eq_by_node"].get(nid, 0.0) - float(d["gpu_h_a100eq"])

    elif t == "audit_flag":
        # {key, severity, reason, node_id?}
        _req(d, "key", "severity", "reason")
        state["audit"].append(dict(d, seq=seq))
        if d.get("node_id") in state["nodes"]:
            state["nodes"][d["node_id"]]["flags"].append({"severity": d["severity"], "reason": d["reason"],
                                                         "seq": seq})

    elif t == "intervention":
        # {by, text}
        _req(d, "by", "text")
        state["interventions"].append(dict(d, seq=seq, ts=ev["ts"]))

    elif t == "gate":
        # {family, decision: go|kill|hold|recycle, stage: scout|develop|confirm|closed, reason, by, call_key?}
        _req(d, "family", "decision", "stage")
        if d["decision"] not in GATE_DECISIONS or d["stage"] not in GATE_STAGES:
            raise ValueError(f"bad gate {d['decision']}/{d['stage']}")
        rec = dict(d, seq=seq)
        state["gates"][d["family"]] = rec
        state["gate_history"].append(rec)

    elif t == "pace":
        # {decision: stay|advance|stop, phase, next_phase?, reason, by}
        _req(d, "decision", "phase")
        if d["decision"] not in PACE_DECISIONS:
            raise ValueError(f"bad pace decision {d['decision']}")
        state["pace"].append(dict(d, seq=seq))

    elif t == "prediction":
        # {id, kind, target, value, sd?, unit, by}  -- checked later against the realised outcome
        _req(d, "id", "kind", "target", "value")
        state["predictions"].append(dict(d, seq=seq))

    elif t == "admission":
        # {count, reason, by}: new method families the manager admitted after the first stage (generation-wise supply)
        _req(d, "count")
        state.setdefault("new_family_admissions", []).append(dict(d, seq=seq))

    elif t in ("log_repaired", "note"):
        pass

    else:
        state["unknown_events"][t] = state["unknown_events"].get(t, 0) + 1

    return state


def fold(events: Iterable[dict[str, Any]], state: dict[str, Any] | None = None) -> dict[str, Any]:
    state = empty() if state is None else state
    for ev in events:
        reduce(state, ev)
    return state
