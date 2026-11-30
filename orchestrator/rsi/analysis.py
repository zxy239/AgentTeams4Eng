"""Post-hoc analysis of a finished (or running) run, from its event log only: the numbers for the paper's results and
discussion, in the same form for every arm and case (``rsi analyze``).

Sections:
* ``process``: GPU-h by purpose / phase / node outcome / node kind, added seeds, retries, the final pick's lineage,
  ideas, LLM calls and API-equivalent cost by role, and the time / GPU-h / LLM cost to reach given reported scores.
* ``curve``: the quality-cost curve of the incumbent (top fidelity, selected on the selection split) with the reported
  score, cumulative GPU-h, LLM cost and wall hours at every change.
* ``decisions``: gates (with the evidence each kill rested on), paces (skips, stops, withdrawn stops), parameter
  edits, Loop C method events, manager revives and node kills.
* ``audits``: re-tests of closed families and the share of audited kills that would have competed (misjudgments).
* ``calibration``: researcher expected vs realised gains (hit rates, rank correlation), manager predictions.
* ``complementarity``: each family's best top-fidelity node against the final pick, item by item.
Only what the log contains is reported; counterfactual branches are not invented (see BENCHMARKS §6).
"""
from __future__ import annotations

import json
import math
import statistics as S
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rsi.core.run import Run
from rsi.evolve import pacer as PC
from rsi.evolve import phases as PH
from rsi.evolve import potential as POT


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 5:
        return None

    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    a, b = rk(xs), rk(ys)
    ma, mb = S.fmean(a), S.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return round(num / den, 3) if den else None


def analyze(run_dir: str | Path, task_spec: dict, *, thresholds: list[float] | None = None,
            sigma: float | None = None) -> dict:
    run = Run(run_dir)
    st = run.state
    ev = list(run.log.iter())
    nodes = st["nodes"]
    t0 = ev[0]["ts"] if ev else 0.0
    seq_ts = {e["seq"]: e["ts"] for e in ev}
    hours = lambda sq: round((seq_ts.get(sq, t0) - t0) / 3600.0, 2)
    top = POT.top_fidelity(task_spec)
    scale = 1.0          # the manager's last sigma_scale (a dataset-level correction of the task sigma)
    for e in ev:
        if e["type"] == "policy_changed":
            v = ((e["data"].get("param_changes") or {}).get("pacer") or {}).get("sigma_scale")
            if isinstance(v, (int, float)):
                scale = float(v)
    sig = sigma or (PH.sigma(st, task_spec)[0] or 1.0) * scale
    metric = (task_spec.get("metric") or {})
    rep_split, name = metric.get("reported_split", "val"), metric.get("name", "score")
    hib = PH.higher_is_better(st)
    sg = PH.sign(st)

    def reported(nid: str) -> float | None:
        by = {s["seed"]: s["value"] for s in nodes[nid]["scores"] if s.get("split") == rep_split
              and s.get("metric") == name}
        return round(S.fmean(by.values()), 4) if by else None

    refunded = {e["data"]["job_key"] for e in ev if e["type"] == "budget_refunded"}   # lost to infrastructure
    charged = [(e["seq"], e["data"]["job_key"], float(e["data"].get("gpu_h_a100eq", 0.0)))
               for e in ev if e["type"] == "budget_charged" and e["data"]["job_key"] not in refunded]
    llm = [e for e in ev if e["type"] == "llm_call"]

    def at(sq: int) -> dict:
        return {"hours": hours(sq), "gpu_h": round(sum(g for s, _, g in charged if s <= sq), 3),
                "llm_usd": round(sum(float(e["data"].get("cost_usd") or 0) for e in llm if e["seq"] <= sq), 2),
                "nodes": sum(1 for e in ev if e["type"] == "node_created" and e["seq"] <= sq)}

    # -- process
    created_seeds = {e["data"]["node_id"]: [int(x) for x in e["data"].get("seeds") or []]
                     for e in ev if e["type"] == "node_created"}
    purpose, extra, retry = defaultdict(float), 0.0, 0.0
    for _, k, g in charged:
        p = k.split(":")
        kind = "dryrun" if "dryrun" in p else "cost" if any(x.startswith("cost") for x in p) else "train"
        purpose[kind] += g
        if kind == "train" and len(p) >= 3 and p[2].startswith("s"):
            if int(p[2][1:]) not in created_seeds.get(p[0], []):
                extra += g
            if len(p) > 3:
                retry += g
    byn = st["ledger"]["gpu_h_a100eq_by_node"]
    by_status, by_kind = defaultdict(float), defaultdict(float)
    for nid, n in nodes.items():
        by_status[n["status"]] += byn.get(nid, 0.0)
        by_kind[n["kind"]] += byn.get(nid, 0.0)
    final = next((e["data"] for e in reversed(ev) if e["type"] == "note" and e["data"].get("kind") == "run_finished"),
                 {})
    final_node = final.get("best_node")
    lineage, stack = set(), [final_node] if final_node else []
    while stack:
        x = stack.pop()
        if x in lineage or x not in nodes:
            continue
        lineage.add(x)
        stack += list(nodes[x].get("parents") or [])
    ideas = [nid for nid, n in nodes.items() if n["kind"] in ("proposal", "composition")
             and not str(n.get("created_by", "")).startswith("human")]
    roles = defaultdict(lambda: {"calls": 0, "usd": 0.0})
    for e in llm:
        r = e["data"]["key"].split(":")[-1].split("#")[0]
        roles[r]["calls"] += 1
        roles[r]["usd"] += float(e["data"].get("cost_usd") or 0)
    total = sum(g for *_, g in charged)
    llm_usd = sum(float(e["data"].get("cost_usd") or 0) for e in llm)

    # -- curve (incumbent at the top fidelity)
    done_seq = {}
    for e in ev:
        if e["type"] == "node_status" and e["data"]["status"] == "done":
            done_seq.setdefault(e["data"]["node_id"], e["seq"])
    curve, best = [], None
    for nid, sq in sorted(done_seq.items(), key=lambda kv: kv[1]):
        if nodes[nid].get("fidelity") != top or nodes[nid]["kind"] in PH.CONTROL_KINDS:
            continue
        m = PH.node_mean(st, nid)
        if m is not None and (best is None or sg * (m - best) > 0):
            best = m
            curve.append({"node": nid, "selection": round(m, 4), "reported": reported(nid), **at(sq)})
    ths = thresholds if thresholds is not None else (
        [float((task_spec.get("human_reference") or {})[name])] if name in (task_spec.get("human_reference") or {})
        else [])
    milestones = {}
    for th in ths:
        hit = next((c for c in curve if c["reported"] is not None and sg * (c["reported"] - th) >= 0), None)
        milestones[f"reported >= {th:g}" if hib else f"reported <= {th:g}"] = hit

    # -- decisions
    gates = st["gate_history"]
    kills = []
    for g in gates:
        if g["decision"] != "kill":
            continue
        fam = g["family"]
        done = [nid for nid, n in nodes.items() if n["family"] == fam and n["kind"] not in PH.CONTROL_KINDS
                and done_seq.get(nid, 1e18) < g["seq"]]
        gains = [x for x in (POT.gain_over_parent(st, nid, sig) for nid in done) if x is not None]
        bg = max(gains) if gains else None
        kills.append({"family": fam, "hours": hours(g["seq"]), "by": g.get("by"), "scored": len(done),
                      "at_top_fidelity": sum(1 for nid in done if nodes[nid].get("fidelity") == top),
                      "best_gain_over_parent_sigma": None if bg is None else round(bg, 2),
                      "class": ("no scored node" if bg is None else "clear loss" if bg < -1 else
                                "tie" if bg <= 1 else "gain > 1 sigma")})
    notes = [e for e in ev if e["type"] == "note"]
    nk = lambda k: [e["data"] for e in notes if e["data"].get("kind") == k]
    paces = [{"hours": hours(p["seq"]), **{k: p.get(k) for k in ("decision", "phase", "next_phase", "skipped",
                                                                  "skip_reason", "evidence", "retracts_stop", "confirms_stop",
                                                                  "final", "by")}}
             for p in st["pace"] if p["decision"] != "stay" or p.get("retracts_stop")]
    revives = [e["data"] for e in ev if e["type"] == "node_status" and e["data"].get("cause") == "revived"]
    mkills = [e["data"] for e in ev if e["type"] == "node_status" and e["data"].get("cause") == "manager"]

    # -- audits
    audits = []
    inc = final_node or (curve[-1]["node"] if curve else None)
    for nid, n in nodes.items():
        if not str(n.get("created_by", "")).startswith("audit:") or n["status"] != "done":
            continue
        pair = PC.paired_gap(st, nid, inc, PC.group_fn(task_spec)) if inc and inc != nid else None
        m, iv = PH.node_mean(st, nid), (PH.node_mean(st, inc) if inc else None)
        gap = sg * (m - iv) / sig if m is not None and iv is not None else None
        competed = (pair is not None and (pair["tie"] or pair["gap"] > 0)) or (pair is None and gap is not None
                                                                                and gap > -1)
        audits.append({"node": nid, "family": n["family"], "audited": (n.get("parents") or [None])[0],
                       "gap_sigma": None if gap is None else round(gap, 2), "would_have_competed": competed,
                       "reported": reported(nid)})
    draws = nk("kill_audit_draw")

    # -- calibration
    pairs = []
    for nid in ideas:
        n = nodes[nid]
        exp = (n.get("proposal") or {}).get("expected_gain_sigma")
        g = POT.gain_over_parent(st, nid, sig) if n["status"] == "done" else None
        if exp is not None and g is not None:
            pairs.append((float(exp), g))
    researcher = None
    if pairs:
        researcher = {"n": len(pairs), "mean_expected": round(S.fmean(p for p, _ in pairs), 3),
                      "median_realised": round(S.median(g for _, g in pairs), 3),
                      "hit_gt0": round(sum(g > 0 for _, g in pairs) / len(pairs), 3),
                      "hit_gt1sigma": round(sum(g > 1 for _, g in pairs) / len(pairs), 3),
                      "spearman": _spearman([p for p, _ in pairs], [g for _, g in pairs])}

    # -- complementarity of every family's best top-fidelity node with the final pick
    comp = []
    if inc:
        for fam, byf in PC.top_by_fidelity(st).items():
            if top in byf and byf[top][0] != inc:
                c = PC.complementarity(st, byf[top][0], inc)
                if c:
                    comp.append({"family": fam, "node": byf[top][0], "oracle_gain": round(c["oracle_gain"], 4),
                                 "better_share": round(c["a_better_share"], 3),
                                 "r": None if c["r"] is None else round(c["r"], 3)})
    return {
        "run_id": st["run"].get("run_id"), "arm": st["run"].get("arm"), "events": len(ev),
        "sigma": sig, "final": final,
        "process": {"gpu_h": round(total, 3), "by_purpose": {k: round(v, 3) for k, v in purpose.items()},
                    "by_node_status": {k: round(v, 3) for k, v in by_status.items()},
                    "by_node_kind": {k: round(v, 3) for k, v in by_kind.items()},
                    "extra_seed_gpu_h": round(extra, 3), "retry_gpu_h": round(retry, 3),
                    "lineage_nodes": len(lineage), "lineage_gpu_h": round(sum(byn.get(x, 0.0) for x in lineage), 3),
                    "ideas": len(ideas), "families": len({n["family"] for n in nodes.values()}),
                    "gpu_h_per_idea": round(total / len(ideas), 3) if ideas else None,
                    "llm_calls": len(llm), "llm_usd": round(llm_usd, 2),
                    "llm_by_role": {r: {"calls": v["calls"], "usd": round(v["usd"], 2)} for r, v in roles.items()},
                    "hours": hours(ev[-1]["seq"]) if ev else 0.0, "milestones": milestones},
        "curve": curve,
        "decisions": {"gates": dict(Counter(g["decision"] for g in gates)), "kills": kills,
                      "kill_classes": dict(Counter(k["class"] for k in kills)), "paces": paces,
                      "param_edits": sum(1 for e in ev if e["type"] == "policy_changed"
                                         and e["data"].get("reason") != "initial policy"),
                      "methods": [{"kind": e["data"]["kind"], **{k: e["data"].get(k) for k in
                                  ("method", "v", "stage", "decision", "loss_new", "loss_old", "n", "card",
                                   "source")},
                                   "hours": hours(e["seq"])} for e in notes if str(e["data"].get("kind",
                                                                                          "")).startswith("method_")],
                      "revives": len(revives), "manager_node_kills": len(mkills),
                      "manager_reports": len(nk("manager_report"))},
        "audits": {"drawn": sum(1 for d in draws if d.get("drawn")), "kills_considered": len(draws),
                   "finished": audits,
                   "misjudgment_share": round(sum(a["would_have_competed"] for a in audits) / len(audits), 3)
                   if audits else None},
        "calibration": {"researcher": researcher, "pacer": PC.calibration(st, sig)},
        "complementarity": sorted(comp, key=lambda c: -c["oracle_gain"]),
    }


def dump(obj: Any, path: str | Path | None) -> str:
    text = json.dumps(obj, indent=1, default=str)
    if path:
        Path(path).write_text(text)
    return text
