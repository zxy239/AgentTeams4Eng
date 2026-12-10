"""Run configuration and task package loading.

A run is created from a run config (YAML). The resolved config is frozen into ``runs/<id>/run.yaml`` and its sha is
recorded in ``run_started``; a resumed run must use the identical frozen config.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RSI_ROOT = Path(__file__).resolve().parents[2]   # the checkout: framework/, orchestrator/, tasks/, configs/

TRAIN_REPORT = "train_report.json"
# V2 (user 2026-11-30): only a sufficiently trained model shows what its idea can do. Every program trains to
# convergence of a criterion it declares and reports it; the framework reads the report (driver._emit_training) and a
# result whose training did not converge is not evidence about its idea (pacer.valid_evidence).
TRAINING_RULE = (
    "Training (framework rule, every task): train until a convergence criterion that the program declares is met "
    "(a loss or residual plateau, a tolerance, a fixed number of passes shown to suffice). The job time limits above "
    "are safety caps, not the stopping rule: size the method so that it converges well within them, and never present "
    "a result cut short by the clock as a finished one. When training ends (and, ideally, as it goes) write "
    f"$RSI_OUTPUTS/{TRAIN_REPORT}: {{\"converged\": true|false, \"criterion\": \"<what was required>\", "
    "\"achieved\": \"<what was reached>\", \"stopped_by\": \"converged|abort|time_limit|stop_file|error\", "
    "\"iterations\": <int>, \"detail\": \"<one sentence>\"} (a program that trains nothing, e.g. one that only "
    "combines saved models, reports converged true with criterion \"no training\"). A result cut short before "
    "convergence (time limit) is reported as not converged: it is not evidence for or against its idea, and an idea "
    "is not closed on it alone. A clear failure IS evidence and may close the idea: stop early (exit 3, one line "
    "\"ABORT: <reason>\", stopped_by \"abort\") on non-finite values, divergence or a violated constraint or cost "
    "cap, never on a small gap measured before convergence. Declare criteria that can be met: tolerances well above "
    "the round-off of the quantity measured and the conditioning of the problem. An accuracy or acceptance test the "
    "program sets itself (a residual, an equilibrium or plateau check) that is not met is reported, never enforced: "
    "the program records it, marks the result not converged, carries on (a later stage may start from that state) "
    "and writes every output, so the evaluator scores what it reached; exit 3 is only for the clear failures above. "
    "The dry run runs a reduced job (fewer stages, a smaller model or less data) through the full code path and "
    "writes every output and the same report: it checks that the program works, not that it converges.")


class ConfigError(ValueError):
    pass


@dataclass
class Task:
    name: str
    root: Path
    spec: dict[str, Any]

    @property
    def brief(self) -> str:
        """The task's brief plus the framework's training rules: the job time limits the orchestrator enforces and the
        training report every program writes (training sufficiency is the framework's business, not the task's)."""
        fid = ", ".join(f"{k} {int(v['time_limit_min'])} min" for k, v in (self.spec.get("fidelity") or {}).items())
        dry = int((self.spec.get("dryrun") or {}).get("time_limit_min", 15))
        return (self.spec["brief"].strip() + f"\n\nJob time limits (enforced: a job still running at its limit is "
                f"killed and its node fails without a score): training at fidelity {fid}; dry-run {dry} min. They are "
                "wall-clock limits on whichever GPU the job is placed, possibly the slowest type the task allows, so "
                "size every stage and every arm of a job to fit with margin.\n\n" + TRAINING_RULE)

    @property
    def metric(self) -> dict[str, Any]:
        return self.spec["metric"]

    @property
    def hidden_paths(self) -> list[str]:
        return [str(Path(p).expanduser()) for p in self.spec.get("hidden_paths", [])]

    @property
    def human_reference(self) -> dict[str, Any]:
        return self.spec.get("human_reference", {})


TASK_REQUIRED = ("name", "brief", "metric", "data_view", "hidden_paths", "human_reference", "budget", "fidelity",
                 "contract", "seeds")


def load_task(path: str | Path) -> Task:
    path = Path(path)
    spec_file = path / "task.yaml" if path.is_dir() else path
    spec = yaml.safe_load(spec_file.read_text())
    missing = [k for k in TASK_REQUIRED if k not in spec]
    if missing:
        raise ConfigError(f"task spec {spec_file} missing {missing}")
    for k in ("name", "higher_is_better", "reported_split"):
        if k not in spec["metric"]:
            raise ConfigError(f"task metric missing {k}")
    return Task(name=spec["name"], root=spec_file.parent, spec=spec)


@dataclass
class RunConfig:
    run_id: str
    arm: str                      # "ours" | "baseline"
    task_path: str
    framework_root: str = str(RSI_ROOT / "framework")
    runs_root: str = str(RSI_ROOT / "runs")
    poll_s: int = 60
    snapshot_every: int = 200     # events
    backends: dict[str, Any] = field(default_factory=dict)
    llm: dict[str, Any] = field(default_factory=dict)
    a100eq_factors: dict[str, float] = field(default_factory=lambda: {"a100": 1.0})
    budget: dict[str, Any] = field(default_factory=dict)  # overrides of task budget, if any
    with_prior: bool = False      # DOWSER only: start from the human method
    # Driver infrastructure knobs (rsi.evolve.driver.DEFAULT_OPTIONS: llm_workers, llm_sync, ...). Not research
    # policy: excluded from the config sha, so they may change between restarts of a run.
    options: dict[str, Any] = field(default_factory=dict)
    # Research policy differences between arms of one case (deep-merged into the arm's policy file), e.g. the fixed-C0
    # arm: {pacer: {self_modify: false}}. Part of the config sha.
    policy_overrides: dict[str, Any] = field(default_factory=dict)
    # ours only: a policy variant of the framework, ``<framework_root>/<variant>/`` with its own policy.yaml and,
    # where present, its own prompts/<role>.md and rules/initial_rules.md (e.g. "plain": the Loop C ablation with a
    # plain LLM manager). Part of the config sha.
    policy_variant: str | None = None

    @property
    def run_dir(self) -> Path:
        return Path(self.runs_root) / self.run_id

    @property
    def policy_path(self) -> Path:
        root = Path(self.framework_root)
        if self.arm == "baseline":
            return root / "baseline/policy.yaml"
        return root / self.policy_variant / "policy.yaml" if self.policy_variant else root / "policy.yaml"

    @property
    def variant_root(self) -> Path | None:
        """The policy variant's directory (its prompts and rules override the framework's), or None."""
        return Path(self.framework_root) / self.policy_variant if self.policy_variant else None

    def policy(self) -> dict[str, Any]:
        pol = yaml.safe_load(self.policy_path.read_text())

        def merge(a: dict, b: dict) -> dict:
            out = dict(a)
            for k, v in b.items():
                out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
            return out
        return merge(pol, self.policy_overrides or {})

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        if not d["options"]:
            d.pop("options")      # configs written before the field existed stay byte-identical
        if not d["policy_overrides"]:
            d.pop("policy_overrides")
        if not d["policy_variant"]:
            d.pop("policy_variant")   # configs without a variant keep their sha
        return d

    def _fingerprint(self, *, backends: bool = False, accounts: bool = False) -> str:
        d = copy.deepcopy(self.to_dict())
        d.pop("options", None)
        if not backends:
            d.pop("backends", None)
        if not accounts:
            for k in ("fallback", "apis"):
                (d.get("llm") or {}).pop(k, None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def sha(self) -> str:
        """Fingerprint of the research-relevant config. Options, backends (where jobs run) and the LLM accounts that
        serve the calls (llm.fallback, llm.apis) are infrastructure and may change on a restart; GPU-type accounting
        factors and the role models stay in."""
        return self._fingerprint()

    def legacy_shas(self) -> list[str]:
        """Fingerprints of earlier versions (runs started earlier recorded one of them): with backends and accounts,
        then with the accounts only."""
        return [self._fingerprint(backends=True, accounts=True), self._fingerprint(accounts=True)]


def load_run_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if raw.get("arm") not in ("ours", "baseline"):
        raise ConfigError("arm must be 'ours' or 'baseline'")
    unknown = set(raw) - set(RunConfig.__dataclass_fields__)
    if unknown:
        raise ConfigError(f"unknown run config keys {sorted(unknown)}")
    var = raw.get("policy_variant")
    if var is not None and (raw["arm"] != "ours" or not isinstance(var, str) or not var.isidentifier()
                            or var in ("baseline", "prompts", "rules", "knowledge_cards")):
        raise ConfigError("policy_variant must name a framework subdirectory (an identifier) and needs arm 'ours'")
    for k in ("task_path", "framework_root", "runs_root"):   # relative paths: from the version folder (V2/)
        if raw.get(k) is not None and not Path(str(raw[k])).is_absolute():
            raw[k] = str(RSI_ROOT / str(raw[k]))
    return RunConfig(**raw)


def freeze(cfg: RunConfig) -> Path:
    """Write runs/<id>/run.yaml once; refuse to overwrite a different frozen config."""
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    frozen = cfg.run_dir / "run.yaml"
    text = yaml.safe_dump(cfg.to_dict(), sort_keys=True)
    if frozen.exists():
        old = yaml.safe_load(frozen.read_text()) or {}
        new = copy.deepcopy(cfg.to_dict())   # compared with keys removed below: never touch the live config
        for k in ("options", "backends"):   # infrastructure: may change on a restart (the frozen file is kept)
            old.pop(k, None)
            new.pop(k, None)
        for d in (old, new):   # which accounts serve the calls is infrastructure too; the role models stay frozen
            for k in ("fallback", "apis"):
                (d.get("llm") or {}).pop(k, None)
        if old != new:
            raise ConfigError(f"{frozen} exists with a different config; a run's config is immutable")
        return frozen
    frozen.write_text(text)
    return frozen
