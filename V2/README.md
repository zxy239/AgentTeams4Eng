# AgentTeams4Eng, version V2

Version V2 of the framework improves and fixes some details of V1, the version used for every run reported in the
paper "Management-Driven AI Agent Teams for Accelerating Computational Engineering Research". All changes are listed
in [CHANGELOG.md](CHANGELOG.md); the important ones follow, with their item numbers in parentheses.


**Search and agents**
- The framework writes the first program. Task packages no longer need a hand-written seed program: the researcher
  proposes up to three first programs of different method families, and the first one trained and scored becomes the
  control (4).
- Multi-objective tasks. An optional composer agent combines the evaluation components a task declares into one
  decision score, with a worst-of or weighted-sum rule in deterministic code, and may revise the rule a few times
  during the run; every scored job is then re-scored. Off by default (8).
- Training sufficiency is the framework's job. Every program trains to its own stated criterion and reports it;
  results cut short by the clock or not converged are not used as evidence for or against an idea (7).
- The coding agent is called the developer throughout, as in the paper (19).

**Seeds and stopping**
- Extra seeds respect the checkpoints a candidate reuses, so no seed is started that a reused parent never trained (1).
- Confirmation seeds train in parallel, and none are spent on negligible gaps or on candidates below the incumbent at
  a plateau (2).
- The seed count is decided again after every new measurement of the seed noise (5).
- Tuning no longer holds a stop decided by the manager (3).

**Management**
- Only the manager's gates admit or close a research direction; the strategist's status is a summary (11).
- A manager decision made during a researcher round takes effect at once, and the re-ask interval grows only after
  decisions that produced no candidate (14, 15).
- A new gain forecaster is adopted only if it also ranks the cases no worse than the active one (6).
- Trusted scores come only from submitted candidates, and consecutive empty manager decisions are flagged (18).

**Code, checks and runtimes**
- Agent sessions run no computation: the developer's smoke tests run as cluster jobs (`rsi-smoke`) (9).
- Dry runs check the code path; a task can require that the evaluator can score the dry run (10).
- A reused checkpoint is handed over with a manifest of its saved format (12).
- Promotion conditions are decided by the orchestrator after scoring, not written into the program (13).
- Every LLM runtime adapter has a stated contract, checked before each developer session (16).
- A forked run can read the diagnostics of the jobs it inherited (17).

All commands below run inside this folder; relative paths in the run configs and task packages are resolved against
it.

## Folder structure

```
framework/      the agents' prompts (framework/prompts), knowledge cards, initial rules and the manager's policy
                (framework/policy.yaml); framework/plain/ is the plain LLM manager used as an ablation
orchestrator/   the event-sourced orchestrator (Python package `rsi`), its tests and design notes
tasks/         the paper's task packages: dowser (seepage segmentation), gpr_tun800 (GPR forward surrogate),
               pinn_vhrm (lining PINN); data are not included (see each task's README)
configs/       one run config per task (the paper's settings of the structured manager), without site settings
```

## Requirements

- Python 3.12 with `pyyaml` (and `pytest` for the tests).
- The Claude Code CLI (`claude` on the `PATH`) and a credential for it: an OAuth token in
  `~/.config/rsi/claude_oauth_token`, or an API key file named in the run config (`llm`).
- A Slurm cluster with GPUs for live runs, and Linux bubblewrap or Landlock for the sandbox that confines candidate
  code (`orchestrator/rsi/supervise/sandbox.py`).

## Quick start (no GPU, no LLM)

The test fixtures contain a toy task. A dry run drives the whole loop with a fake cluster and fake agents:

```
cd orchestrator
python -m pytest -q tests/test_driver.py
```

See `orchestrator/README.md` for the command line (`python -m rsi init / run / status / verify / fork / analyze`).

## Running on your cluster

Site settings live in the run config, not in the framework. A minimal backend entry:

```yaml
backends:
  cluster:
    kind: slurm
    max_gpus: 4                     # our jobs in flight
    gpu_partition: gpu
    cpu_partition: cpu
    any_gres: ["gpu:a100:1"]        # gres options for an ordinary GPU job, in order of preference
    a100_gres: "gpu:a100:1"         # gres for jobs pinned to an A100 (cost measurements)
    gpu_qos: [[120, short], [2880, long]]   # optional: QOS by time limit in minutes
    gres_type_map: {a100: a100}     # Slurm gres type -> GPU label of the A100-equivalent factors
a100eq_factors: {a100: 1.0}         # GPU-hours are charged in A100 equivalents: one factor per GPU type
llm:
  primary: {mode: subscription, model: claude-opus-5-5, effort: high}
```

All options of the backend are documented in `orchestrator/rsi/sched/slurm_cluster.py`. Relative paths in a run
config are resolved against the version folder (V2/).

## Running a task

Put the task's data where its README says, add your site settings (backends, A100-equivalent factors, LLM accounts)
to a copy of its config, then:

```
cd orchestrator
python -m rsi init --config ../configs/gpr-tun800.yaml
python -m rsi run --config ../configs/gpr-tun800.yaml --live
python -m rsi status --config ../configs/gpr-tun800.yaml
```

| config | task |
|---|---|
| `dowser.yaml` | one-shot water-seepage segmentation |
| `gpr-tun800.yaml` | GPR forward surrogate |
| `pinn-vhrm.yaml` | lining PINN |

Without `seed_program` in `task.yaml` the agents write the first program; the paper's first programs
(`seed_noprior/` in each task) can be restored there to start every run of a comparison from the same program.

## Tests

```
cd orchestrator && python -m pytest -q
```

`tests/test_sandbox.py` starts sandboxed processes and signals their process group: run it outside a batch job.
