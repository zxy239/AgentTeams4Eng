# AgentTeams4Eng, version V2

Version V2 of the framework: V1 (the version used for every run reported in the paper "Management-Driven AI Agent
Teams for Accelerating Computational Engineering Research") plus fixes of problems that the paper's runs and later test runs exposed.
The changes are listed in [CHANGELOG.md](CHANGELOG.md); the main ones:

- task packages no longer need a hand-written first program: the researcher proposes up to three first programs of
  different method families, and the first one trained and scored becomes the control;
- training sufficiency is the framework's job: every program trains to its own criterion and reports it, and results
  cut short by the clock are not used as evidence for or against an idea;
- agent sessions run no computation: the developer's smoke tests (role `engineer` in the code) run as cluster jobs (`rsi-smoke`);
- confirmation seeds train in parallel, tuning no longer holds a stop, and an optional composer agent combines several
  evaluation components into one decision score;
- only the manager's gates admit or close a direction, a reused checkpoint is handed over with its saved format, and
  every LLM runtime adapter has a stated contract, checked before each developer session.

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
