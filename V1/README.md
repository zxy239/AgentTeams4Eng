# AgentTeams4Eng, version V1

Version V1 of the framework: the frozen version used for every run reported in the paper "Management-Driven AI Agent
Teams for Accelerating Computational Engineering Research". All commands below run inside this folder; relative paths in the run
configs and task packages are resolved against it.

## Folder structure

```
framework/      the agents' prompts (framework/prompts), knowledge cards, initial rules and the manager's policy
                (framework/policy.yaml); framework/plain/ is the plain LLM manager used as an ablation
orchestrator/   the event-sourced orchestrator (Python package `rsi`), its tests and design notes
tasks/         the paper's task packages: dowser (seepage segmentation), gpr_tun800 (GPR forward surrogate),
               pinn_vhrm (lining PINN); data are not included (see each task's README)
configs/       the run configs of the paper's runs, without site settings
search_trees/  the search tree of each of the paper's eight runs, from the seed program to the final method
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
config are resolved against the version folder (V1/).

## Running a paper task

Put the task's data where its README says, add your site settings (backends, A100-equivalent factors, LLM accounts)
to a copy of one of the configs, then:

```
cd orchestrator
python -m rsi init --config ../configs/gpr-tun800-A2r1.yaml
python -m rsi run --config ../configs/gpr-tun800-A2r1.yaml --live
python -m rsi status --config ../configs/gpr-tun800-A2r1.yaml
```

| config | run in the paper |
|---|---|
| `dowser-A2m5.yaml`, `dowser-A2m5r2.yaml`, `dowser-A2m5r3.yaml` | seepage, Proposed r1-r3 |
| `dowser-A0m5r1.yaml` ... `dowser-A0m5r3.yaml` | seepage, plain LLM manager r1-r3 |
| `dowser-A2m5f1.yaml` ... `dowser-A2m5f3.yaml` | seepage, stress tests (forked from a logged state with `rsi fork`) |
| `gpr-tun800-A2r1.yaml` | GPR forward surrogate |
| `pinn-vhrm-A2r2.yaml` | lining PINN |

The config names are the run IDs of the paper's runs (internal labels).

## Tests

```
cd orchestrator && python -m pytest -q
```

`tests/test_sandbox.py` starts sandboxed processes and signals their process group: run it outside a batch job.
