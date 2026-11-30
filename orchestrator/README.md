# Orchestrator

Event-sourced orchestrator of the research framework: it runs Loop B (propose, implement, review, dry-run, train,
early-stop or promote, card), Loop A (tuning) and Loop C (the manager) on Slurm GPUs with LLM roles.
Design and interfaces: [ARCHITECTURE.md](ARCHITECTURE.md).

## Layout

```
rsi/core/       event log, reducer (State), Run (emit / activities / snapshots), artifacts, ids
rsi/sched/      JobSpec, backends (Slurm, fake), accounting, Pool (idempotent submit, poll, metrics)
rsi/llm/        LLM request/result, Claude CLI backend, fake backend, router (begin/execute/finish; rate limits,
                API fallback), roles
rsi/memory/     cards, rules, family summaries, notebook, baseline notes, context packs, views, audit
rsi/supervise/  hidden paths, data view, permissions, post-call audit, budget checks, OS sandbox (bwrap / Landlock)
rsi/evolve/     driver.py (tick loop, LLM worker pool, two-phase job scripts, cost gating), phases.py (slot views),
                slots/, pacer.py + potential.py + methods.py (Loop C), loop_a.py, workspace.py (git), dryrun.py
                (fakes, incl. the fake cluster's trusted evaluator)
rsi/analysis.py `rsi analyze`; rsi/fork.py `rsi fork`
rsi/cli.py      `rsi` command line (also `python -m rsi`)
tests/          unit tests; test_driver.py / test_cli.py: end-to-end dry runs on tests/fixtures/toy_task;
                test_router_async.py: worker pool, trusted scoring, cost gating, CPU dry-runs
```

Key behaviours (details in ARCHITECTURE.md §3 and §8):

- **Non-blocking LLM calls.** Model sessions run on a bounded worker pool (`options.llm_workers`, default 3; at most
  one per node); every tick still polls, early-stops, promotes and dispatches. Events are written only by the main
  thread. `options.llm_sync: true` (run config `options:`) runs calls inline, deterministically.
- **Trusted scoring.** A job = sandboxed candidate (train + predict) followed by the task's own evaluator
  (`task.yaml: evaluator`), which writes `trusted_result.json`; scores are read only from there. Candidate learning
  curves are used for early stopping only.
- **Inference cost.** `task.yaml: cost_meter` jobs (pinned to the reference GPU) measure nodes about to become the incumbent
  and every node finishing in the final phase; over the explore cap → excluded from incumbency; the final node must
  be measured within the final cap. Cost GPU-h are charged like any job.
- **CPU dry-runs.** `task.yaml: dryrun.gpu: none` (or `cpu_fallback: true`) keeps dry-runs from waiting behind
  training.

## Tests

```
cd orchestrator
python -m pytest -q                                   # whole suite (a few minutes; run it on a compute node)
python -m pytest -q tests/test_router_async.py        # one file
RSI_CRASH_SWEEP=3 python -m pytest -k crash_sweep     # optional: crash after every 3rd event
```

`tests/test_sandbox.py` starts sandboxed processes and signals their process group; run it outside a batch job.

The driver tests cover both arms end to end, crash/resume at many points (including inside an LLM activity, with
several LLM calls in flight, and between a job submission and its record), rate limits and the API fallback, the
audit, budget refusals, failure paths, trusted scoring (a candidate that self-reports a perfect score gets the
evaluator's score; the real two-phase job scripts are run locally on the toy task), cost caps and determinism (two
fresh runs give identical event logs; `test_driver.py` uses `llm_sync`, the pool-mode tests a deterministic step
executor).

## Command line

A run is addressed by `--config run.yaml` or `--run-dir runs/<id>` (default `$RSI_RUN_DIR`).

| command | what it does |
|---|---|
| `rsi init --config run.yaml` | freeze the config into `runs/<id>/run.yaml`, initialise the run (rules, seed node, workspace) |
| `rsi run --config run.yaml --dry [--max-ticks N]` | full loop with the fake cluster + fake roles, in this process |
| `rsi run ... --live` / `rsi tick ... --live` | real backends from the config (Slurm jobs, Claude CLI); `tick` runs its LLM calls inline |
| `rsi status [--json]` | phase, ledger, nodes table, buffer, running jobs |
| `rsi node <id>` | raw view: hypothesis, proposal, commit (`git show --stat`), jobs, curves, scores, card, audit flags |
| `rsi search <query>` | lexical search over cards and hypotheses |
| `rsi views` | regenerate the markdown views in `runs/<id>/memory/` |
| `rsi verify` | full replay equals live state + memory audit (exit 1 on problems) |
| `rsi rollback-view --seq N` | state summary as of event N (read-only) |
| `rsi intervene --text "..."` | log a human intervention |
| `rsi propose --family F --title T --hypothesis H [--parents ...]` | dev phase: create a proposal node |
| `rsi implement <node> --commit SHA` | dev phase: record the node's implementation commit |
| `rsi card <node> --summary S --verdict V --lesson L` | dev phase: write a (validated) card |

Example offline session on the toy task (after copying `tests/fixtures/toy_task` to `<tmp>/tasks/toy` and its `data/`
to `<tmp>/data`, and filling `@TMP@` in `tests/fixtures/toy_task/run.yaml`):

```
python -m rsi init --config run.yaml
python -m rsi run --config run.yaml --dry --max-ticks 2000
python -m rsi status --config run.yaml
python -m rsi verify --config run.yaml
```

`touch runs/<id>/STOP` stops a running loop after the current tick (jobs keep running; a restart resumes them); LLM
sessions already in flight are waited for (up to `options.llm_drain_s`, default 1 h) so their results are recorded.
