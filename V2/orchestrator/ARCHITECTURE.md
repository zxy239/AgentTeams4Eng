# RSI orchestrator — architecture and interfaces

Status (2026-11-08): Loop C is PACER with three levels (state updates, bounded parameter edits, method
self-improvement); used live in the DOWSER development run, revised after its retrospectives.
All code, prompts and framework files are in English.

## 1. Principles

1. **Reliability first.** The orchestrator is engineering, not the research contribution. It must survive crashes,
   cluster failures, LLM rate limits and the 14-day long-cpu wall-clock limit without losing or duplicating work.
2. **Event sourcing.** `runs/<run_id>/events.jsonl` is the single source of truth. It is append-only. Every other piece of
   state (experiment tree, ledger, memory index, phase) is derived by replaying events through a pure reducer.
   Rollback to time *t* = rebuild from the events up to *t*. Snapshots only speed up rebuilds.
3. **Activities are recorded once.** Anything non-deterministic (LLM call, job submission, file generation) runs as an
   *activity* identified by an idempotency key. Before it runs, an `intent` event is written; after it finishes, an
   `activity_completed` event stores the result (large payloads go to the artifact store). On replay or resume the
   recorded result is reused; an LLM call is never repeated for the same key.
4. **Numbers come from the ledger, never from LLM text.** LLM roles write prose fields only; numeric fields of memory
   cards are filled from events by the orchestrator, and a validator rejects mismatches.
5. **The LLM never controls the loop.** Control flow, scheduling, accounting, scoring and supervision are deterministic
   Python. The LLM is called for creative steps only, each time in a fresh session with an orchestrator-assembled context.
6. **Same shell for every arm.** The baseline arm and our arm share scheduler, accounting, supervision and evaluator.
   They differ only in the policy/memory configuration (`framework/` vs `framework/baseline/`).

## 2. Layout

```
orchestrator/rsi/
  core/        events.py (EventLog), state.py (reducer, State), activity.py, artifacts.py, ids.py, snapshot.py
  sched/       base.py (Backend, JobSpec, JobState), slurm_cluster.py, slurm.py, fake.py, accounting.py, pool.py
  llm/         base.py (LLMBackend, LLMRequest, LLMResult), claude_cli.py, fake.py, router.py, roles.py
  memory/      cards.py, rules.py, notebook.py, families.py, context.py, notes.py (baseline), render.py
  supervise/   dataview.py, permissions.py, audit.py, budget.py, sandbox.py + sandbox_launch.py + nest_shell (OS sandbox)
  evolve/      driver.py (main tick loop), phases.py (slot views), workspace.py (git repo + per-node worktrees),
               dryrun.py (offline fake roles + fake cluster), slots/ (allocate, early_stop, promote, phase_switch —
               default implementations; signatures fixed), pacer.py + potential.py (Loop C), methods.py +
               method_runner.py (Loop C level 3), loop_a.py
  analysis.py  `rsi analyze`; fork.py `rsi fork`
  config.py    run config loader and task package loader (tasks/<name>/task.yaml)
  cli.py       `rsi` command line (`python -m rsi` / `python -m rsi.cli`)
orchestrator/tests/   unit tests, dry-run with fake LLM + fake backend, crash/resume and rebuild-consistency tests
framework/            prompts/*.md, rules/initial_rules.md, knowledge_cards/ (template only), policy.yaml,
                      baseline/program.md, baseline/policy.yaml
tasks/<name>/         task.yaml, data_view/, eval/ (hidden), seed/
runs/<run_id>/        events.jsonl, snapshots/, artifacts/, memory/ (rendered views), workspace/ (git repo of
                      candidate code), worktrees/<node>/ (one git worktree per candidate), contexts/ (exact LLM
                      inputs), jobs/<job key>/ (job outputs), data_view/ (agent-visible data), settings/ (per-role
                      permission files), run.yaml (frozen config)
```

## 3. Core (`rsi.core`)

### Event
One JSON object per line: `{"seq": int, "ts": float, "type": str, "data": {...}}`.
`seq` is strictly increasing from 1. Writers append under an exclusive `fcntl.flock`, then `flush` + `os.fsync`.
A torn last line (crash mid-write) is detected on open and truncated, with a warning event `log_repaired`.

### EventLog API
```python
log = EventLog(run_dir)            # opens/creates events.jsonl, repairs a torn tail
ev = log.append(type, data)        # returns the stored event (with seq, ts)
for ev in log.iter(after_seq=0): ...
log.last_seq
```

### State (pure reducer)
`state = State.empty(); state = reduce(state, ev)` for every event; `rebuild(log, upto_seq=None)` returns a State.
`State` is a plain dict-of-dicts serialisable to JSON (so snapshots and equality checks are trivial):
- `run`: config hash, arm, task, started, phase
- `nodes[node_id]`: id, parents, family, kind, hypothesis, status, commit, config, fidelity, seeds, jobs,
  metrics (curves per job), scores, cost (`gpu_h_a100eq`, `infer_s_per_img`), tokens, flags, card_id
- `jobs[job_key]`: key, node_id, backend, cluster job id, state, submitted/started/ended, gpu_type, gpu_h, gpu_h_a100eq
- `intents[key]` and `activities[key]` (result or result artifact ref)
- `ledger`: gpu_h_a100eq total/by phase/by node, llm tokens/cost by role and backend, api_usd
- `memory`: ids of cards, rules, family summaries, notebook versions (content lives in artifacts)
- `policy`: current version id and slot commit
- `budget`: limits copied from run config
Unknown event types are kept in `state["unknown_events"]` (count) and never crash the reducer.

### Event types (MVP)
`run_started, phase_changed, node_created, node_status, node_field, intent, activity_completed, activity_failed,
job_submitted, job_state, metric, score, cost_measured, llm_call, memory_written, policy_changed, budget_charged,
audit_flag, intervention, log_repaired, note`.
`data` schemas are documented in `core/state.py` next to each reducer branch.

### Activities
```python
result = run_activity(ctx, key, kind, fn, *, store_result="inline"|"artifact")
```
- If `activities[key]` exists → return the recorded result (no side effects).
- Else append `intent{key, kind}`, call `fn()`, append `activity_completed{key, kind, result | artifact}`.
- Exceptions → `activity_failed{key, kind, error}`; retries use a new attempt suffix in the key (`key#2`).
- Keys are deterministic functions of (node id, role, attempt) so a resumed run regenerates the same keys.

### Artifacts
Content-addressed store `runs/<id>/artifacts/<sha[:2]>/<sha>`; `put_bytes/put_text/put_json → sha`, `get_*`.
Never overwritten. LLM contexts and outputs, cards, rules and notebooks are stored here.

### Trusted scoring
Scores are never self-reported by candidate code. Every train job (and every dry-run) the driver builds is ONE job
script with two phases (`Driver._two_phase_command`):

1. **candidate** — the task's `commands.train` (train + predict) wrapped by `supervise.sandbox.wrap_command(cmd,
   hidden=<task hidden paths>, writable=[$RSI_OUTPUTS_DIR, $RSI_WORKDIR, $RSI_OUTPUTS_DIR/_tmp], gpu=...)`. It must
   leave the prediction files declared in `task.yaml: evaluator.predictions` in the outputs dir. A failing candidate
   fails the job (`set -e`) before phase 2.
2. **trusted evaluator** — `task.yaml: evaluator.command` from the task package, outside the sandbox, run from the
   task dir (`$RSI_TASK_DIR`, `$RSI_EVAL_DIR` exported; `str.format` fields `task_dir, eval_dir, outputs, result,
   seed, steps, fidelity, node_id, purpose`). It reads the predictions (and the hidden labels) and writes
   `outputs_dir/trusted_result.json` (`{split, metric, value}` or `{"scores": [...]}`). Optional
   `"items": [{split, metric, values: {item id: value}}]`: per-item values of the selection metric (e.g. per-image
   mIoU when the metric is a macro average over images), ingested as `item_scores` events for the paired
   generalisation check (§PACER); items of any other split or metric are ignored, so the reported split never reaches
   the search item by item. Items that appear after a job was scored (evaluator re-run on stored predictions) are
   picked up by a rescan at start and every 30 min.

The driver reads scores ONLY from `trusted_result.json` (a symlink there is refused). Defences against a candidate
that tries to influence phase 2: `trusted_result.json` and the temp dir are deleted before the evaluator starts;
every declared prediction file must be a regular, singly-linked file (no symlink/hard link to a hidden file); the
evaluator must treat predictions as untrusted input (the toy evaluator opens them with `O_NOFOLLOW`, caps the size and
writes its result through a fresh `mkstemp` file). Candidate-written `metrics.jsonl` learning curves remain allowed,
for early stopping only: a candidate that fakes its curve can at most avoid an early kill (it is then trained to the
end and scored by the evaluator); it can never improve its final score. A candidate `result.json` is ignored.

### Inference cost
`task.yaml: cost_meter: {command, gpu: a100, cpus, mem_gb?, time_limit_min, gpu_h_est?}` is a trusted harness that
measures the end-to-end per-image cost of a node's predict entry (`commands.predict`) on the fixed device (the pool
pins `purpose="cost"` to the reference GPU). The driver exports the sandboxed predict command as `$RSI_PREDICT_CMD` (it may
write only `$RSI_PREDICT_OUT` = `outputs_dir/predict`, its worktree and a temp dir; the trained model is in
`$RSI_TRAIN_OUTPUTS`), and the harness, outside the sandbox, times `bash -c "$RSI_PREDICT_CMD"` and writes
`cost.json {infer_s_per_img_mean, infer_s_per_img_median, peak_mem_gb, device}` → event `cost_measured
{node_id, infer_s_per_img (= mean), infer_s_per_img_median, peak_mem_gb, device, job_key}`.
The reference comes from `task.yaml: human_reference.infer_s_per_img` (a number = mean, or `{mean, median}`); caps
apply to the mean, the median is reported. Cost jobs' GPU-h are charged like any other job.

- **When**: a done node that would beat the incumbent (best done node measured within the explore cap — "about to
  become the incumbent"), and, in the final stage (phase spec `final: true`: `ensemble`) or after the manager's stop,
  the contenders for the final (`finalists(measured=False)`), the manager's chosen final first. One measurement at a
  time, best first; a queued one whose node is overtaken is withdrawn (`_drop_unwanted_costs`); a run that stopped
  waits for the contenders' measurements (dowser-A2r3: 12 measurements queued at once on a busy cluster waited 2-4 h,
  froze the strict incumbent and held 11 cards). A card waits for a wanted measurement; a node that becomes a contender only
  later gets its cost after its card (that card is then marked stale).
- **Explore**: measured cost > `cap_explore` × reference → info flag `cost_cap` + `note cost_cap_exceeded`; the node
  is excluded from incumbency (and as promote's incumbent) but kept in memory. Before training, a candidate is gated
  on its measured cost, else on `proposal.predicted_cost_multiple` × reference (`budget.check_inference_cost`, stage
  `explore`, `final` in the final phase; a refused ready node is killed with cause `cost_cap`; controls are exempt).
- **Final**: a node can be declared final only with a measured cost ≤ `cap_final` × reference (unmeasured nodes are
  never eligible). The manager may choose its final among unmeasured contenders; it is measured before the run ends,
  and if it exceeds the cap the best measured finalist is used. `note kind=run_finished` gives `best_node` (best final-eligible node), `best_overall` (best done
  node regardless of cost) and `best_cost` (mean/median vs reference).

## 4. Scheduler (`rsi.sched`)

```python
@dataclass JobSpec: key, node_id, command (bash script text), workdir, outputs_dir, gpu (e.g. "a100"|"any"|"none"),
                    cpus, mem_gb, time_limit_min, purpose ("train"|"dryrun"|"cost"|"eval")
@dataclass JobState: key, backend, job_id, state ("PENDING"|"RUNNING"|"COMPLETED"|"FAILED"|"CANCELLED"|"TIMEOUT"|
                     "LOST"), gpu_type, start_ts, end_ts, exit_code
class Backend:
    name: str
    def capacity(self) -> int                       # free GPU slots we may use now (respecting per-user limits)
    def submit(self, spec: JobSpec) -> str          # returns cluster job id; job name MUST embed spec.key
    def poll(self, job_ids: list[str]) -> dict[str, JobState]
    def cancel(self, job_id: str) -> None
    def reconcile(self, keys: list[str]) -> dict[str, JobState]   # find jobs by key in squeue/sacct (resume path)
    def sync_outputs(self, spec: JobSpec) -> None   # no-op on a local backend; copies outputs back from a remote one
    def gpu_labels(self, spec) -> list[str]         # GPU types it may use for this job (preference order)
    def availability(self, spec) -> Availability | None   # free GPUs per type, competing queue, our own pending
```
- Purposes: `train` and `dryrun` (two-phase scripts, §3 "Trusted scoring"), `cost` (§3 "Inference cost"). Dry-runs
  use `task.yaml: dryrun.gpu: none|any|a100` (default `resources.gpu`); `none` runs them on CPU so they never starve
  behind training, and `dryrun.cpu_fallback: true` sends a GPU dry-run to the CPU when no GPU is free. CPU jobs hold no
  GPU budget. Dispatch skips GPU jobs while no GPU is free but keeps submitting CPU jobs.
- Idempotency: job name `rsi-<run>-<key-hash>`; on resume, intents without `job_submitted` are reconciled before any
  resubmission.
- Jobs report progress by writing `outputs_dir/metrics.jsonl` (`{"step":..,"split":..,"metric":..,"value":..}`); the
  final score is `outputs_dir/trusted_result.json`, written by the task's evaluator (§3). The orchestrator ingests new
  metric lines into `metric` events (byte offsets are tracked in events so ingestion is idempotent).
- Artifact store (local quota): a backend with `store_paths` (e.g. `[model, pred]`, set in the run config or in
  `task.yaml: backend_defaults`) keeps those outputs sub-directories. Its own jobs never copy them back; once a finished
  job's results are read, the driver has the store copy a local job's copies to its job dir (copy, then a check that
  must show no difference) and only then deletes the local copy (note `artifacts_stored`; at most 8 store commands in
  flight). The cost meter needs the trained model locally: before a cost job is submitted the driver fetches the
  node's store paths back (`_cost_model_ready`), and the models of nodes still waiting for a cost measurement are
  not moved. Logs, `metrics.jsonl` and `trusted_result.json` always stay local.
- Reused checkpoints: a node may list earlier nodes in `checkpoints` (researcher proposal field, or added by the
  developer's answer; validated: a known node with a completed, scored training job). Every dry-run and training job of
  the node first copies, outside the sandbox, the `model/` of each seed of each listed node to
  `$RSI_CHECKPOINTS/<node>/s<seed>/` with a `manifest.json` (node, seed, sel score, fidelity, path), and removes the
  copy after the candidate exits (success or failure): they are inputs, so a model the predict entry needs must be in
  the job's own `model/`. The job is placed only on backends that hold every source (the local outputs dir, the
  backend the source ran on, or the store it was moved to); while the store is still moving one it waits
  (`checkpoints_waiting`); a source whose model will not arrive is dropped (`checkpoint_missing`). Local copies of
  reused models are not moved to the store while the node is unfinished. While this cluster has a free GPU, sources
  that sit only in the store are fetched back into their outputs dirs (`store.fetch`), so the job may also run here
  instead of waiting for the store's queue (the job waits for a fetch in progress; a failed fetch does not hold it);
  the artifact mover moves them back once the node is finished. The staged copy is never copied back from a remote backend
  (excluded like the store paths). The run does not end while a candidate's jobs have ended but their results are not read yet.
- Backend probe (`options.probe_new_backends`, default on, with two or more backends): a backend that has not yet
  produced a scored job in this run takes one train / dry-run job of ours at a time, so an environment defect there
  costs one job instead of a batch (`Driver._probe_avoid`, added to the job's `avoid_backends`).
- Stuck queues: a train or dry-run job still pending `repost_after_s` (default 1800) after submission while a GPU it
  may use is free right now (another backend, or another GPU type of the same backend: the type the backend picked
  looked free but was taken first) is marked `job_retry` and cancelled, so its next placement follows the current
  availability (note `job_reposted`; at most `repost_max` per node, purpose and seed). Remote backends that stop or
  resume answering are logged (`backend_down` / `backend_up`).
- Results: a job whose evaluator reports `details.<selection split>.n_predicted == 0` (the candidate wrote no
  prediction, e.g. its own pre-registered abort) is not scored (note `job_aborted`): a missing mask would otherwise
  count as all-background and enter the memory as a very negative result. A node whose seeds all scored identically
  (deterministic) gets no extra seeds. Notes emitted with `_note_once` carry a `once` id and are not repeated after a
  restart.
- Accounting: `gpu_h = elapsed × n_gpu`; `gpu_h_a100eq = gpu_h × factor[gpu_type]` with factors in run config
  (calibrated per task; A100 = 1.0).
- GPU choice follows free GPUs, not a fixed order. Every backend reports `availability`: per-node `sinfo` (idle GPUs
  on usable nodes with enough idle CPUs and memory for the job), all users' pending jobs that compete for them
  (reason Resources/Priority), and our own pending jobs. The Slurm backend reads it directly (cached 60 s).
  `Pool.pick` places a job on (1) the fastest GPU (A100-equivalent factor) that is startable now, i.e. free minus our
  own pending jobs, else (2) a backend where fewer than `max_queued_per_backend` (default 1) of our jobs are waiting:
  fewest of ours first, then the shortest competing queue per free GPU, else (3) a backend without availability
  information. If every backend is busy and already holds its share of our waiting jobs, the job stays in the
  buffer until a GPU frees anywhere. The backend then fixes the GPU type: the Slurm backend chooses the gres among
  `any_gres`. `sbatch --test-only`
  start estimates were rejected as a signal: they predicted a start the next day for a job that started within 15 s.
  Cost-measurement jobs go to the reference hardware: `cost_meter.gpu` on `cost_meter.backend` (default: the first
  backend), where the human reference is measured with the same job shape, so no conversion is needed. On the
  artifact-store backend a model is timed where it is kept (copied into the cost job's dir, never fetched back).
  A cost measured on an earlier `reference_device`, or converted, is stale: it still counts but the node is measured
  again (`<node>:cost:r<n>`). When the reference has no free
  GPU and the task lists `cost_meter.alternates`, a node whose model is already there is timed on
  the alternate and converted: `calibration_pairs` nodes timed on the reference are first timed again on the
  alternate (`costcal` jobs -> `cost_calibration` events), and the smallest alternate/reference ratio seen
  converts (`cost_measured` then carries `measured_s_per_img`, `conversion_ratio`), so a converted cost errs slow.
  There the backend's job root is hidden from candidate code, so the trusted phase copies the model into the cost
  job's own outputs and the predict sandbox re-exposes `$RSI_TRAIN_OUTPUTS` read-only (on every backend).

## 5. LLM (`rsi.llm`)

```python
@dataclass LLMRequest: key, role, prompt (str), workdir, allowed_tools, settings_path, max_turns, output_schema (opt)
@dataclass LLMResult: text, structured (dict|None), usage (tokens), cost_usd, backend ("subscription"|"api"|"fake"),
                      tool_calls (list of {name, input}), is_error, error_kind ("rate_limit"|"auth"|"api"|"timeout"|
                      "schema"|None), raw_ref (artifact sha of the raw stream)
class LLMBackend: def call(self, req: LLMRequest) -> LLMResult
```
- `claude_cli.py`: `claude -p --model claude-opus-5-5 --effort high --output-format stream-json --verbose`, run in
  `req.workdir`, with `--settings <permissions json>`; auth by the OAuth token (subscription) or the API key (api),
  never both, handed over through a pipe (`CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR` / `..._API_KEY_FILE_DESCRIPTOR`),
  never through the environment. The CLI process runs inside the OS sandbox (§7; `sandbox=None` = on when an engine
  works on the host, `True` = required): hidden = the settings' `Read(//...)` deny targets + credential files +
  launcher defaults; writable = workdir (+ git worktree metadata) + the per-call temp dir; network on. Under Landlock
  the agent's shell commands run one Landlock layer deeper (`CLAUDE_CODE_SHELL_PREFIX` → `supervise/nest_shell`), so
  they cannot read the CLI's memory or `/proc/<cli>/environ`. `LLMResult.sandbox` records the engine. The raw stream
  is stored as an artifact; tool calls are extracted for audit.
- `router.py`: subscription first. On `rate_limit`: if the prefetch buffer still covers the GPUs → wait with backoff;
  else if the run's API budget (`api_usd_cap`) allows → retry via API; else wait. Every call is an activity.
  Split for concurrency: `begin(run, req)` (main thread: intent event, exact prompt stored) → `execute(req, snapshot,
  buffer_ok=)` (any thread: backend calls, error classification, in-call retries/backoff, fallback decision; emits
  nothing; API spending of concurrent fallbacks is reserved under a lock) → `finish(run, ticket, outcome)` (main
  thread: one `llm_call` per attempt, then `activity_completed` / `activity_failed`; returns the result or raises the
  classified error). `call()` = begin + execute + finish in the caller's thread.
- `roles.py`: role → prompt template (`framework/prompts/<role>.md`), allowed tools, max turns, output schema.

## 6. Memory (`rsi.memory`)
- **L1 card** (JSON, stored as artifact, rendered to md): `{id, node_id, family, hypothesis, change_summary,
  verdict, lesson, numbers{...}}`. `numbers` are filled by the orchestrator from State; the analyst LLM writes only
  `change_summary, verdict, lesson`. `validate_card` rejects any digit-bearing claim in prose that contradicts `numbers`.
  The verdict is checked against the primary score's `gain` (memory config `card_reference`): v1 (runs recorded
  before it existed) best seed vs the best seed of any parent; v2 (recorded by new runs) seed mean vs the best
  same-fidelity parent's mean, tolerance >= the standard error of the difference, and no numeric check when no
  parent shares the node's fidelity. The version is fixed per run so existing cards never turn stale.
- **L2 rules** `{id, text, scope, evidence[node_ids], confidence, supersedes}`; evidence ids must exist in State.
  **Family summaries** `{family, summary, best_node, n_nodes, status}`.
- **L3 notebook** `{phase, plan, open_questions, version}`. Notebook and family-summary prose may cite only numbers
  recorded in State or given in the task brief (`Run.given_numbers`, e.g. the human reference); the strategist prompt
  states these limits and the token caps (dowser-A2r3: 9 of 10 notebook writes were rejected without the role knowing).
- **L0** raw logs/diffs/curves stay on disk; reachable through tools (`rsi node <id>`, `rsi search <query>`).
- Memory is append-only (new versions supersede old); each write is a `memory_written` event.
- `context.py` builds the role context: L3 always; L2 rules by scope; family summary; top-k L1 cards (same family,
  recent, similar); token budget enforced; the exact context is stored in `contexts/` and as an artifact.
- Baseline arm: `notes.py` — one free-form notes file, appended each round, truncated oldest-first to a token cap.

## 7. Supervision (`rsi.supervise`)
- `dataview.py`: builds `tasks/<name>/data_view/` (symlinks to allowed files only) and the agent workspace.
- `permissions.py`: writes the Claude Code settings JSON per role: deny Read/Edit/Bash access to hidden paths
  (eval labels, val/test annotations, other runs, framework internals), deny WebSearch/WebFetch.
- `audit.py`: scans every LLM call's tool calls for hidden-path access or forbidden commands → `audit_flag`
  (node invalidated if severity is high). Here-document bodies count as stdin data (paths and URLs checked, not
  parsed as redirections) unless a shell reads them.
- `budget.py`: hard checks before every submission: remaining GPU-h (A100-eq; only if the run sets the optional
  `budget.gpu_h_a100eq` safety cap, none by default), per-job time cap, inference-cost cap
  (explore ≤ 5×, final ≤ 1× of the human reference, from task.yaml).
- `sandbox.py` (+ `sandbox_launch.py`, a stdlib-only launcher, Python ≥ 3.6, embedded verbatim in job scripts):
  OS-level confinement of everything agent-controlled — permission rules only bind the CLI's file tools, Bash and
  candidate code run as the same Unix user. `wrap_command(cmd, *, hidden, writable, gpu, network, visible=,
  tmp_dir=, keep_env=, required=True)` → shell string; `argv_wrap` for subprocesses. Path model: everything readable,
  nothing writable, except hidden (unreadable), visible (re-exposed inside hidden), writable; most specific rule wins;
  `~`/`$VAR` are expanded at run time on the target node; defaults hide `~/.ssh`, `~/.claude*`, `~/.config/rsi`,
  other credential files, /tmp, /var/tmp, /run/user. The engine is chosen at run time:
  **bwrap** (user namespaces: read-only bind of /, tmpfs/`/dev/null` masks, private
  /tmp /dev/shm /proc, pid/ipc/uts(/net) namespaces) or **Landlock** (e.g. Ubuntu 24.04 nodes, where AppArmor
  blocks user namespaces and bwrap is absent: allowlist of hierarchies, TCP denied when `network=False` with ABI ≥ 4,
  ptrace/procfs of outside processes blocked). Fail-closed: no usable engine → exit 97, command not run. The launcher
  stays outside as a subreaper supervisor: it forwards SIGTERM/INT/HUP and kills every leftover descendant. Secret-
  looking env vars are dropped except `keep_env`. Jobs: `JobSpec.candidate_command` (+ `JobSpec.sandbox`) runs the
  candidate sandboxed (`writable=[$RSI_OUTPUTS_DIR, $RSI_WORKDIR]`, GPU iff `gpu != "none"`, network off), then
  `JobSpec.command` (trusted phase) outside it in a clean cwd; backends add site paths (`sandbox_hidden`) via
  `RSI_SANDBOX_HIDDEN`, which also applies to
  `wrap_command` output embedded in `JobSpec.command`. Landlock limits: no path remapping (an expanded ancestor of a
  hidden path loses rights on its own entries, e.g. `ls ~` fails), metadata (stat/chmod/utime) is not restricted,
  signals to outside processes are not scoped before Landlock ABI 6.

## 8. Evolve (`rsi.evolve`)
`Driver.tick()` is one step that never waits for an LLM session; `run_forever()` loops `tick(); sleep(poll_s)` (see
`driver.py` docstring).
0. recover: pending submit intents / completed submit activities without `job_submitted` are finished first
   (`Pool.submit` reconciles with the cluster and adopts the job — never a blind resubmission).
1. ingest: `Pool.poll` → `job_state` (+ `budget_charged` for terminal jobs); `Pool.ingest_metrics` → `metric`.
2. decide per node: kills are enforced (STOP file in the job's outputs dir + cancel, re-issued after a restart;
   a done node's cost job is not cancelled); dry-run outcome → `ready`/`failed`; `queued`/`running` from job states;
   `score` from `trusted_result.json` (§3); cost jobs → `cost_measured`;
   ours: `slots.early_stop` on each running seed vs the same-fidelity control → `node_status(killed,
   cause=early_stop)`; when every seed is finished: ours: `slots.promote` (extra seed → `node_field seeds`, else
   `done`); baseline: `done`. A LOST job is resubmitted once (new key `…:r1`); no scored seed → `failed`.
6a. dispatch (refinement): free GPUs are filled from the existing buffer *before* any LLM work of this tick; then
   finished LLM calls are harvested (see "Concurrency" below).
3. memory (ours): analyst card for every finished node whose jobs are all charged and whose wanted cost measurement
   is done (numbers from State; a rejected
   card is retried once with a new attempt key, then a fallback card with the verdict implied by the numbers).
4. phase: `slots.phase_switch` → `phase_changed`; a `control` node (unchanged seed program) is created for a new
   fidelity without one; ours: at each boundary the strategist review (notebook, family summaries, rules — each
   validated, rejects reported); also every `memory.review_every` (20) finished candidates (`mem:<j>:review`).
5. supply: if pipeline nodes (proposed…ready) < `buffer.ready_target` and the budget can still pay one job:
   ours: `slots.allocate` (recorded as an `allocate` activity) → researcher → nodes; baseline: `baseline_agent`
   (triggered by a refill need or new results; its `stop` list kills nodes with cause `agent_stop`, its
   `notes_append` goes to the notes file) → nodes. Then each pipeline node advances: developer in its own worktree
   (`runs/<id>/worktrees/<node>`, branch `node/<node>`; everything it did is squashed into ONE commit with fixed
   author/date, so a re-run after a crash reproduces the same sha) → reviewer (terse) → approved.
6b. dispatch: dry-runs of approved candidates first (short; they unblock the pipeline), then cost measurements, then
   pending seeds of in-flight nodes, then ready nodes (controls first). Every submission passes
   `budget.check_submission` (reservations = estimated GPU-h of uncharged jobs) and training the inference-cost gate
   (§3); a refused in-flight node is finished with what it has.

**Concurrency (LLM worker pool).** A tick never blocks on a model session. An LLM step builds its context and request
on the main thread, `Router.begin` writes the intent (the developer's worktree is hard-reset just before), and
`Router.execute` runs on a bounded `ThreadPoolExecutor` (`options.llm_workers`, default 3; run config `options:`).
Limits: at most `Driver.llm_cap()` calls in flight: `llm_workers`, raised by the number of free GPUs without a ready
candidate up to `llm_workers_max` (default 6; computed once per tick); at most one per node (worktree safety), at most
one per round/phase key. In the DOWSER dev run the LLM pipeline, not the GPUs, was the bottleneck: about 3 of ~20
GPUs were busy on average in the first two days and the ready buffer was empty in most hours.
Each tick harvests the finished futures in sorted key order and records them on the main thread (`Router.finish`;
`Run.emit` is not thread-safe, so no event is ever written from a worker); the launching stage applies the recorded
result when it runs next — the same code path as resuming after a crash. GPU-side stages (recover, poll, ingest, early
stop, promote, cost ingestion, dispatch) run every tick regardless of calls in flight. Phase reviews stay sequential
(review i+1 is built on the memory of review i). Rate limit → `note kind=llm_rate_limited {retry_at}`; no new launch
until then (re-read from the log on restart). Auth error → `needs_human`. A crash leaves the calls in flight as
pending intents; the next process re-launches them under the same keys (worktree reset first), so each lost call is
re-run at most once per crash and no activity is completed twice. Determinism: `options.llm_sync=True` executes every
call inline in its tick (identical event logs run to run; used by the determinism and tick-by-tick tests and by
`rsi tick`). In pool mode the harvest order is deterministic (sorted keys) but completion times are not, so logs
match only under a deterministic completion schedule (the tests' step executor). Run end, a STOP file and `max_ticks`
drain in-flight calls (up to `llm_drain_s`, default 1 h) so their results are recorded.

Slots have fixed signatures `fn(view: dict, params: dict) -> decision dict`; their views are pure functions of State
in `phases.py` (sigma: `task.yaml calibration.sigma`, else the pooled seed std of control nodes, else None → no
kills). Loop C may later rewrite slot files under bounds; in the MVP they are fixed defaults.

Activity keys: LLM `<node>:<role>[#n]`, `round:<r>:researcher[#n]`, `bround:<r>:baseline_agent[#n]`,
`phase:<i>:strategist[#n]`; step activities `round:<r>:allocate|apply`, `bround:<r>:plan|apply`, `phase:<i>:review`
(multi-event steps, written to be safe to re-execute); jobs `<node>:train:s<seed>[:r<k>]`, `<node>:dryrun[:r<k>]`.
LLM failures: `RateLimited` → note, no LLM step until `retry_at` (GPU-side stages continue), then attempt `#n+1`;
`AuthError` → `needs_human` note, supply stops in this process; schema/timeout/… → next attempt next tick, give up
after `llm_max_attempts` counted failures. `buffer_ok` (router API fallback) = ready nodes ≥ free GPUs.
Every call: context pack stored (`contexts/`, artifact, `note kind=context`), prompt stored by the router, result
audited (`audit_flag`; high → `node_status(invalid, cause=audit)`).
Run end: `budget` (nothing active, no LLM call in flight, and the remaining budget cannot pay one job), `stop_file`
(`runs/<id>/STOP`; running jobs are left alone, a restart resumes them) or `needs_human`; a `note kind=run_finished`
marks the final node (best mean over seeds among nodes measured within the final cost cap) and the best overall. `run_started` records `framework_sha`/`task_sha`; a change on restart is noted.

Task fields read by the driver besides the required ones: `commands.{train,dryrun,smoke,predict}` (`str.format`
fields `seed, steps, fidelity, node_id`; jobs also get `RSI_OUTPUTS`, `RSI_SEED`, `RSI_FIDELITY`, `RSI_PURPOSE`,
`RSI_DATA_VIEW`), `evaluator.{command,predictions}` (required), `cost_meter`, `sandbox.network`,
`fidelity.<name>.{steps,time_limit_min,gpu_h_est}`, `default_fidelity`, `resources`, `dryrun.{gpu,cpu_fallback,cpus,
mem_gb,time_limit_min,gpu_h_est}`, `seed_program`, `calibration.sigma`, `inference.{cap_explore,cap_final}`,
`human_reference.infer_s_per_img`, `metric.selection_split`, `eval_dir`, `data_rules`. The data view is built in
`runs/<id>/data_view`. See `tests/fixtures/toy_task/task.yaml`.

### GPU size classes
`JobSpec.gpu`: `any` (any configured type, fastest startable first), `large` (any type except the backend's
`small_types`, default turing / pascal / A100 MIG slices), `a100` (cost measurement), `none`. A train job that fails
with a CUDA out-of-memory error or times out on a small type is infrastructure, not a result: it is resubmitted once
with `gpu="large"` (`Driver.small_gpu_failure`, option `small_gpu_types`).

### Backend settings
Task-specific backend settings live in `task.yaml: backend_defaults.<kind>` and are merged under the run config's
backend entry (`cli.build_driver`). A submit command that fails before Slurm has a job is reported LOST (resubmitted),
not FAILED. Backends and options are infrastructure: they are excluded from the config sha and from the frozen-config
check, so they may change on a restart.

### Failures that are not results
- Small GPU (turing / pascal / MIG): a train job out of memory or time is resubmitted once with `gpu="large"`.
- Mismatched backend software (`env_mismatch_backends`, default none): a train or dry-run job failing with an
  import / API / binary / bfloat16 error is resubmitted with `JobSpec.avoid_backends` (another backend).
- Plateau counting and gate triggers ignore failed / invalid nodes.
- Dev phase: `rsi revive <node> --reason` marks a node's failed latest jobs `job_retry` (resubmitted) and puts the
  node back into the pipeline, logged as an intervention.

### Token economy and proxy curves
- Pre-implementation check (PACER runs): a new proposal first goes to the `prechecker` role (no tools, proposal text
  and rules only); a rejection marks it invalid before any developer session is spent. A failed check lets it through
  (the code review after implementation still applies).
- A family closed by a gate cancels the LLM sessions of its nodes still in flight (`Router.cancel` ->
  `ClaudeCLIBackend.cancel` kills the session's process group; the call ends with error kind `cancelled`).
- Developer sessions: at most 50 turns; the smoke test must finish within 5 minutes on the GPU-less workspace machine.
- `task.yaml: metric.curve_comparable: false` declares that the learning curves candidates report are their own proxy,
  not on the evaluator's scale: no early-stop kills against the control's curve, and the potential of an unscored
  node is an empirical-Bayes prior (`potential.child_gain_prior`): the first parent's gain over its control plus the
  family's typical child gain over the parent (median, spread 1.4826 MAD, so collapsed runs do not set it), shrunk
  towards the run-wide value, which is shrunk towards (0, 3 sigma); without a scored parent, the same-fidelity
  control +- 3 sigma. (A flat parent +- 3 sigma gave every family with a child of the incumbent the same option value.)

### LLM routing (router policy; run config `llm.router`, overridden by `options.router`)
`api_only_until` (epoch): every call goes to the API until then (subscription only when the API is not allowed);
`switch_at_utilization`: once the subscription reports that share of its rate-limit window used, new calls go to the
API until the window resets, a rejected call goes to the API at once. Each window is tracked with the reset time
from the report that names it (`rateLimitType` with its `resetsAt`; later reports naming another window update its
share). A scalar threshold applies to every tracked window; a dict sets it per window (`{five_hour: 0.75,
seven_day: 0.9}`), and a window it does not name counts only when used up. A rejection by any window still stops the
subscription. `reserve_above_utilization`: past that
share, when the API is not allowed (cap reached), wait for the reset instead of using the rest of the subscription
(this pause is the router's own: it is not restored on restart, the router re-derives it from the replayed usage; a
supervisor `note kind=llm_pause_cleared` lifts every pause logged before it);
`inflight_headroom`: each subscription session still running counts as that much extra utilization (long developer
sessions keep using the window after they start; scalar or per window like the threshold); `fallback_if_wait_over_s`: older rule (wait for
short resets). A billing or auth error on the API parks it for `fallback_account_cooldown_s`. A rate-limit pause ends
early for a role whose next call fits the API cap (checked per role, so a cheap review can go while a developer
session cannot), and the router's own reserve pause ends as soon as the subscription is no longer saturated (the
in-flight sessions behind the headroom have finished; note `llm_pause_lifted`). Within a tick, reviews of implemented
candidates (one call away from their GPU jobs) go before cards, the manager and new proposals. The API key reaches the CLI through a pipe fd; the child environment is
stripped of every `ANTHROPIC_*` / `CLAUDE*` variable (inherited desktop-app variables would bill another account).

### Loop C: PACER (`evolve/pacer.py`, `evolve/potential.py`, role `manager`)
Active for ours when the policy has a `pacer` section (the frozen pre-PACER policy in
`tests/fixtures/policy_legacy_v0.yaml` keeps the infrastructure tests on the old flow). Five priors, one decision each:
Portfolio (Stage-Gate + set-based engineering: families move scout -> develop -> confirm or are closed; at least
`pacer.min_open_families` open in the first stage), Appraisal (real options: allocation and gates use the option value
E[max(X - incumbent, 0)] of each family's potential at the top fidelity), Curve pacing (technology S-curve: a plateau
of the best-so-far curve asks the manager to stay / advance along Loop B's move ladder architecture -> inference ->
ensemble / stop; the manager may also advance unasked at any gate, and no stage has a budget share: no GPU-h total is planned, the run's optional limit is a safety cap the dossier mentions only when it is close; by default there is none), Endgame (OCBA seeds, `slots.promote`; the initial repetitions `promote.default_seeds` are a
dataset property the manager sets from the measured seed spread, controls keep at least two seeds unless the task gives
a calibrated sigma; seeds shrink only training noise, so finalists tied on the generalisation check are kept for
combining rather than separated with seeds), Review (PDCA: predictions are logged and checked; the audit
fraction follows the estimator's calibration). Generalisation check (dossier): each family's best top-fidelity node
paired item by item against the incumbent, gap +- the standard error of the mean paired gap when the selection items
are resampled (whole groups when the task declares `metric.item_group`, a regex giving each item's group, only for groups the dataset documents, never inferred from file names: items of one group are not independent; the SE is then cluster-robust and never below the item-level SE); within `pacer.TIE_SE` (2) SE it is a tie, and a kill of a tied family is a gate conflict (held).
- Plateau count (`pacer.stall_count`): candidates finished since the best real top-fidelity score last improved by
  more than one sigma; lower-fidelity candidates count as finished but never move the best (their potential
  estimates had hidden 7 real top-fidelity improvements in the DOWSER dev run; offline replay
  `runs/_scratch/replay_stall.py`).
- Dossier "Parameter stability" line: per management parameter, how often it changed and reversed direction, and the
  share of training jobs that are added seeds. A rejected candidate more than `suspect_sigma` (10) below the
  incumbent gets flag `suspect_result` (shown to the analyst): more likely a bug than evidence about the idea.
- Each process start logs `llm_budget_plan` (switch points, headroom, API cap and spend; `unset` lists what has no
  planned limit).
- Gate semantics: `kill` closes the family and kills its unfinished candidates; `hold` freezes them (no LLM step, no
  new job; running jobs finish) until the gate changes; a `go` with `max_nodes` admits at most that many new
  candidates in the family after the gate (proposals beyond it are rejected); a `go` with `min_parallel` (at most
  `FROZEN max_parallel` 6) keeps that many candidates of the family in flight: the allocation requests the missing
  ones before anything else (`Driver._parallel_deficits`, within `max_nodes`). After the manager's `stop`, a candidate
  that already has a job (dry-run or training) finishes and is scored; one without any is killed (cause `converged`).
  A node killed before any job ran gets its card without an analyst call.
- Events: `gate {family, decision go|kill|hold|recycle, stage scout|develop|confirm|closed, reason, by,
  predicted_best?, top_fidelity?, incumbent_at_gate?, predicted_gain_sigma? (legacy), conflict?, max_nodes?,
  min_parallel?}`, `pace {decision stay|advance|stop, phase, next_phase?, stall, reason, skipped?, skip_reason?,
  evidence?, retracts_stop?, confirms_stop?}`, `note kind=manager_report {call, report}`,
  `prediction {id, kind, target, value, sd}`; node field `audit {drawn, spared, p, u, job_key}`.
- Manager calls `c:<k>:manager` (+ step `c:<k>:apply`) when `pacer.gate_every` candidates finished since the last
  decision, the pacing trigger fired, or `pacer.manager_triggers` fires: a child at least `pacer.strong_signal_sigma`
  (3) above its first parent, `pacer.failure_burst` (3) failed or invalid candidates (the latest status counts, so a
  revived node that fails again counts again), or `pacer.max_quiet_h` (2) hours without a decision while candidates
  finished (the time of each decision is recorded in its apply step). The reasons are listed in the dossier ("Why
  you are called now") and the families concerned are gated. In the DOWSER dev run the manager was called once in the
  11 h after the first trained decoder beat the seed by about 8 points. The dossier (`pacer.dossier`) holds only
  numbers computed from State; besides the sections above it shows the child hit rate, the incumbent's seed agreement
  (`pacer.seed_agreement`: per-item sd across seeds vs between items, pairwise r), the failures since the last decision
  with their job-log hints and last log lines, and the candidates not yet running.
- The manager is also the run's supervisor (it took over what the dev-phase supervisor did by hand): `revive` a failed
  candidate whose failure it judged to be the environment's (its FAILED / TIMEOUT / LOST latest jobs get `job_retry`,
  the node returns to implemented or ready with cause `revived`; at most `FROZEN max_revives` 2 per node);
  `node_actions` kill an unfinished candidate (cause `manager`), e.g. beyond the scope it set; `report` is a short
  progress report for the human governor (`note kind=manager_report`) on every call. Budget raises, data rules,
  protocol and framework code stay with the human.
  A gate contradicted by the 80% interval of the family's potential is held, not executed (`gate_conflict` note).
  Parameter edits must name an editable path (`pacer.EDITABLE`, with bounds) and a card whose `may_change` lists
  its section (`framework/knowledge_cards/*.md`); they are applied as `policy_changed` with the edit list.
- Predictions are absolute or like-for-like, never against a drifting reference: a go gate's `predicted_best` is the
  metric value the family's best top-fidelity node reaches after the gate (checked on those nodes); the researcher's
  `expected_gain_sigma` is the change over the first parent, checked as (node gain - parent gain), each over its own
  same-fidelity control. The dossier lists every family's best node per fidelity, the control per fidelity, and
  states that scores of different fidelities are not comparable.
- Cost measurement (with a cost meter, only measured nodes can be incumbent / final): the meter's time limit must
  fit the per-job cap (checked at start); without an incumbent, measurements run one at a time, best candidate first
  (`Driver._cost_to_submit`; the others stay wanted, so their cards wait); under PACER only top-fidelity nodes are
  measured. Every GPU type a backend can use needs an A100-eq factor (`cli._check_factors`); a backend may declare
  its own `a100eq_factors` (backends are outside the config sha, so a factor can be added to a running run).
- Provisional incumbent (`Driver.search_incumbent`): while the best top-fidelity node's cost is still unmeasured
  (e.g. stuck in the cost hardware's queue), option values, gate conflicts, `incumbent_at_gate` and the dossier use it
  as the reference, flagged provisional (as `slots.promote` already does: only a measured cost above the cap
  excludes). Cost measurement, final pick and the stop rule keep the strict (measured) incumbent.
- Dataset-level corrections belong to the manager, not to framework edits: `pacer.sigma_scale` (0.25-4, card
  `review_pdca`) rescales the task sigma (`Driver.sigma`) when the measured seed spread shown in the dossier
  (`pacer.seed_spread`, pooled within-node sd by fidelity) does not fit the dataset.
- Fidelity: new / scout families run at `pacer.scout_fidelity`, others at the stage fidelity; controls exist for both.
  Incumbent and final pick are top-fidelity nodes; plateau counting carries lower-fidelity results to the top fidelity
  through the potential estimator (`pacer.stall_count`). Ready nodes of confirm/develop families dispatch before scouts.
- Audit lottery: a would-be early-stop kill keeps running with probability `pacer.audit_p(early_stop.audit_p,
  calibration)` (floor 0.05, frozen); the draw is deterministic (`sha256(run_id|job_key)`) and logged.
- Stop (`converged`): in the last stage, after max(2, stall_rounds) finished candidates without a > 1 sigma
  improvement, with the leader verified at the top fidelity and tuned, and on the manager's `stop`. Before the last
  stage the same conditions apply and the manager must give `skip_reason` (the pace records the skipped stages);
  `advance` may also name any later stage in `next_phase` (stage skipping: the evidence already rules a stage out, e.g.
  high seed agreement before an ensemble stage). A stop may list `evidence` nodes; if one of them ends without a valid
  result (failed, invalid, killed, or done without a score), the manager is asked once whether the stop stands
  (`Driver._stop_check`; the run does not end on `converged` meanwhile; `stay` withdraws the stop with
  `retracts_stop`, `stop` confirms it). After a stop nothing new starts; running jobs finish. The budget remains the
  hard cap.
- Plateau and diminishing returns: an improvement counts for `pacer.stall_count` only if it also holds item by item
  (paired check against the previous best: positive and not a tie); `pacer.child_hit_rate` is the share of the last
  `pacer.hit_window` (16) finished proposals and compositions that beat their first parent by > 1 sigma. A full window
  without a hit asks the pace question (`Driver._diminishing_question`, at most once per half window of new children).
  Dev-run-2 replay: a window of 12 fired at 23 h, just before the run's largest gains; 16 first fired at 30 h, 4 h
  after the reported score's plateau and 12 h before the actual first advance.
- Extra seeds (`slots.promote`): with `promote.top_fidelity_only` only top-fidelity close calls get them, and none once
  added seeds are `promote.max_extra_share` (0.2) of the training jobs (dev run 2: 42% of the jobs, 40% of the
  training GPU-h, 11/105 decisions changed).
- Loop A during LLM pauses: random (even) trials need no LLM and are created during a pause (the LLM tuner's odd trials
  wait). When GPUs would idle (free GPUs, no ready candidate, nothing in dry-run, and the LLM pipeline blocked: paused or
  at its session cap), up to `loop_a.idle_fill_trials` (4) extra seeded random trials of the incumbent's composition
  are created, one at a time (`Driver._idle_fill`).
- Researcher feedback (`Driver._researcher_feedback`, appended to its request): its own calibration (mean expected vs
  realised median gain over the first parent, hits > 1 sigma, overall and in the last 20) and the last proposals the
  prechecker or reviewer rejected, with the reason (dev run 2: the same data-rule breach, gates computed on sel
  images, was rejected 20 times).
- Researcher remedy map (V1): the researcher's optional `remedy_map` (error component, remedy type, status tested |
  weak | untested | outside_phase | ruled_out, evidence) is validated leniently (`driver.clean_remedy_map`: malformed
  items dropped, at most 30), kept in the round's apply record, and the latest one (`Driver._remedy_map`) is rendered
  into the next researcher request to be updated, not rewritten (dowser-A2m4: a confounded test drifted to "ruled out"
  in two calls). The PACER dossier lists its open entries (`pacer.remedy_open`: every weak one, untested ones on the
  two largest errors); the plain manager's does not.

### Loop C level 3: control methods (`evolve/methods.py`, `evolve/method_runner.py`)
Loop C works on three levels: state updates (gates, pace, node actions), bounded threshold tuning (`pacer.EDITABLE`,
card-gated) and **method self-improvement**: the manager may rewrite one of Loop C's own control methods with
`method_change {method, hypothesis, card, code, params}`. Methods are pure `run(inputs, params) -> list` functions run
by `method_runner` in a separate process inside the OS sandbox (no network, nothing writable; option
`method_sandbox`, default on) with a restricted namespace (no `open`/`exec`, imports limited to math, statistics,
itertools, functools, collections, bisect, heapq, operator). C0 versions reproduce the built-in behaviour (tested
against it):
- `child_gain`: {mu, sd} of a candidate's gain over its first parent before it runs; an adopted version replaces
  `potential.child_gain_prior` (via `potential.PRIOR_HOOKS[run_id]`), i.e. the option values used by allocation and
  gates. Scored by CRPS on every finished candidate, inputs built as of its creation (`methods.child_gain_cases`).
- `plateau`: positions in the finished-candidate history where the diminishing-returns pace question is asked
  (`Driver._diminishing_question`). Scored by false alarms (an improvement within one window after the question) and
  late or missed questions on flat stretches (`methods.plateau_loss`, frozen window 16).
Takeover protocol (frozen): the candidate must beat the active version on replay of all resolved cases (child_gain:
paired mean CRPS lower by more than one SE, at least `REPLAY_MIN_CASES` 10 cases), then on the next `SHADOW_CASES` (8)
newly resolved cases (prospective) -> `method_adopted`; it is monitored every `MONITOR_CASES` (8) against the version
it replaced and rolled back when worse (`method_rolled_back`). One candidate per method at a time, `MAX_PROPOSALS`
(6) per method per run, a knowledge card (core or `knowledge_cards/library/`) must ground it. Events are notes
`method_proposed / method_evaluated (stage replay|shadow|monitor) / method_adopted / method_rejected /
method_rolled_back`; code in the artifact store; `MethodRegistry` is rebuilt from the log on restart. The dossier
shows each method's contract, version, diagnostics (child_gain: CRPS, bias, 80% coverage, researcher bias; plateau:
questions, loss) and last evaluation; every `pacer.method_review_every` (6) manager calls (once at least 10 cases
are resolved and no candidate is in shadow) it asks for a method review and includes the active code and the full
library. `pacer.self_modify: false` (run config `policy_overrides`) keeps C0 fixed: the fixed-C0 arm; it keeps
level 2 unless `pacer.param_edits: false`. Knowledge cards with broken front matter now raise a ConfigError (in the
DOWSER dev run two of the five PACER cards, curve pacing and PDCA, never reached the manager because of an unquoted
colon in the title).

### Audits of closed families, complementarity
- After every manager kill, a deterministic draw (`pacer.audit_draw`, logged as `kill_audit_draw`) schedules with
  probability `pacer.kill_audit_p` (0.1; `kill_audit_p_thin` 0.3 when the kill rested on at most two scored nodes or
  none at the top fidelity) an audit: a verify node (`created_by audit:<node>`) that re-runs the family's best node at
  the top fidelity, within `pacer.audit_budget_frac` (0.1) of the GPU-h spent. Audits are exempt from gate kills and
  holds. A finished audit is compared with the incumbent (paired over items); one that ties or beats it is a
  possible misjudgment: it calls the manager and is listed in the dossier ("Audits of closed families").
- `pacer.complementarity(state, a, b)`: oracle gain of taking the better of two nodes item by item, the share of items
  where `a` is better and the item correlation; shown in the generalisation check and in `rsi analyze`.

### Selection: the framework's own business (`Driver._sel_cfg`)
The task gives only its data partition. When it includes a selection split (train / val / test: `splits/<val>.txt`
exists) candidates are selected on it as is and the result is reported on test. The selection split may be the
reported one (DOWSER from 11-09: selected and reported on its 194 val images, as in the DOWSER paper, with one fidelity);
then nothing is carved, `selection_change` is refused and checkpoint manifests carry no scores (a candidate must not
choose or weight members by evaluation scores). When it gives only training data and
the reported split (train / val), each run carves its own selection pool from the training pool (`splits/train.txt`,
else `splits/unlabelled.txt`; `metric.selection.pool` overrides): C0 takes `selection.initial_frac` (0.15, at least
`selection.min_items` 40) with the task's seed (the same draw in every arm of a case); Loop C may grow it
(`selection_change {expand: k}`, at most half of the training pool in all), for instance when finalists tie with an
item SE above the seed sd (trigger "selection noise"). Moved items leave the training pool, so later candidates train
on fewer items; earlier ones keep their scores. The run keeps run-local `splits/`, `<sel>/`, `<pool>/` (one symlink
per item) and immutable `splits/<sel>.v<k>.txt`; a job exports `RSI_SEL_LIST` (the version current at submission, or
when its checkpoint sources started training) and the evaluator scores exactly that list (low fidelity: a fixed
prefix of the first pool, `selection.low_frac`, at least 20). A node's value (means, ranking, promotion, the incumbent) is the mean over the items every job of its fidelity was scored on (`memory._base.common_items`), so nodes on different versions are compared on the same items; the paired check uses all items the two share (dowser-A2r3 11-09: the added items scored about 1.4 mIoU lower, so plain means had cost every node on the grown pool about 4 sigma against the incumbent line). `metric.selection.exclude`: documented duplicates that
never straddle training and selection. The final method is the manager's choice at its stop (`pace.final`) among the
finalists (top fidelity, within the final cost cap, not shown worse than the best on the paired check); otherwise the
best eligible mean.

### Fixes after the dowser-A2r3 audit (11-09; `runs/_scratch/formal_fixes.md`)
- Prechecker: its decision is applied whenever its (asynchronous) result is read; a self-imposed rate-limit wait is
  not an outcome (5 rejections had been ignored).
- Gates bind every kind of new candidate (`Driver._family_admits`): hold and a used `max_nodes` stop tuning trials
  and re-runs too; the allocator gives a closed family's slots to new families and the researcher sees why its
  previous round's proposals were not created.
- A gate decision that conflicts with the statistics is not executed (the family keeps its gate); the next dossier
  lists it with every refused request (`_last_refused`), and repeating it executes it.
- An adopted child_gain method runs per open candidate with that candidate's inputs (as in its replay); a method
  proposal with too few resolved cases is refused with the reason and not recorded; shadow uses the replay criterion
  (better by more than one SE); a rollback to a manager version keeps monitoring it against C0.
- Evidence for the plateau and gate counts: done nodes, and kills after a training job ran (`pacer._evidence`); an
  advance's stall is not asked again in the new stage.
- Added seeds are judged by the seeds a node was created with (`node.seeds_created`).
- Memory writes: notebook, family summary and card prose may cite numbers from the task brief
  (`Run.given_numbers`); the strategist and the analyst are told their limits; the strategist's next call lists its
  rejected writes; a role's retry is told why its previous answer could not be used; context packs point to the run's
  readable files (no `rsi` commands, nothing above the run directory).
- Jobs: a job squeue still lists after a NODE_FAIL / PREEMPTED record is requeued, not failed; the infrastructure
  retry cap counts only earlier attempts lost to infrastructure (not queue reposts).
- Presets: `promote.default_seeds` 1 (controls keep 2), `loop_a.idle_fill_trials` 1; the strategist writes lessons,
  not process rules; no role waits for a human.

### Loop B / Loop A / memory details added after the process retrospective
- Graft candidates: nodes of other families with > 1 sigma over their own parent, not yet combined with the
  incumbent's line, are listed in the researcher's request (`Driver._graft_candidates`).
- Fidelity calibration: until `pacer.calibration_pairs` (4) commits are scored at both fidelities, early scouts are
  re-run at the top fidelity as verify nodes.
- Loop A: trial i is a seeded random draw when `i % loop_a.random_every` (4) == 0, else the LLM tuner.
- The analyst's retry tells it why its previous card was rejected.
- Plateau count and plateau-method history share one walk (`pacer.improvement_walk`).

### Arms, convergence, branching, analysis
- Run config `policy_overrides` (deep-merged into the arm's policy, part of the config sha) sets per-arm research
  policy, e.g. the fixed-C0 arm `{pacer: {self_modify: false}}`.
- Run config `policy_variant: <name>` (ours only, part of the config sha) runs on `framework/<name>/policy.yaml`;
  the variant's `prompts/<role>.md` and `rules/initial_rules.md`, where present, replace the framework's
  (`RoleRegistry.variant`, `Driver.rules_path`). `plain` is the Loop C ablation (arm A0, `rsi/evolve/plain.py`): a
  `plain_manager` section instead of `pacer`, and no `early_stop`, `promote` or `phase_switch`. `Driver.manager_on`
  (a manager exists) keys what any manager needs: Loop A, prechecks, audits and repairs, review rounds, manager-planned
  supply, stage entry and the stop path; `Driver.pacer_on` keys PACER's own computations (potentials, sigma checks,
  curve pacing, triggers, audit lotteries, kill audits, verify/scout nodes, cards, parameter and method changes). The
  plain manager sees a dossier of results only, is called every `plain_manager.call_every` finished candidates, when
  nothing is planned and at stage entry, and its stop needs no plateau count (last stage or `skip_reason`, the
  leader's tuning done, no audit or repair open).
- The baseline agent may end its own search (`finish: true`, `finish_reason`): a `pace stop` by `baseline_agent`;
  supply stops and running jobs finish, as for the manager's stop.
- No convergence backstop: every arm ends by its own judgement only (the manager's `pace stop`, the baseline agent's
  `finish`), or when the GPU budget runs out (removed 2026-11-09 at the user's decision; a fixed rule must not end
  a search the arm judges unfinished).
- `rsi fork --from-run-dir SRC --config NEW.yaml --at first_adoption|end|<seq>` (`rsi/fork.py`): a new run with the
  history up to the fork point (`run_started` relabelled, `forked_from` recorded), the artifact store (hard links) and
  the workspace (worktree registrations dropped). Jobs not ended at the fork point are marked LOST in the branch and
  resubmitted under its own job directory; jobs inherited from the source (`note kind=forked shared_jobs`) are read
  but never moved or fetched (`Driver._foreign_jobs`). Used for the fixed-C0 arm of the main case.
  `first_adoption` branches just before the shadow verdict that adopted the first method (its "adopted" verdict
  belongs to the source arm), and a fixed-C0 run never evaluates a candidate (`_method_step` returns; the dossier
  hides it): the branch inherits the candidate that was in shadow as pending (found 11-10 before dowser-A1r4; the
  old fork point would have let the branch adopt child_gain v1 at its first tick).
  Inherited jobs' models are located where the source run left them: its remote job dirs (`job_dir(key, run_id=src)`)
  and the moves in its own log (`artifacts_stored`, also those after the fork point); dowser-A1r4 looked under its
  own run id, found no reused checkpoint, and 13 of its first 26 nodes ran without their warm start (stopped).
- `rsi analyze` (`rsi/analysis.py`): process metrics, the quality-cost curve, milestones (reported score thresholds;
  default the task's human reference), decisions (kills with their evidence class, paces, parameter edits, method
  events, revives, node kills, reports), audits and the misjudgment share, calibration, complementarity; the same JSON
  for every arm and case. Protocol of the formal runs: BENCHMARKS §6.

### Queue age (11-10, infrastructure)
Where Slurm priority is mostly queue age, reposting a stuck job resets its age. `_repost_stuck` therefore reposts a
stuck job on the same backend only once: a job still pending there afterwards waits for jobs ahead in the queue. Moves
to another backend with a free GPU are unchanged. The orchestrator process needs about 4 CPUs and 32 GB with three
developer smoke tests in parallel.

### Backend probe proven by a passed dry-run (11-10, infrastructure)
`_probe_avoid` gives a backend without a proven job one train / dry-run job at a time. Only scored (train) jobs
proved a backend, and dry-runs come first in the queue, so while dry-runs waited on both backends no training could
start (dowser-A0 smoke: two passed dry-runs sat `ready` for hours with GPUs free). A completed dry-run with exit 0
now proves the backend as well; a failed one still proves nothing. Wall clock only (GPU-h unchanged); A2r4 ran
under the old rule.

### Baseline arm after the dowser-A0 audits (11-10; two independent reviews)
Loop C's extensions (stage ladder and move limits, precheck, cards, extra seeds, tuning trials, revive, gates, the
manager's final) are method differences. What was fixed is what broke or distorted the baseline itself:
- Boosters: `_review_rules` allows them where the policy has no stage ladder (the single "main" phase allowed none,
  so every TTA/post-processing candidate was rejected); reviewer/developer wording refers to "allowed now".
- Feedback (`_baseline_feedback`): experiments that ended without a score with status, cause and reason; the previous
  round's refused proposals and ignored stops; GPU-h spent (`PC.spend_line`); the data rules and caps (`rules` field,
  same text as the reviewer's); checkpoints and `predicted_cost_multiple` explained; the metric direction in the
  context header; the final rule in program.md; own pointers (`BASELINE_POINTERS`, no ours-only memory files);
  curves of a task with `curve_comparable: false` labelled as the program's own estimate.
- Pacing: an agent that left slots free by choice is asked again only when a result arrives, or after
  `BASELINE_IDLE_REASK_S` when nothing is under way (it was asked every tick); a `finish` creates nothing new and
  `_supply` returns; reviews get LLM priority as in ours; a discarded round is noted.
- Shared: `final_by` is "manager" only for a manager's final; several fidelities need `default_fidelity`
  (`_check_task`). Without a cost meter no node is ever final (by design): every task needs one.
- Open for the next tasks (not DOWSER): when selection != reported, reported-split scores are in LLM-readable files
  (trusted_result.json, events) — hide them before GPR/masonry; with a GPU-h budget, a run that ends on budget does
  not wait for wanted cost measurements.

## 9. Dev phase vs locked runs
In the DOWSER development phase, the interactive Claude Code session plays the LLM roles through the same CLI
(`rsi propose / implement / card` write the same events as the automated roles; `rsi intervene` logs human input;
`rsi tick --live` advances the loop one step). After locking, `rsi run --live` drives the same code with the
`claude_cli` backend. Real backends are only built with `--live` (safety interlock); `--dry` uses the fake cluster
and the scripted fake roles of `evolve/dryrun.py` in-process (a dry run cannot be resumed by another process). The
`fake` backends make the whole loop testable without GPUs or tokens.
