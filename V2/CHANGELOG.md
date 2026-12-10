# Changes in V2 (relative to V1, the version used for the paper's runs)

V2 improves and fixes the details of V1 listed below.

## 1. Extra seeds respect the checkpoints a candidate reuses

**Problem.** A candidate that loads the model of its parent with the same seed failed at the end of a two-hour training
job because the parent had never been trained with that seed. The framework then tried yet another seed, which failed
in the same way.

**Change.**
- `driver._extra_seeds`: a candidate that reuses checkpoints of other candidates gets new seeds only from those every
  reused candidate has a scored model for. Without such a seed it gets none and is decided on its scored seeds.
- `driver._job_spec`: before a training job is submitted, its seed's inputs are checked. While a reused candidate
  still trains that seed, the job waits. When the reused candidate has finished without it, the seed is removed from
  the candidate before it runs (a candidate's last seed is kept and fails fast on its own start-up check).
- Developer prompt: a program checks at start-up, before any training, that every input the full run reads exists.
- Reviewer prompt: code that checks an input only when it is loaded after training is sent back for repair.

## 2. Confirmation seeds in parallel, none for negligible gaps or at a plateau

**Problem.** Extra seeds for a close call were added one at a time, each after the previous one finished: settling a
gap of 0.0004 SSIM took about 6 hours while GPU slots stood idle. In the same run 33 extra seeds took about a quarter
of the GPU-hours, and in the last third of the run all nine of them went to candidates within 0.6 sigma of the
incumbent.

**Change.**
- `slots/promote.py`, option `confirm_at_once` (on in `policy.yaml`): a close call gets all its remaining extra seeds
  at once, so they train in parallel.
- Option `negligible_sigma` (0.25 in `policy.yaml`, editable by the manager within 0 to 1): a gap below it is decided
  on the seeds already scored.
- Option `plateau_below_no_seed` (on in `policy.yaml`): at a plateau (`stall_rounds` finished candidates without a
  gain) a candidate below the incumbent gets no extra seed; one above it still does.
- Knowledge card `endgame_ocba.md`: keep free slots at work while confirmation seeds train.

## 3. Tuning no longer holds a stop

**Problem.** The manager had decided to stop, but a stop waits until Loop A has tuned the leading candidate, which
needed four tuning trials. Two of them ended without a score at their own gate, and the run waited 1.5 to 3 hours more
for trials whose gains were within the seed noise.

**Change.**
- `driver.tuning_settled`: once `loop_a.settle_after` tuning trials have ended and none beat the tuned composition by
  more than `loop_a.settle_gain_sigma` sigma, its tuning counts as finished: no further trial starts and a stop no
  longer waits for the trials still running. A trial that ended without a score counts as one without a gain.
- Both policies (structured and plain manager) set `settle_after: 2` and `settle_gain_sigma: 0.5`.
- A refused stop records what it waits for (`stop_blocked` in the pace event), and `rsi status` shows it.

## 4. The framework writes the first program

**Problem.** In V1 every task package carried a first program written by hand, which the human had to supply beyond
the task itself.

**Change.**
- A task package no longer needs `seed_program`. Without it the workspace starts empty. The researcher proposes the
  first programs with no constraint on the method beyond the brief, the task rules and the program contract: up to
  three at once (`GENESIS_PARALLEL`), each from a different method family. The developer writes each one, the reviewer
  checks it like any other candidate, and it must pass its smoke test and dry run.
- The first of them to be trained and scored becomes the seed node, the unchanged control of every fidelity
  (event `genesis_promoted`); the others continue as ordinary candidates. No other candidate is proposed, tuned or
  compared before the seed node has been trained and scored, so the data view, the evaluator and the backends have
  been exercised end to end once.
- A failure at any step (no proposal, an unfinished implementation, a rejected review, a failed dry run or training)
  goes back to the researcher with its cause, up to three attempts. When every attempt has failed and no other first
  program is still running, the run ends as `genesis_failed`.
- The task packages keep their first programs (`seed_noprior/`) as an option, commented out in `task.yaml`: set
  `seed_program` to start every run of a comparison from the same program.

## 5. The seed count follows the measured noise

**Problem.** The manager raised the number of seeds per candidate on early evidence and never lowered it after a new,
smaller measurement of the seed noise, so candidates in the middle of a run trained twice as many seeds as needed.

**Change.** Knowledge card `endgame_ocba.md`: after every new measurement of the seed noise, decide
`promote.default_seeds` again from the deciding gaps in sigma (one seed while they are well above 3 sigma, more only
near ties or at a plateau).

## 6. A new gain forecaster must also rank the cases no worse

**Problem.** An adopted gain forecaster with a lower forecast error did not change a single decision in an offline
replay (the top-ranked direction stayed the same in 47 of 48 states), and another adopted forecaster ranked the cases
worse (Spearman 0.56 to 0.20) and did not transfer to the other tasks.

**Change.**
- `methods.compare`: a new `child_gain` version must have a lower CRPS and also a Spearman rank correlation of
  forecast and realised gain no more than 0.1 below the active version's (`RANK_TOL`, frozen) to enter the shadow
  period and to be adopted. The evaluation notes record `rank_new` and `rank_old`.
- Manager prompt: states this requirement.

## 7. Training sufficiency is the framework's job

**Problem.** In a test run, candidates trained on a wall-clock budget and accepted whatever state they had reached
when time ran out. Scores then measured the time given, not what a method can do, and directions were closed on
results that had never converged. Only a sufficiently trained model shows what its idea can do; ensuring this belongs
to the framework, not to the task package.

**Change.**
- `config.TRAINING_RULE` is appended to every task brief and seen by every role: a program trains to its own stated
  criterion (a tolerance, a plateau, or a fixed schedule adopted from its parent or plan); the job's time limit is
  only a safety cap; at the end it writes `$RSI_OUTPUTS/train_report.json` (`converged`, `criterion`, `achieved`,
  `stopped_by`, `iterations`, `detail`). A criterion of the program's own that is not met is reported, not enforced:
  the program still writes all its outputs and the evaluator scores them. Exit code 3 (`stopped_by: "abort"`) is only
  for clear failures (non-finite values, divergence, a violated constraint or cost cap).
- Criteria must be reachable: tolerances well above the round-off and conditioning of the quantity tested. The
  reviewer asks for a reachable criterion with the same intent instead of copying an unreachable number.
- `driver._emit_training` records each finished job's report per seed in the node field `training`.
- `pacer.valid_evidence` / `improvement_walk`: a result cut short by the clock or by the framework (`stopped_by`
  `time_limit` or `stop_file`) on every seed is not evidence: neither a gain nor a failed attempt at a plateau. A
  program that ran to its end without meeting its own criterion is a result of the method as implemented and counts.
  An abort is negative evidence. The manager's dossier flags truncated results, warns when the last three finished
  candidates were all truncated, and notes when no finished candidate met its own criterion (the criterion may be
  unreachable for this problem).
- Early stops and manager kills are decisions, not tests of an idea. The default `early_stop.kill_margin_sigma` rises
  from 1.0 to 3.0, so only clearly failing jobs are stopped.
- `driver._health_check`: a running job whose loss curve turns non-finite after finite values is stopped (cause
  `health`) and a repair node opens; it counts as evidence only if the repair fails the same way.
- Prompts of the researcher, developer and reviewer and the initial rules R6 and R7 state the same rules; the analyst's
  node summary shows each seed's training state.

## 8. Optional metric composer

**Purpose.** A task may report several evaluation components while selection, extra seeds, early stops and the stop
decision still need one number. A composer agent combines the components into one decision score and may revise it,
within limits, during the run. Off by default (`policy.yaml: composer.enabled: false`) and inactive when the task
declares no components.

**Change.**
- `task.yaml: metric.components`: each component is `{split, metric, higher_is_better}`.
- `rsi/evolve/composer.py`: a rule is one of two fixed templates, `worst_of` or `weighted_sum`, one term per component
  with transform `identity|log10`, `offset`, `scale` and `weight`. The rule is deterministic code, so scores stay
  comparable.
- New role `composer` (`framework/prompts/composer.md`): writes the first rule at the start, and is asked again once
  the control's components are measured and at the start of each later stage; it may keep the rule or write a new one
  (at most `composer.max_versions`, default 3; none in the last stage). Before a new version `composite_v<k>` takes
  effect every scored job is re-scored from its stored components (event `metric_composed`).
- No candidate is proposed or compared before the first rule has been checked against the measured control. While a
  composite is the decision score, early stops, curve extrapolation and per-item paired checks are off, and gate
  predictions are compared only within one metric version.

## 9. Smoke tests run as cluster jobs; agent sessions run no computation

**Problem.** A developer session ran 10 to 14 minute training checks on the orchestrator's CPU node, was cut off after
an hour, and its retry started from a reset workspace, losing the code.

**Change.**
- `rsi-smoke` (`rsi/evolve/smoke_client.py`, installed in the workspace's `.smoke/bin/`): the session's command copies
  the workspace and writes a request; the orchestrator (`Driver._serve_smoke`) submits the task's smoke command as a
  job of purpose `smoke` on the cluster's GPUs, sandboxed and without the evaluator, and writes its status, exit code
  and log tail back. A newer request of the same node replaces a running one; the session's smoke jobs are cancelled
  when it ends. Smoke jobs count towards GPU-hours and budget.
- Every Bash command of a session is capped at 2 minutes (`BASH_TIMEOUT_MS`), and `nest_shell` caps the CPU time of
  every process a session starts (`RSI_SESSION_CPU_S`, default 150 s). The developer prompt: edits, imports and small
  function checks in the session; every run of the program through `rsi-smoke`.
- Backends: smoke jobs may use `smoke_extra_gpus` (default 1) GPUs beyond `max_gpus`, so they never wait behind hours
  of training, and go only to backends whose outputs are on the local file system.
- A failed developer call (timeout, crash, unusable answer) with uncommitted changes in the workspace is resumed from
  those files instead of a reset. A session whose output stream has not grown for `IDLE_TIMEOUT_S` (1200 s) is treated
  as stalled and retried.

## 10. Dry runs check the code path; evaluator verdicts

**Change.**
- A dry run passes when it exits with code 0 and writes its training report; a reduced job that did not converge is
  noted in the status reason. The dry run reduces the job size (stages, model, data), not the convergence or
  acceptance tests.
- Task option `dryrun.require_score` (default off): when on, a dry run that the evaluator cannot score fails (the score
  is used only for this check and not shown to the agents). Off by default because some tasks only need the dry run to
  finish.
- An evaluator result file without a score (for example "no states") is final at once; only a missing result file
  waits for the synchronisation grace period.

## 11. Only the manager's gates admit or close a direction

**Problem.** The strategist marked two directions `closed` while the manager's go gates on them still had places, and
the manager later opened one of them again. The allocator skipped `closed` directions while the re-planning check only
looked at go gates and places, so the search idled for about two hours.

**Change.**
- `slots/allocate.py`: with a manager (`managed`), only the manager's gates and quotas admit candidates; the
  strategist's `status` is a summary. Without a manager the strategist's closure still applies.
- `driver._planned_requests`: the researcher round, the idle check (`_search_idle`) and the empty-plan check
  (`_nothing_planned`) read one plan.
- The strategist's review input lists each direction's gate and places left.

## 12. Checkpoint hand-over includes the saved format

**Problem.** Candidates reusing a parent's checkpoint read its saved tensors wrongly, and this showed only in the GPU
dry run: the hand-over named node, seed and fidelity, and a smoke test with stand-in models cannot check the source's
format.

**Change.**
- The trusted phase of every training job runs `rsi/evolve/model_manifest.py` with the task's Python and writes
  `model_manifest.json`: every file under `model/` with its size and, where it can be read safely, tensor keys, shapes
  and types (safetensors headers, npz/npy without pickles, torch files with `weights_only=True`, so no candidate code
  runs). Best effort: it never fails the job.
- `_checkpoint_text` gives each source node's branch and commit and its inventory, and tells the developer to read the
  saving code first (`git show node/<src>:<file>`); the developer prompt says the same.

## 13. Promotion conditions belong to the orchestrator

**Problem.** A researcher wrote "promote only if it beats nX by 1 sigma" into `abort_rule`; the reviewer required
every gate rule of the proposal in the code and sent candidates back, and the developer invented files the framework
does not have.

**Change.** Reviewer prompt: only rules the program can decide at runtime from what it has belong in the code;
comparisons with evaluator scores, other candidates or controls, and promotion are decided by the orchestrator after
scoring. Researcher prompt: promotion conditions are not abort rules.

## 14. A manager decision made during a researcher round takes effect at once

`_researcher_waits` compared the manager's last decision with the previous round's `apply` step, so a go given after
that round's allocation but before its apply was taken as old and waited for the timer. It now compares with the
round's `allocate` step.

## 15. Re-asking the manager: only empty-plan calls count; the first program's score is a result

- `_last_result_seq`: a new result is a candidate's terminal status or the first score of a seed or control node; the
  researcher no longer waits for the 20-minute timer after it declined to propose before the first program scored.
- `_nothing_planned`: a new result with nothing to dispatch asks the manager on the next tick.
- The doubling of the re-ask interval (20 to 160 minutes) counts only manager decisions that produced no candidate
  before the next decision (`_empty_manager_calls`).

## 16. What every LLM runtime adapter must provide, checked before a developer session

**Problem.** An adapter for another runtime gave its sessions no access to the worktree's git metadata and to the run
directory's `jobs/`, `worktrees/` and `memory/`: the developer could not read other nodes' branches and made its own
`.candidate-git`, which was committed into node branches, and the other roles could not read job logs or diagnostics.
Its installation sat under a hidden path, so touching it was flagged by the audit.

**Change.**
- `llm/base.py` documents the contract: write access to the workdir, a temp dir and the worktree's git metadata
  (`git_metadata_dirs`); read access to the run directory except its bookkeeping (`run_dir_readable`); the runtime's
  own installation outside the hidden paths or declared by `install_dirs()` (re-exposed, not audited).
- Before a developer session, each adapter in use runs `preflight()`: the git metadata exists and every parent's
  branch can be read (`git log node/<parent>`); the Claude adapter also checks that the git metadata is not hidden.
  A failed check defers the call and records `developer_preflight_failed` (an infrastructure fault).
- `workspace.commit_node` keeps nested git directories (an embedded repo's `.git`, `.candidate-git`, any directory
  with `HEAD` and `objects/`) out of node commits; an embedded repo's own files are committed as plain files.

## 17. A forked run can read the diagnostics of the jobs it inherited

Inherited jobs stay in the source run's directory, which is hidden as another run, so a fork's researcher reading a
node's diagnostics was flagged and its round discarded. `driver._extend_visible` re-exposes, read-only, the
`diagnostics/` directories and logs of the inherited jobs; the rest of the source run, including the discarded
branch, stays hidden.

## 18. Trusted scores come only from submitted candidates; empty decisions are flagged

**Problem.** Jobs saved extra control outputs, and the manager and the researcher both waited for the orchestrator to
score them, which it never does; nothing ran.

**Change.**
- Researcher and manager prompts (both managers): a trusted score exists only for a submitted candidate's main
  predictions; extra outputs are never scored and nothing is scored on request; a control is compared by submitting it
  as its own candidate (it may reuse the parent's checkpoint and only run inference).
- The manager's dossier flags `allocate.empty_decisions_flag` (default 2) consecutive decisions that produced no
  candidate and asks for a different decision.

## 19. The coding agent is called the developer

**Change.** The role that writes and repairs the code, called `engineer` in V1, is called `developer` in V2: its
prompt (`framework/prompts/developer.md`), its key in the run configs and policies, its events and its code paths. The
paper uses the same name.

## Tests

`orchestrator/tests/test_v2.py` covers the changes (simulated runs with fake agents and a fake cluster show each
mechanism of changes 7 to 18 taking effect). Three tests of `test_retro_fixes.py` that check how tuning trials are
supplied run with the V1 tuning rule (`NO_SETTLE`). The tests read the package's own `framework/`.

## Live runs

All changes are covered by the tests. Changes 4, 7, 9 and 10 have also been exercised in live runs on a new PINN task
that is not part of the paper; changes 11 to 18 come from runs on another LLM runtime and have so far been checked
only by the tests.
