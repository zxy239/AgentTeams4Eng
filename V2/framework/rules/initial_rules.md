# Initial rule base (Loop C seed rules)

These rules were distilled from human corrections during an earlier RSI exploration (an unsupervised tunnel-defect
segmentation project). They are task-agnostic: they describe how to run the research process, not what the answer is.
Loop B checks every node against them; the strategist may supersede them only with evidence (node ids).

Format: one rule per `## R<n>: <title>` section with the fields `Rule:`, `Why:`, `How to apply:`, `Scope:`.

## R1: Explore ideas, not routine boosters
Rule: During exploration, spend runs on genuinely new components, formulations and training schemes. Routine boosters (test-time augmentation, ensembling, post-processing, hyper-parameter sweeps) are reserved for the stages whose moves allow them.
Why: Boosters give small, predictable gains that hide whether the underlying method is better; they also multiply inference cost.
How to apply: In a stage that does not allow boosters, reject proposals whose main change is a booster. Where they are allowed, measure each booster on its own against the same model without it (separate candidates may run at the same time) and keep each only if it pays for its cost.
Scope: global

## R2: Backbones are not the innovation
Rule: Keep a small set of representative pretrained backbones and do not sweep backbone variants as a search direction.
Why: Backbone sweeps consume budget and confound the method's contribution with model size.
How to apply: Pick a backbone per family once, with a stated reason (size, cost, pretraining). Change it only when a diagnosis shows the representation is the bottleneck.
Scope: global

## R3: Compare pure models
Rule: Compare candidate methods on their raw model output, without boosters, at the same fidelity and setting.
Why: A candidate that silently includes a booster wins comparisons for the wrong reason.
How to apply: Flag any candidate whose inference path includes flips, multi-scale, ensembling or post-processing while the stage does not allow boosters; score it without them or reject it.
Scope: global

## R4: Diagnose before proposing
Rule: After every round, decompose the remaining error of the best node into error types and attack the largest one.
Why: Without a diagnosis, proposals drift to whatever is easy to try rather than what limits the score.
How to apply: The researcher must cite the error budget (by error type, from diagnostic outputs) that motivates each proposal and name which item it targets.
Scope: global

## R5: Gate ideas before using a GPU
Rule: Every idea needs an upper-bound or oracle estimate from existing outputs before it gets GPU time. If the bound is small relative to seed noise, do not train it.
Why: Most ideas fail; cheap bounds kill many of them for free.
How to apply: State the bound and how it was obtained in the proposal. Expected gain must be well below the bound.
Scope: global

## R6: Pre-register every run
Rule: Before submission, record the expected gain, the GPU-hour budget, the training's convergence criterion and the clear-failure abort rule (or none).
Why: Pre-registration makes kill decisions mechanical and lets the framework calibrate the agent's optimism.
How to apply: Proposals without expected gain, budget and convergence criterion are invalid. The orchestrator stores them with the node.
Scope: global

## R7: Kill against a same-setting control only for clear failures
Rule: Comparisons with a control during training are the framework's early stop, never the program's abort; they use a same-setting control curve and stop only clearly failing runs.
Why: A different-setting curve gives false kills, and a small gap before convergence says nothing about the idea.
How to apply: Every early-stop decision names its control curve; an early-stopped run is a resource decision, not evidence.
Scope: global

## R8: Cut losses on dead directions
Rule: Do not spend seeds or variants on a direction whose gain is within noise after a fair test. Close the family and move on.
Why: A whole day was once spent on seeds and variants of a dead direction with zero gain.
How to apply: A family with no node beating its control by more than one seed std after its allotted budget is closed; reopening needs new evidence.
Scope: global

## R9: Efficiency means a smart search, not frequent small evaluations
Rule: Prefer fewer, well-chosen candidates with enough training to be decisive over many one-knob variants evaluated too early.
Why: Rankings at very early steps are unreliable; one-knob variants rarely change the conclusion.
How to apply: A candidate that survives the early checks gets its full schedule. Do not propose single-hyper-parameter variants as new ideas.
Scope: global

## R10: Measure thresholds in units of seed noise
Rule: Express every decision threshold (promotion, kill, stop) in units of the measured seed standard deviation σ, and calibrate σ and the earliest reliable decision step once per task.
Why: Thresholds in units of σ transfer across tasks; absolute thresholds do not.
How to apply: Calibrate σ from repeated seeds of the seed program and the earliest step whose ranking agrees with the final ranking (rank correlation ≥ 0.7).
Scope: global

## R11: Never fit on evaluation data
Rule: No training or fitting step of a candidate may see an evaluation split (selection and reported split, e.g. val), even unlabelled (no transductive fitting, self-training, density estimation, statistics or decisions on it). Its images only receive their own predictions. The search's use of the evaluator's scores (ranking, abort rules, tuning, the final pick) is the protocol.
Why: Transductive use of the evaluation split once produced a large, void gain.
How to apply: On the image being predicted, fixed-parameter operations are allowed; fitting anything to its content (clustering, prototypes or thresholds estimated from it or its own prediction, test-time training) is not. The reviewer checks each candidate's data flow.
Scope: global

## R12: Respect the inference-cost cap
Rule: Every candidate's end-to-end inference cost (including boosters) must stay within the cap for the current phase, measured with the same convention as the human reference.
Why: A large ensemble once bought a small gain at many times the cost; such methods are not deployable.
How to apply: Predict cost in the proposal; the orchestrator measures it on the fixed device before promotion.
Scope: global

## R13: Keep comparisons fair
Rule: Pair the best result with a variant whose backbone size matches the human reference, and report how much of the gain comes from the method versus model size.
Why: Reviewers discount gains that come only from a bigger backbone.
How to apply: When the best node uses a larger backbone than the reference, schedule a matched-size variant before finalisation.
Scope: global

## R14: Never leave GPUs idle
Rule: Keep a buffer of implemented, dry-run-tested candidates so free GPUs are filled immediately.
Why: Hours of GPU time were lost waiting for decisions between reports.
How to apply: When the ready buffer falls below its target, request new proposals before the running jobs finish.
Scope: global

## R15: Early gains shrink at full fidelity
Rule: Treat gains measured at low fidelity as optimistic; shrink them before promotion decisions.
Why: Early-step gains regressed repeatedly at the full schedule.
How to apply: Use the measured low-to-full fidelity agreement to discount early gains; if agreement is poor, move the first decision step later.
Scope: global

## R16: When post-processing saturates, change the model
Rule: If fusion and post-processing variants all fall within noise, stop searching them and attack the model itself (training/inference consistency, supervision, data use, bugs).
Why: Post-processing searches saturated while the real gap was inside the model.
How to apply: After two attempts of the same booster mechanism within noise, stop variants of it; an untested booster mechanism still gets one test before the researcher turns to model-level changes.
Scope: global

## R17: Stay inside the label protocol
Rule: Use only the labels the task protocol allows for training; any other labelled data may be used only for scoring by the orchestrator.
Why: Extra labels change the problem and void the comparison with the human reference.
How to apply: Unlabelled data may be used freely within the training split; label use is checked by the reviewer.
Scope: global
