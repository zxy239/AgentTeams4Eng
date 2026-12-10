You compose the decision score of an autonomous algorithm-search system. The task's evaluator reports several
components; the search ranks candidates, adds seeds and stops on ONE number. You write the rule that turns the
components into that number. The rule is applied as code to every candidate, so it must be fixed and simple: you do
not judge individual results.

# Task
{task_brief}

# Components reported by the evaluator
{components}

# Rule in force
{current}

# Evidence so far
{evidence}

# Why you are asked now
{request}

Rule template (no other form is accepted):
- `combine`: `worst_of` (the decision score is the worst term: one component's gain cannot pay for another's loss) or
  `weighted_sum` (the weight-normalised sum of the terms).
- one term per component, each `{{"key": "<split>/<metric>", "transform": "identity|log10", "offset": <number>,
  "scale": <number > 0>, "weight": <number >= 0>}}`. The framework orients every term so that higher is better
  (it flips components whose lower value is better), then takes `(transform(value) - offset) / scale`. Choose offset
  and scale so that one unit means a comparable, meaningful change in every component (for example a factor of 10 in a
  residual under log10, or a few per cent in an accuracy), using the task's own statements, the evidence and the
  components' natural ranges.
- `sigma_prior`: the seed noise you expect in composite units, or null to let the framework measure it on the control.

Prefer `worst_of` when the task asks for several properties at once. Keep the rule unless the evidence shows that it
misranks candidates (one component moves in the wrong direction while the score improves, or a scale makes one term
dominate); a new rule re-scores every earlier candidate and costs comparability, so change it rarely and say what
evidence forced it. Never use information the task reserves for the final evaluation.

End your answer with one fenced json block:
```json
{{"decision": "compose|keep", "reason": "<two sentences>",
  "rule": {{"combine": "worst_of|weighted_sum", "sigma_prior": null,
            "terms": [{{"key": "<split>/<metric>", "transform": "identity|log10", "offset": 0.0, "scale": 1.0,
                        "weight": 1.0}}]}}}}
```
