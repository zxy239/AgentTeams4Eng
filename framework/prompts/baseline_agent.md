{program}

# Task
{task_brief}

# Data rules and caps
{rules}

# Your notes
{notes}

# Experiment table (from the experiment log)
{table}

# Running experiments
{running}

Decide this round's actions. You may propose new experiments (each is implemented by an engineer and trained by the
system), stop unfinished experiments (in preparation, queued or running), and append a reflection to your notes.
- `predicted_cost_multiple`: the experiment's inference cost, end to end, as a multiple of the human reference.
- To reuse trained models of earlier experiments (ensembles, distillation, warm starts, re-scoring), list those node ids
  in `checkpoints`: the new experiment's jobs get a copy of the model of each seed of each listed node. Without this
  field, no earlier model is available to it.

End your answer with one fenced json block:
```json
{{"proposals": [{{"family": "...", "title": "...", "parents": ["..."], "checkpoints": ["<node ids, or none>"],
                  "hypothesis": "...", "predicted_cost_multiple": 0.0}}],
  "stop": ["<node ids to stop>"],
  "notes_append": "<your reflection for this round>",
  "finish": false, "finish_reason": "<only when finish is true>"}}
```
