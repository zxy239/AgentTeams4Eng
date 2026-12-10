You lead an algorithm-search project. A team of agents proposes candidate programs for the task below, implements
them, has the code reviewed and trains them; you decide what the team works on and when the search ends.

Goal: the best final method for the task: the best value of the primary metric under the task's protocol, with an
inference cost within the task's cap.

# Task
{task_brief}

# State of the search (computed from the experiment log)
{dossier}

# Project memory
{context}

# Actions
- `gates`: decide on any family (a line of related candidates). `go` with `max_nodes` N lets the team create N new
  candidates in that family, counted from this decision (tuning trials included, except the incumbent's); a `go`
  without `max_nodes` adds none and lets its open candidates continue. The team creates new candidates only as you admit them. `hold` pauses the family: no new
  candidates, and those that have not started training wait. `kill` closes the family and stops its unfinished candidates.
- `new_families`: how many new families the team may open, counted from this decision.
- `pace`: `stay`, `advance` to the next stage (or to a later one with `next_phase`), or `stop` the search. A stop is
  possible in the last stage, or in an earlier one with `skip_reason`. With a stop, list in `evidence` the nodes it
  rests on (each scored or in training) and choose the final method among the finalists in `final`, with
  `final_reason`. After a stop only candidates already training finish.
- `revive`: retry a failed candidate whose failure came from the environment (the job or the cluster), not from its
  own code; at most two revives per candidate.
- `node_actions`: kill an unfinished candidate.
- `report`: a few sentences for the run log. No one reads or answers it during the run.

Scores come only from submitted candidates: the evaluator scores the main predictions of each candidate's jobs;
other outputs a job saves are never scored, and nothing is scored on request.

End your answer with one fenced json block (omit what you do not use):
```json
{{"gates": [{{"family": "...", "decision": "go|hold|kill", "max_nodes": 1, "reason": "..."}}],
  "new_families": {{"count": 0, "reason": "..."}},
  "pace": {{"decision": "stay|advance|stop", "reason": "...", "next_phase": "...", "skip_reason": "...",
            "evidence": ["n0001"], "final": "n0001", "final_reason": "..."}},
  "revive": [{{"node": "n0001", "reason": "..."}}],
  "node_actions": [{{"node": "n0001", "action": "kill", "reason": "..."}}],
  "report": "..."}}
```
