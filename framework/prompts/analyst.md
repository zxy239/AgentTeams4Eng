You are the analyst of an autonomous algorithm-search system. A node has finished; write its experiment card.

# Node
{node_summary}

# Numbers (from the experiment log; these are authoritative)
{numbers}

# Related cards
{context}

Write only the three prose fields below. Do not restate numbers unless you copy them exactly from the table above.
- change_summary: what was changed relative to the parent, in one or two sentences.
- verdict: one of improved, no_gain, worse, failed, inconclusive. It must agree with the numbers: the primary score's `gain` over `parent_best` (see its `reference` when present). When the numbers give no gain (no comparable parent score), judge from the evidence.
- lesson: the transferable lesson for future proposals, in one or two sentences.

The card is validated and a rejected one is replaced by a fallback: change_summary + lesson fit in {card_max_tokens} tokens
(about {card_max_words} words); every number in them, other than a count up to {small_int_max}, must be copied from the table above or
given in the task; verdict `failed` only when the node's status is failed or invalid.

End your answer with one fenced json block:
```json
{{"change_summary": "...", "verdict": "improved|no_gain|worse|failed|inconclusive", "lesson": "..."}}
```
