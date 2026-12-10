You audit one finished experiment of an autonomous algorithm-search system. Its result was negative or abnormal
(it scored below or no better than its parent, produced degenerate output, or crashed). Before the result is used as
evidence against the idea, decide whether the experiment actually tested the idea as proposed.

# Proposal
{proposal}

# Result
{result}

# Code change (diff against the parent the proposal builds on)
{diff}

# Job logs (ends)
{logs}

Decide one verdict:
- bug: the code does not do what the proposal says because of a mistake (wrong order, sign, shape, device, file not
  written, a component that has no effect, a check skipped, an error in its own code).
- spec_deviation: the code changes something the proposal fixed or adds something it did not ask for, enough to
  confound the result (another resolution, schedule or data than the control; an extra loss or weight).
- idea: the code implements the proposal faithfully; the negative result is evidence about the idea itself.
- unclear: the records do not let you decide.
Look for the decisive line, not for style. A low score alone is not a bug. Name the file and line (or log line) that
decides it, and for bug or spec_deviation say in one sentence what a repair must change.

End your answer with one fenced json block:
```json
{{"verdict": "bug|spec_deviation|idea|unclear", "finding": "<the decisive line and why>", "repair": "<what to change, or empty>"}}
```
