# Knowledge cards (PACER)

The management-science / operations-research knowledge injected into Loop C, one card per file. The five cards form
the PACER framework (`rsi/evolve/pacer.py`): Portfolio (Stage-Gate + set-based engineering), Appraisal (real options),
Curve pacing (technology S-curve), Endgame (OCBA), Review (PDCA / after-action review). The manager role reads every
card; a parameter change must cite a card whose `may_change` lists the policy section it edits, and the value must
stay inside `pacer.EDITABLE`. Cards are fixed before a run and are not editable by any agent.

Card format (`<name>.md`): YAML front matter followed by a markdown body.

```
---
name: fmea
title: Failure Mode and Effects Analysis
applies_when: "a large share of GPU-hours ends in failed or killed nodes"
may_change: [early_stop, promote]        # policy sections this card allows the manager to edit
---
Procedure:
1. ...
```

Rules for cards:
- Procedures must be operational (inputs, steps, outputs), not slogans.
- `may_change` is enforced by the orchestrator: a card cannot authorise edits to other slots.
- Cards are task-agnostic and contain no task-specific constants.
