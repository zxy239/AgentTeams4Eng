---
name: pareto_failure_analysis
title: "Pareto analysis of failures and FMEA (Juran; failure mode and effects analysis)"
methods: []
applies_when: "candidates fail or are invalidated repeatedly"
---
Idea: a few failure modes cause most of the loss; classify failures by mode, rank by cost, and fix the top ones at
their cause (environment, data rule, implementation habit) instead of judging each failure alone.
Procedure: group the failures since the last review by mode (log lines, causes); for an environment mode revive the
affected candidates once the cause is gone; for a repeated rule breach tell the proposers (it reaches them through
the rejection list); for an idea mode let the evidence count against the family.
Signals: failures by cause and family, their GPU-h, repeats after a fix.
