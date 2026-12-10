---
name: theory_of_constraints
title: "Theory of constraints (Goldratt 1984)"
methods: []
applies_when: "throughput is limited: GPUs idle while candidates are scarce, or candidates queue while GPUs are full"
---
Idea: the system's output is set by its bottleneck; improving anything else does not raise throughput. Identify the
constraint, exploit it, subordinate everything else to it, then elevate it.
Procedure: compare the stages (proposal, implementation, review, dry-run, training) by queue length and idle
resources; if GPUs idle with an empty ready buffer, the supply pipeline is the constraint: favour cheap, LLM-free work
(tuning trials, confirmations) and fewer speculative LLM steps elsewhere.
Signals: busy GPUs, ready buffer, LLM sessions in flight, pauses.
