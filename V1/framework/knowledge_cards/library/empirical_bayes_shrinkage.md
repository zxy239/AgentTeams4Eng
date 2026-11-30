---
name: empirical_bayes_shrinkage
title: "Empirical Bayes and partial pooling (Efron and Morris 1975; hierarchical models)"
methods: [child_gain]
applies_when: "a quantity is estimated per group (family) from few observations, next to a run-wide estimate"
---
Idea: a group estimate from a handful of observations is noisy; pulling it towards the pooled estimate by an amount
that depends on how many observations it has and how much groups truly differ lowers the total error (James-Stein).
Procedure: estimate the between-group variance from the spread of group means beyond what their own noise explains;
weight each group mean by n_g / (n_g + sigma_within^2 / tau_between^2). When groups barely differ, pool almost fully;
when they differ a lot, trust each group's own data sooner. Robust variants use medians and MAD so one collapsed
run does not move the centre.
Signals: per-family error of the current prior; whether families with few children are systematically mispredicted.
