---
name: sequential_testing
title: "Sequential probability ratio test (Wald 1945) and Bayesian stopping on a hit rate"
methods: [plateau]
applies_when: "a decision rests on a rate (share of children that pay) estimated from outcomes arriving one by one"
---
Idea: compare two hypotheses about the hit rate, productive p1 and flat p0 < p1, by the running log-likelihood
ratio; stop as soon as it crosses log(B) (accept flat) or log(A). Error rates are set in advance and the expected
sample size is minimal. A Bayesian twin: a Beta prior on the hit rate updated by hits and misses; ask when
P(p < p_min) exceeds a level.
Procedure: set p1 from the run's earlier hit rate (or the reference class), p0 to a fraction of it, alpha and beta
to the costs of a premature and a late question; update with each finished child; ask on the flat boundary; after a
'stay' answer, restart the test.
Signals: the run's hit rate so far, the cost of a wrong advance versus a wasted stretch.
