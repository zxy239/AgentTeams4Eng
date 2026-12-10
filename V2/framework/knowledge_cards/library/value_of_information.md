---
name: value_of_information
title: "Value of information and audit sampling (Howard 1966; Raiffa and Schlaifer)"
methods: [child_gain, plateau]
applies_when: "deciding whether more evidence (a re-test, a confirmation run, an audit of a closed direction) is worth its cost"
---
Idea: information is worth buying when the expected improvement of the decision it can change exceeds its cost. A
small random audit of decisions keeps the estimate of one's own error rate unbiased.
Procedure: for a closed or paused direction, the value of a re-test is roughly P(it would beat the incumbent) times
the gain if it did; audit at random with a small probability and more often where the evidence was thin (few nodes,
low fidelity) or a prediction failed badly.
Signals: audit outcomes (closed directions that would have won), prediction misses, GPU-h left.
