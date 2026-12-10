---
name: cusum_change_detection
title: "Change detection: CUSUM and Page's test (Page 1954)"
methods: [plateau]
applies_when: "deciding when a stream of outcomes has shifted from productive to flat, trading false alarms against delay"
---
Idea: accumulate evidence that the process has moved to the 'flat' regime and alarm when it crosses a threshold;
reset when an observation supports the productive regime. The threshold sets the average run length between false
alarms; a smaller drift parameter detects smaller shifts later.
Procedure: score each finished child, e.g. s = 1 if it fails to beat its parent by one sigma and -k if it does
(k reflects how much rarer hits are when flat); S_t = max(0, S_{t-1} + s_t - drift); alarm when S_t > h. Calibrate h
from the run's own early hit rate: the alarm should be unlikely while hits arrive at that rate.
Signals: alarms followed soon by an improvement (too early), long flat stretches without an alarm (too late).
