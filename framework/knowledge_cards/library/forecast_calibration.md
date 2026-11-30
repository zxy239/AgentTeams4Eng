---
name: forecast_calibration
title: "Calibration of probabilistic forecasts and proper scoring rules (Gneiting and Raftery 2007)"
methods: [child_gain]
applies_when: "a method gives a mean and a spread; outcomes show a bias, or intervals cover far more or less than stated"
---
Idea: a forecast should be sharp subject to being calibrated. A proper scoring rule (CRPS, log score) rewards both;
the realised coverage of central intervals and the mean residual diagnose which is wrong.
Procedure: if the mean residual (realised - predicted) is non-zero, correct the location (e.g. add the recent bias,
or a robust running correction); if the 80% interval covers much less than 80%, widen the spread by the ratio of the
realised to the nominal quantile of |residual| / sd; if it covers much more, narrow it. Re-check on new outcomes:
recalibration fitted on the same cases flatters itself.
Signals: bias, coverage_80, CRPS before and after.
