---
name: review_pdca
title: "PDCA and after-action review (Deming; US Army AAR): plan, act, check the prediction, adjust"
applies_when: "always: read the review section before deciding; act on it when a bias or a calibration problem is visible"
may_change: [early_stop, pacer]
---
Idea: every decision is a prediction. Writing the prediction down and checking it against the outcome is how a team
learns which of its judgements to trust.

Procedure:
1. Compare predicted and realised gains (researcher, gates) and the potential estimator's coverage.
2. If your gate predictions or the researcher's expected gains run high, discount them in this decision and say by how
   much.
3. If the potential estimator's 80% intervals cover the outcome much less than 80% of the time, or audits found wrong
   kills, trust early kills less: raise the audit fraction and widen the kill margin. If kills are consistently right
   and the estimator is calibrated, lower the audit fraction.
4. Check the measuring instrument (gauge R&R): sigma is the yardstick for every gain, kill, close call and the plateau
   count. If the typical (median) seed spread of the candidates (several nodes, same fidelity) differs clearly from
   sigma (roughly by a factor of 1.5 or more), rescale sigma to match it with `pacer.sigma_scale`; this is a property
   of the dataset, not of a direction. Use the median, not the pooled sd: a few unstable nodes with collapsed seeds
   inflate the pooled value; they are a property of those directions (their own risk), not of the yardstick.
Signals: the review section of the dossier; the measured seed spread next to sigma in the status section.
Edits it allows: `early_stop.audit_p`, `early_stop.kill_margin_sigma`, `pacer.gate_every`, `pacer.sigma_scale`.
