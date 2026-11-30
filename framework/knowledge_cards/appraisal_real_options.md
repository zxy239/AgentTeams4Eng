---
name: appraisal_real_options
title: Real options appraisal (option value of continuing; Pandora's box, Weitzman 1979; successive halving as a special case)
applies_when: "deciding which families get GPUs, whether to continue a family, or how much exploration to buy"
may_change: [pacer, early_stop]
---
Idea: a small investment buys the right, not the obligation, to invest more once uncertainty resolves. The value of a
direction is what continuing can still gain (upside above the incumbent, weighted by its probability), divided by the
cost of continuing. Money already spent does not count (no sunk cost). Uncertain but cheap directions are worth a look.

Procedure:
1. For each family read its potential (mu +- sd at the top fidelity) and option value E[max(X - incumbent, 0)].
2. Continue the families with the highest option value per GPU-hour; close the ones whose option value is negligible
   even at the optimistic end, however much they cost so far.
3. Keep a share `pacer.explore_frac` of the requests for unexplored directions.
4. Early stopping is successive halving: a run far below the same-setting control is stopped, and the freed GPU goes
   to a better option.
Signals: option values; GPU-hours already spent per family (to ignore); wrong kills found by audit runs.
Edits it allows: `pacer.explore_frac` (more when every open family has a low option value, less when a family clearly
dominates), `early_stop.kill_margin_sigma` (wider when audits found wrong kills, tighter when the kills were right).
