---
name: portfolio_stage_gate
title: Stage-Gate with set-based concurrent engineering (Cooper 1990; Sobek, Ward and Liker 1999)
applies_when: "families are being explored, developed or closed; early in a stage while the ranking of directions is still unreliable"
may_change: [pacer]
---
Idea: a project passes through stages separated by gates where it is continued (go), killed, put on hold or sent back
(recycle). Set-based engineering keeps a set of alternatives alive and narrows it as evidence accumulates, instead of
choosing one early.

Procedure:
1. A new direction starts in scout: a few cheap runs, at the scout fidelity, to see whether it can matter.
2. At its gate, a scouted family goes to develop only if its potential could beat the incumbent; otherwise kill (no
   plausible upside), hold (upside depends on something not yet available) or recycle (the idea needs a new diagnosis).
3. A developed family whose best node is close to the incumbent goes to confirm (repeat seeds, see `endgame_ocba`).
4. Do not converge on one direction before the scout-fidelity ranking is reliable: keep at least
   `pacer.min_open_families` open in the first stage.
5. A family is beaten only when the generalisation check says so. If its best node ties the incumbent there (the gap
   is within the image-resampling error), the selection split cannot rank the two: do not kill it (the gate refuses a
   kill of a tied family); keep it open, or hold it. A closed family that a later check shows tied, or better, may be
   reopened with go. Ties at the top are candidates for combining, not for elimination (see `endgame_ocba`).
6. A scout that clearly beats its parent or the incumbent (the dossier says "strong signal") is developed at once
   and in parallel: give its go `min_parallel` so several candidates of the family are in flight together, instead
   of one at a time (in the DOWSER dev run the winning direction got 3 of 17 new candidates in the 11 h after its
   first +8-point scout). Lower `min_parallel` again when the family stops paying.
Signals: number of open families; how often scout winners keep their rank after development; gate pass rate; the
generalisation check (paired gap +- image-resampling SE of each family's best node against the incumbent).
Edits it allows: `pacer.min_open_families` (more when scout winners often lose their rank later, fewer when the
ranking is stable), `pacer.scout_quota`, `pacer.gate_every`, `pacer.strong_signal_sigma`, `pacer.failure_burst`,
`pacer.max_quiet_h` (when the manager is called).
