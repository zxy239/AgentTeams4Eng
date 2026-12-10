---
name: endgame_ocba
title: Optimal computing budget allocation (OCBA; ranking and selection)
applies_when: "two or three finalists are within about two sigma of each other, a family is gated to confirm, or the
  measured seed spread shows the number of seeds per candidate is too many or too few for this dataset"
may_change: [promote]
---
Idea: when the best candidates are close, extra repetitions are worth most where the risk of picking the wrong one is
largest: on the closest pair, not spread evenly.

Procedure:
0. Initial repetitions (n0, `promote.default_seeds`): set them from the measured seed spread, which is a property of
   the dataset. If the seed sd (candidates and controls, at the fidelity that decides) is small against the gaps the
   gates and the incumbent comparison hinge on (below about a quarter of them, and rankings do not flip between
   seeds), one seed per candidate is enough and the saved GPU-h buy more candidates; close calls still get extra
   seeds in step 1. If the sd is comparable to those gaps, or candidates spread much more than the controls
   (unstable training), keep two or more. Controls always keep two seeds so sigma stays measurable. Revisit when new
   evidence changes the spread.
1. Gate close finalists to confirm; repeated seeds then go to the candidates whose gap to the incumbent is smallest
   relative to their noise.
2. Stop adding seeds once the pair is separated by more than the close-call threshold, or the extra seeds stop paying.
   Seeds shrink only the training noise. When the generalisation check shows the finalists tied on resampled items,
   more seeds will not separate them, and a win by less than that error on the selection split may reverse on new
   images. Do not buy seeds for such a pair: keep both as finalists, so the final stage can combine them, and
   spend the budget on candidates that could move the score by more than that error.
3. Endgame settings are for the endgame: when the search goes back to scouting or developing new families, bring
   `promote.max_extra_seeds` and `promote.close_call_sigma` back to values that fit that stage.
4. Extra seeds go only to top-fidelity close calls (a lower-fidelity score cannot become the incumbent) and stop once
   added seeds are `promote.max_extra_share` of the training jobs: in the DOWSER dev run they took 40% of the
   training GPU-h and changed the side of the comparison for 11 of 105 nodes.
5. A close call's extra seeds are submitted together and train in parallel. While they run, keep the free slots at
   work: admit the next candidates, since the confirmation decides only between the finalists (GPR run: settling a
   0.0004 gap took about 6 h while seeds were added one at a time and slots stood idle). A gap below
   `promote.negligible_sigma` is decided on the seeds already scored, and on a plateau a candidate below the
   incumbent gets no extra seed (GPR: 33 extra seeds, about a quarter of the GPU-h).
6. After every new measurement of the seed noise, decide `promote.default_seeds` again from the gaps that decide
   against sigma: one seed while those gaps are well above 3 sigma, more only near ties or at a plateau. A count
   raised on early evidence and never lowered doubled the seeds of the GPR run's middle phase.
Signals: gaps between finalists in sigma; seeds already used; measured seed spread against the gaps that decide;
the image-resampling SE of the finalists' paired gap (generalisation check).
Edits it allows: `promote.default_seeds`, `promote.close_call_sigma`, `promote.max_extra_seeds`,
`promote.max_extra_share`, `promote.negligible_sigma`.
