---
name: curve_pacing_s_curve
title: "Technology S-curve (Foster 1986): performance against effort flattens; switch technology when it does"
applies_when: "the best-so-far curve has flattened, or the dossier asks for a pacing decision"
may_change: [phase_switch]
---
Idea: a technology improves slowly, then fast, then flattens as it nears its limit. More effort on a flat curve buys
little; the right move is to switch to the next technology (here: the next stage of Loop B's move ladder, or a new
direction) or to stop when every remaining option is flat.

Procedure:
1. Read the best-so-far curve and the share of the total gain made in the last third of the GPU-hours.
2. If one family is flat but others are not, the answer is a gate (close or hold that family), not a stage change.
3. If the whole portfolio is flat and the stage's typical moves have been tried: advance to the next stage of the
   ladder (architecture -> single-model inference-time methods -> multi-model ensembles).
4. In the last stage, stop when the curve is flat and no open family's optimistic bound reaches a meaningful gain.
5. If the flat part is short or noisy relative to sigma, stay and say what would change the picture.
6. A stage ends on this evidence, never on GPU-h spent: there is no planned total and no budget share per stage
   (training cost differs by task, so totals are not comparable). Advance unasked when the evidence says so.
7. The child hit rate is the earlier signal: when a full window of finished children brings no > 1 sigma gain over
   its parent, the current ideas no longer pay even if the best-so-far curve still creeps up (in the DOWSER dev run
   the selection score rose +2.1 after the last real gain while the reported score rose +0.04). An improvement counts
   only if it also holds item by item (paired check).
8. A stage the evidence already rules out need not be run: advance with `next_phase` to a later stage, or stop before
   the last stage with a `skip_reason`. Example: seeds that agree item by item (high seed agreement) leave little for
   an ensemble stage; inference-time variants all within noise leave little for that stage. List the `evidence` nodes
   a stop rests on; if one of them ends without a valid result you are asked again and may withdraw the stop.
Signals: candidates finished since the last improvement; late gain share; child hit rate; seed agreement; open
families' optimistic bounds.
Edits it allows: `phase_switch.stall_rounds` (more when improvements come in bursts after long flat spells, fewer when
flat spells never ended in a gain).
