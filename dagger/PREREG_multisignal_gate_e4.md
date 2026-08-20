# PREREG — E4: multi-signal shadow gate (recall follow-up to E1)

Date: 2026-08-20. Committed BEFORE any eval-episode signal trace is computed.

## Motivation

E1 closed with the disagreement-only summon gate at precision 1.0 but recall
0.33 → NOT "informative" under the prereg rule; recall is the axis to buy.
This experiment tests, fully offline on already-recorded shadow rollouts,
whether adding two kinematic signals recovers recall without giving up the
precision result.

## Disclosure

- Episode SUCCESS LABELS for all eval runs are already known to the analyst
  (they are the E2/E3 results). Per-step SIGNAL traces of eval episodes have
  NOT been inspected; only calibration-run traces were probed to pick window
  and quantile choices below. Threshold VALUES on eval data are therefore not
  hand-tuned, but the signal families were chosen knowing the qualitative
  failure modes (timeout stalls, pressing-into-puck) from E1/E2 debugging.
- No new rollouts, no training, no GPU: pure replay over existing data.

## Data

- Eval set (shadow, gate never acted, `--no-teleop`): eval_r0, eval_r1,
  eval_ablA, eval_ablB, eval_r2 — 12 episodes each, 60 total.
- Calibration set (threshold-setting only): calib_r0, calib_r1, calib_ablA,
  calib_ablB, calib_r2. Kinematic thresholds use ONLY episodes with
  success=true in these runs (normal-operation reference).

## Signals (per chunk boundary, H = EXEC_HORIZON = 25 steps)

Boundary grid identical to E1: steps 0, H, 2H, … For boundary at step t=bH:

1. **disagree** — recorded `gate_score[t]` (chunk-overlap disagreement),
   threshold = the per-checkpoint calibrated threshold in each eval episode's
   `raas.gate.threshold` metadata. Patience 2 (the live rule; E1 replay).
2. **stall** — motion_b = mean over steps [t−H, t) of ‖Δjoint_pos‖₂ (16-dim).
   Fires when motion_b < STALL_THR. Undefined (never fires) at b=0.
3. **track** — track_b = mean over steps [t−H, t) of
   ‖target_joint_pos − joint_pos‖₂. Fires when track_b > TRACK_THR.
   Undefined at b=0.

STALL_THR = q01, TRACK_THR = q99 of the pooled boundary statistics over
successful calibration episodes (pooled across checkpoints — the units are
physical joint radians, not model-dependent scores).

Patience: disagree 2 (as live); stall 3; track 3 (kinematic abnormality must
be sustained ~2.5 s; timeout-style failures give long runs, so the stricter
patience buys false-positive resistance at little recall cost — chosen
a priori, not tuned).

## Combined rule

Each signal keeps its own consecutive-boundaries-over counter (reset on a
non-over boundary, as in the live gate). The multi-signal gate SUMMONS at the
first boundary where ANY signal's counter reaches its patience. Warning time
= episode_end_s − summon_boundary·H/30, as in E1.

## Readouts (pooled over the 60 episodes)

- Combined gate: precision, recall, false summons per success cell-hour,
  median warning on caught failures, random-trigger baseline (matched summon
  count, 10,000 permutations, seed 0) — identical machinery to E1.
- Disagreement-only on the SAME 60 episodes (E1 rule; E1 itself used only
  eval_r0+eval_r1) — the comparison row.
- Each kinematic signal alone (descriptive ablation).
- Per-run breakdown (descriptive).

## Decision rules (pre-registered)

- **Primary (same rule as E1):** multi-signal gate is *informative* iff
  pooled precision > random-trigger p95 AND pooled recall ≥ 0.5.
- **Secondary (the recall claim):** the multi-signal gate *buys recall* iff
  its pooled recall exceeds disagreement-only pooled recall on the same 60
  episodes by ≥ 0.15 absolute AND its precision stays above the
  random-trigger p95. If precision drops below random p95, the verdict is
  "recall bought at uninformative precision" = negative.
- No threshold, quantile, patience, or window re-tuning after the first eval
  replay. One shot. Failures of the rule are reported as failures.
