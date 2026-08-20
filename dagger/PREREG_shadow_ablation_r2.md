# Prereg: gate validity (E1), corrections-vs-demos ablation (E2), round-2 convergence (E3)

Committed before any run. Task: OpenArm move-puck (MuJoCo), SmolVLA.
Bands: in-distribution y ∈ [-0.03, 0.03]; held-out y ∈ [-0.16, -0.08].
Fixed eval grid: `data/dagger/eval_poses.json` (12 poses; 6 held-out-band, 6 in-band).
All rollouts `--no-teleop` unless stated; all training via `dagger/train_round.sh`
(smolvla_base init, 4000 steps, batch 64 — matching the executed r0/r1 rounds).
Scripted expert (`--scripted-expert`) plays the operator everywhere in E2/E3;
no human in the loop for any new data.

## E1 — Shadow-mode gate validity (offline + one fresh shadow eval)

Data: existing `eval_r0`, `eval_r1` (12+12 eps, gate scores recorded, gate
never acts under --no-teleop), `calib_r0`, `calib_r1` (8+8 clean in-band),
plus ONE fresh shadow eval of the r0 checkpoint on the 12-pose grid seeded
differently (12 eps) if episode counts allow within the session.

Definitions (per episode, using the checkpoint's own calibrated threshold
from its `gate_calibration.json`, patience 2 at chunk boundaries — the same
rule the live gate runs):
- summon: windowed score exceeds threshold on ≥2 consecutive chunk boundaries.
- label: episode failure = `success: false` in metadata.
- warning time: seconds from first summon crossing to episode end (failures only).

Reported (pooled and per checkpoint):
- precision P(failure | summon), recall P(summon | failure)
- false summons per cell-hour on successful episodes
- failure rate while gate silent (silent failures / episodes without summon)
- median warning time
Baselines:
1. random-trigger: summon assigned to a uniformly random chunk boundary per
   episode at the empirical summon rate; 10,000 permutations; report the
   baseline precision distribution and the empirical precision's percentile.
2. fixed global threshold: pooled q95 of both calib sets applied to both
   checkpoints (tests whether per-checkpoint recalibration matters).

Decision rule: gate is "informative" iff empirical precision exceeds the 95th
percentile of the random-trigger distribution AND recall ≥ 0.5 pooled. Small-n
caveat is disclosed either way; no threshold tuning on eval data.

## E2 — Ablation: gated corrections vs frame-matched clean demos

Both arms initialize from smolvla_base, train 4000 steps / batch 64, and are
evaluated `--no-teleop` on the fixed 12-pose grid, 12 episodes (one per pose).

- Collect CORR: gated rollouts of the r0 checkpoint on the held-out band,
  `--scripted-expert`, up to 30 episodes, stopping early once ≥6 triaged
  `policy_error` corrections exist (matches round1's 6). Triage per existing
  rule: only `policy_error` interventions become training data.
- Arm CORR: aggregate round0_demos ∪ CORR-corrections → train.
- Arm CLEAN: collect scripted clean demos (`teleop_collect --scripted`) on the
  held-out band, matching CORR's added frame count within ±10%; aggregate
  round0_demos ∪ CLEAN → train.

Primary readout: success count on the 6 held-out-band poses.
Secondary: all 12 poses; frames added per arm (efficiency per frame).
Prediction under the "corrections beat demos" claim: CORR ≥ CLEAN on the
primary readout at equal-or-fewer added frames. Reported either way; a CLEAN
win or tie is a publishable negative for the artifact's diagram claim.

Confound note (disclosed in advance): the executed round1 used a human Quest
operator; E2's CORR arm re-collects corrections with the scripted expert so
both arms share expert identity. The human-round1 numbers stay in E3 only.

## E3 — Round-2 convergence + no-regression

- Aggregate round0_demos ∪ round1 ∪ CORR (E2's corrections double as round-2
  corrections; aggregation is the documented union rule) → train r2
  (4000 steps, from base) → recalibrate gate (15 in-band clean eps,
  `--calibrate`) → eval on the fixed 12-pose grid, 12 eps.
- Curve reported: eval success r0 0.50 → r1 0.75 → r2 (new), same grid.
- Intervention pressure across rounds: summon rate on held-out-band episodes
  per round's collection run (round1: 8 interventions / 12 eps on record;
  round2: from E2's CORR collection).
- No-regression rule: r2 in-band success (6 in-band poses) ≥ r1 in-band
  success minus 1 episode. Violation is reported as a regression, not hidden.

## Fixed in advance
- No threshold, band, pose-grid, or step-count changes after seeing results.
- Every run's raw episode dirs and summary JSONs are kept; the analysis script
  and loop_report update are committed with the numbers they produce.
- Failures of the scripted expert itself (interventions coded
  operator_precaution because the expert never reached the goal) are counted
  and disclosed; they do not enter training data.

## Amendment a-e2-1 (pre-run, disclosed)

The 30-episode CORR collection yielded 5 triaged policy_error corrections
(target ≥6; 15 failures but only 6 summons — the same low recall E1
measured, seen live). Summon semantics stay untouched; the episode budget is
extended: supplementary batches of 12 episodes, same checkpoint, band, and
protocol, until ≥6 policy_error corrections exist, hard cap 54 total
episodes. If the cap is hit below 6, E2/E3 proceed with what exists and the
shortfall is disclosed in the results.

## Amendment a-e2-2 (pre-CLEAN-collection, disclosed)

The scripted expert could not collect from-scratch demos on the held-out
band: 1/190 attempts succeeded. Diagnosed (probes on record in the session):
the virtual EE marker advanced at STEP per tick regardless of the
slew-limited real arm, so sweeps completed virtually without real contact,
and when the marker was gated on tracking, the fist pinned the puck 1.8 cm
short of the goal radius forever. Fix in scripted_expert.py: (1) the marker
advances only while the real EE is within TRACK_TOL=5 cm, (2) a real arm
that stops moving for 1.5 s lifts clear and replans. From-scratch success
1/190 → 9/10 on the held-out band.

Directionality disclosed: CORR corrections were collected with the UNFIXED
expert; CLEAN demos are collected with the FIXED (more competent) expert.
The asymmetry favors the CLEAN arm, i.e. biases AGAINST the corrections
hypothesis — a CORR win survives it; a CORR loss is partially attributable
to expert quality and will be reported with that caveat.
