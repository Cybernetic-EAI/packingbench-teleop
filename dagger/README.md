# DAgger loop rehearsal (RaaS Phase A+B)

SmolVLA drives the OpenArm move-puck cell in pure MuJoCo; an uncertainty gate
(STAC MMD over the policy's own chunk samples) summons a Meta Quest operator;
corrections are reason-coded at handback, triaged, aggregated (union), the
policy is retrained, gate thresholds recalibrated per checkpoint.

Everything runs in `/sdb-disk/work/smolvla-venv` (mujoco + openarm_control +
openarm_mujoco installed alongside lerobot). Always set `MUJOCO_GL=egl`.
No headset? `kbm_quest_sender.py` speaks the same UDP protocol.

## The loop

```bash
V=/sdb-disk/work/smolvla-venv/bin/python
cd /sdb-disk/work/packingbench-teleop
export MUJOCO_GL=egl HF_HOME=/sdb-disk/hf-cache

# ── Round 0: base policy ──────────────────────────────────────────────
# 1. ~40 teleop demos, puck in the narrow band (y ∈ [-0.03, 0.03]); held-out band is y ∈ [-0.16, -0.08]
$V -m dagger.teleop_collect --out data/dagger/round0_demos --band -0.03 0.03 --episodes 40
# 2. convert + train from smolvla_base
$V -m dagger.convert_v3 --raw data/dagger/round0_demos \
    --out data/dagger/train_r0 --repo-id local/dagger_r0
./dagger/train_round.sh data/dagger/train_r0 local/dagger_r0 outputs/dagger_r0
# 3. calibrate the gate on in-band, gate-off rollouts
$V -m dagger.rollout --checkpoint outputs/dagger_r0/checkpoints/last/pretrained_model \
    --out data/dagger/calib_r0 --band -0.03 0.03 --episodes 15 --calibrate --no-teleop

# ── DAgger round N ────────────────────────────────────────────────────
CKPT=outputs/dagger_r0/checkpoints/last/pretrained_model
# 1. gated rollouts on HELD-OUT poses; operator corrects when summoned
#    (A = take over, B = release, then reason code 1-4 in the terminal)
$V -m dagger.rollout --checkpoint $CKPT --out data/dagger/round1 \
    --band -0.16 -0.08 --episodes 30
# 2. triage (confirm reason codes; only policy_error becomes training data)
$V -m dagger.triage --raw data/dagger/round1
# 3. union-aggregate; refuses below the retrain gate (15 corrections)
$V -m dagger.aggregate --raw data/dagger/round0_demos --raw data/dagger/round1 \
    --out data/dagger/train_r1 --repo-id local/dagger_r1
# 4. retrain + recalibrate for the NEW checkpoint
./dagger/train_round.sh data/dagger/train_r1 local/dagger_r1 outputs/dagger_r1
$V -m dagger.rollout --checkpoint outputs/dagger_r1/checkpoints/last/pretrained_model \
    --out data/dagger/calib_r1 --band -0.03 0.03 --episodes 15 --calibrate --no-teleop
# 5. re-eval both checkpoints on the fixed eval set, compare
$V -m dagger.rollout --checkpoint <ckpt> --out data/dagger/eval_rN \
    --band -0.16 0.03 --eval-poses data/dagger/eval_poses.json --episodes 20 --no-teleop
$V -m dagger.metrics --raw data/dagger/round1 --raw data/dagger/eval_rN
```

Stop when intervention rate on the fixed eval set < 10% or success > 85%.

## Phase A schema

Every episode dir carries `control_owner.npy`, `gate_score.npy`, and
`metadata.json` with `raas{site_id,cell_id,task_id,checkpoint_id,gate{threshold,
handback_threshold,calibration_id}}`, `interventions[{start_frame,end_frame,
reason_code}]`, `episode_kind`, `success`, `object_pose_init`. Reason codes:
`policy_error | environment_fault | operator_precaution | hardware_fault`.
Clean episodes are recorded too — they are the gate's negative class.

Gate calibration lives in `gate_calibration.json` **next to each checkpoint**
(threshold=q95, handback=q50, calibration_id) — recalibrate after every retrain;
a stale threshold is a silently blind gate.

## Field-semantics choices (per the RaaS design doc)

- The gate only **summons**; on summon the arm stops and holds. Control moves
  only when the operator presses **A**, and returns only on explicit **B**
  release followed by a reason code. No auto-handback.
- Only operator-driven frames of triaged `policy_error` interventions are
  imitated; environment faults and precautionary grabs never enter training.
- Aggregation is always the union of all triaged data; retraining is gated on
  corrections collected, not on a schedule.
