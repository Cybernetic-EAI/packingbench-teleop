#!/bin/bash
# E2/E3 closeout (per PREREG_shadow_ablation_r2.md): after ablA/ablB/r2
# trainings exist, calibrate r2's gate, evaluate all three checkpoints on the
# fixed 12-pose grid, and refresh the loop report.
set -euo pipefail
cd "$(dirname "$0")/.."
V=/sdb-disk/work/smolvla-venv/bin/python
export MUJOCO_GL=egl HF_HOME=/sdb-disk/hf-cache

CKPT_ABLA=outputs/dagger_ablA/checkpoints/last/pretrained_model
CKPT_ABLB=outputs/dagger_ablB/checkpoints/last/pretrained_model
CKPT_R2=outputs/dagger_r2/checkpoints/last/pretrained_model

# 1. calibrate the r2 gate (in-band clean rollouts, gate off) — required
#    before any gated use of r2 and for the RaaS metadata of its eval run.
$V -m dagger.rollout --checkpoint "$CKPT_R2" \
    --out data/dagger/calib_r2 --band -0.03 0.03 --episodes 15 --calibrate --no-teleop

# 2. ablation-arm gates: calibrate too, so their eval metadata carries real
#    thresholds (evals are --no-teleop; the gate never acts).
$V -m dagger.rollout --checkpoint "$CKPT_ABLA" \
    --out data/dagger/calib_ablA --band -0.03 0.03 --episodes 15 --calibrate --no-teleop
$V -m dagger.rollout --checkpoint "$CKPT_ABLB" \
    --out data/dagger/calib_ablB --band -0.03 0.03 --episodes 15 --calibrate --no-teleop

# 3. fixed-grid evals (12 poses, one episode per pose).
$V -m dagger.rollout --checkpoint "$CKPT_ABLA" --out data/dagger/eval_ablA \
    --band -0.16 0.03 --eval-poses data/dagger/eval_poses.json --episodes 12 --no-teleop
$V -m dagger.rollout --checkpoint "$CKPT_ABLB" --out data/dagger/eval_ablB \
    --band -0.16 0.03 --eval-poses data/dagger/eval_poses.json --episodes 12 --no-teleop
$V -m dagger.rollout --checkpoint "$CKPT_R2" --out data/dagger/eval_r2 \
    --band -0.16 0.03 --eval-poses data/dagger/eval_poses.json --episodes 12 --no-teleop

# 4. metrics across all runs (existing + new).
$V -m dagger.metrics \
    --raw data/dagger/round1 --raw data/dagger/round2_scripted \
    --raw data/dagger/round2_scripted_b \
    --raw data/dagger/eval_r0 --raw data/dagger/eval_r1 \
    --raw data/dagger/eval_ablA --raw data/dagger/eval_ablB \
    --raw data/dagger/eval_r2 \
    --json data/dagger/loop_report.json

echo "[closeout] done — see data/dagger/loop_report.json"
