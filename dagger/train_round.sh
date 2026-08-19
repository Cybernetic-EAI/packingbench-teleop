#!/bin/bash
# Train a DAgger round checkpoint from an aggregated v3 dataset.
#   ./dagger/train_round.sh <dataset_root> <repo_id> <output_dir> [steps] [init_path]
# init_path defaults to lerobot/smolvla_base (HF cache: /sdb-disk/hf-cache).
set -euo pipefail

DATASET_ROOT=${1:?dataset root}
REPO_ID=${2:?repo id}
OUT=${3:?output dir}
STEPS=${4:-20000}
BATCH=${BATCH_SIZE:-64}
INIT=${5:-lerobot/smolvla_base}
VENV=/sdb-disk/work/smolvla-venv

export HF_HOME=${HF_HOME:-/sdb-disk/hf-cache}

"$VENV/bin/python" -m lerobot.scripts.lerobot_train \
  --policy.path="$INIT" \
  --policy.push_to_hub=false \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=pyav \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq="$STEPS" \
  --output_dir="$OUT" \
  --job_name=dagger_round \
  --wandb.enable=false

echo "checkpoint(s) under: $OUT/checkpoints"
echo "next: calibrate the gate for the new checkpoint:"
echo "  MUJOCO_GL=egl $VENV/bin/python -m dagger.rollout --checkpoint <ckpt>/pretrained_model \\"
echo "      --out data/dagger/calib_<round> --band 0.0 0.03 --episodes 15 --calibrate --no-teleop"
