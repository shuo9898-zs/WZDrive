#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/BILAB/Desktop/WorkZone_Trajectory_Prediction/July24_/baselines/DeMo"
FINAL_ROOT="/mnt/c/Users/BILAB/Desktop/WorkZone_Trajectory_Prediction/July24_/Data"
FINAL_ROOTS="${FINAL_ROOT}/processed_final_lap1,${FINAL_ROOT}/processed_final_lap2"

cd "$REPO"

COMMON=(
  --data-roots "$FINAL_ROOTS"
  --fps 5
  --history-steps 10
  --future-steps 25
  --max-agents 20
  --max-lanes 74
  --max-source-points 234
  --lane-points 20
  --radius 150
  --embed-dim 128
  --num-heads 8
  --mlp-ratio 4.0
  --drop-path 0.2
  --epochs 60
  --warmup-epochs 10
  --lr 0.003
  --weight-decay 0.01
  --gradient-clip 5
  --batch-size 16
  --grad-accum 8
  --eval-batch-size 16
  --num-workers 4
  --seed 2024
)

python -u run_workzone_demo_finalpt.py \
  "${COMMON[@]}" \
  --run-tag final_official_demo_wz_01

python -u run_workzone_demo_finalpt.py \
  "${COMMON[@]}" \
  --run-tag final_official_demo_no_wz_01 \
  --no-wz-map \
  --no-worker-map