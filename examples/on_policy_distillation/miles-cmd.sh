#!/bin/bash
# On-policy distillation on native sandbox attempts: the miles command of one arm, started by the runner's step.sh
# after the student engines, the teacher and the arm's Ray head are up. step.sh exports RUN_DIR, RAY_ADDRESS, MILES_PY,
# TRAINERS, STUDENTS, STUDENT_ADDRS and TEACHER_URL, ROUTER_PORT, and sets CUDA_VISIBLE_DEVICES to the trainer GPUs.
# The students sample in the native pipeline with its runtime root's settings, not with miles' sampling flags.
set -euo pipefail
source "$RUN_DIR/run.env"
B=/ictstr01/scratch/users/franz.srambical/salan/distillation-rollouts

# 48 attempts per student engine; one update per rollout: the global batch counts attempts (rollout_ids), and an
# attempt that cannot train stays in it as a row without targets, so a rollout draws no replacements
batch=${ROLLOUT_BATCH:-$((48 * STUDENTS))}
offload=()
if [[ $TRAINERS == 2 || ${OPD_OFFLOAD:-0} == 1 ]]; then
    offload=(--optimizer-cpu-offload)
fi

cd "$MILES_SRC"
exec "$MILES_PY" train.py \
    --train-backend fsdp --actor-num-nodes 1 --actor-num-gpus-per-node "$TRAINERS" \
    --hf-checkpoint $B/reports/eval-suite/exports/segcache-d1-v2-h2-distill/000708 \
    --loss-type sparse_reverse_kl --calculate-per-token-loss --state-passing-segment-length 16384 \
    --attn-implementation flash_attention_4 --gradient-checkpointing --lr 1e-6 "${offload[@]}" \
    --micro-batch-size 1 --global-batch-size "$batch" \
    --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}' \
    --rollout-external-engine-addrs $STUDENT_ADDRS --rollout-num-gpus "$STUDENTS" --rollout-num-gpus-per-engine 1 \
    --sglang-router-port "$ROUTER_PORT" --sglang-server-concurrency 48 \
    --prompt-data $B/reports/opd-miles-20261202/agents/coder/promptdata/opd-full.jsonl \
    --num-rollout 4 --rollout-batch-size "$batch" --n-samples-per-prompt 1 --no-rollout-shuffle \
    --custom-generate-function-path examples.on_policy_distillation.native_attempt.generate \
    --opd-native-dir "$RUN_DIR/native" --opd-native-students "$STUDENTS" \
    --custom-rm-path miles.rollout.opd_sparse_teacher.reward_func --rm-url "$TEACHER_URL/generate" \
    --save "$RUN_DIR/checkpoints" --save-interval 4 \
    --use-wandb --wandb-team pdoom --wandb-project omegalax --wandb-group "$RUN_NAME" --disable-wandb-random-suffix \
    --wandb-dir "$RUN_DIR/wandb" \
    --use-pytorch-profiler --profile-target train_overall --profile-step-start 2 --profile-step-end 3 \
    --profile-ranks 0 --tensorboard-dir "$RUN_DIR/kpi/profile"
