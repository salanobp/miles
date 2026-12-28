#!/bin/bash
# The trainer and its Ray workers stay in one Slurm step. The student engines are owned by the batch step.
set -euo pipefail
launch=$1
logdir=$2
printf '%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$logdir/slurm-step.tmp"
mv "$logdir/slurm-step.tmp" "$logdir/slurm-step"
fit_pid= gate_pid= ray_pid=
stop() {
    for pid in "$fit_pid" "$gate_pid" "$ray_pid"; do
        if [[ -n $pid ]]; then kill "$pid" 2>/dev/null || true; fi
    done
}
trap stop EXIT
trap 'exit 143' TERM INT
base_port=$PORT_BASE
export CUDA_VISIBLE_DEVICES=$TRAINER_GPUS PYTHONPATH=$MILES_SRC:$KPI_SITE RAY_ADDRESS=$SLURMD_NODENAME:$((base_port + 20))
printf '%s Ray start\n' "$(date -Is)"
"$MILES_ENV/bin/ray" start --head --block --node-ip-address "$SLURMD_NODENAME" --port "$((base_port + 20))" \
    --node-manager-port "$((base_port + 21))" --object-manager-port "$((base_port + 22))" \
    --dashboard-agent-grpc-port "$((base_port + 23))" --dashboard-agent-listen-port "$((base_port + 24))" \
    --metrics-export-port "$((base_port + 25))" --runtime-env-agent-port "$((base_port + 26))" \
    --ray-client-server-port "$((base_port + 27))" --min-worker-port "$((base_port + 100))" \
    --max-worker-port "$((base_port + 199))" --include-dashboard=false --disable-usage-stats \
    --num-gpus "$TRAINERS" --num-cpus 64 --object-store-memory 64000000000 \
    --temp-dir "$RAY_TMPDIR/ray-${logdir##*/}" > "$logdir/ray.log" 2>&1 &
ray_pid=$!
for ((i = 0; i < 60; i++)); do
    if "$MILES_ENV/bin/python" -B -c 'import os, socket; host, port = os.environ["RAY_ADDRESS"].split(":"); socket.create_connection((host, int(port)), timeout=1).close()' 2>/dev/null; then
        break
    fi
    kill -0 "$ray_pid" 2>/dev/null || exit 1
    sleep 2
done
(( i < 60 ))
printf '%s Ray ready and Miles start\n' "$(date -Is)"
touch "$RUN/save-now"
: > "$logdir/miles.log"
bash "$launch/fit.sh" >> "$logdir/miles.log" 2>&1 &
fit_pid=$!
python3 -B "$launch/gate.py" "$RUN" "$logdir/miles.log" "$fit_pid" "$SLURM_JOB_ID-${logdir##*/}" "$START_STEP" 1 &
gate_pid=$!
wait "$fit_pid"
fit_pid=
wait "$gate_pid"
