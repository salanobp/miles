#!/bin/bash
# Sourced by the A allocation. Slurm's live queue is authoritative for the own B job.
hard_stop_report() {
    local tracker=unknown
    [[ ! -s $logdir/final-checkpoint.json && ! -e $logdir/hard-end-unconfirmed.txt ]] || return 0
    if [[ -s $RUN/checkpoints/latest_checkpointed_iteration.txt ]]; then
        read -r tracker < "$RUN/checkpoints/latest_checkpointed_iteration.txt" || tracker=unknown
    fi
    printf '%s hard stop, requested save not confirmed, trainer tracker=%s\n' \
        "$(date -Is)" "$tracker" | tee "$logdir/hard-end-unconfirmed.txt" >&2
}

before_hard_stop() {
    if (( $(date +%s) >= hard_stop )); then
        hard_stop_report
        return 1
    fi
}

b_queue() {
    squeue -h --user "$(id -un)" --name "${RUN##*/}-schueler" --format '%i|%T|%N|%e'
}

b_decision() {
    local active=$1 row=$2 now=$3 id state host end end_epoch
    [[ $row != *$'\n'* ]] || return 1
    IFS='|' read -r id state host end <<< "$row"
    if [[ -z $id ]]; then
        if [[ -n $active ]]; then echo lost; else echo submit; fi
        return
    fi
    if [[ -n $active && ( $id != "$active" || $state != RUNNING || -e $RUN/logs/$id/lease-ended ) ]]; then
        echo lost
        return
    fi
    [[ $state == RUNNING ]] || { echo wait; return; }
    end_epoch=$(date -d "$end" +%s) || return 1
    if [[ -n $active ]]; then
        if (( end_epoch - now <= 10800 )) || [[ -e $RUN/logs/$id/lease-ending ]]; then echo drain; else echo wait; fi
    elif (( end_epoch - now > 10800 )) && [[ -s $RUN/logs/$id/server_info.json && ! -e $RUN/logs/$id/lease-ending
        && ! -e $RUN/logs/$id/lease-ended ]]; then
        printf 'grow %s %s\n' "$id" "$host"
    else
        echo wait
    fi
}

submit_b() {
    local excluded wall
    excluded=$(scontrol show reservation haicu_stefan -o | tr ' ' '\n' | sed -n 's/^Nodes=//p') || return 1
    [[ -n $excluded && $excluded != '(null)' && $excluded != *$'\n'* ]] || return 1
    wall=$(( ($(date -d "$HARD_END_STOP_AT" +%s) - $(date +%s)) / 60 ))
    (( wall > 180 )) || return 0
    (( wall <= 1440 )) || wall=1440
    sbatch --parsable -A haicu -p gpu_p --qos=gpu_normal --constraint=h100_80gb\&lustre \
        --exclude="$excluded,supergpu16,supergpu18" --no-requeue --time="$wall" --signal=B:USR1@180 \
        -N1 -n1 --gres=gpu:8 -c 112 --mem=650G --job-name="${RUN##*/}-schueler" \
        --output="$RUN/logs/gpu-%j.log" "$launch/gpu.sbatch" "$launch" secondary "$hard_stop"
}

stop_quota_poll() {
    if [[ -n ${quota_pid:-} ]]; then
        kill "$quota_pid" 2>/dev/null || true
        quota_pid=
    fi
}

poll_pool_quota() {
    if [[ -n ${quota_pid:-} ]]; then
        if kill -0 "$quota_pid" 2>/dev/null; then return 0; fi
        wait "$quota_pid" || echo 'Pool quota check failed; keeping existing pools' >&2
        quota_pid=
    fi
    if (( SECONDS >= pool_poll_at )); then
        pool_poll_at=$((SECONDS + 30))
        timeout -k 5s 45s "$@" >> "$logdir/pool-quota.log" 2>&1 &
        quota_pid=$!
    fi
}

cancel_retired_quota_pools() {
    local generation=${ELASTIC_ROOTS_FILE%/*} rows id tag attempt
    local -a pending=()
    [[ -e $generation/retired ]] || return 0
    for attempt in 1 2; do
        if (( attempt > 1 )); then sleep 2; fi
        rows=$(timeout -k 2s 5s squeue -h --user "$(id -u)" --name "$POOL_JOB_NAME" -t PENDING -o '%i|%k') || continue
        pending=()
        while IFS='|' read -r id tag; do
            if [[ $id =~ ^[0-9]+$ && $tag == "elastic-pool:${generation##*/}:"* ]]; then pending+=("$id"); fi
        done <<< "$rows"
        if (( ${#pending[@]} )); then
            timeout -k 2s 5s scancel --ctld --state=PENDING "${pending[@]}" || true
        fi
    done
}

batch_prefix() {
    if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then printf 'r%s-' "$SLURM_RESTART_COUNT"; fi
}

retire_pool_roots() {
    local state=$1 primary=$2 roots
    for roots in "$state/roots-$primary-session-"*/roots.txt; do
        if [[ -s $roots ]]; then touch "${roots%/*}/retired"; fi
    done
}
