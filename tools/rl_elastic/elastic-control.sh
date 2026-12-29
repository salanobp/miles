#!/bin/bash
# Runs inside the primary batch script. One controller owns both layout transitions and B submission.
exec 9> "$RUN/state/elastic-controller.lock"
flock -n 9
load_bound() {
    PYTHONPATH=$MILES_SRC "$MILES_ENV/bin/python" -B "$launch/verify-cursor.py" \
        "$RUN" "$FULL_UPDATES" "$CONSUMED_TASKS" "$ROLLOUTS_PER_TASK" --at-most "$1" "${@:2}"
}

rebind_pools() {
    local stage=$RUN/state/roots-$job-${session_log##*/}
    local -a jobs
    touch "$RUN/pool-stop"
    retire_pool_roots "$RUN/state" "$job"
    stop_quota_poll
    if [[ -s $RUN/pool-jobs.txt ]]; then
        mapfile -t jobs < "$RUN/pool-jobs.txt"
        scancel --state=PENDING "${jobs[@]}" 2>/dev/null || true
    fi
    # The existing pools drain and publish their old attempt paths before the namespace is replaced.
    local active
    active=$(squeue -h --name "$POOL_JOB_NAME" --user "$(id -un)" -t RUNNING,CONFIGURING,COMPLETING)
    while [[ -n $active ]]; do
        sleep 5
        active=$(squeue -h --name "$POOL_JOB_NAME" --user "$(id -un)" -t RUNNING,CONFIGURING,COMPLETING)
    done
    RUN=$stage RUNTIMES=$RUNTIMES/$job-${session_log##*/} python3 -B "$launch/bind-inputs.py"
    cmp "$stage/prompts.jsonl" "$RUN/prompts.jsonl"
    if [[ -d $RUN/native ]]; then mv "$RUN/native" "$stage/native"; fi
    if [[ -e $RUN/pool-jobs.txt ]]; then mv "$RUN/pool-jobs.txt" "$stage/pool-jobs.txt"; fi
    mkdir -p "$RUN/native"
    export ELASTIC_ROOTS_FILE=$stage/roots.txt
    rm -f "$RUN/pool-stop"
    before_hard_stop
    bash "$launch/submit-pools.sh" "$job" "$ELASTIC_ROOTS_FILE"
    pool_poll_at=0
}

rebalance_pools() {
    poll_pool_quota python3 -B "$launch/pool_quota.py" "$launch" "$job" "$ELASTIC_ROOTS_FILE" "$RUN/pool-jobs.txt" "$POOL_JOB_NAME"
}

stop_trainer_step() {
    local step= live
    if [[ -s $session_log/slurm-step ]]; then
        read -r step < "$session_log/slurm-step"
        [[ $step =~ ^$job[.][0-9]+$ ]] || return 1
        scancel "$step" 2>/dev/null || true
    else
        kill "$fit_pid" 2>/dev/null || true
    fi
    wait "$fit_pid" || true
    if [[ -z $step && -s $session_log/slurm-step ]]; then
        read -r step < "$session_log/slurm-step"
        [[ $step =~ ^$job[.][0-9]+$ ]] || return 1
        scancel "$step" 2>/dev/null || true
    fi
    if [[ -n $step ]]; then
        while :; do
            if live=$(squeue --steps -h --jobs "$job" -o '%i') &&
                    ! grep -Fxq "$step" <<< "$live"; then
                break
            fi
            sleep 2
        done
    fi
}

max_step=$FULL_UPDATES
active_b= active_host= retiring_b= fit_pid= want= earliest_submit=0
resume_mode=$1
requested_step=$2
base_through=${3:-}
session=0
first_a_rollout_seen=0
refresh_roots=0
allow_older=0 pool_poll_at=0
boot=$(batch_prefix)
export ELASTIC_ROOTS_FILE=$RUN/state/roots-$job-session-${boot}1/roots.txt
if [[ -n $boot ]]; then refresh_roots=1; fi
if [[ $resume_mode == resume ]]; then
    refresh_roots=1
    if [[ $requested_step == latest-safe ]]; then allow_older=1; else max_step=$requested_step; fi
fi
while :; do
    before_hard_stop
    session=$((session + 1))
    session_log=$logdir/session-$boot$session
    mkdir -p "$session_log"
    printf '%s Layout start B=%s\n' "$(date -Is)" "${active_b:-none}" | tee "$session_log/start.log"
    if [[ -n ${warm_pid:-} ]]; then kill "$warm_pid" 2>/dev/null || true; fi
    srun -N1 -n1 --overlap --exact -c 2 --mem=8G --gres=none --time=00:35:00 \
        bash "$launch/trainer-step.sh" --warm "$session_log" > "$session_log/prewarm.log" 2>&1 &
    warm_pid=$!
    export LOAD_ROOT= START_STEP=0 STUDENTS=4 LAYOUT=4-4 NUM_UPDATES=$FULL_UPDATES
    if [[ $resume_mode == resume ]]; then
        base_resume=()
        if [[ -n $base_through ]]; then
            base_load_root=$(mktemp -d "$session_log/base-resume.XXXXXX")/checkpoints
            base_resume=(--base-resume "$base_through" "$base_load_root")
        fi
        receipt=$(load_bound "$max_step" "${base_resume[@]}")
        printf '%s\n' "$receipt" > "$session_log/resume.json"
        read -r START_STEP regenerate <<< "$(python3 -c \
            'import json, sys; r = json.load(sys.stdin); print(r["iteration"], int(r.get("regenerate", False)))' \
            <<< "$receipt")"
        LOAD_ROOT=$RUN/checkpoints
        if (( regenerate )); then LOAD_ROOT=$base_load_root; fi
        if (( session == 1 )) && [[ $requested_step != latest-safe && $START_STEP != "$requested_step" ]]; then
            echo "Required checkpoint $requested_step was not valid" >&2
            exit 1
        fi
    fi
    if (( START_STEP == FULL_UPDATES )); then break; fi
    if (( refresh_roots )); then rebind_pools; refresh_roots=0; fi
    python3 -B "$launch/pool-ready.py" "$RUN" "$POOL_READY_SLOTS" &
    pool_gate_pid=$!
    while kill -0 "$pool_gate_pid" 2>/dev/null; do
        before_hard_stop
        rebalance_pools
        sleep 5
    done
    wait "$pool_gate_pid"
    pool_gate_pid=
    endpoint_args=("$RUN" "$LAYOUT" "$job" "$host")
    if [[ -n $active_b ]]; then
        if row=$(b_queue) &&
                decision=$(b_decision '' "$row" "$(date +%s)") &&
                [[ $decision == "grow $active_b $active_host" ]]; then
            endpoint_args=("$RUN" 4-12 "$job" "$host" "$active_b" "$active_host")
            STUDENTS=12 LAYOUT=4-12
        else
            printf '%s B no longer eligible after saving, continuing on A\n' "$(date -Is)"
            active_b= active_host=
        fi
    fi
    if ! ENGINE_ADDRS=$(python3 -B "$launch/publish-layout.py" "${endpoint_args[@]}"); then
        [[ -n $active_b ]] || exit 1
        scancel "$active_b" 2>/dev/null || true
        active_b= active_host= STUDENTS=4 LAYOUT=4-4
        ENGINE_ADDRS=$(python3 -B "$launch/publish-layout.py" "$RUN" "$LAYOUT" "$job" "$host")
    fi
    export ENGINE_ADDRS
    before_hard_stop
    rm -f "$RUN/state/save-and-stop"
    srun -N1 -n1 --overlap --exact -c 96 --mem=600G --gres=gpu:8 \
        bash "$launch/trainer-step.sh" "$launch" "$session_log" > "$session_log/train-step.log" 2>&1 &
    fit_pid=$!
    want= next_b= next_host=
    lost=0
    while kill -0 "$fit_pid" 2>/dev/null; do
        now=$(date +%s)
        before_hard_stop
        rebalance_pools
        if [[ -n $retiring_b ]] && grep -q 'External weight publication complete' "$session_log/miles.log" 2>/dev/null; then
            scancel "$retiring_b" 2>/dev/null || true
            retiring_b=
        fi
        if (( now >= hard_save )) && [[ $want != finish ]]; then
            want=finish
            touch "$RUN/state/save-and-stop"
        fi
        # A resumed cohort can replay from the checkpoint without opening new tickets.
        if (( ! first_a_rollout_seen )) &&
                grep -q 'First native rollout ticket published at sample ' "$session_log/miles.log" 2>/dev/null; then
            first_a_rollout_seen=1
            printf '%s First new rollout ticket published on A, enabling B\n' "$(date -Is)"
        fi
        if (( allow_b )) && row=$(b_queue) && decision=$(b_decision "$active_b" "$row" "$now"); then
            read -r action next_id next_node <<< "$decision"
            if [[ $action == lost ]]; then
                lost=1
                stop_trainer_step
                break
            fi
            if [[ -z $want ]] && (( now < hard_save && first_a_rollout_seen )); then
                case $action in
                    submit)
                        if (( now >= earliest_submit )); then
                            earliest_submit=$((now + 180))
                            submit_b || echo 'B submission failed; 8-GPU training continues' >&2
                        fi
                        ;;
                    grow|drain)
                        want=$action next_b=$next_id next_host=$next_node
                        printf '%s Save-and-stop %s B=%s\n' "$(date -Is)" "$want" "${next_b:-${active_b:-none}}"
                        touch "$RUN/state/save-and-stop"
                        ;;
                esac
            fi
        fi
        sleep 10
    done
    status=0
    if (( ! lost )); then
        wait "$fit_pid" || status=$?
        if [[ -n $active_b ]]; then
            if (( status != 0 )); then sleep 10; fi
            if row=$(b_queue) && decision=$(b_decision "$active_b" "$row" "$(date +%s)") && [[ $decision == lost ]]; then
                lost=1
                stop_trainer_step
            fi
        fi
    fi
    fit_pid=
    if (( lost )); then
        printf '%s B lost, continuing on A\n' "$(date -Is)"
        if [[ -n $active_b ]]; then scancel "$active_b" 2>/dev/null || true; fi
        active_b= active_host=
        refresh_roots=1 resume_mode=resume max_step=$FULL_UPDATES allow_older=1
        before_hard_stop
        restart_local_students
        continue
    fi
    if (( status != 0 )); then
        if (( allow_older && START_STEP > 1 )) &&
                grep -q 'Strict FSDP checkpoint load failed' "$session_log/miles.log" 2>/dev/null; then
            max_step=$((START_STEP - 1))
            continue
        fi
        # A failed 16-GPU start must not leave the run stopped on an optional node.
        if [[ -n $active_b || -n $retiring_b ]] &&
                ! grep -q 'External weight publication complete' "$session_log/miles.log" 2>/dev/null; then
            scancel "${active_b:-$retiring_b}" 2>/dev/null || true
            active_b= active_host= retiring_b=
            resume_mode=resume max_step=$START_STEP earliest_submit=$(( $(date +%s) + 180 ))
            before_hard_stop
            restart_local_students
            continue
        fi
        exit "$status"
    fi
    if [[ $want == finish ]]; then
        saved=$(load_bound "$FULL_UPDATES")
        step=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["iteration"])' <<< "$saved")
        tracker=$(cat "$RUN/checkpoints/latest_checkpointed_iteration.txt")
        if [[ $step != "$tracker" || -e $RUN/state/save-and-stop ]]; then
            printf '%s hard stop, requested save not confirmed, last valid iteration=%s\n' \
                "$(date -Is)" "$step" | tee "$logdir/hard-end-unconfirmed.txt" >&2
            exit 1
        fi
        printf '%s\n' "$saved" > "$logdir/final-checkpoint.json"
        break
    fi
    if [[ -z $want ]]; then break; fi
    saved=$(load_bound "$FULL_UPDATES")
    step=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["iteration"])' <<< "$saved")
    tracker=$(cat "$RUN/checkpoints/latest_checkpointed_iteration.txt")
    if (( step <= START_STEP )) || [[ $step != "$tracker" || -e $RUN/state/save-and-stop ]]; then
        echo 'The driver exited without confirming a new switch checkpoint' >&2
        exit 1
    fi
    printf '%s Layout checkpoint %s\n' "$(date -Is)" "$step" | tee "$session_log/handover.log"
    if [[ $want == drain ]]; then
        retiring_b=$active_b
        active_b= active_host=
    else
        active_b=$next_b active_host=$next_host
    fi
    max_step=$step resume_mode=resume allow_older=0 base_through=
done
if [[ $want != finish && -e $RUN/checkpoints/latest_checkpointed_iteration.txt ]]; then
    PYTHONPATH=$MILES_SRC "$MILES_ENV/bin/python" -B "$launch/verify-cursor.py" \
        "$RUN" "$FULL_UPDATES" "$CONSUMED_TASKS" "$ROLLOUTS_PER_TASK" > "$logdir/final-checkpoint.json"
fi
