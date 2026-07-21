#!/bin/bash
# loop_wan.sh — rerun run_wan_trained.py until ESC is pressed.
# ESC during a run  -> finish the current run, then stop (safe default)
# ESC twice quickly -> kill the current run immediately and stop

# SCRIPT="run_wan_train.py"
SCRIPT = "force_inference.py"
ARGS="$@"          # pass your usual flags through: ./loop_wan.sh --configs trained_hard ...

stop=0
run_id=0

echo "Looping '$SCRIPT $ARGS' — press ESC to stop (twice to abort current run)."

while [ $stop -eq 0 ]; do
    run_id=$((run_id + 1))
    echo "=== run $run_id ($(date '+%H:%M:%S')) ==="

    python "$SCRIPT" $ARGS &
    pid=$!

    # poll for ESC while python is running
    while kill -0 "$pid" 2>/dev/null; do
        if read -rsn1 -t 1 key && [[ $key == $'\e' ]]; then
            if [ $stop -eq 1 ]; then
                echo ">>> second ESC — killing current run"
                kill "$pid" 2>/dev/null
                break
            fi
            stop=1
            echo ">>> ESC received — will stop after this run (press ESC again to abort now)"
        fi
    done

    wait "$pid" 2>/dev/null
    echo "=== run $run_id finished (exit $?) ==="
done

echo "Stopped after $run_id run(s)."
