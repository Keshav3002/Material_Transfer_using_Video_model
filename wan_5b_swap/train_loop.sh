# #!/bin/bash
# # loop_wan.sh — rerun run_wan_trained.py until ESC is pressed.
# # ESC during a run  -> finish the current run, then stop (safe default)
# # ESC twice quickly -> kill the current run immediately and stop

# SCRIPT="train_swp.py"
# ARGS="$@"          # pass your usual flags through: ./loop_wan.sh --configs trained_hard ...

# stop=0
# run_id=0

# echo "Looping '$SCRIPT $ARGS' — press ESC to stop (twice to abort current run)."

# while [ $stop -eq 0 ]; do
#     run_id=$((run_id + 1))
#     echo "=== run $run_id ($(date '+%H:%M:%S')) ==="

#     python "$SCRIPT" $ARGS &
#     pid=$!

#     # poll for ESC while python is running
#     while kill -0 "$pid" 2>/dev/null; do
#         if read -rsn1 -t 1 key && [[ $key == $'\e' ]]; then
#             if [ $stop -eq 1 ]; then
#                 echo ">>> second ESC — killing current run"
#                 kill "$pid" 2>/dev/null
#                 break
#             fi
#             stop=1
#             echo ">>> ESC received — will stop after this run (press ESC again to abort now)"
#         fi
#     done

#     wait "$pid" 2>/dev/null
#     echo "=== run $run_id finished (exit $?) ==="
# done

# echo "Stopped after $run_id run(s)."
for k in 0.2 0.3 0.4 0.5 0.6; do
  python teacher_force_test.py --ckpt /home/keshav/FROMAT/DiffSynth-Studio/outputs/wan_swap_train_v4/models/swap_v4_step_4000.pt --stream obj --pure_k --k_scale $k --tag k$k
done
python check_motion.py --dir outputs/teacher_force