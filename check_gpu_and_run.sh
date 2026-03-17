#!/bin/bash
# Monitor GPU utilization. When all specified GPUs are idle, run the target command.
# Usage: bash scripts/check_gpu_and_run.sh
# Adjust CHECK_INTERVAL, GPU_IDS, and IDLE_THRESHOLD as needed.

CHECK_INTERVAL=30        # seconds between checks
IDLE_THRESHOLD=5          # GPU utilization % below this = idle
GPU_IDS="0,1,2,3"        # GPUs to monitor
REQUIRED_IDLE_COUNT=3     # must be idle for this many consecutive checks to avoid false triggers

TARGET_CMD="python /mnt/bn/tns-algo-ue-my/yingshuli/code/tns-luban/my_utils/gpu_.py --gpus 0,1,2,3 --level 1"

idle_count=0

echo "[$(date)] Starting GPU monitor. Watching GPUs: ${GPU_IDS}"
echo "[$(date)] Will run: ${TARGET_CMD}"
echo "[$(date)] Trigger after ${REQUIRED_IDLE_COUNT} consecutive idle checks (interval=${CHECK_INTERVAL}s, threshold=${IDLE_THRESHOLD}%)"

while true; do
    # Query utilization for specified GPUs
    utils=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -i "$GPU_IDS" 2>/dev/null)

    if [ -z "$utils" ]; then
        echo "[$(date)] WARNING: nvidia-smi failed, retrying..."
        sleep "$CHECK_INTERVAL"
        continue
    fi

    all_idle=true
    while IFS=', ' read -r idx util; do
        if [ "$util" -gt "$IDLE_THRESHOLD" ]; then
            all_idle=false
            break
        fi
    done <<< "$utils"

    if $all_idle; then
        idle_count=$((idle_count + 1))
        echo "[$(date)] GPUs idle (${idle_count}/${REQUIRED_IDLE_COUNT})"
        if [ "$idle_count" -ge "$REQUIRED_IDLE_COUNT" ]; then
            echo "[$(date)] GPUs confirmed idle. Launching command..."
            eval "$TARGET_CMD"
            echo "[$(date)] Command finished with exit code $?"
            exit 0
        fi
    else
        if [ "$idle_count" -gt 0 ]; then
            echo "[$(date)] GPUs busy again, resetting counter."
        fi
        idle_count=0
    fi

    sleep "$CHECK_INTERVAL"
done
