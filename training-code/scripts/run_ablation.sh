#!/bin/bash
# =============================================================================
# Progressive Ablation: single → dual → core findings (1.2, 1.5) → NCF
# =============================================================================
#
# Exp 1: single mask                          (baseline)
# Exp 2: dual mask                            (+dual)
# Exp 3: dual + core findings 1.2             (+cf)
# Exp 4: dual + core findings 1.5             (+cf stronger)
# Exp 5: dual + core findings 1.2 + NCF       (+ncf)
#
# Each training: ~4h on 4xGPU. Total: ~20h training + ~2.5h eval.
# =============================================================================

set -e
python -m pip install transformers==4.57.1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

# ---- Paths ----
OUTPUT_DIR="output_ablation"
EVAL_OUTPUT_DIR="eval_output_ablation"
CKPT_DIR="/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B"
TRAIN_DATA="data/train_mimic_cxr.json"
EVAL_DATA="data/test_mimic_cxr.json"
IMAGE_FOLDER="/mnt/bn/tns-algo-search-my/Share/phys"
NUM_GPUS=4

# ---- Shared training args ----
TRAIN_COMMON="\
    --seed 42 \
    --model Dimple-7B \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --lora-target-modules all-linear \
    --no-freeze-vision \
    --causal_attention no \
    --dataset llava_next \
    --data-path $TRAIN_DATA \
    --image-folder $IMAGE_FOLDER \
    --preprocessing-num-workers 512 \
    --dataloader-num-workers 16 \
    --learning-rate 1e-4 \
    --warm_up 0.03 \
    --max-seq-length 2048 \
    --epoch 1 \
    --max-steps -1 \
    --gradient-accumulation-steps 1 \
    --per-device-train-batch-size 2 \
    --rescale_loss yes \
    --trainer-type dlm \
    --stage instruct \
    --save-ckpt \
    --save-steps 5000 \
    --logging-steps 50 \
    --close-report \
    --output-dir $OUTPUT_DIR"

# ---- Helpers ----
wait_gpu() {
    echo "Waiting for GPU memory to be released..."
    while true; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
        if [ "$used" -lt 1000 ]; then
            echo "GPU memory free (max used: ${used}MB). Proceeding."
            break
        fi
        echo "  GPU in use (${used}MB). Waiting 10s..."
        sleep 10
    done
}

run_train() {
    local mark=$1
    shift
    local extra_args="$@"

    wait_gpu
    echo ""
    echo "============================================"
    echo " TRAIN: $mark"
    echo " Start: $(date)"
    echo "============================================"

    CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
        --use_deepspeed --deepspeed_config_file deepspeed/stage-2.json \
        --main_process_port 2298 training.py \
        $TRAIN_COMMON \
        --mark "$mark" \
        $extra_args

    echo " Done:  $mark at $(date)"
}

find_adapter() {
    local mark=$1
    find $OUTPUT_DIR -maxdepth 1 -type d -name "*${mark}*" | head -1 | xargs -I {} echo "{}/lora_adapter"
}

run_eval() {
    local exp_name=$1
    local lora_path=$2
    local max_new=$3

    local eval_name="${exp_name}_s75_n${max_new}"

    if [ -f "$EVAL_OUTPUT_DIR/$eval_name/metrics.json" ]; then
        echo "[$eval_name] Already done, skipping."
        return
    fi

    wait_gpu
    echo ""
    echo "============================================"
    echo " EVAL: $eval_name"
    echo "============================================"

    accelerate launch --num_processes $NUM_GPUS --main_process_port 2277 \
        eval_metrics.py \
        --ckpt $CKPT_DIR \
        --data-path $EVAL_DATA \
        --image-folder $IMAGE_FOLDER \
        --output-dir $EVAL_OUTPUT_DIR \
        --exp-name $eval_name \
        --max-new-tokens $max_new \
        --steps 75 \
        --batch-size 1 \
        --alg origin \
        --lora-adapter $lora_path

    echo " Done:  $eval_name at $(date)"
}

# =============================================================================
# Exp 1: single mask (baseline)
# =============================================================================
run_train "exp1_single" \
    --mask_strategy single \
    --core-findings-boost 1.0

ADAPTER_1=$(find_adapter "exp1_single")
run_eval "exp1_single" "$ADAPTER_1" 100
run_eval "exp1_single" "$ADAPTER_1" 120

# =============================================================================
# Exp 2: dual mask
# =============================================================================
run_train "exp2_dual" \
    --mask_strategy dual \
    --core-findings-boost 1.0

ADAPTER_2=$(find_adapter "exp2_dual")
run_eval "exp2_dual" "$ADAPTER_2" 100
run_eval "exp2_dual" "$ADAPTER_2" 120

# =============================================================================
# Exp 3: dual + core findings boost 1.2
# =============================================================================
run_train "exp3_dual_cf1.2" \
    --mask_strategy dual \
    --core-findings-boost 1.2

ADAPTER_3=$(find_adapter "exp3_dual_cf1.2")
run_eval "exp3_dual_cf1.2" "$ADAPTER_3" 100
run_eval "exp3_dual_cf1.2" "$ADAPTER_3" 120

# =============================================================================
# Exp 4: dual + core findings boost 1.5
# =============================================================================
run_train "exp4_dual_cf1.5" \
    --mask_strategy dual \
    --core-findings-boost 1.5

ADAPTER_4=$(find_adapter "exp4_dual_cf1.5")
run_eval "exp4_dual_cf1.5" "$ADAPTER_4" 100
run_eval "exp4_dual_cf1.5" "$ADAPTER_4" 120

# =============================================================================
# Exp 5: dual + core findings 1.2 + NCF
# =============================================================================
run_train "exp5_dual_cf1.2_ncf" \
    --mask_strategy dual \
    --core-findings-boost 1.2 \
    --use-progress-head \
    --progress-lambda 0.1 \
    --progress-mono-lambda 0.01 \
    --progress-position-alpha 1.0

ADAPTER_5=$(find_adapter "exp5_dual_cf1.2_ncf")
run_eval "exp5_dual_cf1.2_ncf" "$ADAPTER_5" 100
run_eval "exp5_dual_cf1.2_ncf" "$ADAPTER_5" 120

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "============================================"
echo " ABLATION COMPLETE — Results"
echo "============================================"
echo ""
printf "%-35s %-10s %-10s %-10s\n" "Experiment" "BLEU-4" "ROUGE-L" "METEOR"
printf "%-35s %-10s %-10s %-10s\n" "----------" "------" "-------" "------"

for f in $EVAL_OUTPUT_DIR/exp*/metrics.json; do
    name=$(basename $(dirname "$f"))
    bleu4=$(python3 -c "import json; print(f'{json.load(open(\"$f\"))[\"bleu4\"]:.4f}')" 2>/dev/null || echo "N/A")
    rougeL=$(python3 -c "import json; print(f'{json.load(open(\"$f\"))[\"rougeL\"]:.4f}')" 2>/dev/null || echo "N/A")
    meteor=$(python3 -c "import json; print(f'{json.load(open(\"$f\"))[\"meteor\"]:.4f}')" 2>/dev/null || echo "N/A")
    printf "%-35s %-10s %-10s %-10s\n" "$name" "$bleu4" "$rougeL" "$meteor"
done
