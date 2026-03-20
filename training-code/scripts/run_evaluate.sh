#!/bin/bash
# Evaluate Dimple models on test set
# Usage:
#   bash scripts/run_evaluate.sh

set -e
python -m pip install transformers==4.57.1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

CKPT_DIR="/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B"
DATA_PATH="data/test_mimic_cxr.json"
IMAGE_FOLDER="/mnt/bn/tns-algo-search-my/Share/phys"
OUTPUT_DIR="eval_output"
NUM_GPUS=4
BATCH_SIZE=1

run_eval() {
    local ckpt=$1
    local exp_name=$2
    local extra_args=${3:-}

    echo ""
    echo "=========================================="
    echo "Evaluating: $exp_name"
    echo "Checkpoint: $ckpt"
    echo "=========================================="

    COMMON_ARGS="eval_metrics.py \
        --ckpt $ckpt \
        --data-path $DATA_PATH \
        --image-folder $IMAGE_FOLDER \
        --output-dir $OUTPUT_DIR \
        --exp-name $exp_name \
        --max-new-tokens 100 \
        --steps 75 \
        --batch-size $BATCH_SIZE \
        --alg origin \
        $extra_args"

    if [ "$NUM_GPUS" -gt 1 ]; then
        accelerate launch --num_processes $NUM_GPUS --main_process_port 2277 $COMMON_ARGS
    else
        python $COMMON_ARGS
    fi
}

# ---- Experiments ----

# # Pretrained Dimple-7B (baseline)
# run_eval "$CKPT_DIR" "Dimple-7B"

# NCF + exp_decay
run_eval "$CKPT_DIR" "lora-dlm-finetune_dual_corefindings1.2_ncf_step75_new100" "--lora-adapter /mnt/bn/tns-algo-search-my/yingshu.li/code/Dimple/training-code/output/Dimple-7B_llava_next_instruct_lr_0.0001_wd_0.0_bs_16_tt_dlm_40ce4e3f_seed_42_lora-dlm-finetune_dual_mask_corefindings_1.2_first_eos_only_ncf/lora_adapter"

# alg_p_threshold 是什么参数？
# transition_mode 是什么参数