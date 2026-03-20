#!/bin/bash
# LoRA DLM finetune from Dimple-7B
# Input: Dimple-7B -> Output: LoRA adapter (DLM)
sudo pip install transformers==4.57.1

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --use_deepspeed --deepspeed_config_file deepspeed/stage-2.json \
    --main_process_port 2298 training.py \
    --seed 42 \
    --model Dimple-7B \
    --mask_strategy dual \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --lora-target-modules all-linear \
    --no-freeze-vision \
    --causal_attention no \
    --dataset llava_next \
    --data-path data/train_mimic_cxr.json \
    --image-folder /mnt/bn/tns-algo-search-my/Share/phys \
    --preprocessing-num-workers 128 \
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
    --core-findings-boost 1.2 \
    --mark lora-dlm-finetune_dual_mask_corefindings_1.2_ncf \
    --save-ckpt \
    --save-steps 5000 \
    --logging-steps 50 \
    --use-progress-head \
    --progress-lambda 0.1 \
    --progress-mono-lambda 0.01 \
    --progress-position-alpha 1.0
        
    # To resume from a checkpoint, uncomment and set the path:
    # --ckpt /path/to/checkpoint-XXXX \
    # --resume-wandb \
    # --wandb-run-id YOUR_WANDB_RUN_ID