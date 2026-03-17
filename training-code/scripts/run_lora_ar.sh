#!/bin/bash
# LoRA AR finetune from Dimple-7B
# Input: Dimple-7B -> Output: LoRA adapter (AR)

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --use_deepspeed --deepspeed_config_file deepspeed/stage-1.json \
    --main_process_port 28100 training.py \
    --seed 0 \
    --model Dimple-7B \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --causal_attention yes \
    --dataset llava_next \
    --data-path data/train_mimic_cxr.json \
    --image-folder /mnt/bn/tns-algo-search-my/Share/phys \
    --learning-rate 2e-4 \
    --batch-size 128 \
    --warm_up 0.03 \
    --max-seq-length 1024 \
    --max-steps 5690 \
    --gradient-accumulation-steps 16 \
    --per-device-train-batch-size 2 \
    --rescale_loss yes \
    --trainer-type autoregressive \
    --stage instruct \
    --mark lora-ar-finetune \
    --save-ckpt \
    --save-steps 400 \
    --logging-steps 1
