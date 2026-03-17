#!/bin/bash
# Autoregressive instruction tuning (Stage 2)
# Input: Dimple-align -> Output: Dimple-ar-instruct

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --use_deepspeed --deepspeed_config_file deepspeed/stage-1.json \
    --main_process_port 28100 training.py \
    --seed 0 \
    --model Dimple-align \
    --causal_attention yes \
    --max-pixel-scale 24 \
    --dataset llava_next \
    --learning-rate 2e-5 \
    --batch-size 128 \
    --warm_up 0.03 \
    --max-seq-length 1024 \
    --epoch 1 \
    --max-steps 5690 \
    --gradient-accumulation-steps 16 \
    --per-device-train-batch-size 2 \
    --mask_strategy single \
    --rescale_loss yes \
    --trainer-type autoregressive \
    --save-steps 1000 \
    --stage instruct \
    --mark autoreg-instruct \
    --save-ckpt \
    --logging-steps 1
