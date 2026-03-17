#!/bin/bash
# Autoregressive alignment training (Stage 1)
# Input: Dimple-raw -> Output: Dimple-align

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --main_process_port 28100 training.py \
    --seed 0 \
    --model Dimple-raw \
    --causal_attention yes \
    --max-pixel-scale 24 \
    --dataset llava_alignment \
    --learning-rate 1e-3 \
    --batch-size 256 \
    --warm_up 0.03 \
    --max-seq-length 1024 \
    --epoch 1 \
    --max-steps 2285 \
    --gradient-accumulation-steps 8 \
    --per-device-train-batch-size 8 \
    --mask_strategy single \
    --rescale_loss yes \
    --trainer-type autoregressive \
    --save-steps 1000 \
    --stage align \
    --mark autoreg-align \
    --save-ckpt \
    --logging-steps 1
