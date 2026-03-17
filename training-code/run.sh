#!/bin/bash
# Dimple training scripts
# Each stage has its own script under scripts/
#
# Full training pipeline (3 stages):
#   1. bash scripts/run_ar_align.sh          # AR alignment: Dimple-raw -> Dimple-align
#   2. bash scripts/run_ar_instruct.sh       # AR instruction tuning: Dimple-align -> Dimple-ar-instruct
#   3. bash scripts/run_dlm_instruct.sh      # DLM diffusion recovery: Dimple-ar-instruct -> Dimple-7B
#
# LoRA finetune (from Dimple-7B):
#   bash scripts/run_lora_dlm.sh             # LoRA DLM finetune
#   bash scripts/run_lora_ar.sh              # LoRA AR finetune

echo "Usage: run individual scripts under scripts/"
echo "  bash scripts/run_ar_align.sh"
echo "  bash scripts/run_ar_instruct.sh"
echo "  bash scripts/run_dlm_instruct.sh"
echo "  bash scripts/run_lora_dlm.sh"
echo "  bash scripts/run_lora_ar.sh"
