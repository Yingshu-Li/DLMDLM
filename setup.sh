#!/bin/bash
# Dimple Environment Setup Script
# Usage: bash setup.sh
# Tested on: Python 3.11, CUDA 12.4, H100 GPUs

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Dimple Environment Setup ==="
echo "Working directory: $SCRIPT_DIR"

# ---------- 1. Core dependencies ----------
echo ""
echo "[1/5] Installing core dependencies..."
pip install "torch>=2.5.1" "torchvision>=0.20.1" --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.57.1
pip install "accelerate>=1.6.0"
pip install deepspeed

# ---------- 2. Training dependencies ----------
echo ""
echo "[2/5] Installing training dependencies..."
pip install wandb datasets Pillow "peft>=0.12.0"
pip install evaluate rouge_score nltk

# ---------- 3. Demo dependencies ----------
echo ""
echo "[3/5] Installing demo dependencies..."
pip install gradio huggingface-hub requests

# ---------- 4. lmms-eval (evaluation framework) ----------
echo ""
echo "[4/5] Installing lmms-eval..."
cd "$SCRIPT_DIR/lmms-eval" && pip install -e . && cd "$SCRIPT_DIR"

# ---------- 5. Verification ----------
echo ""
echo "[5/5] Verifying installation..."
python -c "import torch; print(f'  PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'  Transformers {transformers.__version__}')"
python -c "import accelerate; print(f'  Accelerate {accelerate.__version__}')"
python -c "import deepspeed; print(f'  DeepSpeed {deepspeed.__version__}')"
python -c "import lmms_eval; print('  lmms-eval OK')"
python -c "import wandb; print(f'  wandb {wandb.__version__}')"
python -c "import peft; print(f'  peft {peft.__version__}')"
python -c "import gradio; print(f'  Gradio {gradio.__version__}')"

echo ""
echo "=== Setup complete ==="
