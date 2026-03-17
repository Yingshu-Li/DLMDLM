import torch
from peft import PeftModel
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.modeling_dimple import DimpleModel
from models.processing_dimple import DimpleProcessor

# ========== 填写路径 ==========
BASE_MODEL = "/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B"
LORA_ADAPTER = "/path/to/output/.../lora_adapter"   # AR LoRA 训练输出
OUTPUT_DIR = "/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B-ar-merged"
# ==============================

model = DimpleModel.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
processor = DimpleProcessor.from_pretrained(BASE_MODEL)
print(f"Loaded base model from {BASE_MODEL}")

model = PeftModel.from_pretrained(model, LORA_ADAPTER)
model = model.merge_and_unload()
print("LoRA merged.")

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"Saved to {OUTPUT_DIR}")
