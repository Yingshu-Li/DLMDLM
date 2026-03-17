"""
Test inference with Dimple-7B on the MIMIC-CXR test set.
Usage:
    python test_inference.py --num-samples 5
    python test_inference.py --num-samples -1   # run all
"""
import os
import json
import argparse
import torch
from PIL import Image

from models.processing_dimple import DimpleProcessor
from models.modeling_dimple import DimpleModel
from models.tokenization_dimple import DimpleTokenizer
from models.image_processing_dimple import DimpleImageProcessor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B")
    parser.add_argument("--lora-adapter", type=str, default=None,
                        help="Path to LoRA adapter directory. If set, loads base model from --ckpt and merges adapter.")
    parser.add_argument("--data-path", type=str, default="data/test_mimic_cxr.json")
    parser.add_argument("--image-folder", type=str, default="/mnt/bn/tns-algo-search-my/Share/phys")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples to test (-1 for all)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--alg", type=str, default="origin",
                        help="Decoding algorithm: 'origin' (DLM diffusion) or 'autoregressive' (left-to-right)")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()

    # AR mode: steps must equal max_new_tokens (one token per step)
    if args.alg == "autoregressive":
        args.steps = args.max_new_tokens

    # Load model
    print(f"Loading model from {args.ckpt} ...")
    model = DimpleModel.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16)
    if args.lora_adapter:
        from peft import PeftModel
        print(f"Loading LoRA adapter from {args.lora_adapter} ...")
        model = PeftModel.from_pretrained(model, args.lora_adapter)
        model = model.merge_and_unload()
    model = model.eval().to(args.device)

    tokenizer = DimpleTokenizer.from_pretrained(args.ckpt, padding_side="right")
    img_processor = DimpleImageProcessor.from_pretrained(args.ckpt)
    processor = DimpleProcessor(
        image_processor=img_processor,
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    )
    print("Model loaded.")

    # Load test data
    with open(args.data_path) as f:
        test_data = json.load(f)

    if args.num_samples > 0:
        test_data = test_data[:args.num_samples]
    print(f"Testing on {len(test_data)} samples.\n")

    for idx, item in enumerate(test_data):
        # Prepare image
        image_path = os.path.join(args.image_folder, item["images"][0])
        image = Image.open(image_path).convert("RGB")

        # Build messages in chat format
        messages = []
        for msg in item["messages"]:
            if msg["role"] == "user":
                content = msg["content"]
                # Replace <image> placeholder with proper format
                content_parts = []
                if "<image>" in content:
                    text = content.replace("<image>\n", "").replace("<image>", "")
                    content_parts.append({"type": "image", "image": image})
                    content_parts.append({"type": "text", "text": text})
                else:
                    content_parts.append({"type": "text", "text": content})
                messages.append({"role": "user", "content": content_parts})

        # Apply chat template
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=False)
        inputs = processor(
            text=text,
            images=[image],
            videos=None,
            padding="longest",
            return_tensors="pt",
        ).to(args.device)

        input_ids = inputs.pop("input_ids")

        # Generate
        with torch.no_grad():
            output = model.diffusion_generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                steps=args.steps,
                temperature=args.temperature,
                top_p=args.top_p,
                alg=args.alg,
                use_cache=True,
                alg_p_threshold=0.95,
                use_original_confidence=True,
                decoding_pipeline="dim",
                **inputs,
            )

        # Decode - diffusion_generate returns tensor directly
        if hasattr(output, 'sequences'):
            generated_ids = output.sequences[0][input_ids.shape[1]:]
        else:
            generated_ids = output[0][input_ids.shape[1]:]
        prediction = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Ground truth
        gt = item["messages"][1]["content"] if len(item["messages"]) > 1 else "N/A"

        print(f"=== Sample {idx + 1}/{len(test_data)} ===")
        print(f"Image: {item['images'][0]}")
        print(f"Prompt: {item['messages'][0]['content'][:120]}...")
        print(f"GT:   {gt[:200]}...")
        print(f"Pred: {prediction[:200]}...")
        print()


if __name__ == "__main__":
    main()
