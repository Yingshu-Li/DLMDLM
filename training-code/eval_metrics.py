"""
Evaluate Dimple model on a test set with ROUGE/BLEU/METEOR metrics.

Supports multi-GPU inference via accelerate:
    # Single GPU
    python evaluate.py --ckpt /path/to/model --data-path data/test_mimic_cxr.json --image-folder /path/to/images

    # Multi-GPU
    CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch evaluate.py --ckpt /path/to/model --data-path data/test_mimic_cxr.json --image-folder /path/to/images
"""
import os
import json
import time
import argparse
import torch
from PIL import Image
from tqdm import tqdm
from accelerate import Accelerator

from models.processing_dimple import DimpleProcessor
from models.modeling_dimple import DimpleModel
from models.tokenization_dimple import DimpleTokenizer
from models.image_processing_dimple import DimpleImageProcessor
from utils.text_utils import clean_text


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Dimple on a test set")
    parser.add_argument("--ckpt", type=str, default="/mnt/bn/tns-algo-search-my/yingshu.li/code/ckpt/Dimple-7B")
    parser.add_argument("--data-path", type=str, default="data/test_mimic_cxr.json")
    parser.add_argument("--image-folder", type=str, default="/mnt/bn/tns-algo-search-my/Share/phys")
    parser.add_argument("--output-dir", type=str, default="eval_output")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="Experiment name for the output subfolder. "
                             "If not set, auto-derived from checkpoint directory name.")
    parser.add_argument("--lora-adapter", type=str, default=None,
                        help="Path to LoRA adapter directory. If set, loads base model from --ckpt and merges adapter.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--alg", type=str, default="origin",
                        help="Decoding algorithm: 'origin' (DLM diffusion) or 'autoregressive' (left-to-right)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for inference. >1 enables batched diffusion generation.")
    args = parser.parse_args()

    # Auto-derive exp-name from ckpt path if not provided
    if args.exp_name is None:
        args.exp_name = os.path.basename(os.path.normpath(args.ckpt))

    # Final output dir = output-dir / exp-name
    args.output_dir = os.path.join(args.output_dir, args.exp_name)
    return args


def _build_single_message(item, image_folder):
    """Build chat messages and image list from a single data item."""
    image_path = os.path.join(image_folder, item["images"][0])
    image = Image.open(image_path).convert("RGB")

    messages = []
    for msg in item["messages"]:
        if msg["role"] == "user":
            content = msg["content"]
            content_parts = []
            if "<image>" in content:
                text = content.replace("<image>\n", "").replace("<image>", "")
                content_parts.append({"type": "image", "image": image})
                content_parts.append({"type": "text", "text": text})
            else:
                content_parts.append({"type": "text", "text": content})
            messages.append({"role": "user", "content": content_parts})

    return messages, [image]


def build_inputs(item, image_folder, processor):
    """Build model inputs from a single data item."""
    messages, images = _build_single_message(item, image_folder)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, add_vision_id=False
    )
    inputs = processor(
        text=text, images=images, videos=None, padding="longest", return_tensors="pt",
    )
    return inputs


def build_inputs_batch(items, image_folder, processor):
    """Build batched model inputs from multiple data items."""
    texts = []
    all_images = []
    for item in items:
        messages, images = _build_single_message(item, image_folder)
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=False
        )
        texts.append(text)
        all_images.extend(images)  # flat list of all images across samples

    inputs = processor(
        text=texts, images=all_images, videos=None, padding="longest", return_tensors="pt",
    )
    return inputs


def compute_metrics(predictions, references):
    """Compute BLEU-1/2/3/4, ROUGE-L, and METEOR on the full result set."""
    import evaluate

    results = {}

    # BLEU-1/2/3/4
    bleu = evaluate.load("bleu")
    for n in range(1, 5):
        try:
            bleu_result = bleu.compute(predictions=predictions, references=references, max_order=n)
            results[f"bleu{n}"] = bleu_result["bleu"]
        except ZeroDivisionError:
            results[f"bleu{n}"] = 0.0

    # ROUGE-L
    rouge = evaluate.load("rouge")
    rouge_result = rouge.compute(predictions=predictions, references=references)
    results["rougeL"] = rouge_result["rougeL"]

    # METEOR
    meteor = evaluate.load("meteor")
    meteor_result = meteor.compute(predictions=predictions, references=references)
    results["meteor"] = meteor_result["meteor"]

    return results


def main():
    args = parse_args()
    # AR mode: steps must equal max_new_tokens (one token per step)
    if args.alg == "autoregressive":
        args.steps = args.max_new_tokens

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device

    # Load model
    if rank == 0:
        print(f"Loading model from {args.ckpt} ...")
    model = DimpleModel.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16)
    if args.lora_adapter:
        from peft import PeftModel
        import json as _json
        # Check if adapter has progress_head in modules_to_save
        adapter_config_path = os.path.join(args.lora_adapter, "adapter_config.json")
        if os.path.exists(adapter_config_path):
            with open(adapter_config_path) as _f:
                _adapter_cfg = _json.load(_f)
            if "progress_head" in (_adapter_cfg.get("modules_to_save") or []):
                # Create progress_head on base model before loading adapter
                import torch.nn as _nn
                model.config.use_progress_head = True
                model.progress_head = _nn.Linear(model.config.hidden_size, 1, bias=True).to(dtype=torch.bfloat16)
                if rank == 0:
                    print("Created progress_head for NCF-trained adapter")
        if rank == 0:
            print(f"Loading LoRA adapter from {args.lora_adapter} ...")
        model = PeftModel.from_pretrained(model, args.lora_adapter)
        model = model.merge_and_unload()
    model = model.eval().to(device)

    tokenizer = DimpleTokenizer.from_pretrained(args.ckpt, padding_side="right")
    img_processor = DimpleImageProcessor.from_pretrained(args.ckpt)
    processor = DimpleProcessor(
        image_processor=img_processor,
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    )
    if rank == 0:
        print("Model loaded.")

    # Load test data and shard by rank
    with open(args.data_path) as f:
        test_data = json.load(f)
    total = len(test_data)
    shard = test_data[rank::world_size]
    if rank == 0:
        print(f"Total samples: {total}, samples per rank: ~{len(shard)}, world_size: {world_size}")

    # Inference with incremental writing (JSONL, one result per line)
    os.makedirs(args.output_dir, exist_ok=True)
    rank_file = os.path.join(args.output_dir, f"predictions_rank{rank}.jsonl")

    # Resume support: load already-completed indices
    done_indices = set()
    if os.path.exists(rank_file):
        with open(rank_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_indices.add(json.loads(line)["index"])
        if done_indices:
            print(f"[Rank {rank}] Resuming: {len(done_indices)} samples already done, skipping them.")

    rank_fp = open(rank_file, "a")
    batch_size = args.batch_size
    num_batches = (len(shard) + batch_size - 1) // batch_size
    pbar = tqdm(range(num_batches), desc=f"[Rank {rank}]", disable=(rank != 0))
    num_written = 0
    for batch_idx in pbar:
        batch_start = batch_idx * batch_size
        batch_items = shard[batch_start:batch_start + batch_size]
        batch_global_indices = [rank + (batch_start + j) * world_size for j in range(len(batch_items))]

        # Skip if all items in batch are already done
        if all(idx in done_indices for idx in batch_global_indices):
            continue

        # Filter out already-done items for bookkeeping, but process the full batch
        predictions = {}

        try:
            if batch_size > 1:
                inputs = build_inputs_batch(batch_items, args.image_folder, processor)
            else:
                inputs = build_inputs(batch_items[0], args.image_folder, processor)
            inputs = inputs.to(device)
            input_ids = inputs.pop("input_ids")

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
                    return_dict_in_generate=True,
                    **inputs,
                )

            if hasattr(output, "sequences"):
                generated_ids_batch = output.sequences[:, input_ids.shape[1]:]
            else:
                generated_ids_batch = output[:, input_ids.shape[1]:]

            # Collect NCF info if available
            batch_ncf_info = getattr(output, 'ncf_info', None)

            for j in range(len(batch_items)):
                predictions[j] = tokenizer.decode(generated_ids_batch[j], skip_special_tokens=True)
                if batch_ncf_info and j < len(batch_ncf_info):
                    predictions[f"ncf_{j}"] = batch_ncf_info[j]

        except Exception as e:
            # Fallback: process items individually
            if batch_size > 1:
                print(f"[Rank {rank}] Batch error, falling back to single-sample: {e}")
            for j, item in enumerate(batch_items):
                global_idx = batch_global_indices[j]
                if global_idx in done_indices or j in predictions:
                    continue
                try:
                    inputs = build_inputs(item, args.image_folder, processor)
                    inputs = inputs.to(device)
                    input_ids = inputs.pop("input_ids")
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
                            return_dict_in_generate=True,
                            **inputs,
                        )
                    if hasattr(output, "sequences"):
                        generated_ids = output.sequences[0][input_ids.shape[1]:]
                    else:
                        generated_ids = output[0][input_ids.shape[1]:]
                    predictions[j] = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    # Collect NCF info from fallback path
                    fallback_ncf = getattr(output, 'ncf_info', None)
                    if fallback_ncf and len(fallback_ncf) > 0:
                        predictions[f"ncf_{j}"] = fallback_ncf[0]
                except Exception as e2:
                    print(f"[Rank {rank}] Error on sample {global_idx}: {e2}")
                    predictions[j] = ""

        for j, item in enumerate(batch_items):
            global_idx = batch_global_indices[j]
            if global_idx in done_indices:
                continue
            prediction = predictions.get(j, "")
            gt = item["messages"][1]["content"] if len(item["messages"]) > 1 else ""
            result = {
                "index": global_idx,
                "image": item["images"][0] if item.get("images") else "",
                "ground_truth": gt,
                "prediction": prediction,
                "ground_truth_cleaned": clean_text(gt),
                "prediction_cleaned": clean_text(prediction),
            }
            # Add NCF info if available
            ncf_data = predictions.get(f"ncf_{j}", None)
            if ncf_data is not None:
                result["ncf_info"] = ncf_data
            rank_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
            num_written += 1
        rank_fp.flush()

    rank_fp.close()
    print(f"[Rank {rank}] Saved {num_written} new predictions to {rank_file} (total: {num_written + len(done_indices)})")

    # Synchronize all processes
    accelerator.wait_for_everyone()

    # Rank 0: merge and compute metrics
    if rank == 0:
        all_results = []
        for r in range(world_size):
            rfile = os.path.join(args.output_dir, f"predictions_rank{r}.jsonl")
            # Wait for file (in case of filesystem delay)
            for _ in range(30):
                if os.path.exists(rfile):
                    break
                time.sleep(1)
            with open(rfile) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        all_results.append(json.loads(line))

        # Sort by original index
        all_results.sort(key=lambda x: x["index"])

        # Save merged predictions
        pred_file = os.path.join(args.output_dir, "predictions.json")
        with open(pred_file, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved {len(all_results)} predictions to {pred_file}")

        # Compute metrics on cleaned text
        preds_clean = [r["prediction_cleaned"] for r in all_results]
        refs_clean = [r["ground_truth_cleaned"] for r in all_results]

        metrics = compute_metrics(preds_clean, refs_clean)

        metrics_file = os.path.join(args.output_dir, "metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        print("\n=== Evaluation Results ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        print(f"\nMetrics saved to {metrics_file}")

        # Clean up per-rank files
        for r in range(world_size):
            rfile = os.path.join(args.output_dir, f"predictions_rank{r}.jsonl")
            if os.path.exists(rfile):
                os.remove(rfile)


if __name__ == "__main__":
    main()
