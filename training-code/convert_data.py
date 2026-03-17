"""
Convert LLaVA-format training data to Dimple-compatible format.

Input format (LLaVA):
  {"id": "...", "image": "p10/.../xxx.jpg", "conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}], "core_findings": [...]}

Output format (Dimple):
  {"images": ["/abs/path/to/xxx.jpg"], "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
"""
import json
import sys
import os

INPUT_FILE = "/mnt/bn/tns-algo-search-my/yingshu.li/code/LLaDARRG-main_new_version/train_llava_llada_with_core_findings.json"
OUTPUT_FILE = "/mnt/bn/tns-algo-search-my/yingshu.li/code/Dimple/training-code/data/train_mimic_cxr.json"

ROLE_MAP = {"human": "user", "gpt": "assistant"}


def convert_item(item):
    # Keep relative image path; use --image-folder at training time
    images = [item["image"]]

    # Convert conversations to messages
    messages = []
    for turn in item["conversations"]:
        role = ROLE_MAP[turn["from"]]
        messages.append({"role": role, "content": turn["value"]})

    return {"images": images, "messages": messages}


def main():
    print(f"Reading {INPUT_FILE} ...")
    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} items. Converting ...")
    converted = []
    for item in data:
        converted.append(convert_item(item))

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    print(f"Writing {len(converted)} items to {OUTPUT_FILE} ...")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(converted, f, ensure_ascii=False)

    print("Done.")
    # Print a sample
    print("\nSample output:")
    print(json.dumps(converted[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
