import copy, math, torch, numpy, os, random, re
from io import BytesIO
from typing import BinaryIO
from PIL import Image
from PIL.Image import Image as ImageObject
from copy import deepcopy
from typing import List, Dict, Any
import torch.nn.functional as F
from transformers import DataCollatorForSeq2Seq
from datasets import load_dataset
import warnings
import torch.nn.functional as F
from transformers.utils import logging
from models.image_processing_dimple import smart_resize

logger = logging.get_logger("dimple." + __name__)


def _get_image_grid_thw(image_path, image_processor):
    """Compute image_grid_thw from image dimensions only, without loading pixel data."""
    with Image.open(image_path) as img:
        width, height = img.size

    # Apply the same size constraints as _preprocess_image
    max_pixels = getattr(image_processor, "max_pixels", 768 * 768)
    min_pixels = getattr(image_processor, "min_pixels", 32 * 32)

    if (width * height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (width * height))
        width, height = int(width * resize_factor), int(height * resize_factor)
    if (width * height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (width * height))
        width, height = int(width * resize_factor), int(height * resize_factor)
    if min(width, height) < 28:
        width, height = max(width, 28), max(height, 28)
    if width / height > 200:
        width, height = height * 180, height
    if height / width > 200:
        width, height = width, width * 180

    # smart_resize: align to factor grid
    patch_size = getattr(image_processor, "patch_size", 14)
    merge_size = getattr(image_processor, "merge_size", 2)
    factor = patch_size * merge_size
    resized_height, resized_width = smart_resize(
        height, width,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return (1, resized_height // patch_size, resized_width // patch_size)

def _regularize_images(images: list["ImageInput"], **kwargs) -> dict[str, list["ImageObject"]]:
    r"""Regularize images to avoid error. Including reading and pre-processing."""
    results = []
    for image in images:
        if isinstance(image, (str, BinaryIO)):
            image = Image.open(image)
        elif isinstance(image, bytes):
            image = Image.open(BytesIO(image))

        if not isinstance(image, ImageObject):
            raise ValueError(f"Expect input is a list of images, but got {type(image)}.")

        results.append(_preprocess_image(image, **kwargs))

    return {"images": results}

def _preprocess_image(image: "ImageObject", **kwargs) -> "ImageObject":

    if (image.width * image.height) > kwargs["image_max_pixels"]:
        resize_factor = math.sqrt(kwargs["image_max_pixels"] / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < kwargs["image_min_pixels"]:
        resize_factor = math.sqrt(kwargs["image_min_pixels"] / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != "RGB":
        image = image.convert("RGB")

    if min(image.width, image.height) < 28:
        width, height = max(image.width, 28), max(image.height, 28)
        image = image.resize((width, height))

    if image.width / image.height > 200:
        width, height = image.height * 180, image.height
        image = image.resize((width, height))

    if image.height / image.width > 200:
        width, height = image.width, image.width * 180
        image = image.resize((width, height))

    return image

def exp_dynamic_padding(n: int) -> int:
    if n < 16:
        return 2 ** math.ceil(math.log2(n + 1))
    else:
        return ((n // 16) + 1) * 16

def mul_dynamic_padding(n: int) -> int:
    if n < 8:
        return ((n // 2) + 1) * 2
    elif n < 16:
        return ((n // 4) + 1) * 4
    elif n < 32:
        return ((n // 8) + 1) * 8
    else:
        return ((n // 16) + 1) * 16

def phrase_dynamic_padding(n: int) -> int:
    if n < 64:
        return 64
    elif n < 256:
        return 256
    elif n < 1024:
        return 1024

def random_exp_dynamic_padding(n: int) -> int:
    if n < 16:
        upper_bound = 2 ** math.ceil(math.log2(n + 1))
    else:
        upper_bound = ((n // 16) + 1) * 16
    lower_bound = n + 1
    return random.randint(lower_bound, upper_bound)

def _find_core_token_mask(content, core_findings, tokenizer):
    """
    Returns (ids, mask_vals) where mask_vals[i] is 2 for core finding tokens, 1 otherwise.

    Algorithm:
    1. Tokenize full content once (exact BPE, no boundary issues)
    2. Build char offsets via cumulative single-token decode
    3. For each core_finding, find each word's char position in text
    4. Token is core if its char range overlaps any core word's char range
    """
    ids = tokenizer.encode(content, add_special_tokens=False)

    # Build character offsets by decoding each token individually
    offsets = []
    pos = 0
    for tok_id in ids:
        tok_text = tokenizer.decode([tok_id])
        offsets.append((pos, pos + len(tok_text)))
        pos += len(tok_text)

    # Reconstruct full decoded text for char-range matching
    decoded_full = tokenizer.decode(ids)

    # Find char ranges for each word in each core_finding
    core_word_ranges = []
    for cf in core_findings:
        cf_words = cf.split()
        search_start = 0
        for word in cf_words:
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            match = pattern.search(decoded_full, search_start)
            if match:
                core_word_ranges.append((match.start(), match.end()))
                search_start = match.end()
            else:
                # Fallback: search from beginning
                match = pattern.search(decoded_full)
                if match:
                    core_word_ranges.append((match.start(), match.end()))
                    search_start = match.end()

    # Map tokens: core if char range overlaps any core word range
    mask_vals = []
    for ts, te in offsets:
        is_core = any(ts < we and te > ws for ws, we in core_word_ranges)
        mask_vals.append(2 if is_core else 1)

    return ids, mask_vals


class CustomizedDataProcessor:

    def __init__(
        self,
        tokenizer,
        image_processor,
        default_system="You are a helpful assistant.",
        image_token="<|image_pad|>",
        image_placeholder="<image>",
        stop_words= "<|im_end|>",
        ans_seq_length = -1,
        answer_padding_strategy = "fixed",
        max_seq_length = -1,
        only_text = False,
        image_folder = "",
        use_progress_head = False,
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.default_system = default_system
        self.image_token = image_token
        self.image_placeholder = image_placeholder
        self.stop_words = stop_words
        self.ans_seq_length = ans_seq_length
        self.answer_padding_strategy = answer_padding_strategy
        self.max_seq_length = max_seq_length
        self.text_only = only_text
        self.image_folder = image_folder
        self.use_progress_head = use_progress_head

    def gen_2d_attention_mask(self, cut_offs):
        attn_mask = []
        length = cut_offs[-1]
        for cut_off in cut_offs:
            previous_length = len(attn_mask)
            attn_mask.extend(
                [
                    [1] * cut_off + [0] * (length - cut_off) for _ in range(cut_off - previous_length)
                ]
            )
        return attn_mask
        
    def process(
        self,
        item: Dict[str, Any]
    ):
        item = deepcopy(item)

        merge_length: int = getattr(self.image_processor, "merge_size") ** 2

        if self.image_folder:
            item["images"] = [os.path.join(self.image_folder, img) for img in item["images"]]

        if self.text_only:
            logger.warning_once("text_only is set to True, so images will be ignored.")
            item["images"] = []
            for m_idx, message in enumerate(item["messages"]):
                content = message["content"]
                content = content.replace(self.image_placeholder, "")
                item["messages"][m_idx]["content"] = content

        if len(item["images"]) != 0:
            image_grid_thw = torch.tensor([
                _get_image_grid_thw(img_path, self.image_processor)
                for img_path in item["images"]
            ])
        else:
            image_grid_thw = None

        image_idx = 0
        input_ids = []
        labels = []
        mask_locations = []
        progress_targets_list = []

        attn_cut_points = None
        previous_length = None

        for m_idx, message in enumerate(item["messages"]):
            content = message["content"]
            while self.image_placeholder in content:
                if image_idx >= len(image_grid_thw):
                    raise ValueError(f"`len(images)` is less than the number of {self.image_placeholder} tokens.")

                image_seqlen = image_grid_thw[image_idx].prod() // merge_length
                content = content.replace(
                    self.image_placeholder, f"<|vision_start|>{self.image_token * image_seqlen}<|vision_end|>", 1
                )
                image_idx += 1
            
            role = message["role"]
            
            if m_idx == 0:
                formatted_content = f"<|im_start|>system\n{self.default_system}<|im_end|>"
                ids = self.tokenizer.encode(formatted_content, add_special_tokens=False)

                labels.append([-100] * len(ids))
                mask_locations.append([0] * len(ids))
                input_ids.append(ids)
                if self.use_progress_head:
                    progress_targets_list.append([-1.0] * len(ids))

            if role == "user":
                formatted_content = f"\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
                ids = self.tokenizer.encode(formatted_content, add_special_tokens=False)

                labels.append([-100] * len(ids))
                mask_locations.append([0] * len(ids))
                input_ids.append(ids)
                if self.use_progress_head:
                    progress_targets_list.append([-1.0] * len(ids))

            elif role == "assistant":
                formatted_content = f"{content}"

                # Check for core_findings to build boosted mask values
                item_core_findings = item.get("core_findings", None)
                has_core = item_core_findings and len(item_core_findings) > 0

                if has_core:
                    content_ids, content_mask_vals = _find_core_token_mask(
                        formatted_content, item_core_findings, self.tokenizer)
                else:
                    content_ids = self.tokenizer.encode(formatted_content, add_special_tokens=False)
                    content_mask_vals = [1] * len(content_ids)

                # Padding (baseline behavior)
                tail_token_id = self.tokenizer.pad_token_id
                tail_mask_val = 1

                if self.answer_padding_strategy == "fixed":
                    if self.ans_seq_length > 0:
                        ids = content_ids[:self.ans_seq_length]
                        m_vals = content_mask_vals[:self.ans_seq_length]
                        pad_len = self.ans_seq_length - len(ids)
                        if pad_len > 0:
                            ids = ids + [tail_token_id] * pad_len
                            m_vals = m_vals + [tail_mask_val] * pad_len
                    else:
                        logger.warning_once("ans_seq_length is not set, so no padding and truncation will be applied.")
                        ids = content_ids
                        m_vals = content_mask_vals
                elif self.answer_padding_strategy == "dynamic":
                    ids = content_ids
                    m_vals = content_mask_vals
                    dynamic_length = random_exp_dynamic_padding(len(ids))
                    pad_len = dynamic_length - len(ids)
                    ids = ids + [tail_token_id] * pad_len
                    m_vals = m_vals + [tail_mask_val] * pad_len
                else:
                    raise ValueError(f"Unsupported answer padding strategy: {self.answer_padding_strategy}")

                labels.append(deepcopy(ids))
                mask_locations.append(m_vals)
                input_ids.append(ids)

                # --- NCF progress targets ---
                if self.use_progress_head:
                    content_end_pos = len(content_ids)  # first padding position = EOS
                    eos_pos_in_ids = min(content_end_pos, len(ids) - 1)
                    if eos_pos_in_ids == 0:
                        progress_targets_turn = [0.0] + [-1.0] * (len(ids) - 1)
                    else:
                        progress_targets_turn = []
                        for pos in range(len(ids)):
                            if pos <= eos_pos_in_ids:
                                progress_targets_turn.append(max(0.0, 1.0 - pos / eos_pos_in_ids))
                            else:
                                progress_targets_turn.append(-1.0)
                    progress_targets_list.append(progress_targets_turn)

            else:
                raise NotImplementedError("Unexpected role: {}".format(role))

        if len(item["images"]) != image_idx:
            raise ValueError(f"The number of images does not match the number of {self.image_placeholder} tokens.")

        input_ids = sum(input_ids, [])
        labels = sum(labels, [])
        mask_locations = sum(mask_locations, [])
        if self.use_progress_head:
            progress_targets = sum(progress_targets_list, [])
        attn_mask = None
        order_token = None

        assert len(input_ids) == len(labels) == len(mask_locations)

        if self.max_seq_length > 0:
            input_ids = input_ids[:self.max_seq_length]
            labels = labels[:self.max_seq_length]
            mask_locations = mask_locations[:self.max_seq_length]
            if self.use_progress_head:
                progress_targets = progress_targets[:self.max_seq_length]

        inputs = {
                "images": item["images"],
                "input_ids": input_ids,
                "labels": labels,
                "mask_locations": mask_locations,
            }
        if self.use_progress_head:
            inputs["progress_targets"] = progress_targets

        logger.debug(f"processed inputs: {inputs.keys()}")
        return inputs


class CustomizedDataCollator(DataCollatorForSeq2Seq):

    def __init__(self, 
            image_processor, 
            position_ids_function, 
            need_mask_location = True, 
            *args, 
            **kwargs
            ):
        super().__init__(*args, **kwargs)
        self.image_processor = image_processor
        self.position_ids_function = position_ids_function
        self.need_mask_location = need_mask_location
        
    def __call__(self, features: list[dict[str, Any]]) -> dict[str, "torch.Tensor"]:
        batch_images = []
        for feature in features:
            batch_images.extend(feature["images"])

        if len(batch_images) > 0:
            batch_images = _regularize_images(
                batch_images,
                image_max_pixels=getattr(self.image_processor, "max_pixels", 768 * 768),
                image_min_pixels=getattr(self.image_processor, "min_pixels", 32 * 32),
            )["images"]
            inputs = self.image_processor(batch_images, return_tensors="pt")
        else:
            inputs = {}

        features_ip_lb = [{"input_ids": feature["input_ids"], "labels": feature["labels"]} for feature in features]
        features_ip_lb = super().__call__(features_ip_lb)
        features_ip_ms = [{"input_ids": feature["input_ids"], "labels": feature["mask_locations"]} for feature in features]
        features_ip_ms = super().__call__(features_ip_ms)
        assert torch.allclose(features_ip_lb["input_ids"], features_ip_ms["input_ids"])
        assert torch.allclose(features_ip_lb["attention_mask"], features_ip_ms["attention_mask"])
        inputs.update(features_ip_lb)
        mask_locations = features_ip_ms["labels"].clone()
        mask_locations = torch.clamp(mask_locations, min=0, max=2)  # -100 padding → 0
        if self.need_mask_location:
            inputs["mask_locations"] = (mask_locations >= 1).bool()  # 1,2 all maskable
            inputs["core_mask_locations"] = (mask_locations == 2).bool()

        inputs["position_ids"], inputs["rope_deltas"] = self.position_ids_function(
            inputs["input_ids"],
            image_grid_thw = inputs.get("image_grid_thw", None),
            attention_mask = inputs["attention_mask"],
        )

        # NCF progress targets: float list, manual right-padding
        if features[0].get("progress_targets") is not None:
            assert self.tokenizer.padding_side == "right", \
                "progress_targets manual padding assumes right-padding"
            max_len = inputs["input_ids"].shape[1]
            progress_batch = []
            for f in features:
                pt = f["progress_targets"]
                pt = pt + [-1.0] * (max_len - len(pt))
                progress_batch.append(pt[:max_len])
            inputs["progress_targets"] = torch.tensor(progress_batch, dtype=torch.float32)

        for k in inputs.keys():
            inputs[k] = inputs[k].clone()
        logger.debug(f"collected inputs: {inputs.keys()}")
        return inputs

def load_llava_alignment_dataset(split: str, **kwargs):
    if kwargs["shard"]:
        logger.warning_once("shard is set to True, so the dataset will be loaded in streaming mode.")
        assert kwargs["shuffle"], "shard should be used with shuffle"
    else:
        pass

    if split == "train":
        if kwargs["shard"]:
            return load_dataset(
                    "json", 
                    data_files="/your/path/to/llava_alignment_train_shards/*.json", 
                    split="train",
                    streaming = True
                ).shuffle(seed=kwargs["seed"], buffer_size=65536)
        else:
            if split == "train":
                return load_dataset(
                    "json",
                    data_files="/your/path/to/llava_alignment_train.json",
                    streaming=True
                )["train"].shuffle(seed=kwargs["seed"], buffer_size=65536)
    elif split == "eval":
        return None
    else:
        raise ValueError(f"Unsupported split: {split}")

def load_llava_next_dataset(seed, shuffle = True, shard = False, data_path = ""):
    default_path = "/your/path/to/llava_next_train.json"
    default_shard_path = "/your/path/to/llava_next_train_shards/*.json"
    file_path = data_path if data_path else default_path

    if shard:
        logger.warning_once("shard is set to True, so the dataset will be loaded in streaming mode.")
        assert shuffle, "shard should be used with shuffle"
        shard_path = data_path if data_path else default_shard_path
        return load_dataset(
                "json",
                data_files=shard_path,
                split="train",
                streaming = True
            ).shuffle(seed=seed, buffer_size=65536)
    else:
        dataset = load_dataset("json", data_files=file_path, split="train")
        if shuffle:
            dataset = dataset.shuffle(seed=seed)
        return dataset

def from_llava_format_2_qwen_format(item):
    new_item = []
    images = iter(item["images"])
    for message in item["messages"]:
        content = message["content"]
        if "<image>" in content:
            content = content.strip("\n\t ")
            if content.endswith("<image>"):
                content = content[:-7]
                new_item.append({
                    "role": message["role"],
                    "content": [
                        {"type": "text", "text": content.replace("<image>", "")},
                        {"type": "image", "image": next(images)},
                    ],
                })
            elif content.startswith("<image>"):
                content = content[:-7]
                new_item.append({
                    "role": message["role"],
                    "content": [
                        {"type": "image", "image": next(images)},
                        {"type": "text", "text": content.replace("<image>", "")},
                    ],
                })
            else:
                raise ValueError("not well formed")
        else:
            new_item.append(message)
    return {"messages": new_item, "images": item["images"]}