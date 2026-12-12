"""Materialize benchmark-style ShareGPT pair data and a common, fixed evaluation subset."""
import json
from pathlib import Path

import numpy as np

from evaluate_benchmark_baselines import load_data
from run_benchmark_rerank import OUT, SEED

ROOT = Path.cwd()
DATA = OUT / "llamafactory-data"
IMAGE_ROOT = ROOT / "data/raw/train_images"
PROTOCOL = ("Do these two listings sell the exact same product? Compare the titles and images, "
            "including model, size, variant, bundle quantity, and whether an offer is only an accessory. "
            "Different photos of the same product are allowed. Answer only yes or no.")
INSTRUCT = "Qwen3-VL-2B-Instruct"
TOP = 10
QUERIES = 64


def pair_prompt(a, b):
    return f"{PROTOCOL}\nListing A: <image> {a['title'][:280]}\nListing B: <image> {b['title'][:280]}"


def record(rows, a, b, target):
    return {"messages": [{"role": "user", "content": pair_prompt(rows[a], rows[b])},
                         {"role": "assistant", "content": "yes" if target else "no"}],
            "images": [str(IMAGE_ROOT / rows[i]["image"]) for i in (a, b)]}


def dump(name, value):
    target = DATA / name
    stage = target.with_suffix(".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.replace(target)


def main():
    rows, ids, digest = load_data()
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    training = np.load(OUT / "llama-pair-train.npy")
    examples = []
    for left, right, target, _ in training:
        a, b = int(left), int(right)
        if rng.integers(2):
            a, b = b, a
        examples.append(record(rows, a, b, int(target)))
    dump("shopee_pair_train.json", examples)
    dump("dataset_info.json", {"shopee_pair_train": {
        "file_name": "shopee_pair_train.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant"}}})
    with np.load(OUT / "candidates.npz") as cached:
        if cached["benchmark"].item() != digest or not np.array_equal(cached["posting_ids"], ids):
            raise ValueError("Candidate archive does not match the benchmark split")
        chosen = {}
        for split in ("val", "test"):
            positions = np.sort(rng.choice(len(cached[f"{split}_query"]), QUERIES, replace=False))
            chosen[split] = {"queries": cached[f"{split}_query"][positions].tolist(),
                             "candidates": cached[f"{split}_ids"][positions, :TOP].tolist()}
    dump("scoring_subset.json", {"benchmark": digest, "seed": SEED, "splits": chosen})
    cfg = {
        "stage": "sft", "do_train": True, "finetuning_type": "lora",
        "lora_rank": 16, "lora_alpha": 32, "lora_target": "all", "lora_dropout": 0.05,
        "model_name_or_path": str(ROOT / "models" / INSTRUCT),
        "image_max_pixels": 32768, "image_min_pixels": 4096, "video_max_pixels": 16384,
        "template": "qwen3_vl_nothink", "enable_thinking": False, "flash_attn": "sdpa",
        "freeze_vision_tower": True, "freeze_multi_modal_projector": True,
        "quantization_bit": 4, "quantization_method": "bitsandbytes", "double_quantization": True,
        "dataset": "shopee_pair_train", "dataset_dir": str(ROOT / DATA),
        "cutoff_len": 384, "preprocessing_num_workers": 1, "dataloader_num_workers": 2,
        "output_dir": str(ROOT / OUT / "qwen3-vl-sft"),
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4, "fp16": True,
        "learning_rate": 0.00005, "num_train_epochs": 1, "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine", "seed": SEED,
        "logging_steps": 10, "save_steps": 100, "save_total_limit": 2, "report_to": "none",
    }
    # JSON is valid YAML and avoids a local runtime dependency on a YAML writer.
    (OUT / "llamafactory-sft.yaml").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print("LLAMA_DATA_READY", len(examples), QUERIES, TOP, flush=True)


if __name__ == "__main__":
    main()
