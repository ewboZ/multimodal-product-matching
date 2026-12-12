"""Score the fixed Top-10 subset with the benchmark head, zero-shot VL models, and LoRA."""
import argparse
import fcntl
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluate_benchmark_baselines import load_data, load_vectors
from prepare_llamafactory_rerank import DATA, IMAGE_ROOT, INSTRUCT, PROTOCOL
from run_benchmark_rerank import (
    OUT, evaluate_probabilities, label_arrays, score_candidates, threshold_for,
)
from train_benchmark_arcface import write_json

VLM = ("qwen-instruct-zero", "qwen-instruct-lora", "qwen-vl-reranker-zero", "qwen-vl-reranker-lora")
RERANKER = "Qwen3-VL-Reranker-2B"
RANKING_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
                  'provided. Note that the answer can only be "yes" or "no".')
ADAPTERS = {VLM[1]: "qwen3-vl-sft", VLM[3]: "qwen3-vl-reranker-sft"}


@lru_cache(maxsize=512)
def load_image(name):
    with Image.open(IMAGE_ROOT / name) as image:
        image = image.convert("RGB")
        image.thumbnail((288, 288), Image.Resampling.LANCZOS)
        return image


def segment(text):
    return {"type": "text", "text": text}


def messages(a, b, ranking):
    image = {"type": "image"}
    if ranking:
        parts = [segment("<Instruct>: " + PROTOCOL), segment("<Query>:"), image, segment(a),
                 segment("\n<Document>:"), image, segment(b)]
        return [{"role": "system", "content": [segment(RANKING_SYSTEM)]}, {"role": "user", "content": parts}]
    parts = [segment(PROTOCOL + "\nListing A: "), image, segment(" " + a + "\nListing B: "),
             image, segment(" " + b)]
    return [{"role": "user", "content": parts}]


def paths(rows, query, candidates):
    return [(rows[left], rows[right]) for left, right in zip(np.repeat(query, candidates.shape[1]),
                                                            candidates.ravel())]


def distribution():
    rows, ids, digest = load_data()
    manifest = json.loads((DATA / "scoring_subset.json").read_bytes())
    if manifest["benchmark"] != digest:
        raise ValueError("LLaMA-Factory evaluation subset drifted")
    subsets = {split: (np.array(pair["queries"]), np.array(pair["candidates"]))
               for split, pair in manifest["splits"].items()}
    return rows, ids, digest, subsets


class FrozenImageFeatures:
    """Cache frozen Qwen3-VL image features for repeat scoring."""

    def __init__(self, model):
        self.encode = model.get_image_features
        self.features = {}
        self.names = []

    def __call__(self, pixel_values, image_grid_thw):
        grids = [tuple(grid) for grid in image_grid_thw.tolist()]
        if len(grids) != len(self.names):
            raise ValueError("Image names and visual inputs differ")
        keys = list(zip(self.names, grids))
        missing = {}
        for i, key in enumerate(keys):
            if key not in self.features:
                missing.setdefault(key, i)
        if missing:
            images = pixel_values.split([int(np.prod(grid)) for grid in grids])
            positions = list(missing.values())
            encoded, deepstack = self.encode(torch.cat([images[i] for i in positions]), image_grid_thw[positions])
            deepstack_by_image = [features.split([len(item) for item in encoded]) for features in deepstack]
            for i, key in enumerate(missing):
                self.features[key] = (encoded[i], tuple(features[i] for features in deepstack_by_image))
        components = [self.features[key] for key in keys]
        return tuple(item[0] for item in components), [
            torch.cat(items) for items in zip(*(item[1] for item in components))
        ]


@torch.inference_mode()
def score_model(name, rows, subsets, batch_size, *, cache_vision=False):
    ranking = name in (VLM[2], VLM[3])
    model_dir = Path("models") / (RERANKER if ranking else INSTRUCT)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": 32768}
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float16, local_files_only=True,
                                                        attn_implementation="sdpa").to("cuda")
    image_model = model.model
    if name in ADAPTERS:
        sys.path.append(str(OUT / "scoring-deps"))
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, OUT / ADAPTERS[name], is_trainable=False)
    model.eval()
    image_features = None
    if cache_vision:
        if not ranking:
            raise ValueError("The vision cache has only been checked for the multimodal reranker")
        image_features = FrozenImageFeatures(image_model)
        image_model.get_image_features = image_features
    yes, no = (processor.tokenizer.encode(label, add_special_tokens=False) for label in ("yes", "no"))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("Expected single-token binary answers")
    for split, (query, candidates) in subsets.items():
        target = OUT / f"{name}-{split}.npy"
        partial = OUT / f"{name}-{split}.partial.npy"
        if target.is_file():
            existing = np.load(target)
            if existing.shape != candidates.shape or not np.isfinite(existing).all():
                raise ValueError("Saved score shape is inconsistent with frozen subset")
            continue
        pairs = paths(rows, query, candidates)
        results = np.load(partial).tolist() if partial.is_file() else []
        for start in range(len(results), len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            texts = [processor.apply_chat_template(messages(a["title"][:280], b["title"][:280], ranking),
                                                   tokenize=False, add_generation_prompt=True)
                     for a, b in batch]
            names = [row["image"] for pair in batch for row in pair]
            images = [load_image(name) for name in names]
            if image_features is not None:
                image_features.names = names
            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            prob = (logits[:, yes[0]] - logits[:, no[0]]).sigmoid().cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError("Non-finite Qwen yes/no logit")
            results.extend(prob.tolist())
            if len(results) % 64 == 0 or len(results) == len(pairs):
                staging = partial.with_suffix(".tmp.npy")
                np.save(staging, results)
                staging.replace(partial)
                print(name, split, len(results), "/", len(pairs), flush=True)
        staging = target.with_suffix(".tmp.npy")
        np.save(staging, np.asarray(results).reshape(candidates.shape))
        staging.replace(target)
        partial.unlink(missing_ok=True)


def report(rows, ids, digest, subsets):
    labels, total = label_arrays(rows)
    local = json.loads((OUT / "discriminative.json").read_bytes())
    benchmark_name = max((name for name in local if name != "recall_score"),
                      key=lambda name: local[name]["val"]["group_f1"])
    chosen = torch.load(OUT / f"{benchmark_name}.pt", weights_only=True, map_location="cpu")
    if chosen["benchmark"] != digest:
        raise ValueError("Course pair head was trained on another corpus")
    device = torch.device("cpu")
    vectors = [torch.from_numpy(load_vectors(name, ids, digest)[1]).to(device) for name in chosen["encoders"]]
    dimension = sum(v.shape[1] * 2 for v in vectors)
    model = nn.Sequential(nn.Linear(dimension, 256), nn.LayerNorm(256), nn.GELU(),
                          nn.Dropout(0.1), nn.Linear(256, 1))
    model.load_state_dict(chosen["weights"])
    report = {}
    names = VLM if all((OUT / f"{VLM[3]}-{split}.npy").is_file() for split in subsets) else VLM[:3]
    with np.load(OUT / "candidates.npz") as archived:
        if archived["benchmark"].item() != digest or not np.array_equal(archived["posting_ids"], ids):
            raise ValueError("Saved candidates belong to a different corpus")
        for split, (query, ranks) in subsets.items():
            ix = np.searchsorted(archived[f"{split}_query"], query)
            if not np.array_equal(archived[f"{split}_ids"][ix, :ranks.shape[1]], ranks):
                raise ValueError("Archived candidate IDs differ from the frozen subset")
        for name in ("arcface-recall-score", benchmark_name, *names):
            scores = {}
            for split, (query, ranks) in subsets.items():
                if name == "arcface-recall-score":
                    ix = np.searchsorted(archived[f"{split}_query"], query)
                    scores[split] = archived[f"{split}_score"][ix, :ranks.shape[1]]
                elif name == benchmark_name:
                    scores[split] = score_candidates(model, vectors, query, ranks)
                else:
                    scores[split] = np.load(OUT / f"{name}-{split}.npy")
            threshold = threshold_for(scores["val"], *subsets["val"], labels, total)
            report[name] = {split: evaluate_probabilities(values, *subsets[split], labels, total, threshold)
                            for split, values in scores.items()}
    report = {"benchmark": digest, "common_candidate_depth": 10, "queries_per_split": 64,
              "threshold_selected_on": "val Group F1", "models": report}
    write_json(OUT / "comparison-top10.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*VLM, "report"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-vision", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, ids, digest, subsets = distribution()
    if args.stage == "report":
        report(rows, ids, digest, subsets)
    else:
        with (OUT / f"{args.stage}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if any(not (OUT / f"{args.stage}-{split}.npy").is_file() for split in subsets):
                score_model(args.stage, rows, subsets, args.batch_size, cache_vision=args.cache_vision)


if __name__ == "__main__":
    main()
