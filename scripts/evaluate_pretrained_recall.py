"""Evaluate pretrained text and image encoders on the fixed v2 validation gallery."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path("data/processed/classification_split_v2_seed1234")
IMAGE_ROOT = Path("data/raw/train_images")
CATEGORY_MODEL = Path("runs/title-classification/optuna-mmbert-v2/trial-01/model")
TEXT_MODELS = ("Qwen3-Embedding-0.6B", "harrier-oss-v1-270m")
IMAGE_MODELS = ("siglip-so400m-patch14-384", "siglip2-so400m-patch14-384")
TASK = "Given an Indonesian e-commerce product title, retrieve listings of the exact same product, matching the brand, model and specifications."


def load_rows():
    path = ROOT / "val.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    split = json.loads((ROOT / "split_metadata.json").read_text(encoding="utf-8"))
    if digest != split["splits"]["val"]["sha256"]:
        raise ValueError("Validation split checksum does not match saved metadata.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({row["posting_id"] for row in rows}) != len(rows):
        raise ValueError("Posting IDs must be unique.")
    return rows, digest


@torch.inference_mode()
def encode_text(model_path, titles, batch_size):
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
    dtype = torch.float32 if model_path.name.startswith("harrier") else torch.float16
    model = AutoModel.from_pretrained(
        model_path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True,
    ).to("cuda").eval()

    def batches(texts):
        vectors = []
        for offset in range(0, len(texts), batch_size):
            items = tokenizer(texts[offset:offset + batch_size], padding=True,
                              truncation=True, max_length=128, return_tensors="pt").to("cuda")
            # Left padding makes the last position the final non-padding token.
            hidden = model(**items, use_cache=False).last_hidden_state[:, -1]
            vectors.append(normalize(hidden.float()).cpu().numpy())
        return np.concatenate(vectors)

    return batches([f"Instruct: {TASK}\nQuery: {title}" for title in titles]), batches(titles)


@torch.inference_mode()
def encode_images(model_path, rows, batch_size):
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    names = list(dict.fromkeys(row["image"] for row in rows))
    vectors = []
    for offset in range(0, len(names), batch_size):
        images = []
        for name in names[offset:offset + batch_size]:
            with Image.open(IMAGE_ROOT / name) as handle:
                images.append(ImageOps.exif_transpose(handle).convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to("cuda")
        for key, value in inputs.items():
            if value.is_floating_point():
                inputs[key] = value.half()
        features = model.get_image_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        vectors.append(normalize(features.float()).cpu().numpy())
        if offset % (batch_size * 25) == 0:
            print(model_path.name, offset, "/", len(names), flush=True)
    vectors = np.concatenate(vectors)
    indices = {name: i for i, name in enumerate(names)}
    return vectors[[indices[row["image"]] for row in rows]]


@torch.inference_mode()
def predict_categories(titles, batch_size):
    tokenizer = AutoTokenizer.from_pretrained(CATEGORY_MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        CATEGORY_MODEL, torch_dtype=torch.float16, attn_implementation="sdpa",
        reference_compile=False, local_files_only=True,
    ).to("cuda").eval()
    predictions = []
    for offset in range(0, len(titles), batch_size):
        items = tokenizer(titles[offset:offset + batch_size], padding=True,
                          truncation=True, max_length=64, return_tensors="pt").to("cuda")
        predictions.append(model(**items).logits.float().argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def rank(scores, keep=None, limit=100):
    if keep is not None:
        scores = np.where(keep, scores, -np.inf)
    else:
        scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    # Validation is small enough for an exact, deterministic ranking.
    result = np.argsort(-scores, axis=1, kind="stable")[:, :limit]
    picked = np.take_along_axis(scores, result, axis=1)
    return np.where(np.isfinite(picked), result, -1)


def alternate(left, right, limit=50):
    result = np.full((len(left), limit), -1, dtype=np.int32)
    for i, (text_rank, image_rank) in enumerate(zip(left, right)):
        seen = set()
        for pair in zip(text_rank, image_rank):
            for item in pair:
                if item >= 0 and item not in seen:
                    result[i, len(seen)] = item
                    seen.add(item)
                    if len(seen) == limit:
                        break
            if len(seen) == limit:
                break
    return result


def summarize(ranks, groups, total):
    eligible = total > 0
    found = (ranks >= 0) & (groups[np.maximum(ranks, 0)] == groups[:, None])
    return {f"recall@{k}": float((found[:, :k].sum(axis=1)[eligible] / total[eligible]).mean())
            for k in (10, 50)}


def score_matrix(query, gallery):
    if not np.isfinite(query).all() or not np.isfinite(gallery).all():
        raise ValueError("Non-finite embedding.")
    return query @ gallery.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("text", "image", "compare"))
    parser.add_argument("--model")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    rows, checksum = load_rows()
    args.out.mkdir(parents=True, exist_ok=True)
    titles = [row["title"] for row in rows]

    if args.phase in ("text", "image"):
        candidates = TEXT_MODELS if args.phase == "text" else IMAGE_MODELS
        if args.model not in candidates:
            parser.error(f"--model must be one of {candidates}")
        started = time.perf_counter()
        if args.phase == "text":
            query, gallery = encode_text(Path("models") / args.model, titles, args.batch_size or 64)
        else:
            query = gallery = encode_images(Path("models") / args.model, rows, args.batch_size or 16)
        for vectors in (query, gallery):
            if not np.isfinite(vectors).all():
                raise ValueError(f"{args.model}: non-finite embeddings.")
            if len(vectors) != len(rows) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError("Wrong embedding count or normalization.")
        stage = args.out / f"{args.model}.tmp.npz"
        np.savez(stage, query=query, gallery=gallery, checksum=checksum, seconds=time.perf_counter() - started)
        stage.replace(args.out / f"{args.model}.npz")
        print(f"{args.model}: {gallery.shape}", flush=True)
        return

    predictions = predict_categories(titles, args.batch_size or 64)
    group_names = [row["label_group"] for row in rows]
    groups = np.array(group_names)
    counts = Counter(group_names)
    total = np.array([counts[g] - 1 for g in group_names])
    keep = predictions[:, None] == predictions
    mask_counts = keep.sum(axis=1) - 1
    surviving_positives = (keep & (groups[:, None] == groups)).sum(axis=1) - 1
    rows_with_peers = total > 0
    max_recall = float((surviving_positives[rows_with_peers] / total[rows_with_peers]).mean())

    metrics = {}
    score_by_model = {}
    rankings = {}

    def add(label, full, filtered):
        rankings[label] = full
        metrics[label] = {"full": summarize(full, groups, total), "same_category": summarize(filtered, groups, total)}

    for name in TEXT_MODELS + IMAGE_MODELS:
        with np.load(args.out / f"{name}.npz") as data:
            if str(data["checksum"]) != checksum:
                raise ValueError(f"Embedding row order mismatch: {name}")
            scores = score_matrix(data["query"], data["gallery"])
            score_by_model[name] = scores
            add(name, rank(scores), rank(scores, keep))
            metrics[name]["embedding_seconds"] = float(data["seconds"])

    def best(names):
        return max(names, key=lambda name: (metrics[name]["full"]["recall@50"], metrics[name]["full"]["recall@10"]))

    for text_model in TEXT_MODELS:
        for image_model in IMAGE_MODELS:
            text_scores, image_scores = score_by_model[text_model], score_by_model[image_model]
            suffix = f" ({text_model} + {image_model})"
            mixed = (text_scores + image_scores) * 0.5
            add("50/50特征融合" + suffix, rank(mixed), rank(mixed, keep))
            add("文本图片交替合并" + suffix,
                alternate(rankings[text_model], rankings[image_model]),
                alternate(rank(text_scores, keep), rank(image_scores, keep)))
    selected = best(metrics)
    summary = {
        "split_sha256": checksum, "gallery_size": len(rows), "eligible_queries": int(rows_with_peers.sum()),
        "group_count": len(counts), "max_recall_with_category_filter": max_recall,
        "category_filter_mean_candidates": float(mask_counts.mean()),
        "category_filter_median_candidates": float(np.median(mask_counts)),
        "queries_without_any_same_category_peer": int((rows_with_peers & (surviving_positives == 0)).sum()),
        "selection_rule": "Highest full-gallery Recall@50, breaking ties by Recall@10.",
        "best_text": best(TEXT_MODELS), "best_image": best(IMAGE_MODELS), "selected": selected, "metrics": metrics,
        "text_query_instruction": TASK, "classifier": str(CATEGORY_MODEL),
    }
    with (args.out / "selected_top50.jsonl").open("w", encoding="utf-8") as handle:
        for i, ranked in enumerate(rankings[selected][:, :50]):
            row = {"posting_id": rows[i]["posting_id"], "candidates": [rows[j]["posting_id"] for j in ranked if j >= 0]}
            handle.write(json.dumps(row) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
