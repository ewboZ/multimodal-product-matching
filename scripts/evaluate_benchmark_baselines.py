"""Benchmark pretrained recall on the benchmark gallery in runs/retrieval/benchmark-pretrained."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from evaluate_e5_recall import encode as encode_e5
from evaluate_pretrained_recall import encode_images, encode_text
from recall_benchmark_extension import siglip_text

DATA = Path("data/raw/processed")
OUT = Path(os.environ.get("SHOPEE_BENCHMARK_RUN", "runs/retrieval/benchmark-pretrained"))
QWEN = "Qwen3-Embedding-0.6B"
E5 = "multilingual-e5-large-instruct"
SIGLIP = "siglip-so400m-patch14-384"
SIGLIP2 = "siglip2-so400m-patch14-384"
SIGLIP_TEXT = "siglip2-text"
SPLITS = {"train": (27539, 8811), "val": (3304, 1101), "test": (3407, 1102)}
MODELS = (QWEN, E5, SIGLIP_TEXT, SIGLIP2, SIGLIP)
IMAGE_SHARD_SIZE = 4800


def load_data():
    rows = []
    digest = hashlib.sha256()
    groups_seen = set()
    for split, (expected_rows, expected_groups) in SPLITS.items():
        raw = (DATA / f"{split}.jsonl").read_bytes()
        digest.update(raw)
        groups = [json.loads(line) for line in raw.splitlines() if line.strip()]
        group_ids = []
        start = len(rows)
        for group in groups:
            labels = {str(row["label_group"]) for row in group}
            if len(group) < 2 or len(labels) != 1:
                raise ValueError(f"Invalid same-product group in {split}")
            group_ids.append(labels.pop())
            rows.extend({**row, "title": row["title_processed"]} for row in group)
        if len(rows) - start != expected_rows or len(set(group_ids)) != expected_groups:
            raise ValueError(f"Unexpected split size in {split}")
        if len(group_ids) != len(set(group_ids)) or not groups_seen.isdisjoint(group_ids):
            raise ValueError(f"Duplicate same-product group in {split}")
        groups_seen.update(group_ids)
    ids = np.asarray([row["posting_id"] for row in rows])
    if np.unique(ids).size != ids.size:
        raise ValueError("Gallery contains duplicate posting IDs")
    return rows, ids, digest.hexdigest()


def image_vectors(name, rows, checksum, batch_size):
    unique_rows = {row["image"]: row for row in rows}
    names = list(unique_rows)
    shard_dir = OUT / f"{name}.image-shards"
    shard_dir.mkdir(exist_ok=True)
    arrays = []
    shards = []
    for offset in range(0, len(names), IMAGE_SHARD_SIZE):
        selected = names[offset:offset + IMAGE_SHARD_SIZE]
        shard = shard_dir / f"{offset:05d}.npz"
        if shard.is_file():
            with np.load(shard) as saved:
                if saved["checksum"].item() != checksum or saved["names"].tolist() != selected:
                    raise ValueError(f"{name}: image shard {offset} does not match the gallery")
                vectors = saved["vectors"]
        else:
            vectors = encode_images(Path("models") / name, [unique_rows[image] for image in selected], batch_size)
            staging = shard.with_suffix(".tmp.npz")
            np.savez(staging, vectors=vectors, names=selected, checksum=checksum)
            staging.replace(shard)
        arrays.append(vectors)
        shards.append(shard)
        print(f"{name}: saved {offset + len(selected)}/{len(names)} distinct images", flush=True)

    indices = {image: i for i, image in enumerate(names)}
    return np.concatenate(arrays)[[indices[row["image"]] for row in rows]], shards


def save_vectors(name, rows, ids, checksum, batch_size):
    path = OUT / f"{name}.npz"
    if path.is_file():
        load_vectors(name, ids, checksum)
        print(f"{name}: using saved vectors", flush=True)
        return

    start = time.perf_counter()
    titles = [row["title"] for row in rows]
    model = Path("models") / name
    shards = []
    if name == QWEN:
        query, gallery = encode_text(model, titles, batch_size or 64)
    elif name == E5:
        query, gallery = encode_e5(titles)
    elif name == SIGLIP_TEXT:
        query = gallery = siglip_text(rows)
    else:
        gallery, shards = image_vectors(name, rows, checksum, batch_size or 24)
        query = gallery
    vectors = {"gallery": gallery}
    if query is not gallery:
        vectors["query"] = query
    staging = path.with_suffix(".tmp.npz")
    np.savez(staging, **vectors, postings=ids, checksum=checksum)
    staging.replace(path)
    load_vectors(name, ids, checksum)
    for shard in shards:
        shard.unlink()
    if shards:
        shards[0].parent.rmdir()
    print(f"{name}: {gallery.shape}, {time.perf_counter() - start:.1f}s", flush=True)


def load_vectors(name, ids, checksum):
    with np.load(OUT / f"{name}.npz") as saved:
        if saved["checksum"].item() != checksum or not np.array_equal(saved["postings"], ids):
            raise ValueError(f"{name}: vector data and benchmark gallery differ")
        gallery = saved["gallery"]
        query = saved["query"] if "query" in saved else gallery
    for vectors in (gallery, query):
        if vectors.shape[0] != len(ids) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError(f"{name}: invalid vector count or normalization")
    return query, gallery


def evaluate(query, gallery, query_rows, groups, positives):
    index = faiss.IndexFlatIP(gallery.shape[1])
    index.add(np.ascontiguousarray(gallery, dtype=np.float32))
    all_ranks = []
    for start in range(0, len(query_rows), 128):
        part = query_rows[start:start + 128]
        _, ranks = index.search(np.ascontiguousarray(query[part], dtype=np.float32), 201)
        for row_index, rank in zip(part, ranks):
            all_ranks.append(rank[rank != row_index][:200])
    ranks = np.stack(all_ranks)
    if ranks.shape != (len(query_rows), 200) or (ranks < 0).any():
        raise ValueError("Expected 200 valid non-self candidates per query")
    found = groups[ranks] == groups[query_rows, None]
    total = positives[query_rows]
    metrics = {}
    for k in (10, 50, 200):
        hits = found[:, :k].sum(axis=1)
        metrics[f"recall@{k}"] = float(np.mean(hits / total))
        metrics[f"capped_normalized@{k}"] = float(np.mean(hits / np.minimum(k, total)))
    return metrics


def benchmark(rows, ids, checksum, threads):
    faiss.omp_set_num_threads(threads)
    labels = [str(row["label_group"]) for row in rows]
    _, groups, counts = np.unique(labels, return_inverse=True, return_counts=True)
    positives = counts[groups] - 1
    start = SPLITS["train"][0]
    query_rows = np.arange(start, start + SPLITS["val"][0])
    variants = [(model,) for model in MODELS]
    variants.extend([(QWEN, SIGLIP2), (E5, SIGLIP2), (SIGLIP_TEXT, SIGLIP2), (QWEN, SIGLIP)])
    results = {}
    for variant in variants:
        if not all((OUT / f"{name}.npz").is_file() for name in variant):
            continue
        query, gallery = load_vectors(variant[0], ids, checksum)
        if len(variant) == 2:
            extra_query, extra_gallery = load_vectors(variant[1], ids, checksum)
            # Concatenated unit vectors give the same ranking as equal-weight cosine fusion.
            query = np.concatenate((query, extra_query), axis=1)
            gallery = np.concatenate((gallery, extra_gallery), axis=1)
        label = " + ".join(variant)
        results[label] = evaluate(query, gallery, query_rows, groups, positives)
        print(label, results[label], flush=True)
    summary = {
        "benchmark_split_sha256": checksum, "query_split": "val", "query_count": len(query_rows),
        "gallery_count": len(ids), "results": results,
    }
    staging = OUT / "metrics.tmp.json"
    staging.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    staging.replace(OUT / "metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if any(name not in MODELS for name in args.models):
        parser.error(f"Models must be selected from {', '.join(MODELS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ids, checksum = load_data()
    if args.models and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to extract embeddings")
    for name in args.models:
        save_vectors(name, rows, ids, checksum, args.batch_size)
    benchmark(rows, ids, checksum, args.threads)


if __name__ == "__main__":
    main()
