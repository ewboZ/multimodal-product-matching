"""Extend validation recall experiments with SigLIP 2 text, FAISS, and frozen ArcFace training."""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from evaluate_pretrained_recall import ROOT, alternate, encode_images, encode_text, load_rows, rank, summarize

BASELINE = Path("runs/retrieval/pretrained-val-v2")
SIGLIP = "siglip2-so400m-patch14-384"
QWEN = "Qwen3-Embedding-0.6B"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validation_vectors(name, digest):
    with np.load(BASELINE / f"{name}.npz") as data:
        if str(data["checksum"]) != digest:
            raise ValueError(f"Wrong validation split for {name}")
        return data["query"], data["gallery"]


def labels(rows):
    groups = np.array([row["label_group"] for row in rows])
    counts = Counter(groups)
    sizes = np.array([counts[group] - 1 for group in groups])
    return groups, sizes


@torch.inference_mode()
def siglip_text(rows):
    checkpoint = Path("models") / SIGLIP
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.float16, local_files_only=True).eval().to("cuda")
    vectors = []
    for offset in range(0, len(rows), 64):
        titles = [row["title"].lower() for row in rows[offset:offset + 64]]
        inputs = tokenizer(titles, padding="max_length", truncation=True, max_length=64,
                           return_tensors="pt").to("cuda")
        features = model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        vectors.append(F.normalize(features.float()).cpu().numpy())
    result = np.concatenate(vectors)
    if not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4):
        raise ValueError("SigLIP 2 title embeddings failed normalization.")
    return result


def compare_siglip(out):
    rows, digest = load_rows()
    groups, total = labels(rows)
    titles = siglip_text(rows)
    np.savez(out / "siglip2-title.npz", query=titles, gallery=titles, checksum=digest)
    image, _ = validation_vectors(SIGLIP, digest)
    qwen_query, qwen_gallery = validation_vectors(QWEN, digest)
    text_rank = rank(titles @ titles.T)
    image_scores = image @ image.T
    results = {
        "SigLIP 2 文本": summarize(text_rank, groups, total),
        "SigLIP 2 图文交替合并": summarize(alternate(text_rank, rank(image_scores)), groups, total),
        "SigLIP 2 图文等权": summarize(rank((titles @ titles.T + image_scores) / 2), groups, total),
        "Qwen3 + SigLIP 2 等权": summarize(rank((qwen_query @ qwen_gallery.T + image_scores) / 2), groups, total),
    }
    write_json(out / "siglip2-text-metrics.json", results)
    print(results, flush=True)


def concat(text, image):
    return np.ascontiguousarray(np.concatenate([text, image], axis=1) / np.float32(np.sqrt(2)))


def remove_self(indices):
    result = np.full((len(indices), 50), -1, dtype=np.int64)
    for i, row in enumerate(indices):
        valid = row[(row >= 0) & (row != i)][:50]
        result[i, :len(valid)] = valid
    return result


def measure_index(index, query):
    index.search(query[:128], 51)
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        _, nearest = index.search(query, 51)
        timings.append((time.perf_counter() - started) * 1000 / len(query))
    return remove_self(nearest), float(np.median(timings))


def evaluate_ann(out):
    import faiss
    faiss.omp_set_num_threads(1)
    rows, digest = load_rows()
    groups, total = labels(rows)
    text_q, text_g = validation_vectors(QWEN, digest)
    images, _ = validation_vectors(SIGLIP, digest)
    query, gallery = concat(text_q, images), concat(text_g, images)
    dimension = gallery.shape[1]

    def create(index, fit=False):
        start = time.perf_counter()
        if fit:
            index.train(gallery)
        index.add(gallery)
        return index, time.perf_counter() - start

    flat, flat_time = create(faiss.IndexFlatIP(dimension))
    hnsw, hnsw_time = create(faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT))
    ivf, ivf_time = create(faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, 64,
                                             faiss.METRIC_INNER_PRODUCT), fit=True)
    reference, elapsed = measure_index(flat, query)
    results = {"FlatIP": {**summarize(reference, groups, total), "recall_vs_flat@50": 1.0,
                          "ms_per_query": elapsed, "build_seconds": flat_time}}
    for name, index, field, probes, build in (
        ("HNSW M=32", hnsw, "efSearch", (64, 128), hnsw_time),
        ("IVFFlat nlist=64", ivf, "nprobe", (8, 16), ivf_time),
    ):
        for probe in probes:
            setattr(index.hnsw if field == "efSearch" else index, field, probe)
            ids, elapsed = measure_index(index, query)
            overlap = np.mean([len(set(a) & set(b)) / 50 for a, b in zip(reference, ids)])
            results[f"{name}, {field}={probe}"] = {
                **summarize(ids, groups, total), "recall_vs_flat@50": float(overlap),
                "ms_per_query": elapsed, "build_seconds": build,
            }
    write_json(out / "faiss-metrics.json", {"threads": 1, "gallery_size": len(gallery), "results": results})
    print(results, flush=True)


def training_sample(rows, max_groups):
    path = ROOT / "train.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    split = json.loads((ROOT / "split_metadata.json").read_text(encoding="utf-8"))
    if digest != split["splits"]["train"]["sha256"]:
        raise ValueError("Wrong training split")
    by_group = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_group[row["label_group"]].append(row)
    rng = random.Random(1234)
    eligible = sorted(g for g, postings in by_group.items() if len(postings) >= 2)
    groups = rng.sample(eligible, min(max_groups, len(eligible)))
    if set(groups) & {row["label_group"] for row in rows}:
        raise ValueError("Training groups overlap with validation groups")
    return [row for g in groups for row in rng.sample(by_group[g], min(3, len(by_group[g])))], groups


class FusionHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(dimension, 256), nn.GELU(), nn.Linear(256, dimension))
        nn.init.zeros_(self.layer[-1].weight)
        nn.init.zeros_(self.layer[-1].bias)

    def forward(self, data):
        return F.normalize(data + self.layer(data), dim=1)


def train_arcface(out, max_groups):
    rows, digest = load_rows()
    groups, total = labels(rows)
    training, train_groups = training_sample(rows, max_groups)
    classes = {group: i for i, group in enumerate(train_groups)}
    sample_ids = [r["posting_id"] for r in training]
    cache = out / "arcface-train-features.npz"
    if not cache.is_file():
        q, g = encode_text(Path("models") / QWEN, [r["title"] for r in training], 64)
        image = encode_images(Path("models") / SIGLIP, training, 16)
        stage = cache.with_suffix(".tmp.npz")
        np.savez(stage, query=concat(q, image), gallery=concat(g, image), postings=sample_ids)
        stage.replace(cache)
    with np.load(cache) as cached:
        if cached["postings"].tolist() != sample_ids:
            raise ValueError("Feature cache differs from the sampled training postings")
        features = np.concatenate([cached["query"], cached["gallery"]])
    targets = [classes[row["label_group"]] for row in training] * 2
    x = torch.from_numpy(features).to("cuda")
    y = torch.tensor(targets, device="cuda")
    q, g = validation_vectors(QWEN, digest)
    images, _ = validation_vectors(SIGLIP, digest)
    query = torch.from_numpy(concat(q, images)).to("cuda")
    gallery = torch.from_numpy(concat(g, images)).to("cuda")
    torch.manual_seed(1234)
    head = FusionHead(x.shape[1]).to("cuda")
    proxies = nn.Parameter(F.normalize(torch.randn(len(classes), x.shape[1], device="cuda"), dim=1))
    optimizer = torch.optim.AdamW([*head.parameters(), proxies], lr=1e-3)
    records = []
    best = None
    margin = math.radians(15.0)
    boundary = math.cos(math.pi - margin)
    offset = math.sin(math.pi - margin) * margin

    for epoch in range(1, 7):
        head.train()
        losses = []
        for indices in torch.randperm(len(y), device="cuda").split(128):
            target = y[indices]
            embedding = head(x[indices])
            cosine = (embedding @ F.normalize(proxies).T).clamp(-1 + 1e-6, 1 - 1e-6)
            correct = cosine.gather(1, target[:, None])
            shifted = torch.cos(torch.acos(correct) + margin)
            shifted = torch.where(correct > boundary, shifted, correct - offset)
            logits = cosine.scatter(1, target[:, None], shifted)
            loss = F.cross_entropy(logits * 32, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        head.eval()
        with torch.inference_mode():
            scores = (head(query) @ head(gallery).T).cpu().numpy()
        result = {"epoch": epoch, "loss": torch.stack(losses).mean().item(),
                  **summarize(rank(scores), groups, total)}
        if not np.isfinite(list(result.values())).all():
            raise ValueError("Non-finite ArcFace training result")
        records.append(result)
        if best is None or result["recall@50"] > best["recall@50"]:
            best = result
            torch.save(head.state_dict(), out / "arcface-pilot-fusion.pt")
        print(result, flush=True)

    write_json(out / "arcface-metrics.json", {
        "train_groups": len(train_groups), "train_postings": len(training),
        "seed": 1234, "epochs": records, "best": best,
        "baseline": summarize(rank((query @ gallery.T).cpu().numpy()), groups, total),
        "margin_degrees": 15, "scale": 32, "learning_rate": 1e-3, "batch_size": 128,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("siglip-text", "faiss", "arcface"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-groups", type=int, default=512)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "siglip-text":
        compare_siglip(args.out)
    elif args.phase == "faiss":
        evaluate_ann(args.out)
    else:
        train_arcface(args.out, args.train_groups)


if __name__ == "__main__":
    main()
