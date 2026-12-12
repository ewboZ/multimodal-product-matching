"""Measure Milvus Lite recall and warm client search latency on pinned Shopee datasets."""
import argparse
import csv
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import numpy as np
from pymilvus import DataType, MilvusClient

RETRIEVAL = Path("runs/retrieval")
OUTER = Path("data/raw/processed")
OUTER_SHA = "1e9a386aab13be02d37cd0d3df279c5ae90323ef429845d13e1a6e798e1e7de5"
V2_SHA = "dff09f6ad9912895ef9d0eae04e21d156946f8c5efbd2721d10b6e7bcf6d4378"
QWEN = "Qwen3-Embedding-0.6B"
IMAGE = "siglip2-so400m-patch14-384"
SIGLIP_TEXT = "siglip2-text"
SPLITS = {"train": (27539, 8811), "val": (3304, 1101), "test": (3407, 1102)}
BATCH_SIZE = 32
SINGLE_SAMPLE = 64
SEED = 1234


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_rows(scope):
    if scope == "v2":
        path = Path("data/processed/classification_split_v2_seed1234/val.csv")
        if digest(path) != V2_SHA:
            raise ValueError("Wrong classification v2 validation CSV")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 3152 or len({r["label_group"] for r in rows}) != 1078:
            raise ValueError("Wrong classification v2 validation size")
        return rows, {"val": np.arange(len(rows))}, V2_SHA

    scope_hash = sha256()
    rows, split_indices, used_groups = [], {}, set()
    for split, (count, group_count) in SPLITS.items():
        payload = (OUTER / f"{split}.jsonl").read_bytes()
        scope_hash.update(payload)
        groups = [json.loads(line) for line in payload.splitlines() if line.strip()]
        split_rows = [{**row, "title": row["title_processed"]} for group in groups for row in group]
        labels = {str(row["label_group"]) for row in split_rows}
        if len(split_rows) != count or len(groups) != group_count or len(labels) != group_count:
            raise ValueError(f"Wrong outer {split} size")
        if labels & used_groups:
            raise ValueError("Outer split group overlap")
        used_groups.update(labels)
        split_indices[split] = np.arange(len(rows), len(rows) + count)
        rows.extend(split_rows)
    if scope_hash.hexdigest() != OUTER_SHA:
        raise ValueError("Wrong outer split fingerprint")
    return rows, split_indices, OUTER_SHA


def read_vector(scope, model, ids, checksum):
    directory = "pretrained-val-v2" if scope == "v2" else "benchmark-pretrained"
    with np.load(RETRIEVAL / directory / f"{model}.npz") as data:
        if data["checksum"].item() != checksum:
            raise ValueError(f"Invalid {model} cache fingerprint")
        # v2 caches are bound to the exact CSV bytes. Outer caches also store row IDs.
        if scope == "outer" and not np.array_equal(data["postings"], ids):
            raise ValueError(f"Invalid {model} cache row order")
        gallery = data["gallery"]
        query = data["query"] if "query" in data else gallery
    for matrix in (query, gallery):
        if (matrix.ndim != 2 or len(matrix) != len(ids) or not np.isfinite(matrix).all()
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)):
            raise ValueError(f"Invalid {model} vectors")
    return query, gallery


def join(text, image):
    return np.ascontiguousarray(np.concatenate((text, image), axis=1) / np.float32(np.sqrt(2)))


def load_fused_vectors(scope, ids, checksum):
    img_query, img_gallery = read_vector(scope, IMAGE, ids, checksum)
    text_query, text_gallery = read_vector(scope, QWEN, ids, checksum)
    return join(text_query, img_query), join(text_gallery, img_gallery)


def arcface_vectors(query, gallery, checksum):
    import torch
    from torch import nn
    from torch.nn.functional import normalize

    torch.set_num_threads(1)
    checkpoint_path = RETRIEVAL / "benchmark-arcface" / QWEN / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    spec = checkpoint["fingerprint"]
    if spec["outer"] != checksum or spec["encoders"] != [QWEN, IMAGE]:
        raise ValueError("Wrong ArcFace checkpoint")
    for model, expected in spec["vector_sha256"].items():
        if digest(RETRIEVAL / "benchmark-pretrained" / f"{model}.npz") != expected:
            raise ValueError("ArcFace cached input hash mismatch")
    for split, expected in spec["ft2"].items():
        if digest(Path("data/raw/ft2") / f"{split}.csv") != expected:
            raise ValueError("ArcFace training split fingerprint mismatch")
    dimension = gallery.shape[1]
    layer = nn.Sequential(nn.Linear(dimension, 256), nn.GELU(), nn.Linear(256, dimension)).eval()
    layer.load_state_dict({key.removeprefix("layer."): value for key, value in checkpoint["head"].items()})

    @torch.inference_mode()
    def transform(vectors):
        batches = []
        for part in torch.from_numpy(vectors).split(2048):
            base = normalize(part, dim=1)
            batches.append(normalize(base + layer(base), dim=1).numpy())
        return np.concatenate(batches)

    return transform(query), transform(gallery), digest(checkpoint_path)


def export_outer_arcface(vectors_dir, ids, checksum):
    query, gallery = load_fused_vectors("outer", ids, checksum)
    query, gallery, checkpoint = arcface_vectors(query, gallery, checksum)
    np.save(vectors_dir / "query.npy", query)
    np.save(vectors_dir / "gallery.npy", gallery)
    (vectors_dir / "checkpoint.sha256").write_text(checkpoint, encoding="ascii")


def clean_test_indices(rows, test):
    with Path("data/manifests/raw_image_audit.csv").open(newline="", encoding="utf-8") as stream:
        images = {row["image"]: row["sha256"] for row in csv.DictReader(stream)}

    def keys(row):
        title = unicodedata.normalize("NFKC", row["title"]).casefold()
        return images[row["image"]], " ".join(re.findall(r"[^\W_]+", title))

    with Path("data/raw/ft2/train.csv").open(encoding="utf-8") as stream:
        training_ids = {json.loads(line)["posting_id"] for line in stream if line.strip()}
    train_rows = [row for row in rows[:SPLITS["train"][0]] if row["posting_id"] in training_ids]
    if len(train_rows) != len(training_ids) or len(training_ids) != 23409:
        raise ValueError("Wrong ft2 train mapping")
    train_images, train_titles = map(set, zip(*(keys(row) for row in train_rows)))
    eligible = [index for index in test if keys(rows[index])[0] not in train_images
                and keys(rows[index])[1] not in train_titles]
    if len(eligible) != 3389:
        raise ValueError("Unexpected clean test size")
    return np.asarray(eligible)


def build(client, name, vectors, ids, *, index_type="FLAT", build_params=None):
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("posting_id", DataType.VARCHAR, max_length=64)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=vectors.shape[1])
    client.create_collection(name, schema=schema)
    for offset in range(0, len(vectors), 256):
        part = vectors[offset:offset + 256]
        client.insert(name, [{"id": offset + i, "posting_id": str(ids[offset + i]), "embedding": vector}
                             for i, vector in enumerate(part.tolist())])
    client.flush(name)
    params = client.prepare_index_params()
    # PyMilvus 3.0.4 flattens one layer. Lite 3.2.2 reads build options
    # from the remaining "params" field in the CreateIndex request.
    options = {"params": build_params} if build_params else {}
    params.add_index(field_name="embedding", index_type=index_type, metric_type="IP", params=options)
    start = perf_counter()
    client.create_index(name, index_params=params)
    client.load_collection(name)
    build_s = perf_counter() - start
    if int(client.get_collection_stats(name)["row_count"]) != len(ids):
        raise ValueError("Milvus collection row count mismatch")
    samples = [0, len(ids) // 2, len(ids) - 1]
    recovered = client.get(name, ids=samples, output_fields=["posting_id"])
    if {row["id"]: row["posting_id"] for row in recovered} != {i: str(ids[i]) for i in samples}:
        raise ValueError("Milvus posting ID mismatch")
    index = client.describe_index(name, "embedding")
    if index["index_type"] != index_type or index["metric_type"] != "IP":
        raise ValueError(f"Expected Milvus {index_type} + IP")
    if index["indexed_rows"] != len(ids) or index["pending_index_rows"] != 0:
        raise ValueError("Milvus index did not cover the entire collection")
    if index.get("params", {}) != (build_params or {}):
        raise ValueError(f"Unexpected Milvus build parameters: {index}")
    return build_s, index


def measure(client, name, query, indices, top_k, *, time_single=True, search_params=None):
    def search(part):
        return client.search(name, anns_field="embedding", data=query[part].tolist(),
                             limit=top_k + 1, search_params={"metric_type": "IP", "params": search_params or {}})

    stats = {}
    if time_single:
        for index in indices[:8]:
            search(np.asarray([index]))
        sample = np.random.default_rng(SEED).choice(indices, min(SINGLE_SAMPLE, len(indices)), replace=False)
        times = []
        for _ in range(3):
            for index in sample:
                start = perf_counter()
                search(np.asarray([index]))
                times.append((perf_counter() - start) * 1000)
        stats.update(single_query_ms_p50=float(np.median(times)),
                     single_query_ms_p95=float(np.percentile(times, 95)), single_calls=len(times))
    search(indices[:BATCH_SIZE])

    result = []
    start = perf_counter()
    for offset in range(0, len(indices), BATCH_SIZE):
        part = indices[offset:offset + BATCH_SIZE]
        hits = search(part)
        if len(hits) != len(part):
            raise ValueError("Milvus query shape mismatch")
        for source, ranked in zip(part, hits):
            row = [hit["id"] for hit in ranked if hit["id"] != source][:top_k]
            if len(row) != top_k or len(set(row)) != top_k:
                raise ValueError("Unexpected number of distinct non-self neighbors")
            result.append(row)
    stats["batch_ms_per_query"] = (perf_counter() - start) * 1000 / len(indices)
    return np.asarray(result), stats


def recall(ranks, indices, groups, positives, ks):
    match = groups[ranks] == groups[indices, None]
    return {f"recall@{k}": float((match[:, :k].sum(axis=1) / positives[indices]).mean()) for k in ks}


def benchmark_indexes(client, database, scope, query, gallery, ids, slices, groups, positives, clean):
    configurations = (
        ("FLAT", {}, ({},)),
        ("HNSW", {"M": 32, "efConstruction": 200}, ({"ef": 64}, {"ef": 128})),
        ("IVF_FLAT", {"nlist": 64}, ({"nprobe": 8}, {"nprobe": 16})),
    )
    results, flat_ranks = {}, {}
    for index_type, build_params, settings in configurations:
        name = f"index_{index_type.lower()}"
        print(f"Building {name}", flush=True)
        seconds, spec = build(client, name, gallery, ids, index_type=index_type, build_params=build_params)
        partition = database / "collections" / name / "partitions" / "_default"
        segments = {path.stem for path in (partition / "data").glob("*.parquet")}
        suffix = f".embedding.{index_type.lower()}.idx"
        indexed = {path.name.removesuffix(suffix) for path in (partition / "indexes").glob(f"*{suffix}")}
        if not segments or segments != indexed:
            raise ValueError(f"Missing Milvus {index_type} segment indexes")
        for search_params in settings:
            setting = "_".join(f"{key}{value}" for key, value in search_params.items())
            label = f"{index_type}_{setting}" if setting else index_type
            result = {"build_and_load_s": seconds, "index": spec, "build_params": build_params,
                      "search_params": search_params, "indexed_segments": len(indexed)}
            for split in ("val",) if scope == "v2" else ("val", "test"):
                part = slices[split]
                ranks, times = measure(client, name, query, part, 50, search_params=search_params)
                if index_type == "FLAT":
                    flat_ranks[split] = ranks
                shared = (ranks[:, :, None] == flat_ranks[split][:, None, :]).any(axis=2)
                result[split] = {"queries": len(part), "flat_top50_overlap": float(shared.mean()),
                                 **recall(ranks, part, groups, positives, (10, 50)), **times}
                if split == "test":
                    mask = np.isin(part, clean)
                    result["test_overlap_filtered"] = {"queries": len(clean),
                                                       **recall(ranks[mask], clean, groups, positives, (10, 50))}
                print(label, split, result[split], flush=True)
            results[label] = result
        client.drop_collection(name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("v2", "outer"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", default="runs/retrieval", type=Path)
    parser.add_argument("--compare-indexes", action="store_true")
    args = parser.parse_args()
    rows, slices, checksum = load_rows(args.scope)
    ids = np.asarray([r["posting_id"] for r in rows])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated posting ID")
    _, groups, counts = np.unique([str(r["label_group"]) for r in rows], return_inverse=True, return_counts=True)
    positives = counts[groups] - 1
    if not (positives > 0).all():
        raise ValueError("Unexpected singleton groups")
    print(f"Verified {args.scope}: {len(ids)} listings, SHA-256={checksum}", flush=True)
    metadata = {"scope": args.scope, "split_sha256": checksum, "gallery": len(ids),
                "pymilvus": version("pymilvus"), "milvus_lite": version("milvus-lite"),
                "platform": platform.platform(), "batch_size": BATCH_SIZE, "metric_type": "IP",
                "category_filter": False, "exclude_self": True, "results": {}}
    with TemporaryDirectory(prefix="milvus-recall-", dir=args.scratch) as directory:
        directory = Path(directory)
        if args.compare_indexes and args.scope == "outer":
            # PyTorch and FAISS wheels can carry different OpenMP runtimes.
            # Replay the fusion head before starting the timed Milvus process.
            worker = get_context("spawn").Process(target=export_outer_arcface, args=(directory, ids, checksum))
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"ArcFace vector replay failed: exit {worker.exitcode}")
            query = np.load(directory / "query.npy", mmap_mode="r")
            gallery = np.load(directory / "gallery.npy", mmap_mode="r")
            metadata["arcface_checkpoint_sha256"] = (directory / "checkpoint.sha256").read_text(encoding="ascii")
        else:
            query, gallery = load_fused_vectors(args.scope, ids, checksum)
        database = directory / "benchmark.db"
        client = MilvusClient(str(database))
        try:
            if args.compare_indexes:
                clean = None
                metadata["faiss_cpu"] = version("faiss-cpu")
                metadata["embeddings"] = "Qwen3 + SigLIP 2 equal weight"
                if args.scope == "outer":
                    metadata["embeddings"] = "Qwen3 + SigLIP 2 ArcFace"
                    clean = clean_test_indices(rows, slices["test"])
                metadata["results"] = benchmark_indexes(
                    client, database, args.scope, query, gallery, ids, slices, groups, positives, clean)
            elif args.scope == "v2":
                validation = slices["val"]
                seconds, spec = build(client, "v2", gallery, ids)
                print("v2 index ready", flush=True)
                ranks, times = measure(client, "v2", query, validation, 50)
                result = {**recall(ranks, validation, groups, positives, (10, 50)), **times,
                          "build_and_load_s": seconds, "index": spec}
                metadata["results"]["FLAT"] = result
                print("FLAT", result, flush=True)
            else:
                clean = clean_test_indices(rows, slices["test"])
                clean_mask = np.isin(slices["test"], clean)
                for name in ("equal_weight", "arcface"):
                    if name == "arcface":
                        query, gallery, checkpoint = arcface_vectors(query, gallery, checksum)
                        metadata["arcface_checkpoint_sha256"] = checkpoint
                    print(f"Building {name}", flush=True)
                    seconds, spec = build(client, name, gallery, ids)
                    print(f"{name} index ready", flush=True)
                    result = {"build_and_load_s": seconds, "index": spec}
                    for split in ("val", "test"):
                        part = slices[split]
                        ranks, times = measure(client, name, query, part, 50, time_single=split == "test")
                        result[split] = {"queries": len(part),
                                         **recall(ranks, part, groups, positives, (10, 50)), **times}
                        print(name, split, result[split], flush=True)
                        if split == "test":
                            result["test_overlap_filtered"] = {"queries": len(clean),
                                                               **recall(ranks[clean_mask], clean, groups, positives, (10, 50))}
                    metadata["results"][name] = result
                    print(name, result, flush=True)
        finally:
            client.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix(".tmp")
    stage.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(args.output)


if __name__ == "__main__":
    main()
