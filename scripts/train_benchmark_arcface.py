"""Train frozen-encoder ArcFace heads on ft2 and evaluate on the benchmark gallery."""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import faiss
import numpy as np
import torch
from pytorch_metric_learning.losses import ArcFaceLoss
from torch.nn.functional import normalize

from evaluate_benchmark_baselines import (
    E5, OUT, QWEN, SIGLIP, SIGLIP2, SIGLIP_TEXT, SPLITS, evaluate, load_data, load_vectors,
)
from recall_benchmark_extension import FusionHead

FT = Path("data/raw/ft2")
RESULTS = Path("runs/retrieval/benchmark-arcface")
TEXT_MODELS = (QWEN, SIGLIP_TEXT)
VARIANTS = ((QWEN,), (E5,), (SIGLIP_TEXT,), (SIGLIP2,), (SIGLIP,),
            (QWEN, SIGLIP2), (E5, SIGLIP2), (SIGLIP_TEXT, SIGLIP2), (QWEN, SIGLIP))
SETTINGS = {"seed": 1234, "epochs": 6, "batch_size": 128, "learning_rate": 0.001,
            "margin_degrees": 15, "scale": 32}


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def save_checkpoint(path, state):
    staging = path.with_suffix(".tmp")
    torch.save(state, staging)
    staging.replace(path)


def read_ft2(rows):
    by_id = {str(row["posting_id"]): i for i, row in enumerate(rows)}
    result = []
    hashes = {}
    for split, expected_rows, expected_groups in (("train", 23409, 8811), ("val", 13407, 3040)):
        path = FT / f"{split}.csv"
        payload = path.read_bytes()
        hashes[split] = hashlib.sha256(payload).hexdigest()
        indices = []
        groups = set()
        for line in payload.splitlines():
            row = json.loads(line)
            index = by_id[str(row["posting_id"])]
            original = rows[index]
            if index >= SPLITS["train"][0] or str(row["label_group"]) != str(original["label_group"]):
                raise ValueError(f"{split}: ft2 entry does not match the outer train split")
            if row["image"] != original["image"] or row["title_processed"] != original["title"]:
                raise ValueError(f"{split}: ft2 text or image does not match the benchmark vector input")
            indices.append(index)
            groups.add(str(row["label_group"]))
        if (len(indices) != expected_rows or len(set(indices)) != expected_rows
                or len(groups) != expected_groups):
            raise ValueError(f"Unexpected ft2 {split} size")
        result.append(np.asarray(indices))
    overlap = np.intersect1d(*result).size
    if overlap != 9277:
        raise ValueError(f"Unexpected ft2 posting overlap: {overlap}")
    return result[0], result[1], hashes, int(overlap)


def group_codes(labels):
    _, groups, counts = np.unique(labels, return_counts=True, return_inverse=True)
    return groups, counts[groups] - 1


def query_indices(split):
    start = SPLITS["train"][0]
    if split == "test":
        start += SPLITS["val"][0]
    return np.arange(start, start + SPLITS[split][0])


def filter_shared_queries(rows, train, queries):
    with Path("data/manifests/raw_image_audit.csv").open(newline="", encoding="utf-8") as source:
        image_hashes = {row["image"]: row["sha256"] for row in csv.DictReader(source)}

    def keys(index):
        row = rows[index]
        title = unicodedata.normalize("NFKC", row["title"]).casefold()
        return image_hashes[row["image"]], " ".join(re.findall(r"[^\W_]+", title))

    train_images, train_titles = map(set, zip(*(keys(index) for index in train)))
    shared_images = set()
    shared_titles = set()
    kept = []
    for index in queries:
        image, title = keys(index)
        image_overlap = image in train_images
        title_overlap = bool(title) and title in train_titles
        if image_overlap:
            shared_images.add(image)
        if title_overlap:
            shared_titles.add(title)
        if not (image_overlap or title_overlap):
            kept.append(index)
    return np.asarray(kept), {"queries": len(queries), "excluded_queries": len(queries) - len(kept),
                              "shared_image_sha256": len(shared_images), "shared_titles": len(shared_titles)}


def fusion_vectors(text, image, ids, digest):
    query, gallery = load_vectors(text, ids, digest)
    image_query, image_gallery = load_vectors(image, ids, digest)
    gallery_fused = np.concatenate((gallery, image_gallery), axis=1)
    query_fused = gallery_fused if query is gallery and image_query is image_gallery else np.concatenate(
        (query, image_query), axis=1)
    return query_fused, gallery_fused


def to_device(values, device):
    return normalize(torch.from_numpy(values).to(device))


@torch.inference_mode()
def embed(head, data):
    head.eval()
    return torch.cat([head(batch).cpu() for batch in data.split(2048)]).numpy()


def vector_digest(name):
    with (OUT / f"{name}.npz").open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit(text, rows, ids, digest, device):
    train, val, hashes, overlap = read_ft2(rows)
    fingerprint = {"outer": digest, "ft2": hashes, "encoders": [text, SIGLIP2],
                   "settings": SETTINGS,
                   "vector_sha256": {name: vector_digest(name) for name in (text, SIGLIP2)}}
    labels = np.asarray([str(row["label_group"]) for row in rows])
    val_groups, val_positives = group_codes(labels[val])
    if min(val_positives) < 1:
        raise ValueError("ft2 validation includes a group with no peer")
    groups, positives = group_codes(labels)
    classes, targets = np.unique(labels[train], return_inverse=True)
    query, gallery = fusion_vectors(text, SIGLIP2, ids, digest)
    targets = torch.from_numpy(targets).to(device)
    training_gallery = to_device(gallery[train], device)
    if query is gallery:
        training = training_gallery
    else:
        training = torch.cat((training_gallery, to_device(query[train], device)))
        targets = targets.repeat(2)
    internal_gallery = to_device(gallery[val], device)
    internal_query = internal_gallery if query is gallery else to_device(query[val], device)

    torch.manual_seed(SETTINGS["seed"])
    head = FusionHead(training.shape[1]).to(device)
    arcface = ArcFaceLoss(len(classes), training.shape[1], margin=SETTINGS["margin_degrees"],
                          scale=SETTINGS["scale"]).to(device)
    optimizer = torch.optim.AdamW([*head.parameters(), *arcface.parameters()], lr=SETTINGS["learning_rate"])
    sampler = torch.Generator().manual_seed(SETTINGS["seed"])
    output = RESULTS / text
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    last = output / "last.pt"
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Training inputs changed since the checkpoint")
        head.load_state_dict(saved["head"])
        arcface.load_state_dict(saved["arcface"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler"])
        history = saved["history"]
        best = saved["best"]
    for epoch in range(len(history) + 1, SETTINGS["epochs"] + 1):
        head.train()
        arcface.train()
        losses = []
        for indices in torch.randperm(len(targets), generator=sampler).split(SETTINGS["batch_size"]):
            indices = indices.to(device)
            loss = arcface(head(training[indices]), targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        result = {"epoch": epoch, "loss": float(torch.stack(losses).mean())}
        if not np.isfinite(result["loss"]):
            raise ValueError(f"Non-finite training loss at epoch {epoch}")
        val_gallery = embed(head, internal_gallery)
        val_query = val_gallery if internal_query is internal_gallery else embed(head, internal_query)
        result.update(evaluate(val_query, val_gallery, np.arange(len(val)), val_groups, val_positives))
        if not history or result["recall@200"] > max(item["recall@200"] for item in history):
            best = {"fingerprint": fingerprint, "epoch": epoch,
                    "head": {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}}
        history.append(result)
        save_checkpoint(last, {"fingerprint": fingerprint, "head": head.state_dict(),
                               "arcface": arcface.state_dict(), "optimizer": optimizer.state_dict(),
                               "sampler": sampler.get_state(), "history": history, "best": best})
        print(text, "ft2 validation", result, flush=True)
    if best is None or best["fingerprint"] != fingerprint or best["epoch"] != max(
            history, key=lambda item: item["recall@200"])["epoch"]:
        raise ValueError("Checkpoint metadata disagree with the training history")
    save_checkpoint(output / "best.pt", best)
    head.load_state_dict(best["head"])
    train_gallery = embed(head, to_device(gallery, device))
    train_query = train_gallery if query is gallery else embed(head, to_device(query, device))
    outer_val = query_indices("val")
    result = {"fingerprint": fingerprint, "ft2_train": len(train), "ft2_val": len(val),
              "ft2_train_validation_overlap": overlap, "best_epoch": best["epoch"],
              "history": history, "outer_val_baseline": evaluate(query, gallery, outer_val, groups, positives),
              "outer_val_arcface": evaluate(train_query, train_gallery, outer_val, groups, positives)}
    write_json(output / "metrics.json", result)
    print(text, "outer validation", result["outer_val_arcface"], flush=True)


def final_test(rows, ids, digest, device):
    baseline_info = json.loads((OUT / "metrics.json").read_bytes())
    if baseline_info["benchmark_split_sha256"] != digest or len(baseline_info["results"]) != len(VARIANTS):
        raise ValueError("Pretrained baseline experiment is incomplete")
    validation = {f"pretrained: {name}": scores for name, scores in baseline_info["results"].items()}
    training = {}
    for model in TEXT_MODELS:
        details = json.loads((RESULTS / model / "metrics.json").read_bytes())
        if details["fingerprint"]["outer"] != digest:
            raise ValueError("Outer split changed after training")
        validation[f"ArcFace: {model} + {SIGLIP2}"] = details["outer_val_arcface"]
        training[model] = details
    def priority(name):
        return validation[name]["recall@50"], validation[name]["recall@10"]

    base = max((name for name in validation if name.startswith("pretrained: ")), key=priority)
    trained = max((name for name in validation if name.startswith("ArcFace: ")), key=priority)
    winning_text = trained.removeprefix("ArcFace: ").split(" + ")[0]
    chosen = max((base, trained), key=priority)
    paired = f"pretrained: {winning_text} + {SIGLIP2}"
    selection = {"selection_rule": "Outer val standard Recall@50, tiebreak Recall@10",
                 "best_baseline": base, "best_arcface": trained, "recommended": chosen,
                 "paired_baseline": paired, "benchmark_split_sha256": digest}
    write_json(RESULTS / "selection.json", selection)
    groups, positives = group_codes([str(row["label_group"]) for row in rows])
    test = query_indices("test")
    train_indices, _, _, _ = read_ft2(rows)
    clean_test, overlap = filter_shared_queries(rows, train_indices, test)
    scores = {}
    clean_scores = {}
    for name in dict.fromkeys((base, paired, trained)):
        models = name.split(": ", 1)[1].split(" + ")
        if len(models) == 1:
            query, gallery = load_vectors(models[0], ids, digest)
        else:
            query, gallery = fusion_vectors(*models, ids, digest)
        if name == trained:
            saved = torch.load(RESULTS / winning_text / "best.pt", weights_only=True, map_location="cpu")
            if saved["fingerprint"] != training[winning_text]["fingerprint"]:
                raise ValueError("Selected checkpoint differs from the evaluated checkpoint")
            head = FusionHead(gallery.shape[1]).to(device)
            head.load_state_dict(saved["head"])
            shared = query is gallery
            gallery = embed(head, to_device(gallery, device))
            query = gallery if shared else embed(head, to_device(query, device))
        scores[name] = evaluate(query, gallery, test, groups, positives)
        clean_scores[name] = evaluate(query, gallery, clean_test, groups, positives)
    report = {"selection": selection, "outer_val_queries": SPLITS["val"][0],
              "outer_test_queries": len(test), "gallery": len(ids),
              "outer_val": validation, "outer_test": scores,
              "test_overlap_with_ft2_train": overlap, "outer_test_filtered_queries": clean_scores}
    write_json(RESULTS / "final.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "fit", "test"))
    parser.add_argument("--text", choices=TEXT_MODELS)
    args = parser.parse_args()
    faiss.omp_set_num_threads(4)
    rows, ids, digest = load_data()
    if args.stage == "audit":
        train, val, hashes, overlap = read_ft2(rows)
        print(json.dumps({"benchmark_split_sha256": digest, "ft2_sha256": hashes,
                          "ft2_train": len(train), "ft2_val": len(val), "ft2_overlap": overlap}, indent=2))
        return
    device = torch.device("cuda")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        if args.text is None:
            parser.error("fit requires --text")
        fit(args.text, rows, ids, digest, device)
    else:
        final_test(rows, ids, digest, device)


if __name__ == "__main__":
    main()
