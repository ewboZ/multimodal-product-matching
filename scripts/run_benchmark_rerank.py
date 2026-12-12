"""Mine fixed ArcFace candidates and train symmetric pair scorers."""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from evaluate_benchmark_baselines import QWEN, SIGLIP2, SIGLIP_TEXT, SPLITS, load_data, load_vectors
from train_benchmark_arcface import FusionHead, RESULTS, embed, fusion_vectors, to_device, write_json

OUT = Path("runs/rerank")
SEED = 1234
K = 50
QUARANTINE_SCORE = 0.945
MODELS = {
    "siglip2-image": (SIGLIP2,),
    "siglip2-pair": (SIGLIP_TEXT, SIGLIP2),
    "qwen-siglip2-pair": (QWEN, SIGLIP2),
}


def candidates(rows, ids, fingerprint):
    saved_path = OUT / "candidates.npz"
    checkpoint = RESULTS / QWEN / "best.pt"
    with checkpoint.open("rb") as source:
        head_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if saved_path.exists():
        with np.load(saved_path) as pack:
            if (pack["benchmark"].item() != fingerprint or pack["head"].item() != head_hash
                    or not np.array_equal(pack["posting_ids"], ids)):
                raise ValueError("Saved candidates belong to a different split or checkpoint")
            return {name: (pack[f"{name}_query"], pack[f"{name}_ids"], pack[f"{name}_score"])
                    for name in SPLITS}

    query, gallery = fusion_vectors(QWEN, SIGLIP2, ids, fingerprint)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if weights["fingerprint"]["outer"] != fingerprint:
        raise ValueError("Recall checkpoint is from another corpus")
    cpu = torch.device("cpu")
    head = FusionHead(query.shape[1])
    head.load_state_dict(weights["head"])
    query = embed(head, to_device(query, cpu))
    gallery = embed(head, to_device(gallery, cpu))
    result = {}
    start = 0
    for split, (count, _) in SPLITS.items():
        query_ids = np.arange(start, start + count)
        index = faiss.IndexFlatIP(gallery.shape[1])
        index.add(gallery[:count] if split == "train" else gallery)
        found, score = [], []
        for batch_start in range(0, count, 256):
            selected = query_ids[batch_start:batch_start + 256]
            scores, matches = index.search(query[selected], K + 1)
            for q, ranks, sims in zip(selected, matches, scores):
                keep = ranks != q
                found.append(ranks[keep][:K])
                score.append(sims[keep][:K])
        result[split] = query_ids, np.stack(found), np.stack(score)
        if (result[split][1] == query_ids[:, None]).any():
            raise ValueError("Self candidate")
        print(split, result[split][1].shape, flush=True)
        start += count
    payload = {f"{split}_{key}": values[i] for split, values in result.items()
               for i, key in enumerate(("query", "ids", "score"))}
    stage = OUT / "candidates.tmp.npz"
    np.savez_compressed(stage, **payload, benchmark=fingerprint, head=head_hash, posting_ids=ids)
    stage.replace(saved_path)
    return result


def title_key(value):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


class PairMiner:
    def __init__(self, rows, training):
        self.rows = rows
        self.queries, self.ranks, self.scores = training
        self.groups = [str(row["label_group"]) for row in rows]
        self.members = defaultdict(list)
        self.titles = [title_key(row["title"]) for row in rows]
        with Path("data/manifests/raw_image_audit.csv").open(newline="", encoding="utf-8") as source:
            hashes = {row["image"]: row["sha256"] for row in csv.DictReader(source)}
        self.photos = [hashes[row["image"]] for row in rows]
        for index in self.queries.tolist():
            self.members[self.groups[index]].append(index)

    def eligible(self, left, right):
        return (self.groups[left] != self.groups[right] and self.photos[left] != self.photos[right]
                and (not self.titles[left] or self.titles[left] != self.titles[right]))

    def review(self):
        sample = []
        used = set()
        order = np.argsort(-self.scores[:, 0])
        for offset in order:
            left = int(self.queries[offset])
            right = int(self.ranks[offset, 0])
            key = tuple(sorted((left, right)))
            if key in used or self.groups[left] == self.groups[right]:
                continue
            used.add(key)
            sample.append({
                "score": float(self.scores[offset, 0]), "passes_duplicate_filter": self.eligible(left, right),
                "quarantined": bool(self.scores[offset, 0] >= QUARANTINE_SCORE),
                "a": self.rows[left], "b": self.rows[right],
            })
            if len(sample) == 20:
                break
        write_json(OUT / "hard-negative-review.json", sample)

    def sample(self, seed, limit=None):
        rng = random.Random(seed)
        offsets = list(range(len(self.queries)))
        rng.shuffle(offsets)
        found = []
        used = set()
        counts = Counter()

        def add(left, right, kind):
            key = tuple(sorted((left, right)))
            if key in used:
                return False
            used.add(key)
            counts[kind] += 1
            found.append((left, right, int(kind == "positive"), kind))
            return True

        for offset in offsets:
            left = int(self.queries[offset])
            peers = [index for index in self.members[self.groups[left]] if index != left]
            top = self.ranks[offset].tolist()
            top_set = set(top)
            safe_top = [i for i, score in enumerate(self.scores[offset]) if score < QUARANTINE_SCORE]
            for right in rng.sample(peers, min(2, len(peers))):
                if not add(left, right, "positive"):
                    continue
                pools = {"hard": [top[i] for i in safe_top if i < 10 and self.eligible(left, top[i])],
                         "middle": [top[i] for i in safe_top if i >= 10 and self.eligible(left, top[i])]}
                for _ in range(2):
                    target = rng.choices(("hard", "middle", "random"), weights=(5, 3, 2))[0]
                    if target != "random":
                        pool = pools[target]
                        while pool:
                            right = pool.pop(rng.randrange(len(pool)))
                            if add(left, right, target):
                                break
                        else:
                            target = "random"
                    if target == "random":
                        while True:
                            right = rng.randrange(len(self.queries))
                            if right not in top_set and self.eligible(left, right) and add(left, right, target):
                                break
            if limit and len(found) >= limit:
                break
        rng.shuffle(found)
        return found, counts


def evaluate_probabilities(scores, query, ranks, labels, total, threshold):
    match = labels[ranks] == labels[query, None]
    found = scores >= threshold
    tp = (found & match).sum(axis=1)
    predicted = found.sum(axis=1)
    f1 = (2 * tp / (predicted + total[query])).mean()
    sorted_idx = np.argsort(-scores, axis=1, kind="stable")
    sorted_match = np.take_along_axis(match, sorted_idx, axis=1)
    return {"group_f1": float(f1),
            "pair_precision": float(tp.sum() / max(1, predicted.sum())),
            "pair_recall_within_candidates": float(tp.sum() / max(1, match.sum())),
            "pair_average_precision": float(average_precision_score(match.ravel(), scores.ravel())),
            "ROC_AUC": float(roc_auc_score(match.ravel(), scores.ravel())),
            "recall@1": float((sorted_match[:, :1].sum(axis=1) / total[query]).mean()),
            "recall@5": float((sorted_match[:, :5].sum(axis=1) / total[query]).mean()),
            "recall@10": float((sorted_match[:, :10].sum(axis=1) / total[query]).mean()),
            "threshold": float(threshold)}


def threshold_for(scores, query, ranks, labels, total):
    match = labels[ranks] == labels[query, None]
    grid = np.unique(np.quantile(scores, np.linspace(0, 1, 301)))
    def group_f1(threshold):
        selected = scores >= threshold
        return (2 * (selected & match).sum(axis=1) / (selected.sum(axis=1) + total[query])).mean()
    return max(grid, key=group_f1)


def label_arrays(rows):
    _, labels, counts = np.unique([str(row["label_group"]) for row in rows], return_inverse=True,
                                  return_counts=True)
    return labels, counts[labels] - 1


def pair_features(model, vectors, a, b):
    values = []
    for vec in vectors:
        values.extend([(vec[a] - vec[b]).abs(), vec[a] * vec[b]])
    return model(torch.cat(values, dim=1)).flatten()


@torch.inference_mode()
def score_candidates(model, vectors, query, ranks):
    model.eval()
    a = torch.from_numpy(np.repeat(query, ranks.shape[1])).to(vectors[0].device)
    b = torch.from_numpy(ranks.ravel()).to(vectors[0].device)
    return torch.cat([pair_features(model, vectors, x, y).sigmoid().cpu()
                      for x, y in zip(a.split(1024), b.split(1024))]).numpy().reshape(ranks.shape)


def train(rows, ids, fingerprint, archive, miner):
    labels, total = label_arrays(rows)
    val_query, val_ranks, val_scores = archive["val"]
    test_query, test_ranks, test_scores = archive["test"]
    baseline_threshold = threshold_for(val_scores, val_query, val_ranks, labels, total)
    results = {"recall_score": {
        "val": evaluate_probabilities(val_scores, val_query, val_ranks, labels, total, baseline_threshold),
        "test": evaluate_probabilities(test_scores, test_query, test_ranks, labels, total, baseline_threshold),
    }}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, encoders in MODELS.items():
        enc = [torch.from_numpy(load_vectors(encoder, ids, fingerprint)[1]).to(device)
               for encoder in encoders]
        dimension = sum(item.shape[1] * 2 for item in enc)
        torch.manual_seed(SEED)
        model = nn.Sequential(nn.Linear(dimension, 256), nn.LayerNorm(256), nn.GELU(),
                              nn.Dropout(0.1), nn.Linear(256, 1)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        best = None
        for epoch in range(1, 5):
            samples, counts = miner.sample(SEED + epoch)
            samples = torch.from_numpy(np.asarray([row[:3] for row in samples], dtype=np.int64)).to(device)
            model.train()
            losses = []
            for batch in samples.split(256):
                a, b, y = batch.unbind(1)
                loss = nn.functional.binary_cross_entropy_with_logits(pair_features(model, enc, a, b), y.float())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            val = score_candidates(model, enc, val_query, val_ranks)
            threshold = threshold_for(val, val_query, val_ranks, labels, total)
            metrics = evaluate_probabilities(val, val_query, val_ranks, labels, total, threshold)
            if best is None or metrics["group_f1"] > best["val"]["group_f1"]:
                best = {"epoch": epoch, "val": metrics, "encoders": list(encoders),
                        "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            print(name, epoch, dict(counts), float(torch.stack(losses).mean()), metrics, flush=True)
        weights = best.pop("weights")
        model.load_state_dict(weights)
        best["test"] = evaluate_probabilities(score_candidates(model, enc, test_query, test_ranks),
                                              test_query, test_ranks, labels, total, best["val"]["threshold"])
        torch.save({"weights": weights, "model": name, "benchmark": fingerprint, **best}, OUT / f"{name}.pt")
        results[name] = best
        write_json(OUT / "discriminative.json", results)
    print("DISCRIMINATIVE_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "train"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ids, fingerprint = load_data()
    archive = candidates(rows, ids, fingerprint)
    miner = PairMiner(rows, archive["train"])
    if args.stage == "mine":
        miner.review()
        examples, counts = miner.sample(SEED, 2400)
        stage = OUT / "llama-pair-train.tmp"
        np.save(str(stage), np.asarray(examples))
        Path(str(stage) + ".npy").replace(OUT / "llama-pair-train.npy")
        write_json(OUT / "mining.json", {"benchmark": fingerprint, "top_k": K,
                   "fixed_llama_training_pairs": dict(counts), "negatives_target_mix": [5, 3, 2],
                   "quarantine_score": QUARANTINE_SCORE})
        print("MINING_DONE", dict(counts), flush=True)
    else:
        train(rows, ids, fingerprint, archive, miner)


if __name__ == "__main__":
    main()
