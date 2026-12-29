"""Compare reranker heads, hard-negative sampling, and candidate depth."""
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import torch
from torch import nn

from evaluate_benchmark_baselines import QWEN, SIGLIP2, SIGLIP_TEXT, load_data, load_vectors
from run_benchmark_rerank import (
    OUT, QUARANTINE_SCORE, SEED, PairMiner, candidates, evaluate_probabilities,
    label_arrays, pair_features, threshold_for,
)
from train_benchmark_arcface import (
    RESULTS, FusionHead, embed, fusion_vectors, query_indices, save_checkpoint, to_device, write_json,
)

RUN = OUT / "ablations"
TEMPERATURE = 0.05
EPOCHS = 4
DEPTHS = (50, 100, 200)


class ProjectionMLP(nn.Module):
    def __init__(self, text_dim, image_dim, width=2048):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, width)
        self.img_proj = nn.Linear(image_dim, width)
        self.classifier = nn.Sequential(nn.Linear(width * 4, width), nn.LayerNorm(width),
                                        nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1))

    def forward(self, vectors, a, b):
        text, image = vectors
        return self.classifier(torch.cat((self.text_proj(text[a]), self.img_proj(image[a]),
                                          self.text_proj(text[b]), self.img_proj(image[b])), dim=1)).flatten()


class SymmetricPairClassifier(nn.Sequential):
    """Compare the two listings using absolute differences and elementwise products."""

    def forward(self, vectors, a, b):
        return pair_features(super().forward, vectors, a, b)


def make_head(name, vectors):
    dims = [v.shape[1] for v in vectors]
    if name == "projection_mlp":
        return ProjectionMLP(*dims)
    return SymmetricPairClassifier(
        nn.Linear(2 * sum(dims), 256), nn.LayerNorm(256), nn.GELU(),
        nn.Dropout(0.1), nn.Linear(256, 1),
    )


def pair_key(a, b):
    return min(a, b), max(a, b)


def soften_hard_pairs(miner, examples, seed):
    rng = random.Random(seed)
    used = {pair_key(a, b) for a, b, _, _ in examples}
    result = []
    changed = opportunities = 0
    for a, b, label, kind in examples:
        if kind != "hard":
            result.append((a, b, label, kind))
            continue
        old = pair_key(a, b)
        used.remove(old)
        options = [(int(candidate), float(score)) for candidate, score in
                   zip(miner.ranks[a, :10], miner.scores[a, :10])
                   if score < QUARANTINE_SCORE and miner.eligible(a, candidate)
                   and pair_key(a, candidate) not in used]
        assert any(candidate == b for candidate, _ in options)
        best = max(score for _, score in options)
        choice = rng.choices(options, [math.exp((score - best) / TEMPERATURE) for _, score in options])[0][0]
        used.add(pair_key(a, choice))
        result.append((a, choice, label, kind))
        changed += int(choice != b)
        opportunities += int(len(options) > 1)
    assert len(used) == len(examples) == len(result)
    return result, changed, opportunities


@torch.inference_mode()
def score(model, vectors, q, ranks, reverse=False):
    model.eval()
    device = vectors[0].device
    left = torch.from_numpy(np.repeat(q, ranks.shape[1])).to(device)
    right = torch.from_numpy(ranks.ravel()).to(device)
    if reverse:
        left, right = right, left
    return torch.cat([model(vectors, a, b).sigmoid().cpu()
                      for a, b in zip(left.split(1024), right.split(1024))]).numpy().reshape(ranks.shape)


def timed_score(model, vectors, q, ranks):
    device = vectors[0].device
    score(model, vectors, q[:64], ranks[:64])
    times = []
    for _ in range(3):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        scores = score(model, vectors, q, ranks)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return scores, float(np.median(times))


def fit(name, sampler, vectors, val, labels, total, examples_by_epoch, miner, spec):
    path = RUN / f"{name}-{sampler}.pt"
    device = vectors[0].device
    torch.manual_seed(SEED)
    model = make_head(name, vectors).to(device)
    if path.is_file():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["spec"] != spec:
            raise ValueError(f"{path} does not match the current inputs")
        return saved
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    q, ranks, _ = val
    best = None
    history = []
    for epoch, examples in enumerate(examples_by_epoch, 1):
        changed = selectable = 0
        if sampler == "softmax":
            examples, changed, selectable = soften_hard_pairs(miner, examples, SEED + epoch)
        counts = dict(Counter(kind for _, _, _, kind in examples))
        batches = torch.tensor([sample[:3] for sample in examples], dtype=torch.long, device=device)
        model.train()
        losses = []
        for batch in batches.split(256):
            a, b, y = batch.unbind(1)
            loss = nn.functional.binary_cross_entropy_with_logits(model(vectors, a, b), y.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        values = score(model, vectors, q, ranks)
        cutoff = threshold_for(values, q, ranks, labels, total)
        metrics = evaluate_probabilities(values, q, ranks, labels, total, cutoff)
        record = {"epoch": epoch, "loss": float(torch.stack(losses).mean()), "metrics": metrics,
                  "count": counts, "hard_pairs_changed": changed, "hard_pairs_with_alternatives": selectable}
        history.append(record)
        if best is None or metrics["group_f1"] > best["validation"]["group_f1"]:
            best = {"name": name, "sampler": sampler, "epoch": epoch, "validation": metrics,
                    "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(name, sampler, epoch, round(metrics["group_f1"], 6), counts, changed, flush=True)
    assert best is not None
    model.load_state_dict(best["weights"])
    fwd, latency = timed_score(model, vectors, q, ranks)
    rev = score(model, vectors, q, ranks, reverse=True)
    swap_error = np.abs(fwd - rev)
    best.update(spec=spec, history=history, params=sum(p.numel() for p in model.parameters()),
                validation_ms=latency, swap_mean=float(swap_error.mean()), swap_p95=float(np.quantile(swap_error, .95)),
                swap_max=float(swap_error.max()))
    save_checkpoint(path, best)
    return best


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def deep_candidates(ids, digest, split, cached, spec):
    path = RUN / f"{split}-top200.npz"
    if path.exists():
        with np.load(path) as saved:
            if saved["spec"].item() != json.dumps(spec, sort_keys=True):
                raise ValueError(f"{path} is from a different experiment")
            return saved["query"], saved["ranks"], int(saved["different_top50_rows"])
    query, gallery = fusion_vectors(QWEN, SIGLIP2, ids, digest)
    weights = torch.load(RESULTS / QWEN / "best.pt", weights_only=True, map_location="cpu")
    if weights["fingerprint"]["outer"] != digest:
        raise ValueError("Retrieval checkpoint uses a different corpus")
    head = FusionHead(query.shape[1])
    head.load_state_dict(weights["head"])
    cpu = torch.device("cpu")
    q = query_indices(split)
    q_vectors = embed(head, to_device(query[q], cpu))
    g_vectors = embed(head, to_device(gallery, cpu))
    index = faiss.IndexFlatIP(g_vectors.shape[1])
    index.add(g_vectors)
    old_q, old_ranks, old_scores = cached
    assert np.array_equal(q, old_q)
    rankings = []
    different = 0
    for start in range(0, len(q), 256):
        stop = start + 256
        scores, retrieved = index.search(q_vectors[start:stop], 201)
        for query_id, ids200, scores200, old, old_score in zip(
                q[start:stop], retrieved, scores, old_ranks[start:stop], old_scores[start:stop]):
            keep = ids200 != query_id
            ids200, scores200 = ids200[keep], scores200[keep]
            if not np.allclose(scores200[:50], old_score, atol=2e-6, rtol=1e-5):
                raise ValueError("Top-50 score drift in the expanded candidate retrieval")
            if not np.array_equal(ids200[:50], old):
                different += 1
            extended = np.r_[old, ids200[~np.isin(ids200, old)][:150]]
            if len(extended) != 200 or query_id in extended or len(set(extended)) != 200:
                raise ValueError("Failed to retrieve 200 unique non-self candidates")
            rankings.append(extended)
    ranks = np.stack(rankings)
    stage = path.with_suffix(".tmp.npz")
    np.savez_compressed(stage, query=q, ranks=ranks, spec=json.dumps(spec, sort_keys=True),
                        different_top50_rows=different)
    stage.replace(path)
    return q, ranks, different


def strip_weights(x):
    return {k: v for k, v in x.items() if k != "weights"}


def assess_depths(name, model, vectors, ids, digest, cached, labels, total, spec):
    q, ranks, different = deep_candidates(ids, digest, "val", cached, spec)
    result = {}
    for depth in DEPTHS:
        selected = ranks[:, :depth]
        values, latency = timed_score(model, vectors, q, selected)
        threshold = threshold_for(values, q, selected, labels, total)
        metrics = evaluate_probabilities(values, q, selected, labels, total, threshold)
        match = labels[selected] == labels[q, None]
        result[str(depth)] = {"metrics": metrics, "candidate_recall": float((match.sum(axis=1) / total[q]).mean()),
                              "no_match_queries": int((~match.any(axis=1)).sum()),
                              "milliseconds_per_query": latency / len(q), "total_ms": latency}
        print(name, depth, result[str(depth)], flush=True)
    return result, different


def main():
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("T4 is required for the reranking timing comparison")
    RUN.mkdir(exist_ok=True)
    rows, ids, digest = load_data()
    labels, total = label_arrays(rows)
    archive = candidates(rows, ids, digest)
    miner = PairMiner(rows, archive["train"])
    examples = [miner.sample(SEED + epoch)[0] for epoch in range(1, EPOCHS + 1)]
    for pairs in examples:
        assert sum(p[2] for p in pairs) * 3 == len(pairs)
    vector_names = (SIGLIP_TEXT, SIGLIP2)
    cuda = torch.device("cuda")
    vectors = [torch.from_numpy(load_vectors(name, ids, digest)[1]).to(cuda) for name in vector_names]
    spec = {"version": 1, "benchmark": digest, "candidate_sha256": sha256(OUT / "candidates.npz"),
            "encoders": list(vector_names), "seed": SEED, "epochs": EPOCHS, "temperature": TEMPERATURE}
    args = (vectors, archive["val"], labels, total, examples, miner, spec)
    # Keep the historical "diff" result key for archived ablation comparisons.
    heads = {name: fit(name, "uniform", *args) for name in ("diff", "projection_mlp")}
    pick = lambda record: record["validation"]["group_f1"]
    first = max(heads.values(), key=pick)
    sampling = {"uniform": first, "softmax": fit(first["name"], "softmax", *args)}
    selected = max(sampling.values(), key=pick)
    model = make_head(selected["name"], vectors).to(cuda)
    model.load_state_dict(selected["weights"])
    result, changed_top50 = assess_depths(selected["name"], model, vectors, ids, digest, archive["val"],
                                          labels, total, spec)
    depth = max(DEPTHS, key=lambda k: result[str(k)]["metrics"]["group_f1"])
    summary = {"part1_heads": {k: strip_weights(x) for k, x in heads.items()}, "head_selected": first["name"],
               "part2_samplers": {k: strip_weights(x) for k, x in sampling.items()},
               "part3_depth_validation": result, "validation_queries": len(archive["val"][0]),
               "different_retrieved_top50_rows_preserved": changed_top50,
               "selection": {"head": selected["name"], "sampler": selected["sampler"], "depth": depth,
                             "threshold": result[str(depth)]["metrics"]["threshold"]}}
    write_json(RUN / "results.json", summary)
    print("ABLATIONS_DONE", summary["selection"], flush=True)


if __name__ == "__main__":
    main()
