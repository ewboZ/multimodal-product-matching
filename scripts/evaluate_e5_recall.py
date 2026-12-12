"""Evaluate E5 against the existing Qwen title baseline and fixed SigLIP 2 images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from evaluate_pretrained_recall import TASK, alternate, load_rows, rank, summarize
from recall_benchmark_extension import QWEN, SIGLIP, labels, validation_vectors

E5 = Path("models/multilingual-e5-large-instruct")


@torch.inference_mode()
def encode(titles):
    tokenizer = AutoTokenizer.from_pretrained(E5, local_files_only=True)
    model = AutoModel.from_pretrained(E5, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
    outputs = []
    for texts in ([f"Instruct: {TASK}\nQuery: {s}" for s in titles], titles):
        chunks = []
        for start in range(0, len(texts), 48):
            inputs = tokenizer(texts[start:start+48], truncation=True, max_length=128,
                               padding=True, return_tensors="pt").to("cuda")
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask[..., None]
            pooled = hidden.masked_fill(mask == 0, 0).sum(dim=1) / mask.sum(dim=1)
            chunks.append(F.normalize(pooled).cpu().numpy())
        vectors = np.concatenate(chunks)
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("E5 embeddings did not pass the normalization check.")
        outputs.append(vectors)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, checksum = load_rows()
    groups, total = labels(rows)
    q, g = encode([r["title"] for r in rows])
    np.savez(args.out / "e5-title.npz", query=q, gallery=g, checksum=checksum)
    iq, ig = validation_vectors(SIGLIP, checksum)
    qq, qg = validation_vectors(QWEN, checksum)
    text = q @ g.T
    qwen = qq @ qg.T
    images = iq @ ig.T
    e5_rank = rank(text)
    results = {
        "Qwen3 文本": summarize(rank(qwen), groups, total),
        "E5 文本": summarize(e5_rank, groups, total),
        "Qwen3 + SigLIP 2 等权": summarize(rank((qwen+images)/2), groups, total),
        "E5 + SigLIP 2 等权": summarize(rank((text+images)/2), groups, total),
        "E5 + SigLIP 2 交替合并": summarize(alternate(e5_rank, rank(images)), groups, total),
    }
    (args.out / "e5-recall-metrics.json").write_text(
        json.dumps({"split_sha256": checksum, "queries": len(rows), "results": results},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(results, flush=True)


if __name__ == "__main__":
    main()
