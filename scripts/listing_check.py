"""Search the benchmark catalog for duplicate listings using the selected checkpoints."""
import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from evaluate_benchmark_baselines import QWEN, SIGLIP2, SIGLIP_TEXT, load_data, load_vectors
from evaluate_pretrained_recall import IMAGE_ROOT, TASK
from recall_benchmark_extension import FusionHead
from run_benchmark_rerank import OUT as RERANK_RUN
from train_benchmark_arcface import RESULTS, embed, to_device, vector_digest

TOP_K = 50
MAX_TITLE = 2000
MAX_IMAGE_PIXELS = 25_000_000


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 2)


def pooled(features):
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return normalize(features.float(), dim=1)


@dataclass
class RecallBatch:
    title: str
    image_vector: np.ndarray
    indices: np.ndarray
    similarities: np.ndarray
    query_ms: float
    recall_ms: float
    pool_size: int


class ListingCheck:
    def __init__(self, device="cuda", index_factory=None):
        started = time.perf_counter()
        torch.set_num_threads(4)
        faiss.omp_set_num_threads(4)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Start with --device cpu to use CPU.")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rows, self.ids, self.fingerprint = load_data()
        self.by_id = {str(posting): index for index, posting in enumerate(self.ids)}
        recall_checkpoint = RESULTS / QWEN / "best.pt"
        arcface = torch.load(recall_checkpoint, weights_only=True, map_location="cpu")
        pair = torch.load(RERANK_RUN / "siglip2-pair.pt", weights_only=True, map_location="cpu")
        if arcface["fingerprint"]["outer"] != self.fingerprint or pair["benchmark"] != self.fingerprint:
            raise ValueError("Model checkpoints use a different catalog")
        if pair["encoders"] != [SIGLIP_TEXT, SIGLIP2]:
            raise ValueError("The selected reranker uses different encoders")
        for name, expected in arcface["fingerprint"]["vector_sha256"].items():
            if vector_digest(name) != expected:
                raise ValueError(f"Unexpected file checksum for {name}")

        title_gallery = load_vectors(QWEN, self.ids, self.fingerprint)[1]
        images = load_vectors(SIGLIP2, self.ids, self.fingerprint)[1]
        texts = load_vectors(SIGLIP_TEXT, self.ids, self.fingerprint)[1]
        self.img_gallery, self.txt_gallery = [torch.from_numpy(data).to(self.device)
                                               for data in (images, texts)]
        dimension = title_gallery.shape[1] + images.shape[1]
        self.recall_head = FusionHead(dimension).to(self.device).eval()
        self.recall_head.load_state_dict(arcface["head"])

        def gallery_vectors():
            gallery = np.concatenate((title_gallery, images), axis=1)
            return embed(self.recall_head, to_device(gallery, self.device))

        if index_factory is None:
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(gallery_vectors())
        else:
            with recall_checkpoint.open("rb") as handle:
                checkpoint_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            identity = hashlib.sha256(f"{self.fingerprint}:{checkpoint_digest}".encode()).hexdigest()
            self.index = index_factory(dimension, identity, self.ids, gallery_vectors,
                                       [row["title"] for row in self.rows])
        self.rerank_head = nn.Sequential(
            nn.Linear(2 * (images.shape[1] + texts.shape[1]), 256), nn.LayerNorm(256),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1),
        ).to(self.device).eval()
        self.rerank_head.load_state_dict(pair["weights"])
        self.threshold = float(pair["val"]["threshold"])

        qwen = Path("models") / QWEN
        siglip = Path("models") / SIGLIP2
        self.qwen_tokenizer = AutoTokenizer.from_pretrained(qwen, padding_side="left", local_files_only=True)
        self.siglip_tokenizer = AutoTokenizer.from_pretrained(siglip, local_files_only=True)
        self.image_processor = AutoImageProcessor.from_pretrained(siglip, local_files_only=True)
        self.qwen = AutoModel.from_pretrained(qwen, dtype=self.dtype, attn_implementation="sdpa",
                                              local_files_only=True).to(self.device).eval()
        self.siglip = AutoModel.from_pretrained(siglip, dtype=self.dtype, local_files_only=True).to(self.device).eval()
        self.initialization_ms = elapsed(started)

    def image_path(self, posting_id):
        index = self.by_id.get(posting_id)
        return None if index is None else IMAGE_ROOT / self.rows[index]["image"]

    @torch.inference_mode()
    def check(self, title, image, *, exclude_id=None, include_candidates=False):
        excluded = () if exclude_id is None else (self.by_id[exclude_id],)
        return self.score_listing(title, image, excluded, include_candidates)

    @torch.inference_mode()
    def score_listing(self, title, image, excluded=(), include_candidates=False):
        start = time.perf_counter()
        candidates = self.retrieve(title, image, excluded)
        result = self.rerank(candidates, include_candidates)
        result["timing_ms"]["total"] = elapsed(start)
        return result

    def retrieve(self, title, image, excluded=(), top_k=TOP_K, *, on_search=None):
        return self.retrieve_many(title, image, excluded, top_k, on_search=on_search)[None]

    def encode_query_image(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        inputs = self.image_processor(images=[image], return_tensors="pt").to(self.device)
        inputs = {key: value.to(self.dtype) if value.is_floating_point() else value
                  for key, value in inputs.items()}
        return pooled(self.siglip.get_image_features(**inputs))

    @torch.inference_mode()
    def retrieve_many(self, title, image, excluded=(), top_k=TOP_K, *, categories=(None,), on_search=None):
        title = title.strip()
        if not title or len(title) > MAX_TITLE:
            raise ValueError(f"Title must contain 1–{MAX_TITLE} characters.")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds the 25-megapixel limit.")
        if not 1 <= top_k <= 200:
            raise ValueError("Candidate count must be between 1 and 200.")
        request_start = time.perf_counter()

        img = self.encode_query_image(image)
        qwen_inputs = self.qwen_tokenizer([f"Instruct: {TASK}\nQuery: {title}"],
                                         return_tensors="pt", padding=True, truncation=True,
                                         max_length=128).to(self.device)
        qwen = normalize(self.qwen(**qwen_inputs, use_cache=False).last_hidden_state[:, -1].float(), dim=1)
        query = self.recall_head(normalize(torch.cat((qwen, img), dim=1), dim=1)).cpu().numpy()
        query_ms = elapsed(request_start)

        ignored = set(excluded)
        image_vector = img.cpu().numpy()
        results = {}
        for category in categories:
            if on_search is not None:
                on_search()
            start = time.perf_counter()
            if category is None:
                pool = self.index.ntotal
                excluded_count = len(ignored)
                search_options = {}
            else:
                pool = self.index.category_counts[category]
                excluded_count = sum(int(self.index.category_ids[index] == category) for index in ignored)
                search_options = {"category_id": category}
            count = min(top_k + excluded_count, pool)
            indices = np.empty(0, dtype=np.int64)
            similarities = np.empty(0, dtype=np.float32)
            if count:
                scores, ranks = self.index.search(query, count, **search_options)
                keep = ~np.isin(ranks[0], list(ignored))
                indices, similarities = ranks[0][keep][:top_k], scores[0][keep][:top_k]
            results[category] = RecallBatch(title, image_vector, indices, similarities,
                                            query_ms, elapsed(start), pool - excluded_count)
        return results

    @torch.inference_mode()
    def rerank(self, batch, include_candidates=False, threshold=None, *, query_image=None):
        threshold = self.threshold if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        rerank_start = time.perf_counter()
        indices, similarities = batch.indices, batch.similarities
        if not len(indices):
            return {"threshold": threshold, "catalog_size": self.index.ntotal, "candidate_count": 0,
                    "matches": [], "candidates": [], "timing_ms": {"query_features": batch.query_ms,
                    "recall": batch.recall_ms, "rerank": 0.0, "total": batch.query_ms + batch.recall_ms}}
        img = (self.encode_query_image(query_image) if query_image is not None
               else torch.from_numpy(batch.image_vector).to(self.device))
        siglip_inputs = self.siglip_tokenizer([batch.title.lower()], return_tensors="pt", padding="max_length",
                                               truncation=True, max_length=64).to(self.device)
        txt = pooled(self.siglip.get_text_features(**siglip_inputs))
        idx = torch.from_numpy(indices).to(self.device)
        other_text, other_image = self.txt_gallery[idx], self.img_gallery[idx]
        pair_features = torch.cat(((txt - other_text).abs(), txt * other_text,
                                   (img - other_image).abs(), img * other_image), dim=1)
        scores = self.rerank_head(pair_features).flatten().sigmoid().cpu().numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("The reranker returned invalid scores")
        rerank_ms = elapsed(rerank_start)

        results = []
        for position in np.argsort(-scores, kind="stable"):
            row = self.rows[indices[position]]
            accepted = bool(scores[position] >= threshold)
            if include_candidates or accepted:
                results.append({"posting_id": row["posting_id"], "title": row["title"],
                                "image": row["image"], "score": float(scores[position]),
                                "recall_rank": int(position) + 1,
                                "recall_score": float(similarities[position]),
                                "is_match": accepted,
                                "decision_reason": "accepted" if accepted else "below_threshold"})
        output = {"threshold": threshold, "catalog_size": self.index.ntotal,
                  "candidate_count": len(indices), "matches": [row for row in results if row["is_match"]],
                  "timing_ms": {"query_features": batch.query_ms, "recall": batch.recall_ms,
                                "rerank": rerank_ms, "total": round(batch.query_ms + batch.recall_ms + rerank_ms, 2)}}
        if include_candidates:
            output["candidates"] = results
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True, help="New listing title")
    parser.add_argument("--image", required=True, type=Path, help="Path to the listing image")
    parser.add_argument("--exclude-id", help="Exclude this catalog listing when replaying it")
    parser.add_argument("--all-candidates", action="store_true", help="Include below-threshold candidates")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    service = ListingCheck(args.device)
    try:
        with Image.open(args.image) as image:
            result = service.check(args.title, image, exclude_id=args.exclude_id,
                                   include_candidates=args.all_candidates)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Listing input error: {exc}\n")
    print(f"Index and model initialization: {service.initialization_ms:.2f} ms", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
