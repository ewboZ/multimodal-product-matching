"""Reuse the frozen Instruct pairs with the official rerank prompt."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re

from score_rerank_comparison import DATA, OUT, PROTOCOL, RANKING_SYSTEM, RERANKER, messages
from train_benchmark_arcface import write_json


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main():
    source = DATA / "shopee_pair_train.json"
    subset = DATA / "scoring_subset.json"
    target = OUT / "llamafactory-reranker-data"
    target.mkdir(exist_ok=True)
    original = json.loads(source.read_bytes())
    labels = Counter()
    records = []
    pattern = re.escape(PROTOCOL) + r"\nListing A: <image> (.*)\nListing B: <image> (.*)"
    for row in original:
        question, answer = row["messages"]
        titles = re.fullmatch(pattern, question["content"], flags=re.DOTALL)
        label = answer["content"]
        if (titles is None or question["role"] != "user" or answer["role"] != "assistant"
                or label not in {"yes", "no"} or len(row["images"]) != 2):
            raise ValueError("Unexpected input in the frozen pair dataset")
        prompt = messages(*titles.groups(), ranking=True)[1]["content"]
        text = "".join(segment.get("text", "<image>") for segment in prompt)
        records.append({"messages": [{"role": "user", "content": text}, answer],
                        "system": RANKING_SYSTEM, "images": row["images"]})
        labels[label] += 1
    if labels != {"yes": 800, "no": 1600}:
        raise ValueError(f"Unexpected training count: {labels}")
    write_json(target / "shopee_pair_train.json", records)
    definition = json.loads((DATA / "dataset_info.json").read_bytes())
    definition["shopee_pair_train"]["columns"]["system"] = "system"
    write_json(target / "dataset_info.json", definition)
    config = json.loads((OUT / "llamafactory-sft.yaml").read_bytes())
    config.update(model_name_or_path=str(Path("models", RERANKER).resolve()),
                  output_dir=str((OUT / "qwen3-vl-reranker-sft").resolve()),
                  dataset_dir=str(target.resolve()))
    write_json(OUT / "llamafactory-reranker-sft.yaml", config)
    write_json(OUT / "reranker-sft-inputs.json", {
        "training_pair_source_sha256": digest(source),
        "reranker_training_sha256": digest(target / "shopee_pair_train.json"),
        "fixed_subset_sha256": digest(subset),
        "labels": dict(labels),
    })


if __name__ == "__main__":
    main()
