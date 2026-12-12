"""Split the classification dataset by class, keeping same-product and shared-image groups together."""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

SPLITS = ("train", "val", "test")


def evaluation_quotas(class_sizes, total):
    # Largest remainder apportionment of the 10% target, with each class represented.
    quotas = {category: max(1, size // 10) for category, size in class_sizes.items()}
    remaining = total - sum(quotas.values())
    ranked = sorted(class_sizes, key=lambda category: (
        -(class_sizes[category] - 10 * quotas[category]), category
    ))
    if not 0 <= remaining <= len(ranked):
        raise ValueError("验证或测试配额无法覆盖全部类目")
    for category in ranked[:remaining]:
        quotas[category] += 1
    return quotas


def normalize_title(title):
    title = unicodedata.normalize("NFKC", title).casefold()
    return " ".join(re.findall(r"[^\W_]+", title))


def split_keys(row):
    yield ("sha256", row["image_sha256"])
    title = normalize_title(row["title"])
    if title:
        yield ("title", title)
    # Equal perceptual hashes can collide on unrelated products.
    phash = row["image_phash"]
    if re.fullmatch(r"[0-9a-fA-F]{16}", phash):
        yield ("category_phash", row["category_id"], phash.lower())


def assign_groups(rows, seed):
    group_category = {}
    parent = {}
    first_for_key = {}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for row in rows:
        group, category = row["label_group"], int(row["category_id"])
        if group_category.setdefault(group, category) != category:
            raise ValueError(f"同款组包含多个大类 {group}")
        parent.setdefault(group, group)
        for key in split_keys(row):
            first = first_for_key.setdefault(key, group)
            parent[find(group)] = find(first)

    components = defaultdict(list)
    for group in sorted(parent):
        components[find(group)].append(group)
    by_category = defaultdict(list)
    for groups in components.values():
        category = group_category[groups[0]]
        if any(group_category[g] != category for g in groups):
            raise ValueError(f"同图或同标题约束跨大类 {groups}")
        by_category[category].append(groups)

    class_sizes = Counter(group_category.values())
    eval_quotas = evaluation_quotas(class_sizes, (len(group_category) + 5) // 10)
    targets = Counter()
    assignments = {}
    rng = random.Random(seed)
    for category, bundles in sorted(by_category.items()):
        eval_count = eval_quotas[category]
        quota = dict(zip(SPLITS, (class_sizes[category] - 2 * eval_count, eval_count, eval_count)))
        if quota["train"] < 1:
            raise ValueError(f"类目 {category} 无法覆盖训练集")
        targets.update({(split, category): count for split, count in quota.items()})

        rng.shuffle(bundles)
        # Place multi-group components first. Single-group components fill the remaining quotas.
        for groups in sorted(bundles, key=len, reverse=True):
            candidates = [split for split in SPLITS if quota[split] >= len(groups)]
            if not candidates:
                raise ValueError(f"类目 {category} 的去重约束块无法放入现有配额")
            split = rng.choices(candidates, weights=[quota[name] for name in candidates])[0]
            assignments.update(dict.fromkeys(groups, split))
            quota[split] -= len(groups)
        if any(quota.values()):
            raise ValueError(f"类目 {category} 的配额未填满")

    if Counter((assignments[g], cat) for g, cat in group_category.items()) != targets:
        raise ValueError("实际类目分布与分层配额不一致")
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    with args.dataset.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    if len({row["posting_id"] for row in rows}) != len(rows):
        raise ValueError("刊登 ID 重复")
    if any(not row["posting_id"] or not row["label_group"] or not row["image_sha256"] for row in rows):
        raise ValueError("刊登 ID、同款组或图片哈希缺失")

    assignments = assign_groups(rows, args.seed)
    data = {split: [] for split in SPLITS}
    for row in rows:
        data[assignments[row["label_group"]]].append(row)
    for field in ("posting_id", "label_group", "image_sha256"):
        values = {split: {row[field] for row in part} for split, part in data.items()}
        if any(not values[a].isdisjoint(values[b]) for a, b in combinations(SPLITS, 2)):
            raise ValueError(f"{field} 跨集合重复")

    keys = {split: {key for row in part for key in split_keys(row)} for split, part in data.items()}
    if any(not keys[a].isdisjoint(keys[b]) for a, b in combinations(SPLITS, 2)):
        raise ValueError("复用图片、归一化标题或同类相同感知哈希跨集合")

    args.destination.mkdir(parents=True, exist_ok=True)
    stats = {
        "seed": args.seed, "target_ratio_by_group": [8, 1, 1],
        "keep_together": ["label_group", "image_sha256", "normalized_title", "same_category_image_phash"],
        "source_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "splits": {},
    }
    for split, part in data.items():
        path = args.destination / f"{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(part)
        groups = {row["label_group"]: row["category"] for row in part}
        stats["splits"][split] = {
            "groups": len(groups), "postings": len(part),
            "class_groups": dict(sorted(Counter(groups.values()).items())),
            "class_postings": dict(sorted(Counter(r["category"] for r in part).items())),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(f"{split}: {len(groups):,} groups / {len(part):,} postings")

    (args.destination / "split_metadata.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
