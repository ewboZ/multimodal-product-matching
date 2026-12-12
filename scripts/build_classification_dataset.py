"""Build the unsplit, posting-level product category dataset from the reviewed v5 snapshot."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--prelabels", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/category_taxonomy_v5.json"))
    parser.add_argument("--decisions", type=Path, default=Path("configs/classification_v1_decisions.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw_path = args.data / "raw/train.csv"
    pilot_path = args.data / "annotations/pilot_categories_300.csv"
    image_path = args.images or args.data / "manifests/raw_image_audit.csv"
    rows = read_csv(raw_path)
    pilot = read_csv(pilot_path)
    image_audit = read_csv(image_path)
    with args.prelabels.open(encoding="utf-8") as f:
        prelabels = [json.loads(line) for line in f]
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    require(decisions["prelabel_taxonomy_version"] == taxonomy["version"] == "v5", "类目版本不一致")
    category_ids = {item["name"]: index for index, item in enumerate(taxonomy["categories"])}
    require(len(category_ids) == len(taxonomy["categories"]), "类目名称重复")

    group_labels = {}
    for row in pilot:
        if row["review_status"] == "reviewed":
            group = row["label_group"]
            require(group not in group_labels and row["category"] in category_ids, f"试标组异常 {group}")
            group_labels[group] = (row["category"], "human_pilot")
    pending = set()
    last_sequence = 0
    for row in prelabels:
        group = row["label_group"]
        require(group not in group_labels and group not in pending, f"标签组重复 {group}")
        require(row["number"] == last_sequence + 1, f"预标序号不连续 {group}")
        last_sequence = row["number"]
        if row["status"] == "pending":
            require(not row["category"], f"待确认组已有类目 {group}")
            pending.add(group)
        else:
            require(row["status"] == "prelabeled" and row["category"] in category_ids, f"预标状态或类目异常 {group}")
            group_labels[group] = (row["category"], "codex_prelabel")
    require(len(pending) == 222 and len(group_labels) == 10792, "输入与 v5 全量快照数量不一致")
    hashes = {}
    for row in image_audit:
        image = row["image"]
        require(image not in hashes and row["decode_ok"] == "1" and re.fullmatch(r"[a-f0-9]{64}", row["sha256"]),
                f"图片核验记录异常 {image}")
        hashes[image] = row["sha256"]
    require(set(hashes) == {r["image"] for r in rows}, "原始图片与核验表覆盖不一致")
    groups = {row["label_group"] for row in rows}
    posting_ids = {row["posting_id"] for row in rows}
    require("" not in groups and groups == set(group_labels) | pending, "原始同款组与标签覆盖不一致")
    require("" not in posting_ids and len(rows) == len(posting_ids), "原始刊登 ID 缺失或重复")
    require(all(row["title"].strip() for row in rows if row["label_group"] in group_labels), "保留刊登存在空标题")

    excluded = set()
    reviewed = set()
    for row in decisions["review"]:
        group = row["label_group"]
        require(group not in reviewed and group in group_labels, f"复核记录异常 {group}")
        require(row["previous_category"] == group_labels[group][0], f"复核记录与 v5 类目不一致 {group}")
        reviewed.add(group)
        if row["action"] == "exclude":
            excluded.add(group)
        elif row["action"] == "relabel":
            require(row["category"] in category_ids and row["category"] != group_labels[group][0],
                    f"无效的类目调整 {group}")
            group_labels[group] = (row["category"], "codex_classification_review")
        else:
            require(row["action"] == "keep" and row["category"] == group_labels[group][0], f"无效的复核操作 {group}")

    drop_groups = pending | excluded
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.output / "classification_dataset.csv"
    source_fields = ("posting_id", "label_group", "image", "image_phash", "title")
    fields = (*source_fields, "image_sha256", "category_id", "category", "label_source")
    row_counts = Counter()
    removed_rows = Counter()
    hashes_to_groups = defaultdict(set)
    hashes_to_categories = defaultdict(set)
    with dataset.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            group = row["label_group"]
            if group in drop_groups:
                removed_rows["v5_pending" if group in pending else "review_exclusion"] += 1
                continue
            category, label_source = group_labels[group]
            digest = hashes[row["image"]]
            hashes_to_groups[digest].add(group)
            hashes_to_categories[digest].add(category)
            writer.writerow({**{name: row[name] for name in source_fields}, "image_sha256": digest,
                             "category_id": category_ids[category], "category": category, "label_source": label_source})
            row_counts[category] += 1

    require(all(len(values) == 1 for values in hashes_to_categories.values()), "输出存在完全相同图片被分到不同大类")
    group_counts = Counter(label[0] for group, label in group_labels.items() if group not in excluded)
    source_counts = Counter(label[1] for group, label in group_labels.items() if group not in excluded)
    require(sum(row_counts.values()) + sum(removed_rows.values()) == len(rows), "刊登数对账失败")
    require(sum(group_counts.values()) + len(drop_groups) == len(groups), "同款组数对账失败")
    metadata = {
        "version": decisions["version"], "prelabel_taxonomy_version": taxonomy["version"],
        "posting_count": sum(row_counts.values()), "group_count": sum(group_counts.values()),
        "image_root": "data/raw/train_images", "split_status": "unsplit", "group_source_counts": dict(source_counts),
        "excluded": {"v5_pending_groups": len(pending), "review_exclusions": len(excluded), "posting_counts": dict(removed_rows)},
        "shared_image_hash_count": sum(len(value) > 1 for value in hashes_to_groups.values()),
        "classes": [{**category, "id": category_ids[category["name"]], "groups": group_counts[category["name"]],
                     "postings": row_counts[category["name"]]} for category in taxonomy["categories"]],
        "boundary_rules": taxonomy["boundary_rules"] + decisions["boundary_rules"],
        "csv_sha256": sha256(dataset),
        "source_sha256": {"raw": sha256(raw_path), "pilot": sha256(pilot_path), "prelabels": sha256(args.prelabels),
                          "image_audit": sha256(image_path), "taxonomy": sha256(args.taxonomy), "decisions": sha256(args.decisions)},
    }
    (args.output / "classification_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{metadata['group_count']} groups / {metadata['posting_count']} postings / {len(category_ids)} categories")


if __name__ == "__main__":
    main()
