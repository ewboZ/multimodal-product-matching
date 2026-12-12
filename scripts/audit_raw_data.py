"""Check the Shopee metadata, decode referenced images, and audit benchmark splits."""

import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/manifests"
FIELDS = ("posting_id", "image", "image_phash", "title", "label_group")


def inspect_image(name):
    if Path(name).name != name or name in {".", ".."}:
        return name, "", "ReadError: invalid image filename"

    try:
        content = (RAW / "train_images" / name).read_bytes()
    except OSError as error:
        return name, "", f"ReadError: {error}"

    digest = hashlib.sha256(content).hexdigest()
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return name, digest, f"DecodeError: {error}"
    return name, digest, ""


def read_split(split, originals, digests):
    rows = []
    path = RAW / "processed" / f"{split}.jsonl"
    with path.open(encoding="utf-8") as source:
        for line in source:
            batch = json.loads(line)
            rows.extend(batch if isinstance(batch, list) else [batch])

    ids = [row["posting_id"] for row in rows]
    images = {row["image"] for row in rows}
    counts = Counter(ids)
    mismatches = [
        row["posting_id"]
        for row in rows
        if row["posting_id"] in originals
        and (row["image"], str(row["label_group"])) != originals[row["posting_id"]]
    ]
    return {
        "rows": len(rows),
        "groups": {str(row["label_group"]) for row in rows},
        "ids": set(ids),
        "images": images,
        "sha256": {digests[name] for name in images if name in digests},
        "duplicate_posting_ids": sorted(key for key, count in counts.items() if count > 1),
        "unknown_posting_ids": sorted(set(ids) - originals.keys()),
        "raw_metadata_mismatches": sorted(set(mismatches)),
        "images_without_sha256": sorted(images - digests.keys()),
    }


def main():
    train_csv = (RAW / "train.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(train_csv.decode("utf-8-sig"), newline=""))
    if not set(FIELDS) <= set(reader.fieldnames or []):
        raise ValueError(f"Missing required fields: {reader.fieldnames}")
    rows = list(reader)
    image_groups = defaultdict(set)
    image_postings = defaultdict(list)
    for row in rows:
        if row["image"]:
            image_groups[row["image"]].add(row["label_group"])
            image_postings[row["image"]].append(row["posting_id"])

    names = sorted(image_groups)
    print(f"Scanning {len(names):,} distinct image filenames using 4 CPU workers", flush=True)
    digests = {}
    digest_images = defaultdict(list)
    errors = []
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=OUT, delete=False) as temp:
        tmp_path = Path(temp.name)
        try:
            writer = csv.writer(temp)
            writer.writerow(["image", "sha256", "decode_ok", "error"])
            with ThreadPoolExecutor(max_workers=4) as workers:
                for index, (name, digest, error) in enumerate(workers.map(inspect_image, names), 1):
                    writer.writerow([name, digest, int(not error), error])
                    if digest:
                        digests[name] = digest
                        digest_images[digest].append(name)
                    if error:
                        errors.append({"image": name, "error": error})
                    if index % 5000 == 0 or index == len(names):
                        print(f"{index:,}/{len(names):,} checked", flush=True)
            temp.close()
            os.replace(tmp_path, OUT / "raw_image_audit.csv")
        finally:
            tmp_path.unlink(missing_ok=True)

    conflicts = []
    for digest, files in sorted(digest_images.items()):
        groups = set().union(*(image_groups[name] for name in files))
        groups.discard(None)
        groups.discard("")
        if len(groups) > 1:
            conflicts.append({
                "sha256": digest,
                "label_groups": sorted(groups),
                "files": {
                    name: {
                        "label_groups": sorted(group for group in image_groups[name] if group),
                        "posting_ids": sorted(image_postings[name]),
                    }
                    for name in files
                },
            })

    originals = {row["posting_id"]: (row["image"], row["label_group"]) for row in rows}
    splits = {
        split: read_split(split, originals, digests)
        for split in ("train", "val", "test")
    }
    overlaps = {
        f"{left}/{right}": {
            key: sorted(splits[left][key] & splits[right][key])
            for key in ("ids", "groups", "images", "sha256")
        }
        for left, right in combinations(splits, 2)
    }
    covered = set().union(*(split["ids"] for split in splits.values()))
    group_sizes = Counter(row["label_group"] for row in rows if row["label_group"])
    phash_groups = defaultdict(set)
    for row in rows:
        if row["image_phash"] and row["label_group"]:
            phash_groups[row["image_phash"]].add(row["label_group"])
    inventory = {
        path.name for path in (RAW / "train_images").iterdir() if path.is_file()
    }
    counts = Counter(row["posting_id"] for row in rows)
    summary = {
        "source_csv": "data/raw/train.csv",
        "source_csv_sha256": hashlib.sha256(train_csv).hexdigest(),
        "python": sys.version.split()[0],
        "pillow": PIL.__version__,
        "columns": reader.fieldnames,
        "rows": len(rows),
        "empty_fields": {
            field: sum(not (row[field] or "").strip() for row in rows) for field in FIELDS
        },
        "duplicate_posting_ids": sorted(key for key, count in counts.items() if count > 1),
        "label_groups": len(group_sizes),
        "singleton_label_groups": sum(count == 1 for count in group_sizes.values()),
        "max_label_group_size": max(group_sizes.values(), default=0),
        "referenced_image_filenames": len(names),
        "on_disk_image_filenames": len(inventory),
        "unreferenced_image_filenames": sorted(inventory - image_groups.keys()),
        "image_decode_ok": len(names) - len(errors),
        "image_errors": errors,
        "unique_sha256": len(digest_images),
        "sha256_shared_across_filenames": {
            digest: files for digest, files in sorted(digest_images.items()) if len(files) > 1
        },
        "sha256_shared_across_label_groups": conflicts,
        "phash_shared_across_label_groups_count": sum(len(groups) > 1 for groups in phash_groups.values()),
        "benchmark_splits": {
            name: {key: len(value) if isinstance(value, set) else value for key, value in split.items()}
            for name, split in splits.items()
        },
        "benchmark_splits_uncovered_raw_posting_ids": sorted(originals.keys() - covered),
        "benchmark_split_overlaps": overlaps,
        "benchmark_overlap_sha256_filenames": {
            digest: digest_images[digest]
            for digest in sorted({digest for overlap in overlaps.values() for digest in overlap["sha256"]})
        },
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT, delete=False) as temp:
        tmp_path = Path(temp.name)
        try:
            json.dump(summary, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
            temp.close()
            os.replace(tmp_path, OUT / "raw_data_audit.json")
        finally:
            tmp_path.unlink(missing_ok=True)
    print("Reports saved in data/manifests/", flush=True)


if __name__ == "__main__":
    main()
