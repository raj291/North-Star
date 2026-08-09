from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from construction_safety.audit import (
    BKTree,
    Box,
    ImageRecord,
    UnionFind,
    discover_records,
    load_class_names,
    render_contact_pages,
)


@dataclass
class NormalizedRecord:
    source: ImageRecord
    boxes: list[Box]
    group_id: str = ""
    split: str = ""
    output_name: str = ""
    review_selected: bool = False


@dataclass
class NormalizationResult:
    dataset_id: str
    output_root: Path
    records: list[NormalizedRecord]
    summary: dict[str, Any]


def load_normalization_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("normalization configuration root must be a mapping")
    required = {
        "dataset_id",
        "source_id",
        "target_classes",
        "class_mapping",
        "rejected_classes",
        "exclude_images",
        "include_images_without_target_boxes",
        "deduplicate_exact_images",
        "near_duplicate_hamming_distance",
        "split_ratios",
        "seed",
        "review_queue_size",
        "review_samples_per_class",
    }
    missing = required - document.keys()
    if missing:
        raise ValueError(f"normalization configuration is missing: {', '.join(sorted(missing))}")
    return document


def validate_normalization_config(config: dict[str, Any], source_classes: list[str]) -> None:
    target_classes = config["target_classes"]
    mapping = config["class_mapping"]
    rejected = config["rejected_classes"]
    if (
        not isinstance(target_classes, list)
        or not target_classes
        or len(set(target_classes)) != len(target_classes)
    ):
        raise ValueError("target_classes must be a non-empty list of unique names")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("class_mapping must be a non-empty mapping")
    if not isinstance(rejected, list):
        raise ValueError("rejected_classes must be a list")
    accounted_for = set(mapping) | set(rejected)
    missing = set(source_classes) - accounted_for
    unknown = accounted_for - set(source_classes)
    overlap = set(mapping) & set(rejected)
    if missing:
        raise ValueError(f"source classes are not explicitly mapped or rejected: {sorted(missing)}")
    if unknown:
        raise ValueError(f"configuration references unknown source classes: {sorted(unknown)}")
    if overlap:
        raise ValueError(f"source classes cannot be both mapped and rejected: {sorted(overlap)}")
    invalid_targets = set(mapping.values()) - set(target_classes)
    if invalid_targets:
        raise ValueError(f"mapping references unknown target classes: {sorted(invalid_targets)}")
    ratios = config["split_ratios"]
    if not isinstance(ratios, dict) or set(ratios) != {"train", "val", "test"}:
        raise ValueError("split_ratios must define train, val, and test")
    if any(not isinstance(value, int | float) or value <= 0 for value in ratios.values()):
        raise ValueError("all split ratios must be positive numbers")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1.0")


def map_records(
    records: list[ImageRecord],
    source_classes: list[str],
    config: dict[str, Any],
) -> tuple[list[NormalizedRecord], Counter[str]]:
    target_classes = config["target_classes"]
    target_ids = {name: class_id for class_id, name in enumerate(target_classes)}
    source_to_target = {
        source_classes.index(source_name): target_ids[target_name]
        for source_name, target_name in config["class_mapping"].items()
    }
    excluded = set(config["exclude_images"])
    include_empty = bool(config["include_images_without_target_boxes"])
    counters: Counter[str] = Counter()
    mapped: list[NormalizedRecord] = []
    for record in records:
        if record.relative_image in excluded:
            counters["excluded_by_config"] += 1
            continue
        boxes = [
            Box(
                class_id=source_to_target[box.class_id],
                center_x=box.center_x,
                center_y=box.center_y,
                width=box.width,
                height=box.height,
            )
            for box in record.boxes
            if box.class_id in source_to_target
        ]
        if not boxes and not include_empty:
            counters["excluded_without_target_boxes"] += 1
            continue
        mapped.append(NormalizedRecord(source=record, boxes=boxes))
    counters["mapped_candidates"] = len(mapped)
    return mapped, counters


def deduplicate_exact(
    records: list[NormalizedRecord], enabled: bool
) -> tuple[list[NormalizedRecord], int]:
    if not enabled:
        return records, 0
    by_checksum: dict[str, list[NormalizedRecord]] = defaultdict(list)
    for record in records:
        by_checksum[record.source.checksum].append(record)
    kept: list[NormalizedRecord] = []
    removed = 0
    for group in by_checksum.values():
        group.sort(key=lambda record: record.source.relative_image)
        kept.append(group[0])
        removed += len(group) - 1
    kept.sort(key=lambda record: record.source.relative_image)
    return kept, removed


def assign_group_ids(
    records: list[NormalizedRecord], near_distance: int
) -> list[list[NormalizedRecord]]:
    union_find = UnionFind(len(records))
    by_stem: dict[str, list[int]] = defaultdict(list)
    by_checksum: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_stem[record.source.source_stem].append(index)
        by_checksum[record.source.checksum].append(index)
    for index_groups in (by_stem.values(), by_checksum.values()):
        for indexes in index_groups:
            for index in indexes[1:]:
                union_find.union(indexes[0], index)

    tree = BKTree()
    for index, record in enumerate(records):
        hash_value = int(record.source.perceptual_hash, 16)
        for neighbor in tree.search(hash_value, near_distance):
            union_find.union(index, neighbor)
        tree.add(hash_value, index)

    grouped: dict[int, list[NormalizedRecord]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[union_find.find(index)].append(record)
    groups = list(grouped.values())
    for group in groups:
        identity = "\n".join(sorted(record.source.relative_image for record in group))
        group_id = "grp_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        for record in group:
            record.group_id = group_id
    return groups


def assign_splits(
    groups: list[list[NormalizedRecord]],
    ratios: dict[str, float],
    class_count: int,
    seed: int,
) -> None:
    split_names = ["train", "val", "test"]
    total_images = sum(len(group) for group in groups)
    total_classes = Counter(
        box.class_id for group in groups for record in group for box in record.boxes
    )
    image_targets = {split: total_images * ratios[split] for split in split_names}
    class_targets = {
        split: {
            class_id: total_classes[class_id] * ratios[split] for class_id in range(class_count)
        }
        for split in split_names
    }
    image_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[int]] = {split: Counter() for split in split_names}
    randomizer = random.Random(seed)
    randomized = [(randomizer.random(), group) for group in groups]
    randomized.sort(key=lambda item: (-len(item[1]), item[0]))

    for _, group in randomized:
        group_classes = Counter(box.class_id for record in group for box in record.boxes)
        scores: dict[str, float] = {}
        for split in split_names:
            image_target = image_targets[split]
            image_deficit = (image_target - image_counts[split]) / image_target
            class_deficits = []
            for class_id in range(class_count):
                target = class_targets[split][class_id]
                if target:
                    class_deficits.append((target - class_counts[split][class_id]) / target)
            class_score = sum(class_deficits) / len(class_deficits) if class_deficits else 0
            scores[split] = image_deficit + 0.25 * class_score
        chosen = max(split_names, key=lambda split: (scores[split], -split_names.index(split)))
        for record in group:
            record.split = chosen
        image_counts[chosen] += len(group)
        class_counts[chosen].update(group_classes)


def choose_review_queue(
    records: list[NormalizedRecord],
    class_count: int,
    queue_size: int,
    per_class: int,
    seed: int,
) -> list[NormalizedRecord]:
    randomizer = random.Random(seed)
    selected: dict[str, NormalizedRecord] = {}
    for class_id in range(class_count):
        candidates = [
            record for record in records if any(box.class_id == class_id for box in record.boxes)
        ]
        candidates.sort(key=lambda record: record.source.relative_image)
        randomizer.shuffle(candidates)
        for record in candidates[:per_class]:
            selected[record.source.checksum] = record
    remaining = [record for record in records if record.source.checksum not in selected]
    remaining.sort(key=lambda record: record.source.relative_image)
    randomizer.shuffle(remaining)
    for record in remaining:
        if len(selected) >= min(queue_size, len(records)):
            break
        selected[record.source.checksum] = record
    review = sorted(selected.values(), key=lambda record: (record.split, record.output_name))
    for record in review:
        record.review_selected = True
    return review


def copy_processed_dataset(
    records: list[NormalizedRecord],
    output_root: Path,
    source_id: str,
    target_classes: list[str],
) -> None:
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for record in records:
        suffix = record.source.image_path.suffix.casefold()
        record.output_name = f"{source_id}_{record.source.checksum[:20]}{suffix}"
        destination_image = output_root / "images" / record.split / record.output_name
        destination_label = (
            output_root / "labels" / record.split / f"{Path(record.output_name).stem}.txt"
        )
        shutil.copy2(record.source.image_path, destination_image)
        lines = [
            f"{box.class_id} {box.center_x:.10g} {box.center_y:.10g} "
            f"{box.width:.10g} {box.height:.10g}"
            for box in record.boxes
        ]
        destination_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    data_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {class_id: name for class_id, name in enumerate(target_classes)},
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )


def write_manifest(records: list[NormalizedRecord], output_root: Path, source_id: str) -> None:
    fields = [
        "processed_filename",
        "split",
        "group_id",
        "source_id",
        "original_relative_path",
        "original_filename",
        "original_split",
        "sha256",
        "perceptual_hash",
        "source_stem",
        "target_class_ids",
        "box_count",
        "review_selected",
    ]
    with (output_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in sorted(records, key=lambda value: (value.split, value.output_name)):
            writer.writerow(
                {
                    "processed_filename": record.output_name,
                    "split": record.split,
                    "group_id": record.group_id,
                    "source_id": source_id,
                    "original_relative_path": record.source.relative_image,
                    "original_filename": record.source.image_path.name,
                    "original_split": record.source.split,
                    "sha256": record.source.checksum,
                    "perceptual_hash": record.source.perceptual_hash,
                    "source_stem": record.source.source_stem,
                    "target_class_ids": "|".join(
                        str(class_id) for class_id in sorted({box.class_id for box in record.boxes})
                    ),
                    "box_count": len(record.boxes),
                    "review_selected": str(record.review_selected).lower(),
                }
            )


def validate_split_leakage(records: list[NormalizedRecord]) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    for field_name, value_getter in (
        ("group_id", lambda record: record.group_id),
        ("sha256", lambda record: record.source.checksum),
        ("source_stem", lambda record: record.source.source_stem),
    ):
        values: dict[str, set[str]] = defaultdict(set)
        for record in records:
            values[value_getter(record)].add(record.split)
        for value, splits in values.items():
            if len(splits) > 1:
                violations.append(
                    {
                        "constraint": field_name,
                        "value": value,
                        "splits": "|".join(sorted(splits)),
                    }
                )
    return violations


def write_review_queue(
    review: list[NormalizedRecord], output_root: Path, target_classes: list[str]
) -> int:
    review_root = output_root / "review_queue"
    review_root.mkdir(parents=True, exist_ok=True)
    with (review_root / "review_queue.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "page",
                "slot",
                "processed_filename",
                "split",
                "group_id",
                "original_relative_path",
                "classes",
                "review_status",
                "notes",
            ],
        )
        writer.writeheader()
        for index, record in enumerate(review):
            writer.writerow(
                {
                    "page": index // 20 + 1,
                    "slot": index % 20 + 1,
                    "processed_filename": record.output_name,
                    "split": record.split,
                    "group_id": record.group_id,
                    "original_relative_path": record.source.relative_image,
                    "classes": "|".join(
                        target_classes[class_id]
                        for class_id in sorted({box.class_id for box in record.boxes})
                    ),
                    "review_status": "pending",
                    "notes": "",
                }
            )
    sheet_records = []
    for record in review:
        image_path = output_root / "images" / record.split / record.output_name
        label_path = output_root / "labels" / record.split / f"{Path(record.output_name).stem}.txt"
        sheet_records.append(
            ImageRecord(
                split=record.split,
                image_path=image_path,
                label_path=label_path,
                relative_image=str(image_path.relative_to(output_root)),
                relative_label=str(label_path.relative_to(output_root)),
                source_stem=record.source.source_stem,
                width=record.source.width,
                height=record.source.height,
                checksum=record.source.checksum,
                perceptual_hash=record.source.perceptual_hash,
                boxes=record.boxes,
                readable=True,
            )
        )
    return render_contact_pages(
        sheet_records, target_classes, review_root / "contact_sheets", "review"
    )


def build_summary(
    config: dict[str, Any],
    records: list[NormalizedRecord],
    counters: Counter[str],
    exact_removed: int,
    groups: list[list[NormalizedRecord]],
    violations: list[dict[str, str]],
    review_count: int,
    review_pages: int,
) -> dict[str, Any]:
    split_images = Counter(record.split for record in records)
    split_boxes: dict[str, Counter[int]] = {split: Counter() for split in ("train", "val", "test")}
    for record in records:
        split_boxes[record.split].update(box.class_id for box in record.boxes)
    return {
        "dataset_id": config["dataset_id"],
        "source_id": config["source_id"],
        "seed": config["seed"],
        "target_classes": config["target_classes"],
        "processed_image_count": len(records),
        "processed_box_count": sum(len(record.boxes) for record in records),
        "group_count": len(groups),
        "largest_group_size": max((len(group) for group in groups), default=0),
        "exact_duplicates_removed": exact_removed,
        "excluded_by_config": counters["excluded_by_config"],
        "excluded_without_target_boxes": counters["excluded_without_target_boxes"],
        "split_image_counts": dict(split_images),
        "split_box_counts": {
            split: {
                config["target_classes"][class_id]: count
                for class_id, count in sorted(counts.items())
            }
            for split, counts in split_boxes.items()
        },
        "leakage_violation_count": len(violations),
        "review_queue_count": review_count,
        "review_contact_sheet_pages": review_pages,
    }


def write_report(output_root: Path, summary: dict[str, Any]) -> None:
    split_rows = []
    for split in ("train", "val", "test"):
        boxes = summary["split_box_counts"][split]
        split_rows.append(
            f"| {split} | {summary['split_image_counts'].get(split, 0):,} | "
            + " | ".join(f"{boxes.get(name, 0):,}" for name in summary["target_classes"])
            + " |"
        )
    report = f"""# Processed Dataset: {summary["dataset_id"]}

## Result

- Source: `{summary["source_id"]}`
- Processed images: {summary["processed_image_count"]:,}
- Processed boxes: {summary["processed_box_count"]:,}
- Related-image groups: {summary["group_count"]:,}
- Largest group: {summary["largest_group_size"]:,} images
- Exact duplicates removed: {summary["exact_duplicates_removed"]:,}
- Configured malformed-image exclusions: {summary["excluded_by_config"]:,}
- Images without approved target boxes excluded: {summary["excluded_without_target_boxes"]:,}
- Leakage violations: {summary["leakage_violation_count"]:,}

## New group-aware splits

| Split | Images | person | hardhat | safety_vest |
|---|---:|---:|---:|---:|
{chr(10).join(split_rows)}

## Review gate

The `review_queue/` directory contains {summary["review_queue_count"]:,} normalized images
across {summary["review_contact_sheet_pages"]:,} annotated contact-sheet pages. Update
`review_queue.csv` during manual review. Serious training remains blocked until the queue is
reviewed and any conversion problems are corrected in a new processed dataset version.
"""
    (output_root / "normalization_report.md").write_text(report, encoding="utf-8")


def normalize_dataset(
    source_root: Path,
    output_root: Path,
    config: dict[str, Any],
) -> NormalizationResult:
    working_root = output_root.parent / f".{output_root.name}.building"
    backup_root = output_root.parent / f".{output_root.name}.previous"
    if working_root.exists():
        shutil.rmtree(working_root)
    working_root.mkdir(parents=True)
    source_classes = load_class_names(source_root / "data.yaml")
    validate_normalization_config(config, source_classes)
    records, _ = discover_records(source_root, len(source_classes), 0.0005)
    mapped, counters = map_records(records, source_classes, config)
    mapped, exact_removed = deduplicate_exact(mapped, bool(config["deduplicate_exact_images"]))
    groups = assign_group_ids(mapped, int(config["near_duplicate_hamming_distance"]))
    assign_splits(
        groups, config["split_ratios"], len(config["target_classes"]), int(config["seed"])
    )
    copy_processed_dataset(mapped, working_root, config["source_id"], config["target_classes"])
    review = choose_review_queue(
        mapped,
        len(config["target_classes"]),
        int(config["review_queue_size"]),
        int(config["review_samples_per_class"]),
        int(config["seed"]),
    )
    write_manifest(mapped, working_root, config["source_id"])
    violations = validate_split_leakage(mapped)
    with (working_root / "leakage_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["constraint", "value", "splits"])
        writer.writeheader()
        writer.writerows(violations)
    review_pages = write_review_queue(review, working_root, config["target_classes"])
    summary = build_summary(
        config, mapped, counters, exact_removed, groups, violations, len(review), review_pages
    )
    (working_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(working_root, summary)
    if backup_root.exists():
        shutil.rmtree(backup_root)
    if output_root.exists():
        output_root.rename(backup_root)
    working_root.rename(output_root)
    if backup_root.exists():
        shutil.rmtree(backup_root)
    return NormalizationResult(config["dataset_id"], output_root, mapped, summary)
