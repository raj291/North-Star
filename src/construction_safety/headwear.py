from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from construction_safety.audit import Box, discover_records, load_class_names
from construction_safety.normalization import NormalizedRecord, assign_group_ids, assign_splits


@dataclass(frozen=True)
class CropCandidate:
    record: NormalizedRecord
    anchor: Box
    anchor_index: int


def load_headwear_config(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "dataset_id",
        "base_dataset_id",
        "headwear_source_id",
        "target_classes",
        "source_mapping",
        "crop_context_scale",
        "minimum_anchor_pixels",
        "samples_per_source_class",
        "near_duplicate_hamming_distance",
        "split_ratios",
        "seed",
    }
    if not isinstance(document, dict) or required - document.keys():
        raise ValueError("headwear dataset configuration is incomplete")
    if document["target_classes"] != ["hardhat", "safety_vest", "unprotected_head"]:
        raise ValueError("target classes must preserve the approved three-class order")
    return document


def _pixel_box(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    return (
        (box.center_x - box.width / 2) * width,
        (box.center_y - box.height / 2) * height,
        (box.center_x + box.width / 2) * width,
        (box.center_y + box.height / 2) * height,
    )


def _crop_bounds(
    box: Box, width: int, height: int, context_scale: float
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = _pixel_box(box, width, height)
    side = max(x2 - x1, y2 - y1) * context_scale
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    left = max(0, round(center_x - side / 2))
    top = max(0, round(center_y - side / 2))
    right = min(width, round(center_x + side / 2))
    bottom = min(height, round(center_y + side / 2))
    if right <= left or bottom <= top:
        raise ValueError("crop has no area")
    return left, top, right, bottom


def _labels_in_crop(
    boxes: list[Box],
    bounds: tuple[int, int, int, int],
    width: int,
    height: int,
) -> list[str]:
    left, top, right, bottom = bounds
    crop_width, crop_height = right - left, bottom - top
    labels = []
    for box in boxes:
        x1, y1, x2, y2 = _pixel_box(box, width, height)
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        if not (left <= center_x <= right and top <= center_y <= bottom):
            continue
        clipped_x1, clipped_y1 = max(left, x1), max(top, y1)
        clipped_x2, clipped_y2 = min(right, x2), min(bottom, y2)
        normalized_width = (clipped_x2 - clipped_x1) / crop_width
        normalized_height = (clipped_y2 - clipped_y1) / crop_height
        normalized_x = ((clipped_x1 + clipped_x2) / 2 - left) / crop_width
        normalized_y = ((clipped_y1 + clipped_y2) / 2 - top) / crop_height
        labels.append(
            f"{box.class_id} {normalized_x:.6f} {normalized_y:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )
    return labels


def _copy_base_dataset(
    base_root: Path, working: Path, manifest_rows: list[dict[str, str]]
) -> Counter[str]:
    counts: Counter[str] = Counter()
    with (base_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        base_manifest = {row["processed_filename"]: row for row in csv.DictReader(handle)}
    for split in ("train", "val", "test"):
        for source_image in sorted((base_root / "images" / split).glob("*")):
            output_name = f"base_{source_image.name}"
            source_label = base_root / "labels" / split / f"{source_image.stem}.txt"
            image_dir, label_dir = working / "images" / split, working / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, image_dir / output_name)
            shutil.copy2(source_label, label_dir / f"{Path(output_name).stem}.txt")
            manifest_rows.append(
                {
                    "filename": output_name,
                    "split": split,
                    "source_dataset_id": base_root.name,
                    "source_path": str(source_image.relative_to(base_root)),
                    "group_id": base_manifest[source_image.name]["group_id"],
                    "sample_type": "base_replay",
                }
            )
            counts[split] += 1
    return counts


def build_headwear_finetune_dataset(root: Path, config_path: Path) -> tuple[Path, dict[str, Any]]:
    config = load_headwear_config(config_path)
    base_root = root / "data" / "processed" / config["base_dataset_id"]
    source_root = root / "data" / "raw" / config["headwear_source_id"]
    output_root = root / "data" / "processed" / config["dataset_id"]
    if not (base_root / "manifest.csv").is_file():
        raise FileNotFoundError(f"base dataset is incomplete: {base_root}")

    source_names = load_class_names(source_root / "data.yaml")
    expected_names = set(config["source_mapping"])
    if set(source_names) != expected_names:
        raise ValueError(f"unexpected source classes: {source_names}")
    records, issues = discover_records(source_root, len(source_names), 0.0005)
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        raise ValueError(f"source audit contains {len(errors)} errors")

    target_ids = {name: index for index, name in enumerate(config["target_classes"])}
    source_to_target = {
        source_names.index(source): target_ids[target]
        for source, target in config["source_mapping"].items()
    }
    normalized = [
        NormalizedRecord(
            source=record,
            boxes=[
                Box(
                    source_to_target[box.class_id],
                    box.center_x,
                    box.center_y,
                    box.width,
                    box.height,
                )
                for box in record.boxes
            ],
        )
        for record in records
    ]
    groups = assign_group_ids(normalized, int(config["near_duplicate_hamming_distance"]))
    assign_splits(
        groups, config["split_ratios"], len(config["target_classes"]), int(config["seed"])
    )

    candidates_by_class: dict[int, list[CropCandidate]] = {0: [], 2: []}
    for record in normalized:
        for index, box in enumerate(record.boxes):
            anchor_pixels = max(
                box.width * record.source.width,
                box.height * record.source.height,
            )
            if box.class_id in candidates_by_class and anchor_pixels >= float(
                config["minimum_anchor_pixels"]
            ):
                candidates_by_class[box.class_id].append(CropCandidate(record, box, index))
    randomizer = random.Random(int(config["seed"]))
    selected: list[CropCandidate] = []
    limit = int(config["samples_per_source_class"])
    for candidates in candidates_by_class.values():
        candidates.sort(key=lambda item: (item.record.source.relative_image, item.anchor_index))
        randomizer.shuffle(candidates)
        selected.extend(candidates[:limit])

    working = output_root.parent / f".{output_root.name}.building"
    backup = output_root.parent / f".{output_root.name}.previous"
    if working.exists():
        shutil.rmtree(working)
    working.mkdir(parents=True)
    manifest_rows: list[dict[str, str]] = []
    split_counts = _copy_base_dataset(base_root, working, manifest_rows)
    crop_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    for candidate in sorted(
        selected,
        key=lambda item: (item.record.split, item.record.source.relative_image, item.anchor_index),
    ):
        record = candidate.record
        output_split = "challenge" if record.split == "test" else record.split
        digest = hashlib.sha256(
            f"{record.source.relative_image}:{candidate.anchor_index}".encode()
        ).hexdigest()[:20]
        output_name = f"headwear_{digest}.jpg"
        image_dir, label_dir = working / "images" / output_split, working / "labels" / output_split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(record.source.image_path) as image:
            image = image.convert("RGB")
            bounds = _crop_bounds(
                candidate.anchor, image.width, image.height, float(config["crop_context_scale"])
            )
            labels = _labels_in_crop(record.boxes, bounds, image.width, image.height)
            image.crop(bounds).save(image_dir / output_name, quality=95)
        (label_dir / f"{Path(output_name).stem}.txt").write_text(
            "\n".join(labels) + "\n", encoding="utf-8"
        )
        anchor_class = config["target_classes"][candidate.anchor.class_id]
        class_counts[anchor_class] += 1
        crop_counts[output_split] += 1
        split_counts[output_split] += 1
        manifest_rows.append(
            {
                "filename": output_name,
                "split": output_split,
                "source_dataset_id": config["headwear_source_id"],
                "source_path": record.source.relative_image,
                "group_id": record.group_id,
                "sample_type": anchor_class,
            }
        )

    external_group_splits: dict[str, set[str]] = {}
    for row in manifest_rows:
        if row["source_dataset_id"] != config["headwear_source_id"]:
            continue
        external_group_splits.setdefault(row["group_id"], set()).add(row["split"])
    leaking_groups = {
        group_id: splits for group_id, splits in external_group_splits.items() if len(splits) > 1
    }
    if leaking_groups:
        raise ValueError(f"generated headwear splits contain {len(leaking_groups)} leaking groups")

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(config["target_classes"])),
    }
    challenge_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/challenge",
        "names": dict(enumerate(config["target_classes"])),
    }
    (working / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (working / "data_headwear_challenge.yaml").write_text(
        yaml.safe_dump(challenge_yaml, sort_keys=False), encoding="utf-8"
    )
    with (working / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {
        "dataset_id": config["dataset_id"],
        "base_dataset_id": config["base_dataset_id"],
        "headwear_source_id": config["headwear_source_id"],
        "split_image_counts": dict(sorted(split_counts.items())),
        "headwear_crop_counts": dict(sorted(crop_counts.items())),
        "headwear_anchor_counts": dict(sorted(class_counts.items())),
        "source_group_count": len(groups),
        "generated_headwear_group_leakage_count": len(leaking_groups),
        "source_audit_error_count": len(errors),
    }
    (working / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if backup.exists():
        shutil.rmtree(backup)
    if output_root.exists():
        output_root.rename(backup)
    working.rename(output_root)
    if backup.exists():
        shutil.rmtree(backup)
    return output_root, summary
