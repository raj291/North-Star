from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ReviewResult:
    source_dataset_id: str
    smoke_dataset_id: str
    output_root: Path
    summary: dict[str, Any]


def load_review_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("review configuration root must be a mapping")
    required = {
        "dataset_id",
        "smoke_dataset_id",
        "expected_review_count",
        "reviewed_pages",
        "default_status",
        "reject_entire_group",
        "rejection_reason",
        "rejected_page_slots",
    }
    missing = required - document.keys()
    if missing:
        raise ValueError(f"review configuration is missing: {', '.join(sorted(missing))}")
    if document["default_status"] != "approved":
        raise ValueError("default_status must be approved for a fully reviewed queue")
    return document


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_review_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> None:
    expected = int(config["expected_review_count"])
    if len(rows) != expected:
        raise ValueError(f"expected {expected} review rows, found {len(rows)}")
    configured_pages = {int(page) for page in config["reviewed_pages"]}
    actual_pages = {int(row["page"]) for row in rows}
    if actual_pages != configured_pages:
        expected_pages = sorted(configured_pages)
        found_pages = sorted(actual_pages)
        raise ValueError(f"reviewed page mismatch: expected {expected_pages}, found {found_pages}")
    identities = {(int(row["page"]), int(row["slot"])) for row in rows}
    if len(identities) != len(rows):
        raise ValueError("review queue contains duplicate page/slot identities")


def _apply_decisions(
    rows: list[dict[str, str]], config: dict[str, Any]
) -> tuple[list[dict[str, str]], set[str], int]:
    by_identity = {(int(row["page"]), int(row["slot"])): row for row in rows}
    explicit: set[tuple[int, int]] = set()
    for page, slots in config["rejected_page_slots"].items():
        for slot in slots:
            identity = (int(page), int(slot))
            if identity not in by_identity:
                raise ValueError(f"rejected review item does not exist: page {page}, slot {slot}")
            explicit.add(identity)
    rejected_groups = {by_identity[identity]["group_id"] for identity in explicit}
    reason = str(config["rejection_reason"])
    decided: list[dict[str, str]] = []
    for row in rows:
        updated = dict(row)
        identity = (int(row["page"]), int(row["slot"]))
        group_rejected = bool(config["reject_entire_group"]) and row["group_id"] in rejected_groups
        if identity in explicit:
            updated["review_status"] = "rejected"
            updated["notes"] = reason
        elif group_rejected:
            updated["review_status"] = "rejected"
            updated["notes"] = f"related_group_rejection:{reason}"
        else:
            updated["review_status"] = "approved"
            updated["notes"] = "visually_reviewed"
        decided.append(updated)
    return decided, rejected_groups, len(explicit)


def _copy_subset(
    approved: list[dict[str, str]], source_root: Path, working_root: Path, output_root: Path
) -> tuple[Counter[str], Counter[str]]:
    split_images: Counter[str] = Counter()
    class_boxes: Counter[str] = Counter()
    class_names = yaml.safe_load((source_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    normalized_names = {int(key): value for key, value in class_names.items()}
    for split in ("train", "val", "test"):
        (working_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (working_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for row in approved:
        split = row["split"]
        filename = row["processed_filename"]
        source_image = source_root / "images" / split / filename
        source_label = source_root / "labels" / split / f"{Path(filename).stem}.txt"
        if not source_image.is_file() or not source_label.is_file():
            raise FileNotFoundError(f"missing processed image/label pair for {filename}")
        shutil.copy2(source_image, working_root / "images" / split / filename)
        shutil.copy2(source_label, working_root / "labels" / split / source_label.name)
        split_images[split] += 1
        for line in source_label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_boxes[normalized_names[int(line.split()[0])]] += 1
    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": normalized_names,
    }
    (working_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    return split_images, class_boxes


def apply_review(source_root: Path, output_root: Path, config: dict[str, Any]) -> ReviewResult:
    if source_root.name != config["dataset_id"]:
        raise ValueError("dataset_id does not match the source processed directory")
    review_csv = source_root / "review_queue" / "review_queue.csv"
    manifest_csv = source_root / "manifest.csv"
    rows = _read_csv(review_csv)
    _validate_review_rows(rows, config)
    decided, rejected_groups, explicit_count = _apply_decisions(rows, config)
    approved = [row for row in decided if row["review_status"] == "approved"]
    rejected = [row for row in decided if row["review_status"] == "rejected"]
    if len(approved) < 300:
        raise ValueError(
            f"review gate failed: only {len(approved)} approved images; at least 300 required"
        )

    working_root = output_root.parent / f".{output_root.name}.building"
    backup_root = output_root.parent / f".{output_root.name}.previous"
    if working_root.exists():
        shutil.rmtree(working_root)
    working_root.mkdir(parents=True)
    split_images, class_boxes = _copy_subset(approved, source_root, working_root, output_root)

    fields = list(decided[0])
    _write_csv(working_root / "review_decisions.csv", decided, fields)

    manifest = _read_csv(manifest_csv)
    approved_names = {row["processed_filename"] for row in approved}
    subset_manifest = [row for row in manifest if row["processed_filename"] in approved_names]
    if len(subset_manifest) != len(approved):
        raise ValueError("approved review rows do not match the processed manifest")
    manifest_fields = list(subset_manifest[0])
    _write_csv(working_root / "manifest.csv", subset_manifest, manifest_fields)
    manifest_hash = _sha256(working_root / "manifest.csv")

    group_splits: dict[str, set[str]] = {}
    for row in subset_manifest:
        group_splits.setdefault(row["group_id"], set()).add(row["split"])
    leakage = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leakage:
        raise ValueError(f"group leakage detected in smoke subset: {len(leakage)} groups")

    summary: dict[str, Any] = {
        "source_dataset_id": config["dataset_id"],
        "smoke_dataset_id": config["smoke_dataset_id"],
        "reviewed_image_count": len(decided),
        "approved_image_count": len(approved),
        "rejected_image_count": len(rejected),
        "explicit_rejection_count": explicit_count,
        "rejected_group_count": len(rejected_groups),
        "split_image_counts": dict(sorted(split_images.items())),
        "class_box_counts": dict(sorted(class_boxes.items())),
        "group_leakage_violation_count": 0,
        "manifest_sha256": manifest_hash,
        "review_gate_passed": True,
    }
    (working_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = f"""# Reviewed Smoke Dataset: {config["smoke_dataset_id"]}

- Reviewed images: {len(decided):,}
- Approved images: {len(approved):,}
- Rejected images: {len(rejected):,}
- Explicit bad examples: {explicit_count:,}
- Rejected related-image groups: {len(rejected_groups):,}
- Group leakage violations: 0
- Review gate: **passed** (minimum 300 approved images)
- Manifest SHA-256: `{manifest_hash}`

## Split counts

| Split | Images |
|---|---:|
| Train | {split_images["train"]:,} |
| Validation | {split_images["val"]:,} |
| Test | {split_images["test"]:,} |

This subset contains only normalized records inspected in the 25-page review queue. Related
records belonging to a rejected group were excluded together.
"""
    (working_root / "review_report.md").write_text(report, encoding="utf-8")

    if backup_root.exists():
        shutil.rmtree(backup_root)
    if output_root.exists():
        output_root.rename(backup_root)
    working_root.rename(output_root)
    if backup_root.exists():
        shutil.rmtree(backup_root)
    _write_csv(review_csv, decided, fields)
    return ReviewResult(config["dataset_id"], config["smoke_dataset_id"], output_root, summary)
