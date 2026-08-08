from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def load_class_selection_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {
        "source_dataset_id",
        "dataset_id",
        "class_mapping",
        "keep_images_without_selected_boxes",
    }
    if not isinstance(config, dict) or required - config.keys():
        raise ValueError("class-selection configuration is incomplete")
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_classes(source_root: Path, output_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    source_yaml = yaml.safe_load((source_root / "data.yaml").read_text(encoding="utf-8"))
    source_names = {int(key): value for key, value in source_yaml["names"].items()}
    source_ids = {name: class_id for class_id, name in source_names.items()}
    target_names = list(config["class_mapping"].values())
    if len(set(target_names)) != len(target_names):
        raise ValueError("target class names must be unique")
    target_ids = {name: class_id for class_id, name in enumerate(target_names)}
    id_mapping = {
        source_ids[source_name]: target_ids[target_name]
        for source_name, target_name in config["class_mapping"].items()
    }

    working = output_root.parent / f".{output_root.name}.building"
    backup = output_root.parent / f".{output_root.name}.previous"
    if working.exists():
        shutil.rmtree(working)
    working.mkdir(parents=True)
    manifest_rows: list[dict[str, str]] = []
    with (source_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        source_manifest = list(csv.DictReader(handle))
    rejected_groups: set[str] = set()
    review_dataset_id = config.get("exclude_rejected_groups_from")
    if review_dataset_id:
        review_csv = (
            source_root.parent / str(review_dataset_id) / "review_queue" / "review_queue.csv"
        )
        if not review_csv.is_file():
            raise FileNotFoundError(f"review decisions are missing: {review_csv}")
        with review_csv.open(newline="", encoding="utf-8") as handle:
            review_rows = list(csv.DictReader(handle))
        rejected_groups = {
            row["group_id"] for row in review_rows if row["review_status"] == "rejected"
        }
    split_counts: Counter[str] = Counter()
    box_counts: Counter[str] = Counter()
    empty_count = 0
    excluded_group_count = 0
    for row in source_manifest:
        if row["group_id"] in rejected_groups:
            excluded_group_count += 1
            continue
        split = row["split"]
        filename = row["processed_filename"]
        source_image = source_root / "images" / split / filename
        source_label = source_root / "labels" / split / f"{Path(filename).stem}.txt"
        selected: list[str] = []
        selected_ids: set[int] = set()
        for line in source_label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            old_id = int(parts[0])
            if old_id in id_mapping:
                new_id = id_mapping[old_id]
                selected.append(" ".join([str(new_id), *parts[1:]]))
                selected_ids.add(new_id)
                box_counts[target_names[new_id]] += 1
        if not selected and not config["keep_images_without_selected_boxes"]:
            continue
        if not selected:
            empty_count += 1
        image_dir = working / "images" / split
        label_dir = working / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, image_dir / filename)
        (label_dir / source_label.name).write_text(
            "\n".join(selected) + ("\n" if selected else ""), encoding="utf-8"
        )
        updated = dict(row)
        updated["source_dataset_id"] = config["source_dataset_id"]
        updated["selected_target_class_ids"] = "|".join(
            str(value) for value in sorted(selected_ids)
        )
        updated["selected_box_count"] = str(len(selected))
        manifest_rows.append(updated)
        split_counts[split] += 1

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {class_id: name for class_id, name in enumerate(target_names)},
    }
    (working / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    fields = list(manifest_rows[0])
    with (working / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    group_splits: dict[str, set[str]] = {}
    for row in manifest_rows:
        group_splits.setdefault(row["group_id"], set()).add(row["split"])
    leakage = sum(len(splits) > 1 for splits in group_splits.values())
    if leakage:
        raise ValueError(f"group leakage detected: {leakage}")
    summary = {
        "source_dataset_id": config["source_dataset_id"],
        "dataset_id": config["dataset_id"],
        "image_count": len(manifest_rows),
        "empty_label_image_count": empty_count,
        "excluded_rejected_group_image_count": excluded_group_count,
        "excluded_rejected_group_count": len(rejected_groups),
        "split_image_counts": dict(sorted(split_counts.items())),
        "class_box_counts": dict(sorted(box_counts.items())),
        "group_leakage_violation_count": leakage,
        "manifest_sha256": _sha256(working / "manifest.csv"),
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
    return summary


def package_dataset(dataset_root: Path, archive_path: Path) -> dict[str, Any]:
    if not (dataset_root / "data.yaml").is_file() or not (dataset_root / "manifest.csv").is_file():
        raise FileNotFoundError(f"processed dataset is incomplete: {dataset_root}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    working = archive_path.with_suffix(archive_path.suffix + ".building")
    if working.exists():
        working.unlink()
    file_count = 0
    with zipfile.ZipFile(
        working, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for path in sorted(dataset_root.rglob("*")):
            if not path.is_file() or path.name.endswith(".cache") or path.name == ".DS_Store":
                continue
            archive.write(path, Path(dataset_root.name) / path.relative_to(dataset_root))
            file_count += 1
    working.replace(archive_path)
    checksum = _sha256(archive_path)
    archive_path.with_suffix(archive_path.suffix + ".sha256").write_text(
        f"{checksum}  {archive_path.name}\n", encoding="utf-8"
    )
    return {
        "archive": str(archive_path),
        "sha256": checksum,
        "file_count": file_count,
        "size_bytes": archive_path.stat().st_size,
    }
