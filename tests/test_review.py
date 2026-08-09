import csv
from pathlib import Path

from PIL import Image

from construction_safety.review import apply_review


def test_review_builds_approved_group_safe_subset(tmp_path: Path) -> None:
    source = tmp_path / "processed" / "fixture_v1"
    (source / "review_queue").mkdir(parents=True)
    (source / "data.yaml").write_text(
        "names:\n  0: person\n  1: hardhat\n  2: safety_vest\n", encoding="utf-8"
    )
    review_fields = [
        "page",
        "slot",
        "processed_filename",
        "split",
        "group_id",
        "original_relative_path",
        "classes",
        "review_status",
        "notes",
    ]
    manifest_fields = [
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
    review_rows = []
    manifest_rows = []
    for index in range(302):
        split = ("train", "val", "test")[index % 3]
        name = f"image_{index}.jpg"
        group = "bad_group" if index in {0, 1} else f"group_{index}"
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (index % 255, 0, 0)).save(image_dir / name)
        (label_dir / f"image_{index}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        review_rows.append(
            {
                "page": str(index // 20 + 1),
                "slot": str(index % 20 + 1),
                "processed_filename": name,
                "split": split,
                "group_id": group,
                "original_relative_path": name,
                "classes": "person",
                "review_status": "pending",
                "notes": "",
            }
        )
        manifest_rows.append(
            {
                "processed_filename": name,
                "split": split,
                "group_id": group,
                "source_id": "fixture",
                "original_relative_path": name,
                "original_filename": name,
                "original_split": split,
                "sha256": str(index),
                "perceptual_hash": str(index),
                "source_stem": f"stem_{index}",
                "target_class_ids": "0",
                "box_count": "1",
                "review_selected": "true",
            }
        )
    with (source / "review_queue" / "review_queue.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=review_fields)
        writer.writeheader()
        writer.writerows(review_rows)
    with (source / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    config = {
        "dataset_id": "fixture_v1",
        "smoke_dataset_id": "fixture_smoke_v1",
        "expected_review_count": 302,
        "reviewed_pages": list(range(1, 17)),
        "default_status": "approved",
        "reject_entire_group": True,
        "rejection_reason": "invalid_annotation",
        "rejected_page_slots": {1: [1]},
    }
    output = tmp_path / "processed" / "fixture_smoke_v1"

    result = apply_review(source, output, config)

    assert result.summary["approved_image_count"] == 300
    assert result.summary["rejected_image_count"] == 2
    assert result.summary["rejected_group_count"] == 1
    assert result.summary["review_gate_passed"] is True
    assert (output / "data.yaml").is_file()
    assert len(list((output / "images").glob("*/*.jpg"))) == 300
    decisions = list(csv.DictReader((output / "review_decisions.csv").open(encoding="utf-8")))
    assert decisions[0]["notes"] == "invalid_annotation"
    assert decisions[1]["notes"].startswith("related_group_rejection:")
