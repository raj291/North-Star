import csv
from pathlib import Path

from PIL import Image

from construction_safety.normalization import normalize_dataset


def make_pair(root: Path, split: str, name: str, color: tuple[int, int, int], label: str) -> None:
    image_path = root / split / "images" / f"{name}.jpg"
    label_path = root / split / "labels" / f"{name}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color).save(image_path)
    label_path.write_text(label, encoding="utf-8")


def test_normalization_maps_classes_and_prevents_group_leakage(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "source"
    source.mkdir(parents=True)
    (source / "data.yaml").write_text(
        "names: [Gloves, head, helmet, person, vest]\n", encoding="utf-8"
    )
    make_pair(
        source, "train", "scene_a.rf.one", (255, 0, 0), "3 0.5 0.5 0.8 0.8\n2 0.5 0.2 0.2 0.2\n"
    )
    make_pair(source, "valid", "scene_a.rf.two", (250, 0, 0), "3 0.5 0.5 0.8 0.8\n")
    make_pair(source, "test", "scene_b.rf.one", (0, 255, 0), "4 0.5 0.5 0.4 0.5\n")
    make_pair(source, "train", "negative.rf.one", (0, 0, 255), "0 0.5 0.5 0.2 0.2\n")
    config = {
        "dataset_id": "fixture_v1",
        "source_id": "source",
        "target_classes": ["person", "hardhat", "safety_vest"],
        "class_mapping": {"person": "person", "helmet": "hardhat", "vest": "safety_vest"},
        "rejected_classes": ["Gloves", "head"],
        "exclude_images": [],
        "include_images_without_target_boxes": False,
        "deduplicate_exact_images": True,
        "near_duplicate_hamming_distance": 0,
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "seed": 7,
        "review_queue_size": 3,
        "review_samples_per_class": 1,
    }
    output = tmp_path / "processed" / "fixture_v1"

    result = normalize_dataset(source, output, config)

    assert result.summary["processed_image_count"] == 3
    assert result.summary["excluded_without_target_boxes"] == 1
    assert result.summary["leakage_violation_count"] == 0
    scene_a_splits = {
        record.split for record in result.records if record.source.source_stem == "scene_a"
    }
    assert len(scene_a_splits) == 1
    assert (output / "data.yaml").is_file()
    assert (output / "manifest.csv").is_file()
    with (output / "review_queue/review_queue.csv").open(newline="", encoding="utf-8") as handle:
        review_rows = list(csv.DictReader(handle))
    assert review_rows[0]["page"] == "1"
    assert review_rows[0]["slot"] == "1"
    assert review_rows[0]["original_relative_path"]
    labels = list((output / "labels").glob("*/*.txt"))
    assert labels
    class_ids = {line.split()[0] for path in labels for line in path.read_text().splitlines()}
    assert class_ids <= {"0", "1", "2"}
