from pathlib import Path

from PIL import Image

from construction_safety.audit import audit_dataset, parse_yolo_label


def write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color).save(path)


def write_label(path: Path, content: str = "0 0.5 0.5 0.5 0.5\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_parse_yolo_label_flags_invalid_and_small_boxes(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text(
        "0 0.5 0.5 0.01 0.01\n3 0.5 0.5 0.2 0.2\n0 1.1 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    boxes, issues = parse_yolo_label(
        label, 2, "train", "train/images/sample.jpg", "train/labels/sample.txt", 0.0005
    )
    assert len(boxes) == 1
    assert {issue.code for issue in issues} == {
        "extremely_small_box",
        "unknown_class_id",
        "center_out_of_range",
    }


def test_audit_writes_reports_and_detects_cross_split_duplicate(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "fixture"
    source.mkdir(parents=True)
    (source / "data.yaml").write_text("names: [person, helmet, vest]\n", encoding="utf-8")
    write_image(source / "train/images/shared.rf.one.jpg", (255, 0, 0))
    write_label(source / "train/labels/shared.rf.one.txt")
    write_image(source / "valid/images/shared.rf.two.jpg", (255, 0, 0))
    write_label(source / "valid/labels/shared.rf.two.txt")
    output = tmp_path / "audit"

    result = audit_dataset(
        "fixture",
        source,
        output,
        relevant_classes=["person", "helmet", "vest"],
        random_samples=2,
        class_samples=1,
    )

    assert result.summary["image_count"] == 2
    assert result.summary["box_count"] == 2
    assert result.summary["exact_cross_split_clusters"] == 1
    assert result.summary["same_source_stem_cross_split_clusters"] == 1
    assert (output / "summary.json").is_file()
    assert (output / "report.md").is_file()
    assert list((output / "contact_sheets/random").glob("*.png"))
