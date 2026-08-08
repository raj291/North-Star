from pathlib import Path

import yaml

from construction_safety.transforms import load_class_selection_config, package_dataset


def test_load_class_selection_config(tmp_path: Path) -> None:
    path = tmp_path / "classes.yaml"
    document = {
        "source_dataset_id": "source",
        "dataset_id": "target",
        "class_mapping": {"hardhat": "hardhat"},
        "keep_images_without_selected_boxes": True,
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert load_class_selection_config(path) == document


def test_package_dataset_excludes_cache_files(tmp_path: Path) -> None:
    import zipfile

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "data.yaml").write_text("names: {0: hardhat}\n", encoding="utf-8")
    (dataset / "manifest.csv").write_text("processed_filename\n", encoding="utf-8")
    (dataset / "train.cache").write_text("generated", encoding="utf-8")
    archive = tmp_path / "dataset.zip"

    result = package_dataset(dataset, archive)

    assert result["file_count"] == 2
    with zipfile.ZipFile(archive) as packaged:
        assert "dataset/train.cache" not in packaged.namelist()
