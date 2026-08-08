from pathlib import Path

import pytest

from construction_safety.datasets import dataset_presence, load_registry


def test_registry_loads_all_roadmap_sources() -> None:
    root = Path(__file__).resolve().parents[1]
    sources = load_registry(root / "config" / "dataset_registry.csv")
    assert len(sources) == 10
    assert [source.source_id for source in sources[:3]] == [
        "ppe_detection_zl3mi",
        "construction_management",
        "hard_hat_workers",
    ]


def test_dataset_presence_uses_expected_directory(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = load_registry(root / "config" / "dataset_registry.csv")[0]
    (tmp_path / source.expected_directory).mkdir()
    assert dataset_presence([source], tmp_path) == [(source, True)]


def test_registry_rejects_duplicate_ids(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text(
        "source_id,project_name,project_url,priority,stage,expected_directory,relevant_classes,role,main_warning\n"
        "same,A,https://a,1,primary,a,person,role,warning\n"
        "same,B,https://b,2,primary,b,person,role,warning\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate source_id"):
        load_registry(registry)
