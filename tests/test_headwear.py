from pathlib import Path

import pytest
import yaml

from construction_safety.audit import Box
from construction_safety.headwear import _crop_bounds, _labels_in_crop, load_headwear_config


def test_headwear_config_preserves_target_order(tmp_path: Path) -> None:
    document = {
        "dataset_id": "target",
        "base_dataset_id": "base",
        "headwear_source_id": "source",
        "target_classes": ["hardhat", "safety_vest", "unprotected_head"],
        "source_mapping": {"helmet": "hardhat", "head": "unprotected_head"},
        "crop_context_scale": 1.6,
        "minimum_anchor_pixels": 32,
        "samples_per_source_class": 100,
        "near_duplicate_hamming_distance": 4,
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "seed": 42,
    }
    path = tmp_path / "headwear.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert load_headwear_config(path) == document


def test_headwear_config_rejects_reordered_classes(tmp_path: Path) -> None:
    path = tmp_path / "headwear.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "dataset_id": "target",
                "base_dataset_id": "base",
                "headwear_source_id": "source",
                "target_classes": ["unprotected_head", "hardhat", "safety_vest"],
                "source_mapping": {"helmet": "hardhat", "head": "unprotected_head"},
                "crop_context_scale": 1.6,
                "minimum_anchor_pixels": 32,
                "samples_per_source_class": 100,
                "near_duplicate_hamming_distance": 4,
                "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="approved three-class order"):
        load_headwear_config(path)


def test_crop_label_is_rebased_to_crop_coordinates() -> None:
    anchor = Box(class_id=2, center_x=0.5, center_y=0.5, width=0.2, height=0.2)
    bounds = _crop_bounds(anchor, width=100, height=100, context_scale=2.0)
    assert bounds == (30, 30, 70, 70)
    assert _labels_in_crop([anchor], bounds, 100, 100) == ["2 0.500000 0.500000 0.500000 0.500000"]
