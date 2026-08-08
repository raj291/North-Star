from pathlib import Path
from types import SimpleNamespace

import pytest

from construction_safety.inference import (
    VideoInferenceConfig,
    detections_from_result,
    output_paths,
)


class FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self.values = values

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self) -> list[object]:
        return self.values


class FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = FakeTensor([[10.12345, 20.0, 30.0, 40.98765]])
        self.conf = FakeTensor([0.91234567])
        self.cls = FakeTensor([1.0])

    def __len__(self) -> int:
        return 1


def test_video_config_rejects_invalid_sampling() -> None:
    with pytest.raises(ValueError, match="frame_stride"):
        VideoInferenceConfig(
            source=Path("input.mp4"),
            model=Path("best.pt"),
            output_dir=Path("outputs"),
            frame_stride=0,
        )


def test_output_paths_preserve_source_stem() -> None:
    config = VideoInferenceConfig(
        source=Path("site-camera-01.mov"),
        model=Path("best.pt"),
        output_dir=Path("outputs/site-camera-01"),
    )
    assert output_paths(config) == (
        Path("outputs/site-camera-01/site-camera-01_annotated.mp4"),
        Path("outputs/site-camera-01/site-camera-01_detections.jsonl"),
        Path("outputs/site-camera-01/site-camera-01_summary.json"),
    )


def test_detections_are_serializable_and_named() -> None:
    result = SimpleNamespace(
        boxes=FakeBoxes(), names={0: "hardhat", 1: "safety_vest"}
    )
    assert detections_from_result(result) == [
        {
            "class_id": 1,
            "class_name": "safety_vest",
            "confidence": 0.912346,
            "box_xyxy": [10.123, 20.0, 30.0, 40.988],
        }
    ]
