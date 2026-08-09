from pathlib import Path

import pytest

from construction_safety.association import Box
from construction_safety.tracking_validation import (
    MotRecord,
    evaluate_mot,
    read_mot,
)


def record(frame: int, track_id: int, box: tuple[float, float, float, float]) -> MotRecord:
    return MotRecord(frame=frame, track_id=track_id, box=Box(*box))


def test_read_mot_parses_geometry(tmp_path: Path) -> None:
    path = tmp_path / "gt.txt"
    path.write_text("1,17,10,20,100,200,1,-1,-1,-1\n", encoding="utf-8")
    parsed = read_mot(path)
    assert parsed[1][0].track_id == 17
    assert parsed[1][0].box == Box(10, 20, 110, 220)


def test_tracking_metrics_detect_id_switch_and_fragment() -> None:
    ground_truth = {frame: [record(frame, 1, (10, 10, 110, 210))] for frame in range(1, 5)}
    predictions = {
        1: [record(1, 8, (10, 10, 110, 210))],
        2: [],
        3: [record(3, 9, (10, 10, 110, 210))],
        4: [record(4, 9, (10, 10, 110, 210))],
    }
    metrics = evaluate_mot(ground_truth, predictions)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["id_switches"] == 1
    assert metrics["fragments"] == 1
    assert metrics["mean_establishment_frames"] == 1


def test_tracking_metrics_count_unmatched_predictions() -> None:
    ground_truth = {1: [record(1, 1, (0, 0, 100, 100))]}
    predictions = {1: [record(1, 7, (200, 200, 300, 300))]}
    metrics = evaluate_mot(ground_truth, predictions)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["mota"] == -1.0
