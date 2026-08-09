from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from construction_safety.association import Box
from construction_safety.inference import resolve_device
from construction_safety.manifests import sha256_file
from construction_safety.tracking import TrackedPerson, tracked_people_from_result


@dataclass(frozen=True)
class MotRecord:
    frame: int
    track_id: int
    box: Box
    confidence: float = 1.0


@dataclass(frozen=True)
class TrackingVideoConfig:
    source: Path
    output_dir: Path
    person_model: str
    tracker: Path
    device: str = "auto"
    image_size: int = 640
    confidence: float = 0.10
    iou_threshold: float = 0.50
    max_frames: int | None = None
    codec: str = "mp4v"
    ground_truth_mot: Path | None = None
    display: bool = False
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be greater than zero and at most one")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided")
        if len(self.codec) != 4:
            raise ValueError("codec must contain four characters")


def tracking_output_paths(config: TrackingVideoConfig) -> dict[str, Path]:
    stem = config.source.stem
    return {
        "video": config.output_dir / f"{stem}_tracked.mp4",
        "jsonl": config.output_dir / f"{stem}_tracks.jsonl",
        "mot": config.output_dir / f"{stem}_mot.txt",
        "summary": config.output_dir / f"{stem}_summary.json",
        "validation": config.output_dir / f"{stem}_validation.json",
    }


def read_mot(path: Path) -> dict[int, list[MotRecord]]:
    records: dict[int, list[MotRecord]] = defaultdict(list)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        if len(values) < 6:
            raise ValueError(f"MOT line {line_number} has fewer than six columns")
        frame, track_id = int(float(values[0])), int(float(values[1]))
        left, top, width, height = map(float, values[2:6])
        confidence = float(values[6]) if len(values) > 6 else 1.0
        if frame <= 0 or track_id < 0 or width <= 0 or height <= 0:
            raise ValueError(f"MOT line {line_number} contains invalid geometry or IDs")
        if confidence <= 0:
            continue
        records[frame].append(
            MotRecord(
                frame=frame,
                track_id=track_id,
                box=Box(left, top, left + width, top + height),
                confidence=confidence,
            )
        )
    return dict(records)


def _iou(left: Box, right: Box) -> float:
    intersection = left.intersection_area(right)
    union = left.area + right.area - intersection
    return intersection / union if union else 0.0


def match_frame(
    ground_truth: list[MotRecord],
    predictions: list[MotRecord],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    candidates = [
        (_iou(gt.box, prediction.box), gt_index, prediction_index)
        for gt_index, gt in enumerate(ground_truth)
        for prediction_index, prediction in enumerate(predictions)
    ]
    matches = []
    matched_ground_truth: set[int] = set()
    matched_predictions: set[int] = set()
    for iou, gt_index, prediction_index in sorted(candidates, reverse=True):
        if iou < iou_threshold:
            break
        if gt_index in matched_ground_truth or prediction_index in matched_predictions:
            continue
        matched_ground_truth.add(gt_index)
        matched_predictions.add(prediction_index)
        matches.append((gt_index, prediction_index))
    return matches


def evaluate_mot(
    ground_truth_by_frame: dict[int, list[MotRecord]],
    predictions_by_frame: dict[int, list[MotRecord]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    total_ground_truth = sum(len(records) for records in ground_truth_by_frame.values())
    total_predictions = sum(len(records) for records in predictions_by_frame.values())
    matched_total = 0
    id_switches = 0
    last_prediction_by_gt: dict[int, int] = {}
    observations_by_gt: dict[int, list[tuple[int, bool]]] = defaultdict(list)

    for frame in sorted(set(ground_truth_by_frame) | set(predictions_by_frame)):
        ground_truth = ground_truth_by_frame.get(frame, [])
        predictions = predictions_by_frame.get(frame, [])
        matches = match_frame(ground_truth, predictions, iou_threshold)
        matched_total += len(matches)
        match_by_ground_truth = dict(matches)
        for gt_index, gt in enumerate(ground_truth):
            prediction_index = match_by_ground_truth.get(gt_index)
            observations_by_gt[gt.track_id].append((frame, prediction_index is not None))
            if prediction_index is None:
                continue
            prediction_id = predictions[prediction_index].track_id
            previous_id = last_prediction_by_gt.get(gt.track_id)
            if previous_id is not None and previous_id != prediction_id:
                id_switches += 1
            last_prediction_by_gt[gt.track_id] = prediction_id

    false_negatives = total_ground_truth - matched_total
    false_positives = total_predictions - matched_total
    fragments = 0
    establishment_delays = []
    mostly_tracked = 0
    for observations in observations_by_gt.values():
        was_matched = False
        had_match = False
        matched_frames = 0
        first_frame = observations[0][0]
        first_matched_frame = None
        for frame, is_matched in observations:
            if is_matched:
                matched_frames += 1
                if first_matched_frame is None:
                    first_matched_frame = frame
                if had_match and not was_matched:
                    fragments += 1
                had_match = True
            was_matched = is_matched
        if first_matched_frame is not None:
            establishment_delays.append(first_matched_frame - first_frame + 1)
        if matched_frames / len(observations) >= 0.8:
            mostly_tracked += 1

    track_count = len(observations_by_gt)
    precision = matched_total / total_predictions if total_predictions else 0.0
    recall = matched_total / total_ground_truth if total_ground_truth else 0.0
    mota = (
        1.0 - (false_negatives + false_positives + id_switches) / total_ground_truth
        if total_ground_truth
        else 0.0
    )
    return {
        "iou_threshold": iou_threshold,
        "ground_truth_detections": total_ground_truth,
        "predicted_detections": total_predictions,
        "matched_detections": matched_total,
        "precision": precision,
        "recall": recall,
        "mota": mota,
        "id_switches": id_switches,
        "fragments": fragments,
        "ground_truth_tracks": track_count,
        "mostly_tracked_tracks": mostly_tracked,
        "mostly_tracked_ratio": mostly_tracked / track_count if track_count else 0.0,
        "mean_establishment_frames": (
            sum(establishment_delays) / len(establishment_delays) if establishment_delays else None
        ),
        "max_establishment_frames": max(establishment_delays, default=None),
        "note": "Use the exported MOT file with TrackEval for HOTA and IDF1.",
    }


def _track_color(track_id: int) -> tuple[int, int, int]:
    return (
        50 + (track_id * 47) % 206,
        50 + (track_id * 89) % 206,
        50 + (track_id * 131) % 206,
    )


def _draw_tracks(frame: Any, tracks: list[TrackedPerson], cv2_module: Any) -> None:
    for track in tracks:
        box = track.detection.box
        x1, y1, x2, y2 = map(round, (box.x1, box.y1, box.x2, box.y2))
        color = _track_color(track.track_id)
        cv2_module.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2_module.putText(
            frame,
            f"ID {track.track_id} | person {track.detection.confidence:.2f}",
            (x1, max(20, y1 - 6)),
            cv2_module.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2_module.LINE_AA,
        )


def run_tracking_video(config: TrackingVideoConfig) -> dict[str, Any]:
    if not config.source.is_file():
        raise FileNotFoundError(f"video does not exist: {config.source}")
    if not config.tracker.is_file():
        raise FileNotFoundError(f"tracker configuration does not exist: {config.tracker}")
    if config.ground_truth_mot is not None and not config.ground_truth_mot.is_file():
        raise FileNotFoundError(f"ground truth does not exist: {config.ground_truth_mot}")

    paths = tracking_output_paths(config)
    material_outputs = [paths["video"], paths["jsonl"], paths["mot"], paths["summary"]]
    if not config.overwrite and any(path.exists() for path in material_outputs):
        raise FileExistsError("tracking output already exists; use --overwrite to replace it")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    import cv2
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(config.source))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {config.source}")
    width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    writer = cv2.VideoWriter(
        str(paths["video"]),
        cv2.VideoWriter_fourcc(*config.codec),
        source_fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"could not create output video: {paths['video']}")

    device = resolve_device(config.device)
    model = YOLO(config.person_model)
    if "person" not in model.names.values():
        capture.release()
        writer.release()
        raise ValueError("person model does not expose a person class")
    person_class_id = next(class_id for class_id, name in model.names.items() if name == "person")

    frames = 0
    inference_seconds = 0.0
    unique_track_ids: set[int] = set()
    predictions_by_frame: dict[int, list[MotRecord]] = {}
    try:
        with (
            paths["jsonl"].open("w", encoding="utf-8") as jsonl_handle,
            paths["mot"].open("w", encoding="utf-8") as mot_handle,
        ):
            while config.max_frames is None or frames < config.max_frames:
                success, frame = capture.read()
                if not success:
                    break
                frame_number = frames + 1
                started = time.perf_counter()
                result = model.track(
                    source=frame,
                    persist=True,
                    tracker=str(config.tracker),
                    classes=[person_class_id],
                    imgsz=config.image_size,
                    conf=config.confidence,
                    device=device,
                    verbose=False,
                )[0]
                inference_seconds += time.perf_counter() - started
                tracks = tracked_people_from_result(result)
                predictions_by_frame[frame_number] = []
                for track in tracks:
                    unique_track_ids.add(track.track_id)
                    box = track.detection.box
                    record = MotRecord(
                        frame=frame_number,
                        track_id=track.track_id,
                        box=box,
                        confidence=track.detection.confidence,
                    )
                    predictions_by_frame[frame_number].append(record)
                    jsonl_handle.write(
                        json.dumps(
                            {
                                "frame": frame_number,
                                "timestamp_seconds": (frame_number - 1) / source_fps,
                                "track_id": track.track_id,
                                "person_confidence": round(track.detection.confidence, 6),
                                "box_xyxy": [
                                    round(box.x1, 3),
                                    round(box.y1, 3),
                                    round(box.x2, 3),
                                    round(box.y2, 3),
                                ],
                            }
                        )
                        + "\n"
                    )
                    mot_handle.write(
                        f"{frame_number},{track.track_id},{box.x1:.3f},{box.y1:.3f},"
                        f"{box.width:.3f},{box.height:.3f},{track.detection.confidence:.6f},"
                        "-1,-1,-1\n"
                    )
                _draw_tracks(frame, tracks, cv2)
                writer.write(frame)
                frames += 1
                if config.display:
                    cv2.imshow("North Star - ByteTrack Validation", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    finally:
        capture.release()
        writer.release()
        if config.display:
            cv2.destroyAllWindows()

    model_path = Path(config.person_model)
    summary: dict[str, Any] = {
        "config": {
            **asdict(config),
            "source": str(config.source),
            "output_dir": str(config.output_dir),
            "tracker": str(config.tracker),
            "ground_truth_mot": str(config.ground_truth_mot) if config.ground_truth_mot else None,
        },
        "source_sha256": sha256_file(config.source),
        "person_model_sha256": sha256_file(model_path) if model_path.is_file() else None,
        "tracker_sha256": sha256_file(config.tracker),
        "frames_processed": frames,
        "source_fps": source_fps,
        "unique_track_ids": len(unique_track_ids),
        "tracked_detections": sum(len(records) for records in predictions_by_frame.values()),
        "average_inference_ms": inference_seconds * 1000.0 / frames if frames else 0.0,
        "inference_fps": frames / inference_seconds if inference_seconds else 0.0,
        "outputs": {name: str(path) for name, path in paths.items() if name != "validation"},
    }
    if config.ground_truth_mot is not None:
        validation = evaluate_mot(
            read_mot(config.ground_truth_mot),
            predictions_by_frame,
            iou_threshold=config.iou_threshold,
        )
        paths["validation"].write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        summary["validation"] = validation
        summary["outputs"]["validation"] = str(paths["validation"])
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
