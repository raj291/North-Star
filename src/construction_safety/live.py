from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from construction_safety.association import (
    Box,
    Detection,
    HelmetAssociation,
    associate_hardhats,
)
from construction_safety.events import EventLifecycle, EventState, SQLiteEventStore
from construction_safety.evidence import EvidenceManager, EvidenceObservation
from construction_safety.inference import detections_from_result, resolve_device
from construction_safety.temporal import (
    TemporalHelmetEvaluator,
    TemporalHelmetStatus,
    TrackTemporalSummary,
)
from construction_safety.tracking import TrackedPerson, tracked_people_from_result


@dataclass(frozen=True)
class LiveHelmetConfig:
    ppe_model: Path
    person_model: str
    camera_index: int = 0
    device: str = "auto"
    image_size: int = 640
    person_confidence: float = 0.10
    hardhat_confidence: float = 0.50
    confirmed_hardhat_confidence: float = 0.70
    min_person_height: float = 80.0
    head_fraction: float = 0.3
    tracker: str = "bytetrack.yaml"
    temporal_window_seconds: float = 3.0
    temporal_minimum_track_age_seconds: float = 3.0
    temporal_minimum_valid_observations: int = 12
    temporal_missing_ratio: float = 0.8
    track_retention_seconds: float = 3.0
    mirror: bool = True
    show_head_regions: bool = False
    camera_session: str = "webcam_0"
    event_database: Path | None = None
    evidence_dir: Path | None = None
    max_frames: int | None = None

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be non-negative")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= self.person_confidence <= 1.0:
            raise ValueError("person_confidence must be between 0 and 1")
        if not 0.0 <= self.hardhat_confidence <= 1.0:
            raise ValueError("hardhat_confidence must be between 0 and 1")
        if not self.hardhat_confidence <= self.confirmed_hardhat_confidence <= 1.0:
            raise ValueError("confirmed_hardhat_confidence must be at least hardhat_confidence")
        if self.min_person_height <= 0:
            raise ValueError("min_person_height must be positive")
        if not 0.1 <= self.head_fraction <= 0.6:
            raise ValueError("head_fraction must be between 0.1 and 0.6")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided")
        if not self.camera_session.strip():
            raise ValueError("camera_session must not be empty")
        if self.evidence_dir is not None and self.event_database is None:
            raise ValueError("event_database is required when evidence_dir is configured")


@dataclass(frozen=True)
class LiveHelmetResult:
    frames: int
    average_processing_ms: float
    average_fps: float
    unique_tracks: int
    possible_missing_observations: int
    confirmed_events: int = 0
    resolved_events: int = 0


@dataclass(frozen=True)
class TrackedHelmetObservation:
    tracked_person: TrackedPerson
    association: HelmetAssociation
    temporal: TrackTemporalSummary


def _model_detections(result: Any, class_name: str) -> list[Detection]:
    detections = []
    for record in detections_from_result(result):
        if record["class_name"] != class_name:
            continue
        detections.append(
            Detection(
                box=Box(*record["box_xyxy"]),
                confidence=float(record["confidence"]),
                class_name=class_name,
            )
        )
    return detections


def _integer_box(box: Box) -> tuple[int, int, int, int]:
    return tuple(round(value) for value in (box.x1, box.y1, box.x2, box.y2))


def _draw_label(
    frame: Any,
    cv2_module: Any,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x, y = origin
    font = cv2_module.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (width, height), baseline = cv2_module.getTextSize(text, font, scale, thickness)
    label_top = max(0, y - height - baseline - 8)
    cv2_module.rectangle(frame, (x, label_top), (x + width + 8, y), color, thickness=-1)
    cv2_module.putText(
        frame,
        text,
        (x + 4, y - baseline - 3),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2_module.LINE_AA,
    )


def _draw_associations(
    frame: Any,
    observations: list[TrackedHelmetObservation],
    hardhats: list[Detection],
    cv2_module: Any,
    *,
    show_head_regions: bool,
) -> None:
    temporal_style = {
        TemporalHelmetStatus.ESTABLISHING: ((180, 140, 40), "ESTABLISHING"),
        TemporalHelmetStatus.HELMET_DETECTED: ((40, 180, 40), "HELMET DETECTED"),
        TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT: (
            (0, 80, 255),
            "POSSIBLE MISSING HARDHAT",
        ),
        TemporalHelmetStatus.UNKNOWN_VISIBILITY: ((130, 130, 130), "HELMET UNKNOWN"),
    }
    for observation in observations:
        association = observation.association
        color, label = temporal_style[observation.temporal.status]
        x1, y1, x2, y2 = _integer_box(association.person.box)
        cv2_module.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)
        ratio = observation.temporal.missing_ratio
        ratio_text = f" | missing {ratio:.0%}" if ratio is not None else ""
        _draw_label(
            frame,
            cv2_module,
            f"ID {observation.tracked_person.track_id} | {label}{ratio_text}",
            (x1, max(y1, 24)),
            color,
        )
        if show_head_regions:
            hx1, hy1, hx2, hy2 = _integer_box(association.head_region)
            cv2_module.rectangle(frame, (hx1, hy1), (hx2, hy2), (255, 200, 0), 1)

    for hardhat in hardhats:
        x1, y1, x2, y2 = _integer_box(hardhat.box)
        cv2_module.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), thickness=2)
        _draw_label(
            frame,
            cv2_module,
            f"hardhat {hardhat.confidence:.2f}",
            (x1, max(y1, 24)),
            (255, 160, 0),
        )


def run_live_helmet_detection(
    config: LiveHelmetConfig,
    *,
    model_factory: Callable[[str], Any] | None = None,
    cv2_module: Any | None = None,
) -> LiveHelmetResult:
    if not config.ppe_model.is_file():
        raise FileNotFoundError(f"PPE model is not a file: {config.ppe_model}")
    if cv2_module is None:
        import cv2 as cv2_module
    if model_factory is None:
        from ultralytics import YOLO

        model_factory = YOLO

    device = resolve_device(config.device)
    person_model = model_factory(config.person_model)
    ppe_model = model_factory(str(config.ppe_model))
    if "person" not in person_model.names.values():
        raise ValueError("person model does not expose a person class")
    if "hardhat" not in ppe_model.names.values():
        raise ValueError("PPE model does not expose a hardhat class")

    person_class_id = next(
        class_id for class_id, name in person_model.names.items() if name == "person"
    )
    hardhat_class_id = next(
        class_id for class_id, name in ppe_model.names.items() if name == "hardhat"
    )
    if sys.platform == "darwin" and hasattr(cv2_module, "CAP_AVFOUNDATION"):
        capture = cv2_module.VideoCapture(config.camera_index, cv2_module.CAP_AVFOUNDATION)
    else:
        capture = cv2_module.VideoCapture(config.camera_index)
    temporal_evaluator = TemporalHelmetEvaluator(
        window_seconds=config.temporal_window_seconds,
        minimum_track_age_seconds=config.temporal_minimum_track_age_seconds,
        minimum_valid_observations=config.temporal_minimum_valid_observations,
        missing_ratio_threshold=config.temporal_missing_ratio,
        track_retention_seconds=config.track_retention_seconds,
    )
    event_store = SQLiteEventStore(config.event_database) if config.event_database else None
    event_lifecycle = EventLifecycle(config.camera_session) if event_store else None
    evidence_manager = (
        EvidenceManager(config.evidence_dir, event_store)
        if config.evidence_dir is not None and event_store is not None
        else None
    )
    frames = 0
    processing_seconds = 0.0
    smoothed_fps = 0.0
    seen_track_ids: set[int] = set()
    possible_missing_observations = 0
    confirmed_events = 0
    resolved_events = 0
    window_name = "Construction Safety - ByteTrack Helmet Observation"
    unreadable_since: float | None = None

    try:
        if not capture.isOpened():
            raise ValueError(f"could not open camera index {config.camera_index}")
        capture.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
        while config.max_frames is None or frames < config.max_frames:
            success, frame = capture.read()
            if not success or frame is None:
                unreadable_since = unreadable_since or time.monotonic()
                if time.monotonic() - unreadable_since >= 5.0:
                    raise RuntimeError(
                        f"camera {config.camera_index} returned no readable frames for 5 seconds; "
                        "close other camera apps, check macOS Camera permission, or try --camera 1"
                    )
                time.sleep(0.05)
                continue
            unreadable_since = None
            if config.mirror:
                frame = cv2_module.flip(frame, 1)
            original_frame = frame.copy() if evidence_manager else None

            frame_started = time.perf_counter()
            person_predictions = person_model.track(
                source=frame,
                persist=True,
                tracker=config.tracker,
                classes=[person_class_id],
                imgsz=config.image_size,
                conf=config.person_confidence,
                device=device,
                verbose=False,
            )
            ppe_predictions = ppe_model.predict(
                source=frame,
                classes=[hardhat_class_id],
                imgsz=config.image_size,
                conf=config.hardhat_confidence,
                device=device,
                verbose=False,
            )
            if not person_predictions or not ppe_predictions:
                raise RuntimeError("a model returned no result for the current frame")

            tracked_people = tracked_people_from_result(person_predictions[0])
            persons = [tracked_person.detection for tracked_person in tracked_people]
            hardhats = _model_detections(ppe_predictions[0], "hardhat")
            height, width = frame.shape[:2]
            associations = associate_hardhats(
                persons,
                hardhats,
                frame_width=width,
                frame_height=height,
                min_person_height=config.min_person_height,
                head_fraction=config.head_fraction,
                confirmed_hardhat_confidence=config.confirmed_hardhat_confidence,
            )
            timestamp_seconds = time.monotonic()
            observations = [
                TrackedHelmetObservation(
                    tracked_person=tracked_person,
                    association=association,
                    temporal=temporal_evaluator.update(
                        tracked_person.track_id,
                        association.state,
                        timestamp_seconds,
                    ),
                )
                for tracked_person, association in zip(tracked_people, associations, strict=True)
            ]
            if event_lifecycle is not None and event_store is not None:
                for observation in observations:
                    changes = event_lifecycle.observe(
                        track_id=observation.tracked_person.track_id,
                        helmet_state=observation.association.state,
                        temporal=observation.temporal,
                        timestamp_seconds=timestamp_seconds,
                    )
                    for change in changes:
                        event_store.save_change(change)
                        confirmed_events += change.transition == "event_confirmed"
                        resolved_events += change.transition == "event_resolved"

            lost_tracks = temporal_evaluator.prune(timestamp_seconds)
            if event_lifecycle is not None and event_store is not None:
                for change in event_lifecycle.resolve_lost_tracks(lost_tracks, timestamp_seconds):
                    event_store.save_change(change)
                    resolved_events += 1
            seen_track_ids.update(item.tracked_person.track_id for item in observations)
            possible_missing_observations += sum(
                item.temporal.status is TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT
                for item in observations
            )
            _draw_associations(
                frame,
                observations,
                hardhats,
                cv2_module,
                show_head_regions=config.show_head_regions,
            )
            if evidence_manager is not None and event_lifecycle is not None:
                for observation in observations:
                    ratio = observation.temporal.missing_ratio
                    if ratio is None:
                        continue
                    evidence_manager.consider(
                        event_lifecycle,
                        EvidenceObservation(
                            track_id=observation.tracked_person.track_id,
                            person_box=observation.tracked_person.detection.box,
                            person_confidence=observation.tracked_person.detection.confidence,
                            absence_ratio=ratio,
                        ),
                        original_frame=original_frame,
                        annotated_frame=frame,
                        timestamp_seconds=timestamp_seconds,
                        cv2_module=cv2_module,
                    )

            frame_seconds = time.perf_counter() - frame_started
            processing_seconds += frame_seconds
            current_fps = 1.0 / frame_seconds if frame_seconds else 0.0
            smoothed_fps = current_fps if frames == 0 else 0.9 * smoothed_fps + 0.1 * current_fps
            detected = sum(
                item.temporal.status is TemporalHelmetStatus.HELMET_DETECTED
                for item in observations
            )
            possible_missing = sum(
                item.temporal.status is TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT
                for item in observations
            )
            pending = len(observations) - detected - possible_missing
            active_events = (
                sum(
                    event_lifecycle.event_for_track(item.tracked_person.track_id) is not None
                    and event_lifecycle.event_for_track(item.tracked_person.track_id).state
                    is EventState.ACTIVE
                    for item in observations
                )
                if event_lifecycle is not None
                else 0
            )
            status = (
                f"FPS {smoothed_fps:.1f} | tracks {len(observations)} | helmet {detected} | "
                f"possible missing {possible_missing} | events {active_events} | "
                f"pending/unknown {pending}"
            )
            cv2_module.putText(
                frame,
                status,
                (12, 28),
                cv2_module.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2_module.LINE_AA,
            )
            cv2_module.putText(
                frame,
                "Temporal observation only - no alerts - press Q or Esc to exit",
                (12, height - 16),
                cv2_module.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
                cv2_module.LINE_AA,
            )
            cv2_module.imshow(window_name, frame)
            frames += 1
            key = cv2_module.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if event_lifecycle is not None and event_store is not None:
            for change in event_lifecycle.finish(time.monotonic()):
                event_store.save_change(change)
                resolved_events += 1
        capture.release()
        cv2_module.destroyAllWindows()

    average_processing_ms = processing_seconds * 1000.0 / frames if frames else 0.0
    average_fps = frames / processing_seconds if processing_seconds else 0.0
    return LiveHelmetResult(
        frames=frames,
        average_processing_ms=average_processing_ms,
        average_fps=average_fps,
        unique_tracks=len(seen_track_ids),
        possible_missing_observations=possible_missing_observations,
        confirmed_events=confirmed_events,
        resolved_events=resolved_events,
    )
