from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from construction_safety.association import (
    Box,
    Detection,
    HelmetAssociation,
    HelmetState,
    associate_hardhats,
)
from construction_safety.inference import detections_from_result, resolve_device


@dataclass(frozen=True)
class LiveHelmetConfig:
    ppe_model: Path
    person_model: str
    camera_index: int = 0
    device: str = "auto"
    image_size: int = 640
    person_confidence: float = 0.35
    hardhat_confidence: float = 0.50
    min_person_height: float = 80.0
    head_fraction: float = 0.3
    mirror: bool = True
    show_head_regions: bool = False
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
        if self.min_person_height <= 0:
            raise ValueError("min_person_height must be positive")
        if not 0.1 <= self.head_fraction <= 0.6:
            raise ValueError("head_fraction must be between 0.1 and 0.6")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided")


@dataclass(frozen=True)
class LiveHelmetResult:
    frames: int
    average_processing_ms: float
    average_fps: float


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
    associations: list[HelmetAssociation],
    hardhats: list[Detection],
    cv2_module: Any,
    *,
    show_head_regions: bool,
) -> None:
    state_style = {
        HelmetState.DETECTED: ((40, 180, 40), "HELMET DETECTED"),
        HelmetState.NOT_DETECTED: ((0, 80, 255), "HELMET NOT DETECTED"),
        HelmetState.UNKNOWN: ((130, 130, 130), "HELMET UNKNOWN"),
    }
    for association in associations:
        color, label = state_style[association.state]
        x1, y1, x2, y2 = _integer_box(association.person.box)
        cv2_module.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)
        _draw_label(
            frame,
            cv2_module,
            f"{label}  person {association.person.confidence:.2f}",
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
    capture = cv2_module.VideoCapture(config.camera_index)
    frames = 0
    processing_seconds = 0.0
    smoothed_fps = 0.0
    window_name = "Construction Safety - Live Helmet Observation"

    try:
        if not capture.isOpened():
            raise ValueError(f"could not open camera index {config.camera_index}")
        capture.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
        while config.max_frames is None or frames < config.max_frames:
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("camera stopped returning readable frames")
            if config.mirror:
                frame = cv2_module.flip(frame, 1)

            frame_started = time.perf_counter()
            person_predictions = person_model.predict(
                source=frame,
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

            persons = _model_detections(person_predictions[0], "person")
            hardhats = _model_detections(ppe_predictions[0], "hardhat")
            height, width = frame.shape[:2]
            associations = associate_hardhats(
                persons,
                hardhats,
                frame_width=width,
                frame_height=height,
                min_person_height=config.min_person_height,
                head_fraction=config.head_fraction,
            )
            _draw_associations(
                frame,
                associations,
                hardhats,
                cv2_module,
                show_head_regions=config.show_head_regions,
            )

            frame_seconds = time.perf_counter() - frame_started
            processing_seconds += frame_seconds
            current_fps = 1.0 / frame_seconds if frame_seconds else 0.0
            smoothed_fps = current_fps if frames == 0 else 0.9 * smoothed_fps + 0.1 * current_fps
            detected = sum(item.state is HelmetState.DETECTED for item in associations)
            not_detected = sum(item.state is HelmetState.NOT_DETECTED for item in associations)
            unknown = sum(item.state is HelmetState.UNKNOWN for item in associations)
            status = (
                f"FPS {smoothed_fps:.1f} | people {len(persons)} | helmet {detected} | "
                f"not detected {not_detected} | unknown {unknown}"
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
                "Frame observation only - press Q or Esc to exit",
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
        capture.release()
        cv2_module.destroyAllWindows()

    average_processing_ms = processing_seconds * 1000.0 / frames if frames else 0.0
    average_fps = frames / processing_seconds if processing_seconds else 0.0
    return LiveHelmetResult(
        frames=frames,
        average_processing_ms=average_processing_ms,
        average_fps=average_fps,
    )
