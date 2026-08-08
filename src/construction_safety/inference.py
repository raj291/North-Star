from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from construction_safety.manifests import sha256_file


@dataclass(frozen=True)
class VideoInferenceConfig:
    source: Path
    model: Path
    output_dir: Path
    device: str = "auto"
    image_size: int = 640
    confidence: float = 0.25
    iou: float = 0.7
    max_detections: int = 300
    frame_stride: int = 1
    max_frames: int | None = None
    codec: str = "mp4v"
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= self.iou <= 1.0:
            raise ValueError("iou must be between 0 and 1")
        if self.max_detections <= 0:
            raise ValueError("max_detections must be positive")
        if self.frame_stride <= 0:
            raise ValueError("frame_stride must be positive")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided")
        if len(self.codec) != 4:
            raise ValueError("codec must be a four-character OpenCV code")


@dataclass(frozen=True)
class VideoInferenceResult:
    video_path: Path
    detections_path: Path
    summary_path: Path
    frames_read: int
    frames_inferred: int
    detections: int
    source_fps: float
    average_inference_ms: float
    inference_fps: float
    end_to_end_fps: float


def resolve_device(requested: str) -> str:
    if requested.casefold() != "auto":
        return requested

    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def output_paths(config: VideoInferenceConfig) -> tuple[Path, Path, Path]:
    stem = config.source.stem
    return (
        config.output_dir / f"{stem}_annotated.mp4",
        config.output_dir / f"{stem}_detections.jsonl",
        config.output_dir / f"{stem}_summary.json",
    )


def detections_from_result(result: Any) -> list[dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.detach().cpu().tolist()
    confidences = boxes.conf.detach().cpu().tolist()
    class_ids = boxes.cls.detach().cpu().tolist()
    names = result.names
    detections = []
    for coordinates_row, confidence, class_id_value in zip(
        coordinates, confidences, class_ids, strict=True
    ):
        class_id = int(class_id_value)
        class_name = (
            names[class_id]
            if not isinstance(names, dict)
            else names.get(class_id, str(class_id))
        )
        detections.append(
            {
                "class_id": class_id,
                "class_name": str(class_name),
                "confidence": round(float(confidence), 6),
                "box_xyxy": [round(float(value), 3) for value in coordinates_row],
            }
        )
    return detections


def _safe_source_fps(capture: Any, cv2_module: Any) -> float:
    fps = float(capture.get(cv2_module.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("video does not report a valid FPS")
    return fps


def _ensure_outputs_available(paths: tuple[Path, ...], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"output already exists: {joined}")


def run_video_inference(
    config: VideoInferenceConfig,
    *,
    model_factory: Callable[[str], Any] | None = None,
    cv2_module: Any | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> VideoInferenceResult:
    if not config.source.is_file():
        raise FileNotFoundError(f"video is not a file: {config.source}")
    if not config.model.is_file():
        raise FileNotFoundError(f"model is not a file: {config.model}")

    if cv2_module is None:
        import cv2 as cv2_module
    if model_factory is None:
        from ultralytics import YOLO

        model_factory = YOLO

    video_path, detections_path, summary_path = output_paths(config)
    final_paths = (video_path, detections_path, summary_path)
    _ensure_outputs_available(final_paths, config.overwrite)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    partial_video = video_path.with_name(f"{video_path.stem}.partial{video_path.suffix}")
    partial_detections = detections_path.with_name(
        f"{detections_path.stem}.partial{detections_path.suffix}"
    )
    partial_summary = summary_path.with_name(f"{summary_path.stem}.partial{summary_path.suffix}")
    partial_paths = (partial_video, partial_detections, partial_summary)
    for path in partial_paths:
        path.unlink(missing_ok=True)

    device = resolve_device(config.device)
    model_sha256 = sha256_file(config.model)
    model_id = f"{config.model.stem}:{model_sha256[:12]}"
    model = model_factory(str(config.model))
    capture = cv2_module.VideoCapture(str(config.source))
    writer = None
    frames_read = 0
    frames_inferred = 0
    detection_count = 0
    inference_seconds = 0.0
    started = time.perf_counter()
    last_progress = started
    failed = False

    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {config.source}")
        source_fps = _safe_source_fps(capture, cv2_module)
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError(f"video contains no readable frames: {config.source}")

        height, width = frame.shape[:2]
        fourcc = cv2_module.VideoWriter_fourcc(*config.codec)
        writer = cv2_module.VideoWriter(
            str(partial_video), fourcc, source_fps, (width, height)
        )
        if not writer.isOpened():
            raise ValueError(
                f"could not create output video with codec {config.codec}: {video_path}"
            )

        with partial_detections.open("w", encoding="utf-8") as detections_file:
            frame_index = 0
            while success and frame is not None:
                if config.max_frames is not None and frames_read >= config.max_frames:
                    break

                annotated_frame = frame
                frames_read += 1
                if frame_index % config.frame_stride == 0:
                    inference_started = time.perf_counter()
                    predictions = model.predict(
                        source=frame,
                        imgsz=config.image_size,
                        conf=config.confidence,
                        iou=config.iou,
                        max_det=config.max_detections,
                        device=device,
                        verbose=False,
                    )
                    frame_inference_seconds = time.perf_counter() - inference_started
                    inference_seconds += frame_inference_seconds
                    if not predictions:
                        raise RuntimeError(f"model returned no result for frame {frame_index}")
                    prediction = predictions[0]
                    frame_detections = detections_from_result(prediction)
                    annotated_frame = prediction.plot()
                    frames_inferred += 1
                    detection_count += len(frame_detections)
                    record = {
                        "frame_index": frame_index,
                        "timestamp_seconds": round(frame_index / source_fps, 6),
                        "width": width,
                        "height": height,
                        "model_id": model_id,
                        "inference_ms": round(frame_inference_seconds * 1000.0, 3),
                        "detections": frame_detections,
                    }
                    detections_file.write(json.dumps(record, sort_keys=True) + "\n")

                writer.write(annotated_frame)
                now = time.perf_counter()
                if progress_callback is not None and now - last_progress >= 5.0:
                    progress_callback(frames_read, frames_inferred)
                    last_progress = now
                frame_index += 1
                success, frame = capture.read()

        elapsed_seconds = time.perf_counter() - started
        average_inference_ms = (
            inference_seconds * 1000.0 / frames_inferred if frames_inferred else 0.0
        )
        inference_fps = frames_inferred / inference_seconds if inference_seconds else 0.0
        end_to_end_fps = frames_read / elapsed_seconds if elapsed_seconds else 0.0
        result = VideoInferenceResult(
            video_path=video_path,
            detections_path=detections_path,
            summary_path=summary_path,
            frames_read=frames_read,
            frames_inferred=frames_inferred,
            detections=detection_count,
            source_fps=source_fps,
            average_inference_ms=average_inference_ms,
            inference_fps=inference_fps,
            end_to_end_fps=end_to_end_fps,
        )
        summary = {
            "source": str(config.source),
            "source_width": width,
            "source_height": height,
            "model": str(config.model),
            "model_id": model_id,
            "model_sha256": model_sha256,
            "device": device,
            "settings": {
                "image_size": config.image_size,
                "confidence": config.confidence,
                "iou": config.iou,
                "max_detections": config.max_detections,
                "frame_stride": config.frame_stride,
                "max_frames": config.max_frames,
                "codec": config.codec,
            },
            "results": {
                **asdict(result),
                "video_path": str(video_path),
                "detections_path": str(detections_path),
                "summary_path": str(summary_path),
            },
        }
        partial_summary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except Exception:
        failed = True
        raise
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if failed:
            for path in partial_paths:
                path.unlink(missing_ok=True)

    partial_video.replace(video_path)
    partial_detections.replace(detections_path)
    partial_summary.replace(summary_path)
    return result
