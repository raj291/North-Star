from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from construction_safety.association import Box
from construction_safety.events import EventChange, EventLifecycle, EventState, SQLiteEventStore


@dataclass(frozen=True)
class EvidenceObservation:
    track_id: int
    person_box: Box
    person_confidence: float
    absence_ratio: float


class EvidenceManager:
    def __init__(self, output_dir: Path, store: SQLiteEventStore) -> None:
        self.output_dir = output_dir
        self.store = store
        output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def score(
        observation: EvidenceObservation,
        frame: Any,
        cv2_module: Any,
    ) -> float:
        height, width = frame.shape[:2]
        frame_area = max(float(width * height), 1.0)
        size_score = min(observation.person_box.area / (frame_area * 0.25), 1.0)
        x1 = max(0, min(width, round(observation.person_box.x1)))
        y1 = max(0, min(height, round(observation.person_box.y1)))
        x2 = max(x1, min(width, round(observation.person_box.x2)))
        y2 = max(y1, min(height, round(observation.person_box.y2)))
        person_crop = frame[y1:y2, x1:x2]
        sharpness_source = person_crop if person_crop.size else frame
        gray = cv2_module.cvtColor(sharpness_source, cv2_module.COLOR_BGR2GRAY)
        sharpness = float(cv2_module.Laplacian(gray, cv2_module.CV_64F).var())
        sharpness_score = min(sharpness / 500.0, 1.0)
        return (
            0.35 * observation.person_confidence
            + 0.25 * size_score
            + 0.25 * observation.absence_ratio
            + 0.15 * sharpness_score
        )

    def consider(
        self,
        lifecycle: EventLifecycle,
        observation: EvidenceObservation,
        *,
        original_frame: Any,
        annotated_frame: Any,
        timestamp_seconds: float,
        cv2_module: Any,
    ) -> bool:
        event = lifecycle.event_for_track(observation.track_id)
        if event is None or event.state is not EventState.ACTIVE:
            return False
        score = self.score(observation, original_frame, cv2_module)
        if event.evidence_score is not None and score <= event.evidence_score:
            return False

        event_dir = self.output_dir / event.event_id
        event_dir.mkdir(parents=True, exist_ok=True)
        original_path = event_dir / "evidence_original.jpg"
        annotated_path = event_dir / "evidence_annotated.jpg"
        if not cv2_module.imwrite(str(original_path), original_frame):
            raise RuntimeError(f"could not write evidence image: {original_path}")
        if not cv2_module.imwrite(str(annotated_path), annotated_frame):
            raise RuntimeError(f"could not write evidence image: {annotated_path}")

        updated = lifecycle.update_evidence(
            observation.track_id,
            original=str(original_path.resolve()),
            annotated=str(annotated_path.resolve()),
            score=score,
        )
        metadata = {
            **updated.as_dict(),
            "selected_seconds": timestamp_seconds,
            "person_confidence": observation.person_confidence,
            "person_box_xyxy": [
                observation.person_box.x1,
                observation.person_box.y1,
                observation.person_box.x2,
                observation.person_box.y2,
            ],
        }
        (event_dir / "evidence_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.store.save_change(EventChange("evidence_updated", updated))
        return True
