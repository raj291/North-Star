from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from construction_safety.association import Box, Detection


@dataclass(frozen=True)
class TrackedPerson:
    track_id: int
    detection: Detection


def tracked_people_from_result(result: Any) -> list[TrackedPerson]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    tracked_people = []
    for box, confidence, class_id, track_id in zip(
        boxes.xyxy.cpu().tolist(),
        boxes.conf.cpu().tolist(),
        boxes.cls.cpu().tolist(),
        boxes.id.cpu().tolist(),
        strict=True,
    ):
        class_name = str(result.names[int(class_id)])
        if class_name != "person":
            continue
        tracked_people.append(
            TrackedPerson(
                track_id=int(track_id),
                detection=Detection(
                    box=Box(*map(float, box)),
                    confidence=float(confidence),
                    class_name=class_name,
                ),
            )
        )
    return tracked_people
