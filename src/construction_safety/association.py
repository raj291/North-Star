from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def intersection_area(self, other: Box) -> float:
        width = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1))
        return width * height

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float
    class_name: str


class HelmetState(str, Enum):
    DETECTED = "helmet_detected"
    NOT_DETECTED = "helmet_not_detected"
    UNKNOWN = "unknown_visibility"


@dataclass(frozen=True)
class HelmetAssociation:
    person: Detection
    head_region: Box
    state: HelmetState
    hardhat: Detection | None = None
    score: float | None = None


def expected_head_region(
    person: Box,
    *,
    frame_width: int,
    frame_height: int,
    head_fraction: float = 0.3,
) -> Box:
    horizontal_margin = person.width * 0.1
    upward_margin = person.height * 0.1
    return Box(
        x1=max(0.0, person.x1 - horizontal_margin),
        y1=max(0.0, person.y1 - upward_margin),
        x2=min(float(frame_width), person.x2 + horizontal_margin),
        y2=min(float(frame_height), person.y1 + person.height * head_fraction),
    )


def _candidate_score(head_region: Box, hardhat: Detection) -> float | None:
    if hardhat.box.area <= 0 or head_region.area <= 0:
        return None
    intersection_over_hardhat = head_region.intersection_area(hardhat.box) / hardhat.box.area
    center_inside = head_region.contains(hardhat.box.center)
    if not center_inside and intersection_over_hardhat < 0.3:
        return None

    head_center_x, head_center_y = head_region.center
    hardhat_center_x, hardhat_center_y = hardhat.box.center
    distance = math.hypot(
        (hardhat_center_x - head_center_x) / max(head_region.width, 1.0),
        (hardhat_center_y - head_center_y) / max(head_region.height, 1.0),
    )
    proximity = max(0.0, 1.0 - distance)
    return 0.55 * min(1.0, intersection_over_hardhat) + 0.25 * proximity + 0.2 * hardhat.confidence


def associate_hardhats(
    persons: list[Detection],
    hardhats: list[Detection],
    *,
    frame_width: int,
    frame_height: int,
    min_person_height: float = 80.0,
    head_fraction: float = 0.3,
    confirmed_hardhat_confidence: float = 0.0,
) -> list[HelmetAssociation]:
    if not 0.0 <= confirmed_hardhat_confidence <= 1.0:
        raise ValueError("confirmed_hardhat_confidence must be between 0 and 1")
    head_regions = [
        expected_head_region(
            person.box,
            frame_width=frame_width,
            frame_height=frame_height,
            head_fraction=head_fraction,
        )
        for person in persons
    ]
    candidates: list[tuple[float, int, int]] = []
    for person_index, head_region in enumerate(head_regions):
        for hardhat_index, hardhat in enumerate(hardhats):
            score = _candidate_score(head_region, hardhat)
            if score is not None:
                candidates.append((score, person_index, hardhat_index))

    assigned_people: dict[int, tuple[int, float]] = {}
    assigned_hardhats: set[int] = set()
    for score, person_index, hardhat_index in sorted(candidates, reverse=True):
        if person_index in assigned_people or hardhat_index in assigned_hardhats:
            continue
        assigned_people[person_index] = (hardhat_index, score)
        assigned_hardhats.add(hardhat_index)

    associations = []
    for person_index, (person, head_region) in enumerate(zip(persons, head_regions, strict=True)):
        assignment = assigned_people.get(person_index)
        if assignment is not None:
            hardhat_index, score = assignment
            associations.append(
                HelmetAssociation(
                    person=person,
                    head_region=head_region,
                    state=(
                        HelmetState.DETECTED
                        if hardhats[hardhat_index].confidence >= confirmed_hardhat_confidence
                        else HelmetState.UNKNOWN
                    ),
                    hardhat=hardhats[hardhat_index],
                    score=score,
                )
            )
            continue

        head_is_clipped = person.box.y1 <= 2.0
        person_is_too_small = person.box.height < min_person_height
        state = (
            HelmetState.UNKNOWN
            if head_is_clipped or person_is_too_small
            else HelmetState.NOT_DETECTED
        )
        associations.append(HelmetAssociation(person=person, head_region=head_region, state=state))
    return associations
