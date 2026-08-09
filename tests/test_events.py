from pathlib import Path

import cv2
import numpy as np

from construction_safety.association import Box, HelmetState
from construction_safety.events import EventLifecycle, EventState, SQLiteEventStore
from construction_safety.evidence import EvidenceManager, EvidenceObservation
from construction_safety.temporal import TemporalHelmetStatus, TrackTemporalSummary


def summary(
    status: TemporalHelmetStatus, *, track_id: int = 7, ratio: float | None = None
) -> TrackTemporalSummary:
    return TrackTemporalSummary(
        track_id=track_id,
        status=status,
        track_age_seconds=3.0,
        total_observations=12,
        valid_observations=12,
        missing_ratio=ratio,
    )


def test_one_frame_miss_never_confirms_and_candidate_resolves() -> None:
    lifecycle = EventLifecycle("camera_a")
    changes = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.ESTABLISHING, ratio=1.0),
        timestamp_seconds=1.0,
    )
    assert [change.transition for change in changes] == ["candidate_created"]
    assert changes[0].event.state is EventState.CANDIDATE

    changes = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.DETECTED,
        temporal=summary(TemporalHelmetStatus.HELMET_DETECTED, ratio=0.0),
        timestamp_seconds=2.0,
    )
    assert changes[0].event.state is EventState.RESOLVED
    assert changes[0].event.confirmed_seconds is None
    assert changes[0].event.resolution_reason == "candidate_not_confirmed"


def test_persistent_miss_confirms_once_and_compliance_resolves() -> None:
    lifecycle = EventLifecycle("camera_a")
    lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.ESTABLISHING, ratio=1.0),
        timestamp_seconds=1.0,
    )
    changes = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT, ratio=0.9),
        timestamp_seconds=4.0,
    )
    assert [change.transition for change in changes] == ["event_confirmed"]
    event_id = changes[0].event.event_id

    duplicate = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT, ratio=1.0),
        timestamp_seconds=4.1,
    )
    assert duplicate == []
    assert lifecycle.event_for_track(7).event_id == event_id

    resolved = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.DETECTED,
        temporal=summary(TemporalHelmetStatus.HELMET_DETECTED, ratio=0.0),
        timestamp_seconds=8.0,
    )
    assert resolved[0].event.resolution_reason == "compliance_restored"


def test_lost_track_resolves_active_event() -> None:
    lifecycle = EventLifecycle("camera_a")
    lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT, ratio=1.0),
        timestamp_seconds=1.0,
    )
    changes = lifecycle.resolve_lost_tracks({7}, 5.0)
    assert changes[0].event.state is EventState.RESOLVED
    assert changes[0].event.resolution_reason == "track_lost"


def test_sqlite_store_persists_transitions_reviews_and_stream(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "events.db")
    lifecycle = EventLifecycle("camera_a")
    changes = lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT, ratio=0.9),
        timestamp_seconds=1.0,
    )
    for change in changes:
        store.save_change(change)

    events = store.list_events(state="active")
    assert len(events) == 1
    event_id = events[0]["event_id"]
    reviewed = store.review(
        event_id, decision="confirmed", reviewer="safety_officer", notes="Reviewed"
    )
    assert reviewed["review_decision"] == "confirmed"
    assert [item["transition"] for item in store.stream()] == [
        "candidate_created",
        "event_confirmed",
        "event_reviewed",
    ]


def test_best_evidence_is_saved_and_lower_score_is_ignored(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "events.db")
    lifecycle = EventLifecycle("camera_a")
    for change in lifecycle.observe(
        track_id=7,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary(TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT, ratio=0.9),
        timestamp_seconds=1.0,
    ):
        store.save_change(change)

    manager = EvidenceManager(tmp_path / "evidence", store)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    observation = EvidenceObservation(
        track_id=7,
        person_box=Box(10, 10, 90, 90),
        person_confidence=0.9,
        absence_ratio=0.9,
    )
    assert manager.consider(
        lifecycle,
        observation,
        original_frame=frame,
        annotated_frame=frame,
        timestamp_seconds=2.0,
        cv2_module=cv2,
    )
    assert not manager.consider(
        lifecycle,
        observation,
        original_frame=frame,
        annotated_frame=frame,
        timestamp_seconds=3.0,
        cv2_module=cv2,
    )
    event_dir = tmp_path / "evidence" / lifecycle.event_for_track(7).event_id
    assert (event_dir / "evidence_original.jpg").is_file()
    assert (event_dir / "evidence_annotated.jpg").is_file()
    assert (event_dir / "evidence_metadata.json").is_file()
