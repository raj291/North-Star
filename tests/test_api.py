from pathlib import Path

from fastapi.testclient import TestClient

from construction_safety.api import create_app
from construction_safety.association import HelmetState
from construction_safety.events import EventLifecycle, SQLiteEventStore
from construction_safety.temporal import TemporalHelmetStatus, TrackTemporalSummary


def seed_event(database: Path) -> str:
    store = SQLiteEventStore(database)
    lifecycle = EventLifecycle("camera_api")
    summary = TrackTemporalSummary(
        track_id=4,
        status=TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT,
        track_age_seconds=3.0,
        total_observations=12,
        valid_observations=12,
        missing_ratio=1.0,
    )
    changes = lifecycle.observe(
        track_id=4,
        helmet_state=HelmetState.NOT_DETECTED,
        temporal=summary,
        timestamp_seconds=3.0,
    )
    for change in changes:
        store.save_change(change)
    return changes[-1].event.event_id


def test_api_queries_reviews_and_streams_events(tmp_path: Path) -> None:
    database = tmp_path / "events.db"
    event_id = seed_event(database)
    client = TestClient(create_app(database))

    assert client.get("/health").json()["status"] == "ok"
    listing = client.get("/events", params={"state": "active"}).json()
    assert listing["count"] == 1
    assert client.get(f"/events/{event_id}").status_code == 200

    reviewed = client.post(
        f"/events/{event_id}/review",
        json={"decision": "confirmed", "reviewer": "tester", "notes": "valid"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["review_decision"] == "confirmed"

    stream = client.get("/stream/events").json()
    assert stream["next_sequence"] == 3
    assert stream["events"][-1]["transition"] == "event_reviewed"


def test_api_returns_404_and_validates_reviews(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "events.db"))
    assert client.get("/events/missing").status_code == 404
    response = client.post(
        "/events/missing/review",
        json={"decision": "invalid", "reviewer": ""},
    )
    assert response.status_code == 422


def test_websocket_replays_durable_event_stream(tmp_path: Path) -> None:
    database = tmp_path / "events.db"
    event_id = seed_event(database)
    client = TestClient(create_app(database))
    with client.websocket_connect("/ws/events?after_sequence=0") as websocket:
        first = websocket.receive_json()
    assert first["event_id"] == event_id
    assert first["transition"] == "candidate_created"
