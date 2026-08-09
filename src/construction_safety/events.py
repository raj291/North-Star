from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from construction_safety.association import HelmetState
from construction_safety.temporal import TemporalHelmetStatus, TrackTemporalSummary


class EventState(str, Enum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    RESOLVED = "resolved"


@dataclass(frozen=True)
class SafetyEvent:
    event_id: str
    camera_session: str
    track_id: int
    event_type: str
    state: EventState
    first_observed_seconds: float
    last_observed_seconds: float
    confirmed_seconds: float | None = None
    resolved_seconds: float | None = None
    absence_ratio: float | None = None
    resolution_reason: str | None = None
    evidence_original: str | None = None
    evidence_annotated: str | None = None
    evidence_score: float | None = None
    revision: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "camera_session": self.camera_session,
            "track_id": self.track_id,
            "event_type": self.event_type,
            "state": self.state.value,
            "first_observed_seconds": self.first_observed_seconds,
            "last_observed_seconds": self.last_observed_seconds,
            "confirmed_seconds": self.confirmed_seconds,
            "resolved_seconds": self.resolved_seconds,
            "absence_ratio": self.absence_ratio,
            "resolution_reason": self.resolution_reason,
            "evidence_original": self.evidence_original,
            "evidence_annotated": self.evidence_annotated,
            "evidence_score": self.evidence_score,
            "revision": self.revision,
        }


@dataclass(frozen=True)
class EventChange:
    transition: str
    event: SafetyEvent


class EventLifecycle:
    """Session-local probable-hardhat event state machine keyed by anonymous track ID."""

    def __init__(self, camera_session: str) -> None:
        if not camera_session.strip():
            raise ValueError("camera_session must not be empty")
        self.camera_session = camera_session
        self._open_by_track: dict[int, SafetyEvent] = {}

    def observe(
        self,
        *,
        track_id: int,
        helmet_state: HelmetState,
        temporal: TrackTemporalSummary,
        timestamp_seconds: float,
    ) -> list[EventChange]:
        current = self._open_by_track.get(track_id)
        if helmet_state is HelmetState.NOT_DETECTED:
            if current is None:
                current = SafetyEvent(
                    event_id=f"evt_{uuid4().hex[:16]}",
                    camera_session=self.camera_session,
                    track_id=track_id,
                    event_type="probable_missing_hardhat",
                    state=EventState.CANDIDATE,
                    first_observed_seconds=timestamp_seconds,
                    last_observed_seconds=timestamp_seconds,
                    absence_ratio=temporal.missing_ratio,
                )
                self._open_by_track[track_id] = current
                changes = [EventChange("candidate_created", current)]
            else:
                current = replace(
                    current,
                    last_observed_seconds=timestamp_seconds,
                    absence_ratio=temporal.missing_ratio,
                )
                self._open_by_track[track_id] = current
                changes = []

            if (
                temporal.status is TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT
                and current.state is EventState.CANDIDATE
            ):
                current = replace(
                    current,
                    state=EventState.ACTIVE,
                    confirmed_seconds=timestamp_seconds,
                    revision=current.revision + 1,
                )
                self._open_by_track[track_id] = current
                changes.append(EventChange("event_confirmed", current))
            return changes

        if (
            current is not None
            and helmet_state is HelmetState.DETECTED
            and temporal.status is TemporalHelmetStatus.HELMET_DETECTED
        ):
            reason = (
                "compliance_restored"
                if current.state is EventState.ACTIVE
                else "candidate_not_confirmed"
            )
            return [self._resolve(track_id, timestamp_seconds, reason)]
        return []

    def resolve_lost_tracks(
        self, track_ids: set[int], timestamp_seconds: float
    ) -> list[EventChange]:
        return [
            self._resolve(track_id, timestamp_seconds, "track_lost")
            for track_id in sorted(track_ids)
            if track_id in self._open_by_track
        ]

    def finish(self, timestamp_seconds: float) -> list[EventChange]:
        return [
            self._resolve(track_id, timestamp_seconds, "session_ended")
            for track_id in sorted(tuple(self._open_by_track))
        ]

    def event_for_track(self, track_id: int) -> SafetyEvent | None:
        return self._open_by_track.get(track_id)

    def update_evidence(
        self,
        track_id: int,
        *,
        original: str,
        annotated: str,
        score: float,
    ) -> SafetyEvent:
        current = self._open_by_track[track_id]
        updated = replace(
            current,
            evidence_original=original,
            evidence_annotated=annotated,
            evidence_score=score,
            revision=current.revision + 1,
        )
        self._open_by_track[track_id] = updated
        return updated

    def _resolve(self, track_id: int, timestamp_seconds: float, reason: str) -> EventChange:
        current = self._open_by_track.pop(track_id)
        resolved = replace(
            current,
            state=EventState.RESOLVED,
            last_observed_seconds=timestamp_seconds,
            resolved_seconds=timestamp_seconds,
            resolution_reason=reason,
            revision=current.revision + 1,
        )
        return EventChange("event_resolved", resolved)


class SQLiteEventStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS safety_events (
                    event_id TEXT PRIMARY KEY,
                    camera_session TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    state TEXT NOT NULL,
                    first_observed_seconds REAL NOT NULL,
                    last_observed_seconds REAL NOT NULL,
                    confirmed_seconds REAL,
                    resolved_seconds REAL,
                    absence_ratio REAL,
                    resolution_reason TEXT,
                    evidence_original TEXT,
                    evidence_annotated TEXT,
                    evidence_score REAL,
                    revision INTEGER NOT NULL,
                    review_decision TEXT,
                    reviewer TEXT,
                    review_notes TEXT,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_events_session_state
                    ON safety_events(camera_session, state);
                CREATE TABLE IF NOT EXISTS event_stream (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    transition TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def save_change(self, change: EventChange) -> int:
        event = change.event
        payload = event.as_dict()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO safety_events (
                    event_id, camera_session, track_id, event_type, state,
                    first_observed_seconds, last_observed_seconds, confirmed_seconds,
                    resolved_seconds, absence_ratio, resolution_reason, evidence_original,
                    evidence_annotated, evidence_score, revision
                ) VALUES (
                    :event_id, :camera_session, :track_id, :event_type, :state,
                    :first_observed_seconds, :last_observed_seconds, :confirmed_seconds,
                    :resolved_seconds, :absence_ratio, :resolution_reason, :evidence_original,
                    :evidence_annotated, :evidence_score, :revision
                )
                ON CONFLICT(event_id) DO UPDATE SET
                    state=excluded.state,
                    last_observed_seconds=excluded.last_observed_seconds,
                    confirmed_seconds=excluded.confirmed_seconds,
                    resolved_seconds=excluded.resolved_seconds,
                    absence_ratio=excluded.absence_ratio,
                    resolution_reason=excluded.resolution_reason,
                    evidence_original=excluded.evidence_original,
                    evidence_annotated=excluded.evidence_annotated,
                    evidence_score=excluded.evidence_score,
                    revision=excluded.revision
                """,
                payload,
            )
            cursor = connection.execute(
                "INSERT INTO event_stream(event_id, transition, payload) VALUES (?, ?, ?)",
                (event.event_id, change.transition, json.dumps(payload, sort_keys=True)),
            )
            return int(cursor.lastrowid)

    def list_events(
        self,
        *,
        state: str | None = None,
        camera_session: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if state:
            clauses.append("state = ?")
            values.append(state)
        if camera_session:
            clauses.append("camera_session = ?")
            values.append(camera_session)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        values.append(max(1, min(limit, 1000)))
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM safety_events{where} ORDER BY first_observed_seconds DESC LIMIT ?",
                values,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM safety_events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return dict(row) if row else None

    def stream(self, after_sequence: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT sequence, event_id, transition, payload, created_at
                FROM event_stream WHERE sequence > ? ORDER BY sequence LIMIT ?
                """,
                (max(0, after_sequence), max(1, min(limit, 1000))),
            ).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def review(
        self, event_id: str, *, decision: str, reviewer: str, notes: str = ""
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE safety_events SET review_decision=?, reviewer=?, review_notes=?,
                    reviewed_at=CURRENT_TIMESTAMP WHERE event_id=?
                """,
                (decision, reviewer, notes, event_id),
            )
            if cursor.rowcount == 0:
                return None
            row = connection.execute(
                "SELECT * FROM safety_events WHERE event_id=?", (event_id,)
            ).fetchone()
            payload = dict(row)
            connection.execute(
                "INSERT INTO event_stream(event_id, transition, payload) VALUES (?, ?, ?)",
                (event_id, "event_reviewed", json.dumps(payload, sort_keys=True)),
            )
        return payload
