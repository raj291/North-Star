from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from construction_safety.association import HelmetState


class TemporalHelmetStatus(str, Enum):
    ESTABLISHING = "establishing_track"
    HELMET_DETECTED = "helmet_detected"
    POSSIBLE_MISSING_HARDHAT = "possible_missing_hardhat"
    UNKNOWN_VISIBILITY = "unknown_visibility"


@dataclass(frozen=True)
class TrackObservation:
    timestamp_seconds: float
    state: HelmetState


@dataclass(frozen=True)
class TrackTemporalSummary:
    track_id: int
    status: TemporalHelmetStatus
    track_age_seconds: float
    total_observations: int
    valid_observations: int
    missing_ratio: float | None


@dataclass
class _TrackHistory:
    first_seen_seconds: float
    last_seen_seconds: float
    observations: deque[TrackObservation] = field(default_factory=deque)


class TemporalHelmetEvaluator:
    def __init__(
        self,
        *,
        window_seconds: float = 3.0,
        minimum_track_age_seconds: float = 3.0,
        minimum_valid_observations: int = 12,
        missing_ratio_threshold: float = 0.8,
        track_retention_seconds: float = 3.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not 0 < minimum_track_age_seconds <= window_seconds:
            raise ValueError("minimum_track_age_seconds must be within the temporal window")
        if minimum_valid_observations <= 0:
            raise ValueError("minimum_valid_observations must be positive")
        if not 0.5 < missing_ratio_threshold <= 1.0:
            raise ValueError("missing_ratio_threshold must be greater than 0.5")
        if track_retention_seconds <= 0:
            raise ValueError("track_retention_seconds must be positive")
        self.window_seconds = window_seconds
        self.minimum_track_age_seconds = minimum_track_age_seconds
        self.minimum_valid_observations = minimum_valid_observations
        self.missing_ratio_threshold = missing_ratio_threshold
        self.track_retention_seconds = track_retention_seconds
        self._histories: dict[int, _TrackHistory] = {}

    def update(
        self,
        track_id: int,
        state: HelmetState,
        timestamp_seconds: float,
    ) -> TrackTemporalSummary:
        history = self._histories.get(track_id)
        if history is None:
            history = _TrackHistory(timestamp_seconds, timestamp_seconds)
            self._histories[track_id] = history
        elif timestamp_seconds < history.last_seen_seconds:
            raise ValueError("track observations must be time ordered")

        history.last_seen_seconds = timestamp_seconds
        history.observations.append(TrackObservation(timestamp_seconds, state))
        cutoff = timestamp_seconds - self.window_seconds
        while history.observations and history.observations[0].timestamp_seconds < cutoff:
            history.observations.popleft()
        return self._summarize(track_id, history, timestamp_seconds)

    def prune(self, timestamp_seconds: float) -> set[int]:
        removed = {
            track_id
            for track_id, history in self._histories.items()
            if timestamp_seconds - history.last_seen_seconds > self.track_retention_seconds
        }
        for track_id in removed:
            del self._histories[track_id]
        return removed

    def _summarize(
        self,
        track_id: int,
        history: _TrackHistory,
        timestamp_seconds: float,
    ) -> TrackTemporalSummary:
        valid = [
            observation
            for observation in history.observations
            if observation.state is not HelmetState.UNKNOWN
        ]
        missing_ratio = (
            sum(observation.state is HelmetState.NOT_DETECTED for observation in valid) / len(valid)
            if valid
            else None
        )
        track_age = timestamp_seconds - history.first_seen_seconds
        if track_age < self.minimum_track_age_seconds:
            status = TemporalHelmetStatus.ESTABLISHING
        elif missing_ratio is None:
            status = TemporalHelmetStatus.UNKNOWN_VISIBILITY
        elif len(valid) < self.minimum_valid_observations:
            status = TemporalHelmetStatus.ESTABLISHING
        elif missing_ratio >= self.missing_ratio_threshold:
            status = TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT
        elif missing_ratio <= 1.0 - self.missing_ratio_threshold:
            status = TemporalHelmetStatus.HELMET_DETECTED
        else:
            status = TemporalHelmetStatus.UNKNOWN_VISIBILITY
        return TrackTemporalSummary(
            track_id=track_id,
            status=status,
            track_age_seconds=track_age,
            total_observations=len(history.observations),
            valid_observations=len(valid),
            missing_ratio=missing_ratio,
        )
