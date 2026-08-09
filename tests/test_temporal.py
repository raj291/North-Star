from construction_safety.association import HelmetState
from construction_safety.temporal import TemporalHelmetEvaluator, TemporalHelmetStatus


def evaluator() -> TemporalHelmetEvaluator:
    return TemporalHelmetEvaluator(
        window_seconds=3.0,
        minimum_track_age_seconds=3.0,
        minimum_valid_observations=4,
        missing_ratio_threshold=0.8,
        track_retention_seconds=2.0,
    )


def test_single_frame_cannot_become_possible_missing() -> None:
    summary = evaluator().update(17, HelmetState.NOT_DETECTED, 0.0)
    assert summary.status is TemporalHelmetStatus.ESTABLISHING


def test_sustained_missing_observations_cross_confirmation_ratio() -> None:
    monitor = evaluator()
    for timestamp in (0.0, 1.0, 2.0):
        monitor.update(17, HelmetState.NOT_DETECTED, timestamp)
    summary = monitor.update(17, HelmetState.NOT_DETECTED, 3.0)
    assert summary.status is TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT
    assert summary.missing_ratio == 1.0


def test_unknown_visibility_is_excluded_from_valid_denominator() -> None:
    monitor = evaluator()
    monitor.update(17, HelmetState.NOT_DETECTED, 0.0)
    monitor.update(17, HelmetState.UNKNOWN, 1.0)
    monitor.update(17, HelmetState.NOT_DETECTED, 2.0)
    monitor.update(17, HelmetState.NOT_DETECTED, 2.5)
    summary = monitor.update(17, HelmetState.NOT_DETECTED, 3.0)
    assert summary.valid_observations == 4
    assert summary.missing_ratio == 1.0
    assert summary.status is TemporalHelmetStatus.POSSIBLE_MISSING_HARDHAT


def test_sustained_detection_recovers_after_missing_window_expires() -> None:
    monitor = evaluator()
    for timestamp in (0.0, 1.0, 2.0, 3.0):
        monitor.update(17, HelmetState.NOT_DETECTED, timestamp)
    for timestamp in (4.0, 5.0, 6.0):
        monitor.update(17, HelmetState.DETECTED, timestamp)
    summary = monitor.update(17, HelmetState.DETECTED, 7.0)
    assert summary.status is TemporalHelmetStatus.HELMET_DETECTED
    assert summary.missing_ratio == 0.0


def test_track_histories_are_independent_and_pruned_after_retention() -> None:
    monitor = evaluator()
    monitor.update(17, HelmetState.NOT_DETECTED, 0.0)
    monitor.update(22, HelmetState.DETECTED, 1.0)
    assert monitor.prune(2.5) == {17}
    assert monitor.prune(3.5) == {22}
