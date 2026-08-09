from types import SimpleNamespace

from construction_safety.tracking import tracked_people_from_result


class FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self.values = values

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self) -> list[object]:
        return self.values


def test_tracked_people_preserve_anonymous_track_ids() -> None:
    boxes = SimpleNamespace(
        xyxy=FakeTensor([[10, 20, 110, 220], [200, 30, 260, 100]]),
        conf=FakeTensor([0.91, 0.8]),
        cls=FakeTensor([0, 1]),
        id=FakeTensor([17, 22]),
    )
    result = SimpleNamespace(boxes=boxes, names={0: "person", 1: "bicycle"})
    tracked = tracked_people_from_result(result)
    assert len(tracked) == 1
    assert tracked[0].track_id == 17
    assert tracked[0].detection.class_name == "person"


def test_result_without_confirmed_tracks_is_empty() -> None:
    result = SimpleNamespace(boxes=SimpleNamespace(id=None))
    assert tracked_people_from_result(result) == []
