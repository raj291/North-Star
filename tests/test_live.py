from pathlib import Path
from types import SimpleNamespace

from construction_safety.events import SQLiteEventStore
from construction_safety.live import LiveHelmetConfig, run_live_helmet_detection


class FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self.values = values

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self) -> list[object]:
        return self.values


class FakeBoxes:
    def __init__(self, *, tracked: bool) -> None:
        self.xyxy = FakeTensor([[100, 100, 300, 400]] if tracked else [])
        self.conf = FakeTensor([0.9] if tracked else [])
        self.cls = FakeTensor([0] if tracked else [])
        self.id = FakeTensor([17]) if tracked else None

    def __len__(self) -> int:
        return len(self.conf.values)


class FakeModel:
    def __init__(self, class_name: str) -> None:
        self.names = {0: class_name}
        self.track_arguments = None

    def track(self, **arguments):
        self.track_arguments = arguments
        return [SimpleNamespace(boxes=FakeBoxes(tracked=True), names=self.names)]

    def predict(self, **_arguments):
        return [SimpleNamespace(boxes=FakeBoxes(tracked=False), names=self.names)]


class FakeCapture:
    def isOpened(self) -> bool:
        return True

    def set(self, *_arguments) -> None:
        return None

    def read(self):
        return True, SimpleNamespace(shape=(480, 640, 3))

    def release(self) -> None:
        return None


class WarmingCapture(FakeCapture):
    def __init__(self) -> None:
        self.read_attempts = 0

    def read(self):
        self.read_attempts += 1
        if self.read_attempts == 1:
            return False, None
        return super().read()


class FakeCV2:
    CAP_PROP_BUFFERSIZE = 1
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 0

    def VideoCapture(self, _camera_index: int) -> FakeCapture:
        return FakeCapture()

    @staticmethod
    def flip(frame, _axis):
        return frame

    @staticmethod
    def rectangle(*_arguments, **_keywords) -> None:
        return None

    @staticmethod
    def getTextSize(*_arguments):
        return (100, 12), 2

    @staticmethod
    def putText(*_arguments, **_keywords) -> None:
        return None

    @staticmethod
    def imshow(*_arguments) -> None:
        return None

    @staticmethod
    def waitKey(_delay: int) -> int:
        return -1

    @staticmethod
    def destroyAllWindows() -> None:
        return None


class WarmingCV2(FakeCV2):
    def __init__(self) -> None:
        self.capture = WarmingCapture()

    def VideoCapture(self, _camera_index: int) -> WarmingCapture:
        return self.capture


def test_live_hardhat_confidence_uses_evaluated_default() -> None:
    config = LiveHelmetConfig(ppe_model=Path("best.pt"), person_model="yolo11n.pt")
    assert config.hardhat_confidence == 0.50
    assert config.confirmed_hardhat_confidence == 0.70
    assert config.person_confidence == 0.10


def test_live_pipeline_uses_persistent_bytetrack(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    person_model = FakeModel("person")
    ppe_model = FakeModel("hardhat")

    def model_factory(identifier: str) -> FakeModel:
        return person_model if identifier == "person.pt" else ppe_model

    result = run_live_helmet_detection(
        LiveHelmetConfig(
            ppe_model=checkpoint,
            person_model="person.pt",
            device="cpu",
            tracker="custom_bytetrack.yaml",
            max_frames=1,
        ),
        model_factory=model_factory,
        cv2_module=FakeCV2(),
    )

    assert result.frames == 1
    assert result.unique_tracks == 1
    assert result.possible_missing_observations == 0
    assert person_model.track_arguments["persist"] is True
    assert person_model.track_arguments["tracker"] == "custom_bytetrack.yaml"
    assert person_model.track_arguments["conf"] == 0.10


def test_live_pipeline_allows_camera_warmup_frame(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    person_model = FakeModel("person")
    ppe_model = FakeModel("hardhat")
    camera = WarmingCV2()

    def model_factory(identifier: str) -> FakeModel:
        return person_model if identifier == "person.pt" else ppe_model

    result = run_live_helmet_detection(
        LiveHelmetConfig(
            ppe_model=checkpoint,
            person_model="person.pt",
            device="cpu",
            max_frames=1,
        ),
        model_factory=model_factory,
        cv2_module=camera,
    )

    assert result.frames == 1
    assert camera.capture.read_attempts == 2


def test_live_pipeline_persists_and_resolves_candidate_on_shutdown(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    database = tmp_path / "events.db"
    person_model = FakeModel("person")
    ppe_model = FakeModel("hardhat")

    def model_factory(identifier: str) -> FakeModel:
        return person_model if identifier == "person.pt" else ppe_model

    result = run_live_helmet_detection(
        LiveHelmetConfig(
            ppe_model=checkpoint,
            person_model="person.pt",
            device="cpu",
            event_database=database,
            max_frames=1,
        ),
        model_factory=model_factory,
        cv2_module=FakeCV2(),
    )

    assert result.confirmed_events == 0
    assert result.resolved_events == 1
    events = SQLiteEventStore(database).list_events()
    assert events[0]["state"] == "resolved"
    assert events[0]["resolution_reason"] == "session_ended"
