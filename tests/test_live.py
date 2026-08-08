from pathlib import Path

from construction_safety.live import LiveHelmetConfig


def test_live_hardhat_confidence_uses_evaluated_default() -> None:
    config = LiveHelmetConfig(ppe_model=Path("best.pt"), person_model="yolo11n.pt")
    assert config.hardhat_confidence == 0.50
