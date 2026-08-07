from pathlib import Path

import pytest

from construction_safety.experiments import (
    evaluation_batch_size,
    load_experiment_config,
    sha256_file,
)


def test_experiment_config_requires_reproducibility_fields(tmp_path: Path) -> None:
    path = tmp_path / "experiment.yaml"
    path.write_text("experiment_id: incomplete\n", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration is missing"):
        load_experiment_config(path)


def test_sha256_file_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text("record\n", encoding="utf-8")
    assert sha256_file(path) == sha256_file(path)
    assert len(sha256_file(path)) == 64


def test_evaluation_batch_replaces_training_autobatch() -> None:
    assert evaluation_batch_size({"batch_size": -1}) == 16
    assert evaluation_batch_size({"batch_size": -1, "evaluation_batch_size": 24}) == 24
