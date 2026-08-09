import importlib.util
from pathlib import Path

import yaml


def _load_validate_dataset():
    script = Path(__file__).parents[1] / "scripts" / "run_colab_training.py"
    spec = importlib.util.spec_from_file_location("run_colab_training", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_dataset


def test_validate_dataset_rewrites_every_data_yaml(tmp_path: Path) -> None:
    validate_dataset = _load_validate_dataset()
    dataset_root = tmp_path / "dataset"
    (dataset_root / "images" / "test").mkdir(parents=True)
    (dataset_root / "labels" / "test").mkdir(parents=True)
    (dataset_root / "images" / "test" / "sample.jpg").write_bytes(b"image")
    (dataset_root / "labels" / "test" / "sample.txt").write_text("", encoding="utf-8")
    (dataset_root / "manifest.csv").write_text("filename\nsample.jpg\n", encoding="utf-8")
    for filename in ("data.yaml", "data_headwear_challenge.yaml"):
        (dataset_root / filename).write_text(
            yaml.safe_dump({"path": "/local/mac/path", "test": "images/test"}),
            encoding="utf-8",
        )

    validate_dataset(dataset_root)

    for filename in ("data.yaml", "data_headwear_challenge.yaml"):
        document = yaml.safe_load((dataset_root / filename).read_text(encoding="utf-8"))
        assert document["path"] == str(dataset_root.resolve())
