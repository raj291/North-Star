from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_experiment_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("experiment configuration root must be a mapping")
    required = {
        "experiment_id", "description", "model", "dataset_id", "epochs", "image_size",
        "batch_size", "workers", "device", "seed", "deterministic", "pretrained",
        "patience", "unseen_image_count",
    }
    missing = required - document.keys()
    if missing:
        raise ValueError(f"experiment configuration is missing: {', '.join(sorted(missing))}")
    return document


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _package_versions() -> dict[str, str]:
    packages = ["ultralytics", "torch", "torchvision", "opencv-python", "numpy", "Pillow", "PyYAML"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    converted = {}
    for name, value in metrics.items():
        try:
            converted[name] = float(value)
        except (TypeError, ValueError):
            continue
    return converted


def run_smoke_experiment(root: Path, config_path: Path) -> tuple[Path, dict[str, Any]]:
    from ultralytics import YOLO
    import torch

    config = load_experiment_config(config_path)
    dataset_root = root / "data" / "processed" / config["dataset_id"]
    data_yaml = dataset_root / "data.yaml"
    manifest = dataset_root / "manifest.csv"
    if not data_yaml.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"processed dataset is incomplete: {dataset_root}")
    run_project = root / "runs" / "detect"
    requested_run = run_project / config["experiment_id"]
    if requested_run.exists():
        raise FileExistsError(f"experiment output already exists: {requested_run}")

    metadata: dict[str, Any] = {
        "experiment_id": config["experiment_id"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": "construction-safety experiments smoke",
        "config": config,
        "config_sha256": sha256_file(config_path),
        "dataset_manifest_sha256": sha256_file(manifest),
        "git_commit": _git_commit(root),
        "git_worktree_clean": not bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
            ).stdout.strip()
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "torch_mps_available": torch.backends.mps.is_available(),
        "seed": int(config["seed"]),
    }

    model = YOLO(str(config["model"]))
    train_results = model.train(
        data=str(data_yaml),
        epochs=int(config["epochs"]),
        imgsz=int(config["image_size"]),
        batch=int(config["batch_size"]),
        workers=int(config["workers"]),
        device=str(config["device"]),
        seed=int(config["seed"]),
        deterministic=bool(config["deterministic"]),
        pretrained=bool(config["pretrained"]),
        patience=int(config["patience"]),
        project=str(run_project),
        name=str(config["experiment_id"]),
        exist_ok=False,
        plots=True,
        verbose=True,
    )
    run_dir = Path(train_results.save_dir)
    shutil.copy2(config_path, run_dir / "experiment_config.yaml")
    best_weights = run_dir / "weights" / "best.pt"
    trained_model = YOLO(str(best_weights))
    test_results = trained_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(config["image_size"]),
        batch=int(config["batch_size"]),
        workers=int(config["workers"]),
        device=str(config["device"]),
        project=str(run_dir),
        name="test_evaluation",
        exist_ok=False,
        plots=True,
        verbose=True,
    )

    unseen_images = sorted((dataset_root / "images" / "test").glob("*"))[
        : int(config["unseen_image_count"])
    ]
    trained_model.predict(
        source=[str(path) for path in unseen_images],
        imgsz=int(config["image_size"]),
        device=str(config["device"]),
        conf=0.25,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(run_dir),
        name="unseen_images",
        exist_ok=False,
        verbose=True,
    )
    metadata.update(
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(run_dir),
            "best_weights": str(best_weights),
            "validation_metrics": _numeric_metrics(train_results.results_dict),
            "test_metrics": _numeric_metrics(test_results.results_dict),
            "unseen_images": [str(path.relative_to(root)) for path in unseen_images],
            "unseen_video_status": "pending: no unseen construction video supplied",
        }
    )
    (run_dir / "reproducibility.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_dir, metadata
