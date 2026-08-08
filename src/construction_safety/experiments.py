from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def load_experiment_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("experiment configuration root must be a mapping")
    required = {
        "experiment_id",
        "description",
        "model",
        "dataset_id",
        "epochs",
        "image_size",
        "batch_size",
        "workers",
        "device",
        "seed",
        "deterministic",
        "pretrained",
        "patience",
        "unseen_image_count",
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


def evaluation_batch_size(config: dict[str, Any]) -> int:
    value = int(config.get("evaluation_batch_size", config["batch_size"]))
    return value if value > 0 else 16


def run_detection_experiment(
    root: Path,
    config_path: Path,
    backup_root: Path | None = None,
    model_override: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    config = load_experiment_config(config_path)
    if str(config["device"]).casefold() not in {"mps", "cpu"}:
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            str(config.get("cuda_allocator", "expandable_segments:True")),
        )
    import torch
    from ultralytics import YOLO

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and not bool(config["deterministic"]):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dataset_root = root / "data" / "processed" / config["dataset_id"]
    data_yaml = dataset_root / "data.yaml"
    manifest = dataset_root / "manifest.csv"
    if not data_yaml.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"processed dataset is incomplete: {dataset_root}")
    configured_project = Path(str(config.get("run_project", "runs/detect")))
    run_project = (
        configured_project if configured_project.is_absolute() else root / configured_project
    )
    requested_run = run_project / config["experiment_id"]
    if requested_run.exists():
        raise FileExistsError(f"experiment output already exists: {requested_run}")

    metadata: dict[str, Any] = {
        "experiment_id": config["experiment_id"],
        "started_at_utc": datetime.now(UTC).isoformat(),
        "command": f"construction-safety experiments train --config {config_path}",
        "config": config,
        "config_sha256": sha256_file(config_path),
        "dataset_manifest_sha256": sha256_file(manifest),
        "git_commit": _git_commit(root),
        "git_worktree_clean": not bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "torch_mps_available": torch.backends.mps.is_available(),
        "torch_cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": int(config["seed"]),
    }

    def release_accelerator_cache() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    release_accelerator_cache()

    def on_train_start(trainer: Any) -> None:
        run_dir = Path(trainer.save_dir)
        shutil.copy2(config_path, run_dir / "experiment_config.yaml")
        (run_dir / "reproducibility_started.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def on_fit_epoch_end(trainer: Any) -> None:
        if bool(config.get("cleanup_accelerator_cache_each_epoch", False)):
            release_accelerator_cache()

    def on_model_save(trainer: Any) -> None:
        if backup_root is None:
            return
        period = max(1, int(config.get("save_period", 1)))
        completed_epoch = int(trainer.epoch) + 1
        if completed_epoch % period and completed_epoch != int(config["epochs"]):
            return
        destination = backup_root / str(config["experiment_id"])
        (destination / "weights").mkdir(parents=True, exist_ok=True)
        for name in ("last.pt", "best.pt"):
            source = Path(trainer.save_dir) / "weights" / name
            if source.is_file():
                shutil.copy2(source, destination / "weights" / name)
        for name in (
            "results.csv",
            "args.yaml",
            "experiment_config.yaml",
            "reproducibility_started.json",
        ):
            source = Path(trainer.save_dir) / name
            if source.is_file():
                shutil.copy2(source, destination / name)
        (destination / "checkpoint_status.json").write_text(
            json.dumps(
                {
                    "completed_epoch": completed_epoch,
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    configured_model = Path(str(config["model"]))
    if model_override is not None:
        model_source = model_override
    elif configured_model.is_absolute():
        model_source = configured_model
    elif configured_model.parent != Path("."):
        model_source = root / configured_model
    else:
        model_source = configured_model
    if model_source.parent != Path(".") and not model_source.is_file():
        raise FileNotFoundError(f"model checkpoint does not exist: {model_source}")
    model = YOLO(str(model_source))
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_model_save", on_model_save)
    train_arguments: dict[str, Any] = dict(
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
        plots=bool(config.get("plots", True)),
        verbose=True,
        cache=config.get("cache", False),
        amp=bool(config.get("amp", True)),
        save_period=int(config.get("save_period", -1)),
        optimizer=str(config.get("optimizer", "auto")),
        cos_lr=bool(config.get("cosine_learning_rate", False)),
        close_mosaic=int(config.get("close_mosaic", 10)),
        max_det=int(config.get("max_detections", 300)),
    )
    if "learning_rate" in config:
        train_arguments["lr0"] = float(config["learning_rate"])
    if "final_learning_rate_factor" in config:
        train_arguments["lrf"] = float(config["final_learning_rate_factor"])
    if "validation_confidence" in config:
        train_arguments["conf"] = float(config["validation_confidence"])
    train_results = model.train(**train_arguments)
    run_dir = Path(train_results.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    trained_model = YOLO(str(best_weights))
    evaluation_batch = evaluation_batch_size(config)
    test_results = trained_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(config["image_size"]),
        batch=evaluation_batch,
        workers=int(config["workers"]),
        device=str(config["device"]),
        project=str(run_dir),
        name="test_evaluation",
        exist_ok=False,
        plots=True,
        verbose=True,
        conf=float(config.get("final_validation_confidence", 0.001)),
        max_det=int(config.get("max_detections", 300)),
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
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "run_directory": str(run_dir),
            "best_weights": str(best_weights),
            "validation_metrics": _numeric_metrics(train_results.results_dict),
            "test_metrics": _numeric_metrics(test_results.results_dict),
            "unseen_images": [str(path.relative_to(root)) for path in unseen_images],
            "unseen_video_status": "pending: no unseen construction video supplied",
        }
    )
    additional_metrics: dict[str, dict[str, float]] = {}
    for evaluation in config.get("additional_test_sets", []):
        name = str(evaluation["name"])
        evaluation_yaml = dataset_root / str(evaluation["data_yaml"])
        if not evaluation_yaml.is_file():
            raise FileNotFoundError(f"additional evaluation YAML does not exist: {evaluation_yaml}")
        results = trained_model.val(
            data=str(evaluation_yaml),
            split="test",
            imgsz=int(config["image_size"]),
            batch=evaluation_batch,
            workers=int(config["workers"]),
            device=str(config["device"]),
            project=str(run_dir),
            name=name,
            exist_ok=False,
            plots=True,
            verbose=True,
            conf=float(config.get("final_validation_confidence", 0.001)),
            max_det=int(config.get("max_detections", 300)),
        )
        additional_metrics[name] = _numeric_metrics(results.results_dict)
    metadata["additional_test_metrics"] = additional_metrics
    (run_dir / "reproducibility.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if backup_root is not None:
        destination = backup_root / str(config["experiment_id"])
        shutil.copytree(run_dir, destination, dirs_exist_ok=True)
    release_accelerator_cache()
    return run_dir, metadata


run_smoke_experiment = run_detection_experiment
