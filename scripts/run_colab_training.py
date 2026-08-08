from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import yaml

from construction_safety.experiments import run_detection_experiment


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"unsafe archive member: {member.filename}")
        archive.extractall(destination)


def validate_dataset(dataset_root: Path) -> None:
    with (dataset_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    images = list((dataset_root / "images").glob("*/*"))
    labels = list((dataset_root / "labels").glob("*/*.txt"))
    if len(manifest) != len(images) or len(images) != len(labels):
        counts = f"manifest={len(manifest)}, images={len(images)}, labels={len(labels)}"
        raise ValueError(f"dataset count mismatch: {counts}")
    dataset_yamls = sorted(dataset_root.glob("data*.yaml"))
    if not dataset_yamls:
        raise ValueError("dataset does not contain a data YAML file")
    for yaml_path in dataset_yamls:
        document = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        document["path"] = str(dataset_root.resolve())
        yaml_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage data locally and train on a Colab CUDA GPU")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-zip", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable; select a GPU runtime before training")
    archive = args.dataset_zip.resolve()
    if args.expected_sha256 and sha256_file(archive) != args.expected_sha256:
        raise ValueError("dataset archive SHA-256 does not match")
    root = args.repo_root.resolve()
    if Path("/content") not in root.parents:
        raise RuntimeError("this staging script must run from a Colab /content workspace")
    data_parent = root / "data" / "processed"
    data_parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset_root = data_parent / config["dataset_id"]
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    safe_extract(archive, data_parent)
    validate_dataset(dataset_root)
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {dataset_root}")
    run_dir, metadata = run_detection_experiment(
        root,
        args.config.resolve(),
        backup_root=args.backup_dir.resolve(),
        model_override=args.model.resolve() if args.model else None,
    )
    print(f"Completed: {run_dir}")
    print(f"Test metrics: {metadata['test_metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
