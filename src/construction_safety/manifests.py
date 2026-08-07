from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from construction_safety.datasets import DatasetSource


REQUIRED_FIELDS = {
    "source_id",
    "project_name",
    "project_url",
    "dataset_version",
    "retrieved_at",
    "license",
    "original_image_count",
    "original_classes",
    "export_format",
    "preprocessing",
    "augmentations",
    "raw_archive_sha256",
    "notes",
}
PLACEHOLDER_MARKERS = ("REPLACE_", "RECORD_", "VERIFY_")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("manifest root must be a mapping")
    return document


def validate_manifest(
    document: dict[str, Any],
    registry: dict[str, DatasetSource],
) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_FIELDS - document.keys()
    extra = document.keys() - REQUIRED_FIELDS
    if missing:
        errors.append(f"missing fields: {', '.join(sorted(missing))}")
    if extra:
        errors.append(f"unknown fields: {', '.join(sorted(extra))}")

    source_id = document.get("source_id")
    if source_id not in registry:
        errors.append(f"source_id is not in the dataset registry: {source_id!r}")
    elif document.get("project_url") != registry[source_id].project_url:
        errors.append("project_url does not match the dataset registry")

    for key, value in document.items():
        rendered = str(value)
        if any(marker in rendered for marker in PLACEHOLDER_MARKERS):
            errors.append(f"{key} still contains a placeholder")

    retrieved_at = document.get("retrieved_at")
    if not isinstance(retrieved_at, date):
        errors.append("retrieved_at must be an ISO date (YYYY-MM-DD)")
    elif retrieved_at > date.today():
        errors.append("retrieved_at cannot be in the future")

    image_count = document.get("original_image_count")
    if not isinstance(image_count, int) or isinstance(image_count, bool) or image_count <= 0:
        errors.append("original_image_count must be a positive integer")

    for key in ("original_classes", "preprocessing", "augmentations"):
        if key in document and not isinstance(document[key], list):
            errors.append(f"{key} must be a list")

    archive_hash = document.get("raw_archive_sha256", "")
    if not isinstance(archive_hash, str) or not SHA256_PATTERN.fullmatch(archive_hash):
        errors.append("raw_archive_sha256 must be exactly 64 hexadecimal characters")

    for key in ("project_name", "dataset_version", "license", "export_format"):
        value = document.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a non-empty string")

    return errors
