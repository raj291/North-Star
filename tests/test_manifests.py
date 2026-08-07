from datetime import date, timedelta
from pathlib import Path

from construction_safety.datasets import load_registry
from construction_safety.manifests import sha256_file, validate_manifest


def registry_map():
    root = Path(__file__).resolve().parents[1]
    sources = load_registry(root / "config" / "dataset_registry.csv")
    return {source.source_id: source for source in sources}


def valid_document() -> dict:
    source = registry_map()["ppe_detection_zl3mi"]
    return {
        "source_id": source.source_id,
        "project_name": source.project_name,
        "project_url": source.project_url,
        "dataset_version": "12",
        "retrieved_at": date.today(),
        "license": "CC BY 4.0",
        "original_image_count": 6267,
        "original_classes": ["person", "helmet", "vest", "head"],
        "export_format": "YOLOv8",
        "preprocessing": [],
        "augmentations": [],
        "raw_archive_sha256": "a" * 64,
        "notes": "Audited against the version page.",
    }


def test_valid_manifest_passes() -> None:
    assert validate_manifest(valid_document(), registry_map()) == []


def test_manifest_rejects_future_date_and_bad_hash() -> None:
    document = valid_document()
    document["retrieved_at"] = date.today() + timedelta(days=1)
    document["raw_archive_sha256"] = "not-a-hash"
    errors = validate_manifest(document, registry_map())
    assert "retrieved_at cannot be in the future" in errors
    assert "raw_archive_sha256 must be exactly 64 hexadecimal characters" in errors


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "archive.zip"
    path.write_bytes(b"construction-safety")
    assert sha256_file(path) == "a0e8515038b5f13367e3c119ca73aa88c38f7e0a61bd5663aeb5e1c219cc903f"
