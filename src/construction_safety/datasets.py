from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSource:
    source_id: str
    project_name: str
    project_url: str
    priority: int
    stage: str
    expected_directory: str
    relevant_classes: tuple[str, ...]
    role: str
    main_warning: str

    @property
    def is_primary(self) -> bool:
        return self.stage == "primary"


REQUIRED_COLUMNS = {
    "source_id",
    "project_name",
    "project_url",
    "priority",
    "stage",
    "expected_directory",
    "relevant_classes",
    "role",
    "main_warning",
}


def load_registry(path: Path) -> list[DatasetSource]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Registry is missing columns: {', '.join(sorted(missing))}")

        sources: list[DatasetSource] = []
        seen: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            source_id = row["source_id"].strip()
            if not source_id:
                raise ValueError(f"Registry line {line_number} has an empty source_id")
            if source_id in seen:
                raise ValueError(f"Duplicate source_id in registry: {source_id}")
            seen.add(source_id)
            try:
                priority = int(row["priority"])
            except ValueError as exc:
                raise ValueError(
                    f"Registry line {line_number} has invalid priority: {row['priority']}"
                ) from exc
            sources.append(
                DatasetSource(
                    source_id=source_id,
                    project_name=row["project_name"].strip(),
                    project_url=row["project_url"].strip(),
                    priority=priority,
                    stage=row["stage"].strip(),
                    expected_directory=row["expected_directory"].strip(),
                    relevant_classes=tuple(
                        value.strip()
                        for value in row["relevant_classes"].split("|")
                        if value.strip()
                    ),
                    role=row["role"].strip(),
                    main_warning=row["main_warning"].strip(),
                )
            )
    return sorted(sources, key=lambda source: source.priority)


def dataset_presence(
    sources: list[DatasetSource], raw_root: Path
) -> list[tuple[DatasetSource, bool]]:
    return [(source, (raw_root / source.expected_directory).is_dir()) for source in sources]
