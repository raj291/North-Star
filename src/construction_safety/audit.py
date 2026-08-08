from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
BOX_COLORS = (
    "#e63946",
    "#f4a261",
    "#2a9d8f",
    "#457b9d",
    "#9b5de5",
    "#00b4d8",
    "#ff006e",
)


@dataclass(frozen=True)
class Box:
    class_id: int
    center_x: float
    center_y: float
    width: float
    height: float

    @property
    def area_fraction(self) -> float:
        return self.width * self.height


@dataclass
class AuditIssue:
    severity: str
    code: str
    split: str
    image_path: str
    label_path: str
    detail: str


@dataclass
class ImageRecord:
    split: str
    image_path: Path
    label_path: Path | None
    relative_image: str
    relative_label: str
    source_stem: str
    width: int = 0
    height: int = 0
    checksum: str = ""
    perceptual_hash: str = ""
    boxes: list[Box] = field(default_factory=list)
    readable: bool = False


@dataclass
class AuditResult:
    source_id: str
    source_root: Path
    output_root: Path
    class_names: list[str]
    records: list[ImageRecord]
    issues: list[AuditIssue]
    exact_clusters: list[list[ImageRecord]]
    near_clusters: list[list[ImageRecord]]
    sequence_clusters: list[list[ImageRecord]]
    summary: dict


def load_class_names(data_yaml: Path) -> list[str]:
    with data_yaml.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("data.yaml root must be a mapping")
    names = document.get("names")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    if isinstance(names, dict):
        try:
            ordered = sorted((int(key), value) for key, value in names.items())
        except (TypeError, ValueError) as exc:
            raise ValueError("data.yaml class IDs must be integers") from exc
        if not all(isinstance(value, str) for _, value in ordered):
            raise ValueError("data.yaml class names must be strings")
        return [value for _, value in ordered]
    raise ValueError("data.yaml must contain a names list or mapping")


def sha256_path(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_label(
    path: Path,
    class_count: int,
    split: str,
    relative_image: str,
    relative_label: str,
    small_area_threshold: float,
) -> tuple[list[Box], list[AuditIssue]]:
    boxes: list[Box] = []
    issues: list[AuditIssue] = []
    seen: set[tuple[int, float, float, float, float]] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [
            AuditIssue("error", "unreadable_label", split, relative_image, relative_label, str(exc))
        ]

    if not lines:
        issues.append(
            AuditIssue(
                "warning", "empty_label", split, relative_image, relative_label, "no objects"
            )
        )
    for line_number, line in enumerate(lines, start=1):
        tokens = line.split()
        if len(tokens) != 5:
            issues.append(
                AuditIssue(
                    "error",
                    "invalid_column_count",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: expected 5 values, found {len(tokens)}",
                )
            )
            continue
        try:
            class_id = int(tokens[0])
            values = tuple(float(token) for token in tokens[1:])
        except ValueError:
            issues.append(
                AuditIssue(
                    "error",
                    "invalid_number",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: values are not valid numbers",
                )
            )
            continue
        center_x, center_y, width, height = values
        if not all(math.isfinite(value) for value in values):
            issues.append(
                AuditIssue(
                    "error",
                    "non_finite_box",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: box contains NaN or infinity",
                )
            )
            continue
        if not 0 <= class_id < class_count:
            issues.append(
                AuditIssue(
                    "error",
                    "unknown_class_id",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: class {class_id} is outside 0..{class_count - 1}",
                )
            )
            continue
        if not (0 <= center_x <= 1 and 0 <= center_y <= 1):
            issues.append(
                AuditIssue(
                    "error",
                    "center_out_of_range",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: center=({center_x:g}, {center_y:g})",
                )
            )
            continue
        if width <= 0 or height <= 0:
            issues.append(
                AuditIssue(
                    "error",
                    "zero_area_box",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: size=({width:g}, {height:g})",
                )
            )
            continue
        if width > 1 or height > 1:
            issues.append(
                AuditIssue(
                    "error",
                    "size_out_of_range",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: size=({width:g}, {height:g})",
                )
            )
            continue
        box = Box(class_id, center_x, center_y, width, height)
        key = (class_id, *values)
        if key in seen:
            issues.append(
                AuditIssue(
                    "warning",
                    "duplicate_box",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: exact duplicate annotation",
                )
            )
        seen.add(key)
        if (
            center_x - width / 2 < 0
            or center_x + width / 2 > 1
            or center_y - height / 2 < 0
            or center_y + height / 2 > 1
        ):
            issues.append(
                AuditIssue(
                    "warning",
                    "box_crosses_boundary",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: normalized box extends beyond the image",
                )
            )
        if box.area_fraction < small_area_threshold:
            issues.append(
                AuditIssue(
                    "info",
                    "extremely_small_box",
                    split,
                    relative_image,
                    relative_label,
                    f"line {line_number}: area={box.area_fraction:.8f}",
                )
            )
        boxes.append(box)
    return boxes, issues


def source_stem(path: Path) -> str:
    return path.stem.split(".rf.", maxsplit=1)[0].casefold()


def discover_records(
    source_root: Path,
    class_count: int,
    small_area_threshold: float,
) -> tuple[list[ImageRecord], list[AuditIssue]]:
    records: list[ImageRecord] = []
    issues: list[AuditIssue] = []
    split_names = [
        name for name in ("train", "valid", "val", "test") if (source_root / name).is_dir()
    ]
    if not split_names:
        raise ValueError(f"No train/valid/val/test split directories found in {source_root}")

    for split in split_names:
        image_root = source_root / split / "images"
        label_root = source_root / split / "labels"
        images = (
            {
                path.stem: path
                for path in sorted(image_root.iterdir())
                if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
            }
            if image_root.is_dir()
            else {}
        )
        labels = (
            {path.stem: path for path in sorted(label_root.glob("*.txt")) if path.is_file()}
            if label_root.is_dir()
            else {}
        )

        for stem in sorted(labels.keys() - images.keys()):
            label_path = labels[stem]
            issues.append(
                AuditIssue(
                    "error",
                    "orphan_label",
                    split,
                    "",
                    str(label_path.relative_to(source_root)),
                    "label has no matching image",
                )
            )
        for stem, image_path in sorted(images.items()):
            label_path = labels.get(stem)
            relative_image = str(image_path.relative_to(source_root))
            relative_label = str(label_path.relative_to(source_root)) if label_path else ""
            record = ImageRecord(
                split=split,
                image_path=image_path,
                label_path=label_path,
                relative_image=relative_image,
                relative_label=relative_label,
                source_stem=source_stem(image_path),
            )
            if label_path is None:
                issues.append(
                    AuditIssue(
                        "error",
                        "missing_label",
                        split,
                        relative_image,
                        "",
                        "image has no matching label",
                    )
                )
            else:
                record.boxes, label_issues = parse_yolo_label(
                    label_path,
                    class_count,
                    split,
                    relative_image,
                    relative_label,
                    small_area_threshold,
                )
                issues.extend(label_issues)
            try:
                record.checksum = sha256_path(image_path)
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    record.width, record.height = image.size
                    record.perceptual_hash = str(imagehash.phash(image))
                record.readable = True
            except (OSError, ValueError) as exc:
                issues.append(
                    AuditIssue(
                        "error", "corrupt_image", split, relative_image, relative_label, str(exc)
                    )
                )
            records.append(record)
    return records, issues


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def clusters(self, records: list[ImageRecord]) -> list[list[ImageRecord]]:
        grouped: dict[int, list[ImageRecord]] = defaultdict(list)
        for index, record in enumerate(records):
            grouped[self.find(index)].append(record)
        return [group for group in grouped.values() if len(group) > 1]


class BKTree:
    def __init__(self) -> None:
        self.root: tuple[int, int, dict] | None = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = (value, index, {})
            return
        node = self.root
        while True:
            node_value, _, children = node
            distance = self.distance(value, node_value)
            if distance not in children:
                children[distance] = (value, index, {})
                return
            node = children[distance]

    def search(self, value: int, threshold: int) -> list[int]:
        if self.root is None:
            return []
        matches: list[int] = []
        pending = [self.root]
        while pending:
            node_value, index, children = pending.pop()
            distance = self.distance(value, node_value)
            if distance <= threshold:
                matches.append(index)
            lower, upper = distance - threshold, distance + threshold
            pending.extend(child for edge, child in children.items() if lower <= edge <= upper)
        return matches


def duplicate_clusters(
    records: list[ImageRecord], near_distance: int
) -> tuple[list[list[ImageRecord]], list[list[ImageRecord]], list[list[ImageRecord]]]:
    exact_by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    sequence_by_stem: dict[str, list[ImageRecord]] = defaultdict(list)
    readable = [record for record in records if record.readable]
    for record in readable:
        exact_by_hash[record.checksum].append(record)
        sequence_by_stem[record.source_stem].append(record)
    exact = [group for group in exact_by_hash.values() if len(group) > 1]
    sequences = [group for group in sequence_by_stem.values() if len(group) > 1]

    union_find = UnionFind(len(readable))
    tree = BKTree()
    for index, record in enumerate(readable):
        hash_value = int(record.perceptual_hash, 16)
        for neighbor in tree.search(hash_value, near_distance):
            union_find.union(index, neighbor)
        tree.add(hash_value, index)
    near = union_find.clusters(readable)
    return exact, near, sequences


def cross_split(group: list[ImageRecord]) -> bool:
    return len({record.split for record in group}) > 1


def class_statistics(
    records: list[ImageRecord], class_names: list[str], small_area: float
) -> list[dict]:
    box_areas: dict[int, list[float]] = defaultdict(list)
    images_with_class: Counter[int] = Counter()
    for record in records:
        present: set[int] = set()
        for box in record.boxes:
            box_areas[box.class_id].append(box.area_fraction)
            present.add(box.class_id)
        images_with_class.update(present)
    rows: list[dict] = []
    for class_id, name in enumerate(class_names):
        areas = box_areas[class_id]
        rows.append(
            {
                "class_id": class_id,
                "class_name": name,
                "box_count": len(areas),
                "images_with_class": images_with_class[class_id],
                "small_box_count": sum(area < small_area for area in areas),
                "mean_area_fraction": statistics.fmean(areas) if areas else 0,
                "median_area_fraction": statistics.median(areas) if areas else 0,
            }
        )
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_cluster_csv(path: Path, cluster_type: str, clusters: list[list[ImageRecord]]) -> None:
    rows = []
    for cluster_id, group in enumerate(sorted(clusters, key=lambda value: -len(value)), start=1):
        rows.append(
            {
                "cluster_type": cluster_type,
                "cluster_id": cluster_id,
                "image_count": len(group),
                "splits": "|".join(sorted({record.split for record in group})),
                "cross_split": str(cross_split(group)).lower(),
                "members": "|".join(record.relative_image for record in group),
            }
        )
    write_csv(
        path,
        ["cluster_type", "cluster_id", "image_count", "splits", "cross_split", "members"],
        rows,
    )


def annotate_thumbnail(
    record: ImageRecord, class_names: list[str], size: tuple[int, int]
) -> Image.Image:
    with Image.open(record.image_path) as source:
        source = ImageOps.exif_transpose(source).convert("RGB")
        original_width, original_height = source.size
        scale = min(size[0] / original_width, size[1] / original_height)
        resized_size = (
            max(1, round(original_width * scale)),
            max(1, round(original_height * scale)),
        )
        source = source.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "#111827")
    offset_x = (size[0] - source.width) // 2
    offset_y = (size[1] - source.height) // 2
    canvas.paste(source, (offset_x, offset_y))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for box in record.boxes:
        color = BOX_COLORS[box.class_id % len(BOX_COLORS)]
        x1 = offset_x + (box.center_x - box.width / 2) * source.width
        y1 = offset_y + (box.center_y - box.height / 2) * source.height
        x2 = offset_x + (box.center_x + box.width / 2) * source.width
        y2 = offset_y + (box.center_y + box.height / 2) * source.height
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = class_names[box.class_id]
        text_box = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((x1, y1), label, fill="white", font=font)
    return canvas


def render_contact_pages(
    records: list[ImageRecord],
    class_names: list[str],
    output_dir: Path,
    prefix: str,
    page_size: int = 20,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_width, tile_height = 260, 220
    image_height = 185
    columns, rows = 5, 4
    font = ImageFont.load_default()
    page_count = 0
    for page_index in range(0, len(records), page_size):
        page_records = records[page_index : page_index + page_size]
        sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#e5e7eb")
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(page_records):
            row, column = divmod(index, columns)
            left, top = column * tile_width, row * tile_height
            thumbnail = annotate_thumbnail(record, class_names, (tile_width - 10, image_height))
            sheet.paste(thumbnail, (left + 5, top + 5))
            caption = f"{record.split}: {record.image_path.name}"
            if len(caption) > 38:
                caption = caption[:35] + "..."
            draw.text((left + 6, top + image_height + 8), caption, fill="#111827", font=font)
        page_count += 1
        sheet.save(output_dir / f"{prefix}_{page_count:03d}.png", optimize=True)
    return page_count


def generate_contact_sheets(
    records: list[ImageRecord],
    class_names: list[str],
    relevant_classes: list[str],
    output_root: Path,
    seed: int,
    random_samples: int,
    class_samples: int,
) -> dict[str, int]:
    randomizer = random.Random(seed)
    readable = [record for record in records if record.readable]
    random_selection = randomizer.sample(readable, min(random_samples, len(readable)))
    page_counts = {
        "random": render_contact_pages(
            random_selection, class_names, output_root / "random", "random"
        )
    }
    lookup = {name.casefold(): class_id for class_id, name in enumerate(class_names)}
    for requested_name in relevant_classes:
        class_id = lookup.get(requested_name.casefold())
        if class_id is None:
            continue
        candidates = [
            record for record in readable if any(box.class_id == class_id for box in record.boxes)
        ]
        selection = randomizer.sample(candidates, min(class_samples, len(candidates)))
        safe_name = (
            "".join(character if character.isalnum() else "_" for character in requested_name)
            .strip("_")
            .lower()
        )
        page_counts[requested_name] = render_contact_pages(
            selection, class_names, output_root / "classes" / safe_name, safe_name
        )
    return page_counts


def build_summary(
    source_id: str,
    records: list[ImageRecord],
    issues: list[AuditIssue],
    class_rows: list[dict],
    exact: list[list[ImageRecord]],
    near: list[list[ImageRecord]],
    sequences: list[list[ImageRecord]],
    contact_pages: dict[str, int],
) -> dict:
    split_counts = Counter(record.split for record in records)
    issue_counts = Counter(issue.code for issue in issues)
    severity_counts = Counter(issue.severity for issue in issues)
    return {
        "source_id": source_id,
        "image_count": len(records),
        "readable_image_count": sum(record.readable for record in records),
        "label_count": sum(record.label_path is not None for record in records),
        "box_count": sum(len(record.boxes) for record in records),
        "images_with_zero_objects": sum(not record.boxes for record in records),
        "split_image_counts": dict(sorted(split_counts.items())),
        "class_distribution": class_rows,
        "issue_counts": dict(sorted(issue_counts.items())),
        "severity_counts": dict(sorted(severity_counts.items())),
        "exact_duplicate_clusters": len(exact),
        "exact_cross_split_clusters": sum(cross_split(group) for group in exact),
        "near_duplicate_clusters": len(near),
        "near_cross_split_clusters": sum(cross_split(group) for group in near),
        "same_source_stem_clusters": len(sequences),
        "same_source_stem_cross_split_clusters": sum(cross_split(group) for group in sequences),
        "contact_sheet_pages": contact_pages,
    }


def write_report(result: AuditResult) -> None:
    summary = result.summary
    class_lines = [
        "| ID | Class | Boxes | Images | Very small | Median area |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary["class_distribution"]:
        class_lines.append(
            f"| {row['class_id']} | `{row['class_name']}` | {row['box_count']:,} | "
            f"{row['images_with_class']:,} | {row['small_box_count']:,} | "
            f"{row['median_area_fraction']:.6f} |"
        )
    issue_lines = [f"- `{code}`: {count:,}" for code, count in summary["issue_counts"].items()] or [
        "- No annotation or image-integrity issues detected."
    ]
    report = f"""# Dataset Audit: {result.source_id}

## Inventory

- Images: {summary["image_count"]:,}
- Readable images: {summary["readable_image_count"]:,}
- Matching labels: {summary["label_count"]:,}
- Bounding boxes: {summary["box_count"]:,}
- Images with zero parsed objects: {summary["images_with_zero_objects"]:,}
- Split images: {json.dumps(summary["split_image_counts"], sort_keys=True)}

## Class distribution

{chr(10).join(class_lines)}

## Automated issues

{chr(10).join(issue_lines)}

Severity totals: {json.dumps(summary["severity_counts"], sort_keys=True)}

## Duplicate and leakage signals

- Exact duplicate clusters: {summary["exact_duplicate_clusters"]:,}
- Exact clusters crossing splits: {summary["exact_cross_split_clusters"]:,}
- Perceptual near-duplicate clusters: {summary["near_duplicate_clusters"]:,}
- Near-duplicate clusters crossing splits: {summary["near_cross_split_clusters"]:,}
- Repeated source-filename clusters: {summary["same_source_stem_clusters"]:,}
- Repeated source-filename clusters crossing splits:
  {summary["same_source_stem_cross_split_clusters"]:,}

Any cross-split cluster is a leakage warning and must be resolved before using the public
split for model selection or final evaluation. Perceptual clusters are review candidates,
not automatic proof that images share the same original scene.

## Visual review

Annotated contact sheets are in `contact_sheets/`. They are deterministic for the recorded
seed and include the roadmap-required random sample plus per-relevant-class samples.

## Gate decision

This automated report does not approve the source. A human must review the contact sheets,
confirm the geometry of `person`, `helmet`, `vest`, and `head`, verify license attribution,
and assess duplicate clusters before normalization.
"""
    (result.output_root / "report.md").write_text(report, encoding="utf-8")


def audit_dataset(
    source_id: str,
    source_root: Path,
    output_root: Path,
    relevant_classes: list[str],
    seed: int = 42,
    random_samples: int = 200,
    class_samples: int = 50,
    near_distance: int = 4,
    small_area_threshold: float = 0.0005,
) -> AuditResult:
    class_names = load_class_names(source_root / "data.yaml")
    records, issues = discover_records(source_root, len(class_names), small_area_threshold)
    exact, near, sequences = duplicate_clusters(records, near_distance)
    class_rows = class_statistics(records, class_names, small_area_threshold)
    output_root.mkdir(parents=True, exist_ok=True)

    write_csv(
        output_root / "issues.csv",
        ["severity", "code", "split", "image_path", "label_path", "detail"],
        (issue.__dict__ for issue in issues),
    )
    write_csv(
        output_root / "class_distribution.csv",
        [
            "class_id",
            "class_name",
            "box_count",
            "images_with_class",
            "small_box_count",
            "mean_area_fraction",
            "median_area_fraction",
        ],
        class_rows,
    )
    write_cluster_csv(output_root / "exact_duplicates.csv", "exact", exact)
    write_cluster_csv(output_root / "near_duplicates.csv", "perceptual", near)
    write_cluster_csv(output_root / "source_stem_clusters.csv", "source_stem", sequences)
    contact_pages = generate_contact_sheets(
        records,
        class_names,
        relevant_classes,
        output_root / "contact_sheets",
        seed,
        random_samples,
        class_samples,
    )
    summary = build_summary(
        source_id, records, issues, class_rows, exact, near, sequences, contact_pages
    )
    summary.update(
        {
            "seed": seed,
            "random_sample_target": random_samples,
            "class_sample_target": class_samples,
            "near_duplicate_hamming_distance": near_distance,
            "small_box_area_threshold": small_area_threshold,
        }
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = AuditResult(
        source_id,
        source_root,
        output_root,
        class_names,
        records,
        issues,
        exact,
        near,
        sequences,
        summary,
    )
    write_report(result)
    return result
