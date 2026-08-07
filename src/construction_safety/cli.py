from __future__ import annotations

import argparse
import sys
from pathlib import Path

from construction_safety.audit import audit_dataset
from construction_safety.datasets import dataset_presence, load_registry
from construction_safety.experiments import load_experiment_config, run_smoke_experiment
from construction_safety.manifests import load_manifest, sha256_file, validate_manifest
from construction_safety.normalization import load_normalization_config, normalize_dataset
from construction_safety.review import apply_review, load_review_config


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def command_datasets_status(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    sources = load_registry(root / "config" / "dataset_registry.csv")
    rows = dataset_presence(sources, root / "data" / "raw")
    print(f"Dataset inventory: {root / 'data' / 'raw'}")
    print("STATUS   STAGE      SOURCE_ID                     PROJECT")
    for source, present in rows:
        status = "present" if present else "missing"
        print(f"{status:<8} {source.stage:<10} {source.source_id:<29} {source.project_name}")
    present_count = sum(present for _, present in rows)
    print(f"\n{present_count}/{len(rows)} registered sources present")
    missing_primary = [source.source_id for source, present in rows if source.is_primary and not present]
    if missing_primary:
        print("Primary sources still needed: " + ", ".join(missing_primary))
    return 0


def command_datasets_audit(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    sources = load_registry(root / "config" / "dataset_registry.csv")
    registry = {source.source_id: source for source in sources}
    source = registry.get(args.source_id)
    if source is None:
        print(f"Unknown source_id: {args.source_id}", file=sys.stderr)
        return 2
    source_root = root / "data" / "raw" / source.expected_directory
    if not source_root.is_dir():
        print(f"Dataset is not present: {source_root}", file=sys.stderr)
        return 2
    output_root = root / "data" / "audits" / source.source_id
    print(f"Auditing {source.source_id} from {source_root}")
    result = audit_dataset(
        source_id=source.source_id,
        source_root=source_root,
        output_root=output_root,
        relevant_classes=list(source.relevant_classes),
        seed=args.seed,
        random_samples=args.random_samples,
        class_samples=args.class_samples,
        near_distance=args.near_distance,
        small_area_threshold=args.small_area_threshold,
    )
    summary = result.summary
    print(f"Images: {summary['image_count']:,}")
    print(f"Boxes: {summary['box_count']:,}")
    print(f"Errors: {summary['severity_counts'].get('error', 0):,}")
    print(f"Warnings: {summary['severity_counts'].get('warning', 0):,}")
    print(f"Near-duplicate clusters crossing splits: {summary['near_cross_split_clusters']:,}")
    print(f"Report: {output_root / 'report.md'}")
    return 1 if summary["severity_counts"].get("error", 0) else 0


def command_manifests_validate(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    sources = load_registry(root / "config" / "dataset_registry.csv")
    registry = {source.source_id: source for source in sources}
    manifest_root = root / "manifests" / "sources"
    paths = sorted(path for path in manifest_root.glob("*.yaml") if not path.name.startswith("_"))
    if not paths:
        print(f"No completed source manifests found in {manifest_root}")
        print("Copy _template.yaml after downloading the first source dataset.")
        return 0

    failure_count = 0
    seen_source_ids: set[str] = set()
    for path in paths:
        try:
            document = load_manifest(path)
            errors = validate_manifest(document, registry)
        except (OSError, ValueError) as exc:
            errors = [str(exc)]
            document = {}
        source_id = document.get("source_id")
        if source_id in seen_source_ids:
            errors.append(f"duplicate manifest for source_id: {source_id}")
        if source_id:
            seen_source_ids.add(source_id)
        if errors:
            failure_count += 1
            print(f"FAIL {path.name}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"PASS {path.name}")
    print(f"\nValidated {len(paths)} manifest(s); {failure_count} failed")
    return 1 if failure_count else 0


def command_sha256(args: argparse.Namespace) -> int:
    path = args.path.resolve()
    if not path.is_file():
        print(f"Not a file: {path}", file=sys.stderr)
        return 2
    print(f"{sha256_file(path)}  {path}")
    return 0


def command_experiments_smoke(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config_path = args.config.resolve() if args.config else root / "config" / "experiments" / "exp000_smoke.yaml"
    config = load_experiment_config(config_path)
    print(f"Running {config['experiment_id']} with {config['model']} on {config['device']}")
    run_dir, metadata = run_smoke_experiment(root, config_path)
    print(f"Run: {run_dir}")
    print(f"Validation metrics: {metadata['validation_metrics']}")
    print(f"Test metrics: {metadata['test_metrics']}")
    print(f"Unseen image predictions: {run_dir / 'unseen_images'}")
    return 0


def command_datasets_normalize(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config_path = args.config.resolve() if args.config else root / "config" / "normalization" / f"{args.source_id}.yaml"
    config = load_normalization_config(config_path)
    if config["source_id"] != args.source_id:
        print("source_id does not match the normalization configuration", file=sys.stderr)
        return 2
    source_root = root / "data" / "raw" / args.source_id
    output_root = root / "data" / "processed" / config["dataset_id"]
    if not source_root.is_dir():
        print(f"Dataset is not present: {source_root}", file=sys.stderr)
        return 2
    print(f"Normalizing {args.source_id} into {output_root}")
    result = normalize_dataset(source_root, output_root, config)
    summary = result.summary
    print(f"Processed images: {summary['processed_image_count']:,}")
    print(f"Processed boxes: {summary['processed_box_count']:,}")
    print(f"Groups: {summary['group_count']:,}")
    print(f"Leakage violations: {summary['leakage_violation_count']:,}")
    print(f"Review queue: {summary['review_queue_count']:,}")
    print(f"Report: {output_root / 'normalization_report.md'}")
    return 1 if summary["leakage_violation_count"] else 0


def command_datasets_apply_review(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config_path = args.config.resolve() if args.config else root / "config" / "reviews" / f"{args.dataset_id}.yaml"
    config = load_review_config(config_path)
    if config["dataset_id"] != args.dataset_id:
        print("dataset_id does not match the review configuration", file=sys.stderr)
        return 2
    source_root = root / "data" / "processed" / args.dataset_id
    output_root = root / "data" / "processed" / config["smoke_dataset_id"]
    print(f"Applying reviewed decisions to {source_root}")
    result = apply_review(source_root, output_root, config)
    summary = result.summary
    print(f"Reviewed images: {summary['reviewed_image_count']:,}")
    print(f"Approved images: {summary['approved_image_count']:,}")
    print(f"Rejected images: {summary['rejected_image_count']:,}")
    print(f"Rejected groups: {summary['rejected_group_count']:,}")
    print(f"Review gate passed: {summary['review_gate_passed']}")
    print(f"Smoke dataset: {output_root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="construction-safety")
    parser.set_defaults(handler=lambda _: parser.print_help() or 0)
    parser.add_argument(
        "--root",
        type=Path,
        default=project_root(),
        help="project root (defaults to the installed source tree)",
    )
    commands = parser.add_subparsers(dest="command")

    datasets = commands.add_parser("datasets", help="dataset inventory commands")
    dataset_commands = datasets.add_subparsers(dest="dataset_command")
    status = dataset_commands.add_parser("status", help="show locally present source datasets")
    status.set_defaults(handler=command_datasets_status)
    audit = dataset_commands.add_parser("audit", help="audit one raw YOLO source dataset")
    audit.add_argument("source_id")
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--random-samples", type=int, default=200)
    audit.add_argument("--class-samples", type=int, default=50)
    audit.add_argument("--near-distance", type=int, default=4)
    audit.add_argument("--small-area-threshold", type=float, default=0.0005)
    audit.set_defaults(handler=command_datasets_audit)
    normalize = dataset_commands.add_parser(
        "normalize", help="create a configured three-class processed dataset"
    )
    normalize.add_argument("source_id")
    normalize.add_argument("--config", type=Path)
    normalize.set_defaults(handler=command_datasets_normalize)
    apply_review_parser = dataset_commands.add_parser(
        "apply-review", help="apply reviewed decisions and create a smoke-test dataset"
    )
    apply_review_parser.add_argument("dataset_id")
    apply_review_parser.add_argument("--config", type=Path)
    apply_review_parser.set_defaults(handler=command_datasets_apply_review)

    manifests = commands.add_parser("manifests", help="source-manifest commands")
    manifest_commands = manifests.add_subparsers(dest="manifest_command")
    validate = manifest_commands.add_parser("validate", help="validate completed source manifests")
    validate.set_defaults(handler=command_manifests_validate)

    checksum = commands.add_parser("sha256", help="calculate a raw archive SHA-256")
    checksum.add_argument("path", type=Path)
    checksum.set_defaults(handler=command_sha256)

    experiments = commands.add_parser("experiments", help="reproducible model experiments")
    experiment_commands = experiments.add_subparsers(dest="experiment_command")
    smoke = experiment_commands.add_parser("smoke", help="run Experiment 0 smoke training")
    smoke.add_argument("--config", type=Path)
    smoke.set_defaults(handler=command_experiments_smoke)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
