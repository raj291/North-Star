from __future__ import annotations

import argparse
import sys
from pathlib import Path

from construction_safety.audit import audit_dataset
from construction_safety.datasets import dataset_presence, load_registry
from construction_safety.experiments import (
    load_experiment_config,
    run_detection_experiment,
    run_smoke_experiment,
)
from construction_safety.headwear import build_headwear_finetune_dataset
from construction_safety.inference import VideoInferenceConfig, run_video_inference
from construction_safety.live import LiveHelmetConfig, run_live_helmet_detection
from construction_safety.manifests import load_manifest, sha256_file, validate_manifest
from construction_safety.normalization import load_normalization_config, normalize_dataset
from construction_safety.review import apply_review, load_review_config
from construction_safety.transforms import (
    load_class_selection_config,
    package_dataset,
    select_classes,
)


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
    missing_primary = [
        source.source_id for source, present in rows if source.is_primary and not present
    ]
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
    config_path = (
        args.config.resolve()
        if args.config
        else root / "config" / "experiments" / "exp000_smoke.yaml"
    )
    config = load_experiment_config(config_path)
    print(f"Running {config['experiment_id']} with {config['model']} on {config['device']}")
    run_dir, metadata = run_smoke_experiment(root, config_path)
    print(f"Run: {run_dir}")
    print(f"Validation metrics: {metadata['validation_metrics']}")
    print(f"Test metrics: {metadata['test_metrics']}")
    print(f"Unseen image predictions: {run_dir / 'unseen_images'}")
    return 0


def command_experiments_train(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config_path = args.config.resolve()
    config = load_experiment_config(config_path)
    print(f"Running {config['experiment_id']} with {config['model']} on {config['device']}")
    backup_root = args.backup_dir.resolve() if args.backup_dir else None
    run_dir, metadata = run_detection_experiment(root, config_path, backup_root=backup_root)
    print(f"Run: {run_dir}")
    print(f"Validation metrics: {metadata['validation_metrics']}")
    print(f"Test metrics: {metadata['test_metrics']}")
    return 0


def command_inference_video(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    default_model = root.joinpath(
        "runs", "detect", "exp001_two_class_ppe_cuda", "weights", "best.pt"
    )
    model = args.model.resolve() if args.model else default_model
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else root / "outputs" / "video_inference" / args.source.stem
    )
    config = VideoInferenceConfig(
        source=args.source.resolve(),
        model=model,
        output_dir=output_dir,
        device=args.device,
        image_size=args.image_size,
        confidence=args.confidence,
        iou=args.iou,
        max_detections=args.max_detections,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        codec=args.codec,
        overwrite=args.overwrite,
    )
    try:
        result = run_video_inference(
            config,
            progress_callback=lambda read, inferred: print(
                f"Progress: {read:,} frames read, {inferred:,} inferred", flush=True
            ),
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"Video inference failed: {exc}", file=sys.stderr)
        return 2

    print(f"Annotated video: {result.video_path}")
    print(f"Detections: {result.detections_path}")
    print(f"Summary: {result.summary_path}")
    print(f"Frames: {result.frames_inferred:,} inferred / {result.frames_read:,} read")
    print(f"Detections: {result.detections:,}")
    print(f"Average inference: {result.average_inference_ms:.1f} ms")
    print(f"Inference throughput: {result.inference_fps:.1f} FPS")
    print(f"End-to-end throughput: {result.end_to_end_fps:.1f} FPS")
    return 0


def command_inference_webcam(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    default_ppe_model = root.joinpath(
        "runs", "detect", "exp002_head_state_finetune_cuda", "weights", "best.pt"
    )
    default_tracker = root / "config" / "tracking" / "bytetrack_person.yaml"
    local_person_model = root / "yolo11n.pt"
    event_database = (
        (args.event_database or root / "outputs" / "events" / "events.db").resolve()
        if args.persist_events
        else None
    )
    evidence_dir = (
        (args.events_dir or root / "outputs" / "events" / "evidence").resolve()
        if args.persist_events
        else None
    )
    config = LiveHelmetConfig(
        ppe_model=args.ppe_model.resolve() if args.ppe_model else default_ppe_model,
        person_model=(
            str(args.person_model.resolve())
            if args.person_model
            else str(local_person_model)
            if local_person_model.is_file()
            else "yolo11n.pt"
        ),
        camera_index=args.camera,
        device=args.device,
        image_size=args.image_size,
        person_confidence=args.person_confidence,
        hardhat_confidence=args.hardhat_confidence,
        confirmed_hardhat_confidence=args.confirmed_hardhat_confidence,
        min_person_height=args.min_person_height,
        head_fraction=args.head_fraction,
        tracker=str(args.tracker.resolve()) if args.tracker else str(default_tracker),
        temporal_window_seconds=args.temporal_window_seconds,
        temporal_minimum_track_age_seconds=args.temporal_minimum_track_age_seconds,
        temporal_minimum_valid_observations=args.temporal_minimum_valid_observations,
        temporal_missing_ratio=args.temporal_missing_ratio,
        track_retention_seconds=args.track_retention_seconds,
        mirror=not args.no_mirror,
        show_head_regions=args.show_head_regions,
        camera_session=args.camera_session,
        event_database=event_database,
        evidence_dir=evidence_dir,
        max_frames=args.max_frames,
    )
    try:
        result = run_live_helmet_detection(config)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Live inference failed: {exc}", file=sys.stderr)
        return 2
    print(f"Frames processed: {result.frames:,}")
    print(f"Average processing: {result.average_processing_ms:.1f} ms")
    print(f"Average throughput: {result.average_fps:.1f} FPS")
    print(f"Unique anonymous tracks: {result.unique_tracks:,}")
    print(f"Possible-missing observations: {result.possible_missing_observations:,}")
    print(f"Confirmed events: {result.confirmed_events:,}")
    print(f"Resolved events: {result.resolved_events:,}")
    if event_database:
        print(f"Event database: {event_database}")
    return 0


def command_backend_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from construction_safety.api import create_app
    except (ImportError, RuntimeError) as exc:
        print(f"Backend startup failed: {exc}", file=sys.stderr)
        return 2
    app = create_app(args.database.resolve())
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def command_datasets_normalize(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config_path = (
        args.config.resolve()
        if args.config
        else root / "config" / "normalization" / f"{args.source_id}.yaml"
    )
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
    config_path = (
        args.config.resolve()
        if args.config
        else root / "config" / "reviews" / f"{args.dataset_id}.yaml"
    )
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


def command_datasets_select_classes(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config = load_class_selection_config(args.config.resolve())
    source_root = root / "data" / "processed" / config["source_dataset_id"]
    output_root = root / "data" / "processed" / config["dataset_id"]
    summary = select_classes(source_root, output_root, config)
    print(f"Dataset: {output_root}")
    print(f"Images: {summary['image_count']:,}")
    print(f"Boxes: {summary['class_box_counts']}")
    print(f"Empty-label negatives: {summary['empty_label_image_count']:,}")
    print(f"Rejected-group images excluded: {summary['excluded_rejected_group_image_count']:,}")
    print(f"Leakage violations: {summary['group_leakage_violation_count']:,}")
    return 0


def command_datasets_package(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dataset_root = root / "data" / "processed" / args.dataset_id
    result = package_dataset(dataset_root, args.output.resolve())
    print(f"Archive: {result['archive']}")
    print(f"Files: {result['file_count']:,}")
    print(f"Size: {result['size_bytes'] / (1024 * 1024):.1f} MiB")
    print(f"SHA-256: {result['sha256']}")
    return 0


def command_datasets_build_headwear(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    output_root, summary = build_headwear_finetune_dataset(root, args.config.resolve())
    print(f"Dataset: {output_root}")
    print(f"Split images: {summary['split_image_counts']}")
    print(f"Headwear crops: {summary['headwear_crop_counts']}")
    print(f"Headwear anchors: {summary['headwear_anchor_counts']}")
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
    select_parser = dataset_commands.add_parser(
        "select-classes", help="derive a processed dataset with a selected class ontology"
    )
    select_parser.add_argument("--config", type=Path, required=True)
    select_parser.set_defaults(handler=command_datasets_select_classes)
    package_parser = dataset_commands.add_parser(
        "package", help="create a verified ZIP archive of a processed dataset"
    )
    package_parser.add_argument("dataset_id")
    package_parser.add_argument("--output", type=Path, required=True)
    package_parser.set_defaults(handler=command_datasets_package)
    headwear_parser = dataset_commands.add_parser(
        "build-headwear", help="build replay-safe hardhat/head fine-tuning data"
    )
    headwear_parser.add_argument("--config", type=Path, required=True)
    headwear_parser.set_defaults(handler=command_datasets_build_headwear)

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
    train = experiment_commands.add_parser("train", help="run a configured detection experiment")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument(
        "--backup-dir",
        type=Path,
        help="copy periodic checkpoints and final artifacts to this directory",
    )
    train.set_defaults(handler=command_experiments_train)

    inference = commands.add_parser("inference", help="run local model inference")
    inference_commands = inference.add_subparsers(dest="inference_command")
    video = inference_commands.add_parser(
        "video", help="annotate a recorded video and write JSONL detections"
    )
    video.add_argument("source", type=Path, help="input video path")
    video.add_argument(
        "--model",
        type=Path,
        help="checkpoint path (defaults to the Experiment 1 best checkpoint)",
    )
    video.add_argument("--output-dir", type=Path)
    video.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA device")
    video.add_argument("--image-size", type=int, default=640)
    video.add_argument("--confidence", type=float, default=0.25)
    video.add_argument("--iou", type=float, default=0.7)
    video.add_argument("--max-detections", type=int, default=300)
    video.add_argument("--frame-stride", type=int, default=1)
    video.add_argument("--max-frames", type=int)
    video.add_argument("--codec", default="mp4v")
    video.add_argument("--overwrite", action="store_true")
    video.set_defaults(handler=command_inference_video)

    webcam = inference_commands.add_parser(
        "webcam", help="track people and observe temporal hardhat state from a camera"
    )
    webcam.add_argument("--camera", type=int, default=0)
    webcam.add_argument("--ppe-model", type=Path)
    webcam.add_argument("--person-model", type=Path)
    webcam.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA device")
    webcam.add_argument("--image-size", type=int, default=640)
    webcam.add_argument("--person-confidence", type=float, default=0.10)
    webcam.add_argument("--hardhat-confidence", type=float, default=0.50)
    webcam.add_argument("--confirmed-hardhat-confidence", type=float, default=0.70)
    webcam.add_argument("--min-person-height", type=float, default=80.0)
    webcam.add_argument("--head-fraction", type=float, default=0.3)
    webcam.add_argument("--tracker", type=Path)
    webcam.add_argument("--temporal-window-seconds", type=float, default=3.0)
    webcam.add_argument("--temporal-minimum-track-age-seconds", type=float, default=3.0)
    webcam.add_argument("--temporal-minimum-valid-observations", type=int, default=12)
    webcam.add_argument("--temporal-missing-ratio", type=float, default=0.8)
    webcam.add_argument("--track-retention-seconds", type=float, default=3.0)
    webcam.add_argument("--show-head-regions", action="store_true")
    webcam.add_argument("--no-mirror", action="store_true")
    webcam.add_argument("--persist-events", action="store_true")
    webcam.add_argument("--camera-session", default="webcam_0")
    webcam.add_argument("--event-database", type=Path)
    webcam.add_argument("--events-dir", type=Path)
    webcam.add_argument("--max-frames", type=int, help=argparse.SUPPRESS)
    webcam.set_defaults(handler=command_inference_webcam)

    backend = commands.add_parser("backend", help="serve persisted safety events")
    backend_commands = backend.add_subparsers(dest="backend_command")
    serve = backend_commands.add_parser("serve", help="start the event review API")
    serve.add_argument("--database", type=Path, default=Path("outputs/events/events.db"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=command_backend_serve)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
