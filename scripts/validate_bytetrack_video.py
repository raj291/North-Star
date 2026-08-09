from __future__ import annotations

import argparse
from pathlib import Path

from construction_safety.tracking_validation import TrackingVideoConfig, run_tracking_video


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    local_person_model = root / "yolo11n.pt"
    parser = argparse.ArgumentParser(
        description="Run ByteTrack on a video and optionally compare it with MOT ground truth"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--person-model",
        default=str(local_person_model) if local_person_model.is_file() else "yolo11n.pt",
    )
    parser.add_argument(
        "--tracker",
        type=Path,
        default=root / "config" / "tracking" / "bytetrack_person.yaml",
    )
    parser.add_argument("--ground-truth-mot", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA device")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        summary = run_tracking_video(
            TrackingVideoConfig(
                source=args.video.resolve(),
                output_dir=args.output_dir.resolve(),
                person_model=args.person_model,
                tracker=args.tracker.resolve(),
                device=args.device,
                image_size=args.image_size,
                confidence=args.confidence,
                iou_threshold=args.iou_threshold,
                max_frames=args.max_frames,
                codec=args.codec,
                ground_truth_mot=(
                    args.ground_truth_mot.resolve() if args.ground_truth_mot else None
                ),
                display=args.display,
                overwrite=args.overwrite,
            )
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Frames processed: {summary['frames_processed']:,}")
    print(f"Unique anonymous tracks: {summary['unique_track_ids']:,}")
    print(f"Tracked detections: {summary['tracked_detections']:,}")
    print(f"Inference throughput: {summary['inference_fps']:.1f} FPS")
    for name, path in summary["outputs"].items():
        print(f"{name}: {path}")
    if "validation" in summary:
        metrics = summary["validation"]
        print(f"Tracking precision: {metrics['precision']:.3f}")
        print(f"Tracking recall: {metrics['recall']:.3f}")
        print(f"ID switches: {metrics['id_switches']:,}")
        print(f"Fragments: {metrics['fragments']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
