# Recorded Video Inference

This stage checks whether the Experiment 1 detector behaves credibly on footage that did
not come from its training source. It deliberately runs detection only; tracking and safety
event logic remain out of scope until the video has been reviewed.

## Input footage

Use a construction-site video that is genuinely independent of the Roboflow training
dataset. Record its source, license or permission, site/camera context, resolution, frame
rate, lighting, and any expected PPE. Do not use footage containing sensitive material that
you are not authorized to process.

## Command

The default model is the locally imported Experiment 1 `best.pt` checkpoint:

```bash
.venv/bin/construction-safety inference video /path/to/unseen_construction_video.mp4
```

For a quick pipeline check before processing the full video:

```bash
.venv/bin/construction-safety inference video /path/to/unseen_construction_video.mp4 \
  --max-frames 150
```

Useful options:

- `--model /path/to/best.pt` selects another checkpoint.
- `--device auto` selects CUDA, then MPS, then CPU according to availability.
- `--confidence 0.25` sets the displayed and exported detection threshold.
- `--frame-stride 2` infers every second frame while retaining every source frame in the
  annotated video. Non-inferred frames are written unchanged.
- `--output-dir /path/to/output` controls artifact placement.
- `--overwrite` intentionally replaces an existing result with the same source name.

The default output directory is `outputs/video_inference/<source-name>/`. The command writes:

- `<source>_annotated.mp4` — source-resolution video at the source frame rate;
- `<source>_detections.jsonl` — one bounded-memory JSON record per inferred frame; and
- `<source>_summary.json` — model checksum, settings, counts, and performance measurements.

## Review gate

Review the full annotated video and record at least:

- missed hardhats and vests;
- false detections on clothing, machinery, signs, or background objects;
- distant, blurred, occluded, back-facing, and crowded workers;
- lighting and camera-angle failures;
- stretches where frame-to-frame detections flicker; and
- average inference and end-to-end FPS from the summary file.

This recorded-video command intentionally remains a detection-only baseline. The webcam
command now contains the first ByteTrack and temporal-observation implementation, but a
tracked recorded-video exporter and representative tracking challenge report remain Phase 6
work. Do not interpret a missing PPE detection as a violation.
