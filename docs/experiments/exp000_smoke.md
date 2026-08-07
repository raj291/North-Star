# Experiment 0: Pipeline Smoke Test

- Date: 2026-08-07
- Model: YOLO11n pretrained checkpoint
- Dataset: `construction_ppe_smoke_v1`
- Dataset manifest SHA-256: `a0e0c3bf865d224325f40f2cc101049cea4e54c821c52ba5f40d85574027a845`
- Input size: 320 px
- Epochs: 2
- Batch size: 8
- Device: Apple M2 MPS
- Seed: 42
- Status: pipeline passed; detection quality failed

## Held-out test metrics

| Metric | Result |
|---|---:|
| Precision | 0.0122 |
| Recall | 0.6977 |
| mAP50 | 0.1957 |
| mAP50–95 | 0.0876 |

Ultralytics computes these aggregate metrics across confidence thresholds. At the configured
visual-review confidence of 0.25, the model produced no detections on the 20 exported held-out
images. The normalized validation and test confusion matrices assigned all ground-truth
objects to background at that operating point.

## Decision

The run proved that model loading, three-class remapping, dataset loading, MPS training,
validation, checkpoint saving, metric export, confusion-matrix generation, and held-out-image
prediction all work end to end. It is not a usable baseline after only two epochs.

Do not begin ByteTrack. The next model experiment must train long enough to create visually
credible individual-frame detections, then be checked on a genuinely unseen construction-site
video before tracking begins.

Generated artifacts are under `runs/detect/exp000_smoke/` and remain excluded from Git. The
tracked run configuration is `config/experiments/exp000_smoke.yaml`.
