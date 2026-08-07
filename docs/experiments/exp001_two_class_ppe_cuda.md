# Experiment 1: Two-Class PPE CUDA Baseline

- Date: 2026-08-07
- Model: YOLO11n pretrained checkpoint
- Dataset: `construction_ppe_two_class_full_v1`
- Dataset manifest SHA-256: `813173ad16791b0506c4dae1a5adae5874baba5f233f813d9db284670fe5a6ab`
- Dataset archive SHA-256: `5b60119d45010b14fda38dd919233b778fbc1b18c18069f0aaac5e37994071c4`
- Classes: `hardhat`, `safety_vest`
- Input size: 640 px
- Epochs: 50
- Training batch: Ultralytics AutoBatch
- Evaluation batch: 16
- Device: NVIDIA Tesla T4 (Colab)
- Software: Ultralytics 8.3.174, PyTorch 2.7.1+cu126, torchvision 0.22.1+cu126
- Seed: 42
- Status: credible source-only baseline; external-video evaluation pending

## Dataset

The leakage-safe split contains 2,241 images: 1,554 train, 320 validation, and 367 test.
It includes 3,973 hardhat boxes, 2,632 safety-vest boxes, and 206 negative images. All 40
rejected review groups were excluded. The source-provided splits were not used because the
dataset audit found extensive duplicate leakage.

## Validation metrics

The best checkpoint was selected on the 320-image validation split.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| All | 0.905 | 0.870 | 0.922 | 0.609 |
| Hardhat | 0.884 | 0.880 | 0.905 | 0.585 |
| Safety vest | 0.927 | 0.861 | 0.938 | 0.633 |

## Held-out test metrics

The final evaluation used `best.pt` on 367 images containing 1,070 labeled instances.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| All | 0.907 | 0.889 | 0.934 | 0.612 |
| Hardhat | 0.924 | 0.893 | 0.933 | 0.579 |
| Safety vest | 0.891 | 0.885 | 0.935 | 0.645 |

T4 test speed was 1.3 ms preprocessing, 4.1 ms inference, and 2.6 ms postprocessing per
image in the measured batched evaluation. These numbers are hardware- and batch-dependent.

## Visual review

A side-by-side ground-truth/prediction review was completed for 40 held-out test images.
The detector generally localized hardhats and vests well, kept obvious non-PPE negatives
clean, and remained useful in crowded, rotated, and small-worker scenes. Several apparent
extra detections were plausible PPE objects omitted by the source annotations. A few
low-confidence detections and enlarged boxes remained on ambiguous or partially visible
objects.

This review passes the individual-frame visual gate provisionally. It does not establish
real-world generalization: the reviewed images are held out without group leakage, but still
come from the same public dataset source. Annotation completeness and ontology consistency
also limit how precisely the metrics represent field performance.

## Reproducibility and artifacts

The downloaded run archive is `exp001_two_class_ppe_cuda.zip`:

```text
size: 154.0 MiB
SHA-256: 86673352f0f038c61b5662324eedac49a860d9b8a55c69a8792cabed3be2954d
```

Generated weights, plots, predictions, and the imported run remain excluded from Git under
`runs/detect/exp001_two_class_ppe_cuda/`. The tracked configuration is
`config/experiments/exp001_two_class_ppe_cuda.yaml`.

The runner uses a positive evaluation batch size because Ultralytics AutoBatch (`batch=-1`)
is valid for training but not for the standalone test dataloader.

## Decision

Keep this checkpoint as the first source-only two-class baseline. The next gate is inference
and error analysis on genuinely unseen construction-site video. Do not add ByteTrack until
the detector's frame-level behavior on that external footage is acceptable.
