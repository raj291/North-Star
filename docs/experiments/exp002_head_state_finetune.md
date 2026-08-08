# Experiment 2: Hardhat Versus Unprotected Head

## Objective

Reduce false hardhat detections on baseball caps, hats, hair, and bare heads without losing
the Experiment 1 hardhat or safety-vest performance. The production ontology is:

```text
0: hardhat
1: safety_vest
2: unprotected_head
```

The ABC v1 source maps `helmet` to `hardhat` and `head` to `unprotected_head`. Its public
splits are rejected because 287 perceptual and 315 repeated-source groups cross them.

## Dataset construction

The builder retains all 2,241 leakage-safe Experiment 1 images and adds 2,400 deterministic
tight head-region crops: 1,200 hardhat anchors and 1,200 unprotected-head anchors. Crops
smaller than 32 source pixels are excluded. Related images stay in one new split.

```bash
.venv/bin/construction-safety datasets build-headwear \
  --config config/datasets/construction_ppe_head_state_v2.yaml

.venv/bin/construction-safety datasets package construction_ppe_head_state_v2 \
  --output outputs/colab/construction_ppe_head_state_v2.zip
```

The locked Experiment 1 test set remains `images/test`. New-source test groups are stored in
`images/challenge` and evaluated through `data_headwear_challenge.yaml`.

## Core training code

The project runner wraps the following Ultralytics operations with checksums, metadata,
checkpoint backups, and separate test evaluations. This is the central model-training logic:

```python
from ultralytics import YOLO

model = YOLO("/content/exp001_two_class_ppe_best.pt")  # Experiment 1 checkpoint

model.train(
    data="/content/North-Star/data/processed/construction_ppe_head_state_v2/data.yaml",
    epochs=25,
    imgsz=640,
    batch=-1,                 # CUDA AutoBatch
    device=0,                 # Tesla T4
    workers=4,
    amp=True,
    cache="disk",
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    cos_lr=True,
    close_mosaic=5,
    patience=8,
    seed=42,
)

best = YOLO(
    "/content/North-Star/runs/detect/exp002_head_state_finetune_cuda/weights/best.pt"
)
best.val(data=".../data.yaml", split="test", batch=16, device=0)
best.val(data=".../data_headwear_challenge.yaml", split="test", batch=16, device=0)
```

Use `scripts/run_colab_training.py` for the real run rather than executing this simplified
snippet, because the runner verifies the archive, captures reproducibility metadata, saves
periodic checkpoints, and evaluates both test sets.

## Results

Experiment 2 completed all 25 epochs on a Colab Tesla T4. The original locked test achieved
precision `0.904`, recall `0.877`, mAP50 `0.922`, and mAP50-95 `0.591`. The headwear
challenge achieved precision `0.898`, recall `0.915`, mAP50 `0.957`, and mAP50-95 `0.692`.

A deterministic 200-image mixed evaluation used 100 locked-test images and 100 headwear
challenge images. It achieved overall mAP50 `0.921` and mAP50-95 `0.622`; hardhat mAP50 was
`0.927`. Correctly matched hardhat detections had mean confidence `0.757` and median
confidence `0.792`.

The hardhat operating-point sweep was:

| Confidence | Precision | Recall |
| ---: | ---: | ---: |
| 0.25 | 0.861 | 0.917 |
| 0.40 | 0.895 | 0.895 |
| 0.50 | 0.914 | 0.884 |
| 0.60 | 0.940 | 0.851 |
| 0.70 | 0.948 | 0.721 |

Live observation therefore defaults to `0.50`, the best measured balance for this sample.

## Acceptance gate

- Original locked test hardhat and vest metrics must not regress materially.
- The headwear challenge false-hardhat rate must improve over Experiment 1.
- Baseball caps and other non-hardhat headwear should resolve to `unprotected_head`.
- Full-image and live-video predictions must continue to be reviewed before tracking begins.
- A single `unprotected_head` frame remains an observation, not a confirmed violation.
