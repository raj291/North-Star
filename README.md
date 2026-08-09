<div align="center">

# 🏗️ North Star

### Real-Time Construction Safety Vision

Detect workers, hardhats, and safety vests from video—then turn uncertain frame-level
predictions into persistent, reviewable safety events.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.174-111F68?logo=yolo&logoColor=white)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/tests-12%20passing-2ea44f)](#verification)
[![Phase](https://img.shields.io/badge/phase-baseline%20training-f59e0b)](#project-status)

</div>

> [!IMPORTANT]
> North Star is a decision-support prototype, not a replacement for qualified safety
> personnel. A missed detection is not proof of a violation, and a single uncertain frame
> must never create an alert.

## Vision pipeline

```mermaid
flowchart LR
    A["Camera / Video"] --> B["OpenCV capture"]
    B --> C["Person + PPE detection"]
    C --> D["ByteTrack worker tracking"]
    D --> E["Person–PPE association"]
    E --> F["Temporal safety rules"]
    F --> G["Reviewable event + evidence"]

    style A fill:#0f172a,color:#fff,stroke:#38bdf8
    style C fill:#172554,color:#fff,stroke:#60a5fa
    style D fill:#312e81,color:#fff,stroke:#a78bfa
    style F fill:#7c2d12,color:#fff,stroke:#fb923c
    style G fill:#14532d,color:#fff,stroke:#4ade80
```

The first detector deliberately uses only three output classes:

| ID | Class | Meaning |
|---:|---|---|
| 0 | `person` | A worker's visible body extent |
| 1 | `hardhat` | The physical hardhat |
| 2 | `safety_vest` | The visible vest garment |

Missing PPE is inferred later through spatial association, visibility, and persistence.
It is not represented as an object class.

## Project status

```mermaid
flowchart LR
    P1["1 · Foundations ✓"] --> P2["2 · Dataset audit ✓"]
    P2 --> P3["3 · Normalize + split ✓"]
    P3 --> P4["4 · Baseline training ✓"]
    P4 --> P5["5 · Video inference"]
    P5 --> P6["6 · ByteTrack"]
    P6 --> P7["7 · Temporal events"]
    P7 --> P8["8 · Backend"]

    style P1 fill:#14532d,color:#fff,stroke:#4ade80
    style P2 fill:#14532d,color:#fff,stroke:#4ade80
    style P3 fill:#14532d,color:#fff,stroke:#4ade80
    style P4 fill:#14532d,color:#fff,stroke:#4ade80
    style P5 fill:#78350f,color:#fff,stroke:#fbbf24
```

Current milestone: evaluate the detector on genuinely unseen construction-site video. The
first credible two-class YOLO11n baseline completed 50 epochs on a Tesla T4 and reached
**0.934 mAP50 / 0.612 mAP50–95** on the leakage-safe held-out test split. See the complete
[Experiment 1 report](docs/experiments/exp001_two_class_ppe_cuda.md).

### PPE Detection v3 audit

| Check | Result |
|---|---:|
| Readable images with matching labels | 6,210 |
| Parsed bounding boxes | 26,430 |
| Malformed mixed-format annotations | 2 |
| Extremely small boxes flagged | 114 |
| Near-duplicate clusters crossing supplied splits | 798 |
| Repeated source-name clusters crossing supplied splits | 702 |

The source is conditionally approved for training, but its supplied validation and test
splits are rejected because of extensive leakage. See the complete
[audit decision](docs/dataset_audits/ppe_detection_zl3mi_v3.md).

## Quick start

The project targets Python 3.11 because newer interpreter releases may not yet be supported
by the pinned PyTorch and Ultralytics stack.

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev,vision]'
```

Check locally available sources and validate their provenance manifests:

```bash
.venv/bin/construction-safety datasets status
.venv/bin/construction-safety manifests validate
```

Run the complete audit for the first source:

```bash
.venv/bin/construction-safety datasets audit ppe_detection_zl3mi
```

Create the configured three-class, group-aware processed dataset:

```bash
.venv/bin/construction-safety datasets normalize ppe_detection_zl3mi
```

Apply the tracked visual-review decisions and reproduce the approved smoke subset:

```bash
.venv/bin/construction-safety datasets apply-review construction_ppe_v1
```

Run the tracked Experiment 0 configuration (generated runs and weights stay outside Git):

```bash
.venv/bin/construction-safety experiments smoke
```

Build and package the full two-class source-only baseline dataset:

```bash
.venv/bin/construction-safety datasets select-classes \
  --config config/datasets/construction_ppe_two_class_full_v1.yaml
.venv/bin/construction-safety datasets package construction_ppe_two_class_full_v1 \
  --output outputs/colab/construction_ppe_two_class_full_v1.zip
```

For CUDA training through a Colab runtime connected to VS Code, follow the
[Colab/VS Code training guide](docs/training/colab_vscode.md).

Run the trained `best.pt` checkpoint on genuinely unseen construction-site video:

```bash
.venv/bin/construction-safety inference video /path/to/unseen_construction_video.mp4
```

The command preserves the source resolution and frame rate, saves an annotated MP4, streams
per-frame detections to JSONL, and records a performance summary. See the
[recorded-video inference guide](docs/inference/video.md).

Run live person–hardhat observation from the default webcam:

```bash
.venv/bin/construction-safety inference webcam
```

Press `Q` or `Esc` to exit. “Helmet not detected” is a frame-level observation, not a
confirmed violation. See the [webcam guide](docs/inference/webcam.md).

Build the Experiment 2 replay dataset for hardhat versus unprotected-head fine-tuning:

```bash
.venv/bin/construction-safety datasets build-headwear \
  --config config/datasets/construction_ppe_head_state_v2.yaml
```

The dataset retains the original locked test set and adds a separate headwear challenge
split. See the [Experiment 2 design](docs/experiments/exp002_head_state_finetune.md).

### Experiment 2 results

Experiment 2 fine-tuned the Experiment 1 checkpoint for 25 epochs on a Colab Tesla T4.
Its locked-test mAP50 was `0.922`, and its separate headwear-challenge mAP50 was `0.957`.
A controlled A/B evaluation then ran both checkpoints on all 380 headwear-challenge images:

| Model and confidence | Hardhat precision | Hardhat recall | False-hardhat images |
| --- | ---: | ---: | ---: |
| Experiment 1 at 0.50 | 0.667 | 0.216 | 4 / 171 |
| Experiment 2 at 0.50 | 0.934 | 0.877 | 5 / 171 |
| Experiment 2 at 0.70 | 0.960 | 0.750 | 2 / 171 |

Experiment 2 is the selected checkpoint because it substantially improves usable hardhat
recognition. Live observation currently defaults to confidence `0.50`. For the upcoming
tracking stage, confidence at or above `0.70` is the candidate positive decision boundary;
the `0.50–0.70` range should remain uncertain until temporal logic is implemented. This
does not yet constitute a compliance alert or replace human review.

The audit command:

- verifies every image/label pair and image file;
- parses YOLO labels without trusting malformed input;
- reports class counts and suspicious object sizes;
- detects exact and perceptual duplicate groups;
- flags candidate leakage across splits; and
- creates deterministic annotated contact sheets for human review.

Generated reports are written to `data/audits/<source_id>/`. Raw datasets are never
modified.

## Dataset workflow

```mermaid
flowchart TD
    R["Immutable raw export"] --> A["Integrity + annotation audit"]
    A --> V{"Visually approved?"}
    V -- No --> Q["Repair / exclude / review queue"]
    V -- Yes --> M["Configured class mapping"]
    Q --> M
    M --> G["Duplicate-aware grouping"]
    G --> S["Leakage-safe train / val / test"]
    S --> D["Versioned processed dataset"]
    D --> T["Reproducible training run"]
```

Raw source labels retain their original ontology. Normalization accepts only mappings that
have been visually confirmed. For PPE Detection v3:

```text
person  → person
helmet  → hardhat
vest    → safety_vest
```

`Gloves`, `Safety-Boot`, `glass`, and `head` are rejected rather than silently remapped.

## Repository structure

```text
North-Star/
├── config/                     # Dataset registry and future mappings
├── data/
│   ├── raw/                    # Immutable source exports; ignored by Git
│   ├── audits/                 # Generated QA reports; ignored by Git
│   └── processed/              # Versioned derived datasets; ignored by Git
├── docs/
│   ├── annotation_guidelines.md
│   └── dataset_audits/
├── manifests/sources/          # Version, license, provenance, and archive hashes
├── src/construction_safety/    # Auditing and dataset command-line tools
├── tests/
└── pyproject.toml
```

## Verification

```bash
.venv/bin/pytest
```

Current result: **26 tests passing**.

## Safety and privacy boundaries

- No facial recognition or worker identification
- No productivity scoring or behavioral surveillance
- Probable violations require temporal confirmation
- Uncertain or occluded observations may remain `unknown`
- Evidence is intended for human review
- Deployment requires local workplace-monitoring and data-protection review

## Data and licensing

Datasets, generated outputs, model weights, and training runs are intentionally excluded
from Git. Each source must have a versioned manifest containing its project URL, license,
class list, preprocessing, augmentations, retrieval date, and archive SHA-256.

The first audited source is **PPE Detection v3**, distributed under CC BY 4.0 according to
its Roboflow export metadata. Dataset licenses apply to the data, not automatically to this
repository's source code.

---

<div align="center">

**Build the evidence before building the alert.**

</div>
