<div align="center">

# 🏗️ North Star

### Real-Time Construction Safety Vision

Detect workers, hardhats, and safety vests from video—then turn uncertain frame-level
predictions into persistent, reviewable safety events.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.174-111F68?logo=yolo&logoColor=white)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/tests-48%20passing-2ea44f)](#verification)
[![Phase](https://img.shields.io/badge/phase-local%20milestone%20complete-16a34a)](#project-status)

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

The live pipeline combines a general person detector with the specialized PPE model:

| Source | Class | Meaning |
|---|---|---|
| COCO person model | `person` | A worker's visible body extent |
| Experiment 2 PPE model | `hardhat` | The physical hardhat |
| Experiment 2 PPE model | `safety_vest` | The visible vest garment |
| Experiment 2 PPE model | `unprotected_head` | A visible head without a hardhat |

`unprotected_head` provides explicit negative headwear evidence, while worker-level safety
state is still inferred through spatial association, visibility, and persistence. A model
class alone never creates a violation event.

## Project status

```mermaid
flowchart LR
    P1["1 · Foundations ✓"] --> P2["2 · Dataset audit ✓"]
    P2 --> P3["3 · Normalize + split ✓"]
    P3 --> P4["4 · Baseline training ✓"]
    P4 --> P5["5 · Video inference ✓"]
    P5 --> P6["6 · ByteTrack ✓"]
    P6 --> P7["7 · Hardhat event lifecycle ✓"]
    P7 --> P8["8 · Local backend + stream ✓"]

    style P1 fill:#14532d,color:#fff,stroke:#4ade80
    style P2 fill:#14532d,color:#fff,stroke:#4ade80
    style P3 fill:#14532d,color:#fff,stroke:#4ade80
    style P4 fill:#14532d,color:#fff,stroke:#4ade80
    style P5 fill:#14532d,color:#fff,stroke:#4ade80
    style P6 fill:#14532d,color:#fff,stroke:#4ade80
    style P7 fill:#14532d,color:#fff,stroke:#4ade80
    style P8 fill:#14532d,color:#fff,stroke:#4ade80
```

Current milestone: validate the completed local vision-and-event system on representative
site footage before production deployment. Experiment 2 reached **0.922 locked-test mAP50** and
**0.957 headwear-challenge mAP50**. ByteTrack now assigns session-local person IDs while a
three-second rolling history prevents a single missed detection from becoming a probable
missing-hardhat observation.

### Execution status — 2026-08-09

| Area | Status | Evidence or next gate |
|---|---|---|
| Repository, audits, normalization, and leakage-safe splits | Complete | Reproducible manifests, builders, and automated checks |
| Experiment 1 baseline | Complete | Locked-test mAP50 `0.934` |
| Experiment 2 head-state model | Complete and selected | Locked-test mAP50 `0.922`; headwear-challenge mAP50 `0.957` |
| Recorded-video and frame-level webcam inference | Complete | Annotated outputs plus live person–hardhat association |
| ByteTrack person tracking | Functionally complete | Controlled sequence plus two-person crossing, movement, camera-motion, loss, and re-entry tests passed |
| Temporal helmet observations | Complete | Three-second window, confidence uncertainty band, unknown visibility, and 80% missing rule |
| Missing-hardhat event lifecycle and evidence | Complete | Candidate, confirmation, deduplication, resolution, best-frame evidence, and JSON metadata |
| Local API, database, and event streaming | Complete | FastAPI, SQLite WAL persistence, review endpoints, durable replay, and WebSockets |
| Production infrastructure and dashboard | Deferred | PostgreSQL/Redis adapters, authentication, deployment, and reviewer UI require a pilot environment |

ByteTrack Phase 6 is functionally complete. A two-person live test covered movement,
crossing paths, camera movement, loss from view, and re-entry. IDs remained stable while a
person stayed detectable; re-entry after track loss correctly started a new anonymous ID.
This is whole-person motion tracking, not face recognition. Formal MOT scoring remains
available for future tracker tuning. Steps 7 and 8 now turn temporally confirmed observations
into deduplicated review events, resolve them after restored compliance or track loss, retain
the best evidence, and expose durable query/review/stream interfaces. Events remain human-review
decision support; the backend does not send automatic disciplinary alerts.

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
.venv/bin/python -m pip install -e '.[dev,vision,backend]'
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

Run the complete live pipeline with durable events and evidence:

```bash
.venv/bin/construction-safety inference webcam \
  --device mps \
  --persist-events \
  --camera-session macbook_demo
```

Press `Q` or `Esc` to exit. IDs are temporary within one camera session and are never worker
identities. The command maintains a bounded three-second observation history and writes
review events to `outputs/events/events.db`. See the [webcam guide](docs/inference/webcam.md),
[event/backend guide](docs/events/backend.md), and [ByteTrack design](docs/tracking/bytetrack.md).

Serve the local review API and interactive OpenAPI documentation:

```bash
.venv/bin/construction-safety backend serve
```

Open `http://127.0.0.1:8000/docs`. Durable event replay is available at
`/stream/events`, with live updates at `/ws/events`.

Generate tracked-video validation artifacts manually:

```bash
.venv/bin/python scripts/validate_bytetrack_video.py /path/to/challenge.mp4 \
  --output-dir outputs/tracking/challenge \
  --device mps \
  --display
```

Add `--ground-truth-mot /path/to/gt.txt` to calculate tracking precision, recall, MOTA,
ID switches, fragmentation, mostly-tracked ratio, and establishment time.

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

Current result: **48 tests passing**.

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
