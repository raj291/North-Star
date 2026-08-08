# Live Webcam Helmet Observation

The live command combines two detectors:

- the COCO-pretrained YOLO11n checkpoint detects `person`; and
- the trained Experiment 1 checkpoint detects `hardhat`.

It associates each hardhat with at most one person's expected head region. This is a
single-frame observation tool, not a violation detector. An unmatched visible person is
marked **HELMET NOT DETECTED**, which can also mean occlusion, blur, distance, or detector
error. Small people and people whose head is outside the frame are marked **HELMET UNKNOWN**.

## Run

From the repository root:

```bash
.venv/bin/construction-safety inference webcam
```

Press `Q` or `Esc` to close the window. macOS may ask for camera permission for the terminal
or Codex application running the command. If camera `0` is not the intended camera, select
another index:

```bash
.venv/bin/construction-safety inference webcam --camera 1
```

Useful tuning controls:

```bash
.venv/bin/construction-safety inference webcam \
  --person-confidence 0.35 \
  --hardhat-confidence 0.25 \
  --show-head-regions
```

Use `--device cpu` if the MPS backend causes a compatibility problem. Lowering
`--image-size` can improve speed, but it may reduce detection of small or distant hardhats.

## Interpretation

- Green: a hardhat was detected and spatially associated with the person.
- Orange/red: no hardhat was detected in the expected head region for this frame.
- Gray: the head is clipped or the person is too small for a responsible conclusion.
- Blue: a raw hardhat detection.

The command does not create alerts, identify people, track workers, or confirm noncompliance.
Temporal confirmation must wait until ByteTrack and multi-frame safety rules are implemented.
