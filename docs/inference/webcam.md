# Live ByteTrack Helmet Observation

The live command combines three operations:

1. A COCO-pretrained YOLO11n model detects people and ByteTrack connects those detections
   across frames with temporary anonymous IDs.
2. Experiment 2 detects hardhats in each current frame.
3. Spatial association and a bounded temporal history estimate each track's helmet state.

ByteTrack does not identify a person. `ID 17` only means the seventeenth temporary track in
the current camera session, and the number may change after a long occlusion or re-entry.

## Run

From the repository root:

```bash
.venv/bin/construction-safety inference webcam
```

Press `Q` or `Esc` to close the window. macOS may ask for camera permission for the terminal
or Codex application. Select another camera with `--camera 1` when necessary.

The production-oriented defaults are:

```bash
.venv/bin/construction-safety inference webcam \
  --person-confidence 0.10 \
  --hardhat-confidence 0.50 \
  --confirmed-hardhat-confidence 0.70 \
  --temporal-window-seconds 3 \
  --temporal-minimum-track-age-seconds 3 \
  --temporal-minimum-valid-observations 12 \
  --temporal-missing-ratio 0.80 \
  --show-head-regions
```

Enable the Step 7 event lifecycle and evidence output:

```bash
.venv/bin/construction-safety inference webcam \
  --device mps \
  --persist-events \
  --camera-session macbook_demo \
  --show-head-regions
```

Confirmed events are deduplicated by camera session, anonymous track ID, and violation type.
They resolve after sustained helmet detection, track loss, or session shutdown. SQLite data
is written to `outputs/events/events.db`; the selected original, annotated, and metadata
evidence files are written below `outputs/events/evidence/<event_id>/`.

The low person threshold is intentional: ByteTrack uses lower-confidence detections to keep
an existing track alive. The custom settings are stored in
`config/tracking/bytetrack_person.yaml`.

## Helmet confidence and visibility

- A spatially associated hardhat at confidence `0.70` or higher is a valid detected
  observation.
- An associated hardhat between `0.50` and `0.70` remains uncertain.
- No associated hardhat is a missing observation only when the person's head region is
  sufficiently visible and large.
- A clipped, small, or ambiguous head remains unknown.

Unknown observations are excluded from the temporal missing ratio.

## Temporal interpretation

- **ESTABLISHING**: the anonymous track is younger than three seconds or lacks enough valid
  observations.
- **HELMET DETECTED**: at most 20% of valid observations in the rolling window are missing.
- **POSSIBLE MISSING HARDHAT**: at least 80% of valid observations across an established
  track's rolling window are missing.
- **HELMET UNKNOWN**: the valid observations are mixed or visibility is insufficient.

Lost frames do not count as missing-hardhat observations. Track history is retained briefly
for occlusion and then removed. With `--persist-events`, one-frame misses remain candidates,
confirmed events are stored once, compliance or track loss resolves them, and the best
available evidence frame is retained. No automatic disciplinary alert is sent.

Use `--device cpu` if MPS causes a compatibility problem. Lowering `--image-size` can improve
speed but may reduce detection of small or distant people and hardhats.
