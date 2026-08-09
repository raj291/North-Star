# ByteTrack Person Tracking

## What ByteTrack does

YOLO detection answers “where is a person in this frame?” ByteTrack adds continuity by
matching the current person boxes to recent boxes and assigning a temporary `track_id`.
The ID allows helmet observations from multiple frames to belong to one anonymous track.

```mermaid
flowchart LR
    F1["Frame: person box"] --> B["ByteTrack matching"]
    F2["Next frame: person box"] --> B
    B --> T["Anonymous track ID"]
    T --> A["Current-frame hardhat association"]
    A --> H["Three-second observation history"]
    H --> S["Detected / possible missing / unknown"]
```

The project tracks people only. Hardhats remain frame-local detections and are assigned to
the strongest compatible head region without allowing one hardhat to satisfy two people.

## Selected starting settings

| Setting | Value | Purpose |
|---|---:|---|
| `track_high_thresh` | 0.35 | Strong association threshold |
| `track_low_thresh` | 0.10 | Recover existing tracks from weak detections |
| `new_track_thresh` | 0.35 | Prevent weak detections from creating tracks |
| `track_buffer` | 30 frames | Preserve tracks through short occlusion |
| `match_thresh` | 0.80 | Motion and overlap matching threshold |
| `fuse_score` | true | Combine detection score with matching |

These are starting values, not validated production settings. Representative challenge
clips must cover crossings, entry and exit, partial occlusion, crowds, camera motion, and
small distant workers. Review identity switches, fragmentation, lost tracks, stability, and
time to establish a track.

## Current verification

- Tracking orchestration, confidence-band, temporal behavior, camera warm-up, and MOT
  evaluation are covered by 39 passing tests, including verification that live inference calls ByteTrack
  with persistence.
- A 20-frame controlled MPS sequence using a translated construction image established two
  person tracks by frame 3 and preserved both IDs through all remaining tracked frames.
- A two-person macOS webcam test covered movement, crossing paths, camera movement, loss
  from view, and re-entry. IDs stayed stable while each person remained detectable.
- Re-entry after a person was lost created a new ID. This is expected: ByteTrack uses
  whole-person boxes and motion, not faces or biometric re-identification.
- The configuration is accepted for Phase 7. MOT ground-truth scoring remains available
  when future data or deployment conditions require tracker tuning.

## Manual validation script

Run ByteTrack on a recorded challenge clip:

```bash
.venv/bin/python scripts/validate_bytetrack_video.py /path/to/challenge.mp4 \
  --output-dir outputs/tracking/challenge \
  --device mps \
  --display
```

The output directory contains:

- an annotated MP4 with anonymous track IDs;
- JSONL records with frame, timestamp, ID, confidence, and person box;
- MOTChallenge-format predictions;
- a reproducibility and performance summary.

After annotating the clip with stable person IDs in CVAT and exporting MOT format, run:

```bash
.venv/bin/python scripts/validate_bytetrack_video.py /path/to/challenge.mp4 \
  --output-dir outputs/tracking/challenge_scored \
  --ground-truth-mot /path/to/gt.txt \
  --device mps
```

The additional validation report includes box-level tracking precision and recall, MOTA,
ID switches, fragmentation, mostly-tracked ratio, and track-establishment frames. Use the
exported prediction file with TrackEval when HOTA and IDF1 are required.

## Safety boundaries

- Track IDs are session-local and are not worker identities.
- A lost person detection does not count as a missing-hardhat observation.
- Unknown visibility is excluded from the missing ratio.
- At least three seconds and 12 valid observations are required before a possible-missing
  state can appear.
- A possible-missing state is still an observation, not an alert or confirmed violation.
