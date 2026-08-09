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

- Tracking orchestration, confidence-band, and temporal behavior is covered by 35 passing
  tests, including verification that live inference calls ByteTrack with persistence.
- A 20-frame controlled MPS sequence using a translated construction image established two
  person tracks by frame 3 and preserved both IDs through all remaining tracked frames.
- The local camera device opened during the bounded smoke run but returned no readable
  frames, so a manual webcam rerun remains required when macOS camera access is available.
- Crossing, crowd, occlusion, and camera-motion challenge clips are still required before
  the tracker settings can be accepted.

## Safety boundaries

- Track IDs are session-local and are not worker identities.
- A lost person detection does not count as a missing-hardhat observation.
- Unknown visibility is excluded from the missing ratio.
- At least three seconds and 12 valid observations are required before a possible-missing
  state can appear.
- A possible-missing state is still an observation, not an alert or confirmed violation.
