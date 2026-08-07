# PPE Detection v3 Audit Decision

- Audit date: 2026-08-07
- Source ID: `ppe_detection_zl3mi`
- Source format: YOLOv11 detection export

## Automated inventory

- 6,210 readable images and 6,210 matching, non-empty label files
- 26,430 valid detection boxes parsed
- 2 invalid annotation lines containing segmentation polygons in detection label files
- 114 boxes below the audit's `0.0005` normalized-area review threshold
- 3 exact duplicate clusters; none cross the supplied splits
- 1,285 perceptual near-duplicate clusters; 798 cross the supplied splits
- 927 repeated source-filename clusters; 702 cross the supplied splits

The export README reports 6,267 images, which does not match the 6,210 image files in
the downloaded archive. This discrepancy remains recorded in the source manifest.

## Visual review completed

The audit reviewed deterministic annotated sheets containing:

- 200 randomly sampled images
- 50 images containing `person`
- 50 images containing `helmet`
- 50 images containing `vest`
- 50 images containing `head`

Samples can overlap between the random and class-specific queues.

### Geometry findings

- `person` boxes usually describe the visible body extent, but person annotation
  completeness is inconsistent across the broader source. Some images containing people
  have only head, glasses, or other PPE labels.
- `helmet` boxes usually tightly describe a physical hardhat. The source also includes
  isolated, held, and product-style PPE images, which cannot automatically imply worn PPE.
- `vest` boxes generally describe the visible garment rather than the entire person.
- `head` boxes describe the head or face region and must not be mapped to `person` or
  `hardhat`.
- The two invalid `helmet` records are polygon annotations mixed into detection labels:
  `gozluk_229_jpg.rf.955d07053d0381ae92848bf7787f4bfe` and
  `gozluk_245_jpg.rf.fac4a21bcfda1bcad5d32100a5f6a6c9`.

### Domain findings

The source contains construction scenes, generic industrial scenes, PPE product photos,
stock and watermarked images, staged portraits, non-construction groups, low-resolution
examples, rotated frames, and strong exposure/noise/blur augmentation. This diversity may
help training, but it does not represent a deployment-style construction test set.

## Decision

**Conditionally approved as a training source; rejected as a trustworthy validation or
test split in its current form.**

The only candidate class mappings are:

| Source ID | Source class | Target ID | Target class |
|---:|---|---:|---|
| 5 | `person` | 0 | `person` |
| 4 | `helmet` | 1 | `hardhat` |
| 6 | `vest` | 2 | `safety_vest` |

Classes `Gloves`, `Safety-Boot`, `glass`, and `head` must be rejected by the normalization
configuration. The two polygon records must be excluded or manually repaired in the
processed dataset; raw labels must remain unchanged.

Before training, create new group-aware splits so no source-filename group, exact hash, or
near-duplicate cluster crosses train, validation, and test. Use this source for the first
training baseline only after reviewing the normalized 300–500-image smoke-test subset.
