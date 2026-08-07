# construction_ppe_v1

- Generated: 2026-08-07
- Source: `ppe_detection_zl3mi`, dataset version 3
- Normalization seed: 42
- Target ontology: `person`, `hardhat`, `safety_vest`
- Status: normalized review complete; smoke-test subset approved

## Conversion result

| Split | Images | Person boxes | Hardhat boxes | Safety-vest boxes |
|---|---:|---:|---:|---:|
| Train | 1,794 | 3,990 | 2,996 | 2,090 |
| Validation | 390 | 831 | 591 | 430 |
| Test | 385 | 838 | 654 | 450 |
| **Total** | **2,569** | **5,659** | **4,241** | **2,970** |

## Rules applied

- Mapped `person` to `person`, `helmet` to `hardhat`, and `vest` to `safety_vest`.
- Explicitly rejected `Gloves`, `Safety-Boot`, `glass`, and `head`.
- Excluded two files containing segmentation polygons in detection-format labels.
- Excluded 3,639 images without any approved target boxes; these are not treated as
  negatives because target-class annotation completeness is uncertain.
- Grouped records through original source stems, exact checksums, and perceptual hashes at
  Hamming distance 2.
- Assigned entire connected groups to one split using a deterministic, class-aware greedy
  split with 70/15/15 targets.
- Found zero group, checksum, or source-stem leakage violations after splitting.

## Reproducibility artifacts

The generated dataset under `data/processed/construction_ppe_v1/` contains:

- `data.yaml`: portable Ultralytics configuration
- `manifest.csv`: per-image provenance, checksums, groups, and original splits
- `leakage_report.csv`: machine-readable split-integrity result
- `summary.json`: deterministic conversion statistics
- `normalization_report.md`: human-readable conversion report
- `review_queue/`: 500 selected images and 25 normalized annotation sheets

Generated datasets remain outside Git. The tracked normalization configuration is
`config/normalization/ppe_detection_zl3mi.yaml`.

## Gate

All 500 normalized samples were visually reviewed. Forty related-image groups were rejected
because inherited source labels incorrectly treated PPE product layouts or equipment as
`person`. Group-level exclusion rejected 106 queue records and approved 394 records.

The reviewed `construction_ppe_smoke_v1` subset contains 272 train, 50 validation, and 72
test images with zero group leakage. Its manifest SHA-256 is
`a0e0c3bf865d224325f40f2cc101049cea4e54c821c52ba5f40d85574027a845`. The tracked decision
policy is `config/reviews/construction_ppe_v1.yaml`.
