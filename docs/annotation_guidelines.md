# Construction PPE Annotation Guidelines

Version: 0.1 (smoke-test dataset)

## Ontology

The unified detector has exactly three classes:

| ID | Class | Box describes |
|---:|---|---|
| 0 | `person` | One worker's visible body extent |
| 1 | `hardhat` | The physical hardhat only |
| 2 | `safety_vest` | The visible vest garment only |

Missing PPE is not an object class. Do not create `no_hardhat`, `no_vest`,
`head`, or similar labels. Missing PPE will be inferred later from person–PPE
association, visibility, and persistence across frames.

## General box rules

- Draw the tightest axis-aligned box that encloses the visible object.
- Include visible object pixels; avoid unnecessary background.
- Annotate each distinct object once. Do not stack duplicate boxes.
- Keep boxes inside image boundaries.
- Do not guess at a fully hidden extent. Box only the visible extent.
- Skip an object when its class cannot be identified confidently, even at high zoom.
- Treat reflections, posters, mannequins, screens, and printed people as negatives.
- Flag ambiguous examples for review instead of inventing a convention mid-task.

## Person policy

Annotate each real visible worker, including workers without PPE.

- Use the visible body extent when legs or other parts are occluded or outside frame.
- Include partially visible workers when enough body structure remains to identify a person.
- In crowds, separate people whenever their visible bodies can be distinguished.
- Do not label a face or isolated head as a person.
- Do not label statues, mannequins, photos, reflections, or people visible only on screens.

## Hardhat policy

Annotate a worn or clearly visible physical construction hardhat.

- Box the hardhat shell, not the worker's entire head.
- Annotate partially occluded hardhats when the object remains identifiable.
- Do not label ordinary hats, caps, hair, heads, or hardhat-like background objects.
- Do not automatically label a carried or ground hardhat as worn. Preserve it only if the
  source policy requires all physical hardhats, and mark the example for downstream review.
- If source annotations mix heads and hardhats in one class, reject the mapping until a
  visual audit establishes consistent geometry.

## Safety-vest policy

Annotate the visible safety-vest garment, not the full torso or person.

- The vest may be reflective or high-visibility, but bright color alone is insufficient.
- Look for garment boundaries, vest shape, reflective strips, or a clear safety-vest design.
- Annotate a partially visible vest when it is still identifiable.
- Do not label ordinary bright shirts, jackets, backpacks, reflective equipment, or signage.
- Flag carried or hanging vests for review; they must not later be associated as worn PPE.

## Occlusion, truncation, and small objects

- `occluded`: another object hides part of the target.
- `truncated`: the image boundary cuts off part of the target.
- Keep identifiable occluded or truncated objects and use native CVAT attributes where
  available; standard YOLO exports may not preserve these attributes.
- For very small objects, zoom in and annotate only when class and boundaries are credible.
  Do not create a minimum-size rule that silently removes distant hardhats from evaluation.

## Review checklist

Review all validation and test images and every training image in the first 300–500-image
smoke-test dataset. For each image confirm:

1. Every visible worker has one `person` box.
2. Hardhats are physical hardhats with tight boxes.
3. Vests are garments rather than whole torsos or bright clothing.
4. No negative-condition classes were converted to target classes.
5. Class IDs and box boundaries are valid.
6. Crowds, image edges, and small objects were inspected at high zoom.
7. Ambiguities are recorded rather than resolved inconsistently.

## Export contract

Export Ultralytics YOLO detection labels with one line per object:

```text
class_id center_x center_y width height
```

All four coordinates must be normalized to `[0, 1]`, and width and height must be
strictly positive. Keep the native CVAT export as the annotation source of truth.
