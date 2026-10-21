# Day 24 Block 2 — Five-Field Semantic Encoder

Starting commit: `75ac493`.

## Implementation

- Implemented deterministic TRAIN-only categorical encoding.
- Preserved five semantic fields: `(q, e, rho, u, g)`.
- `rho` encodes subject, relation, and reference together.
- `u` encodes arm and gripper intentions together.
- Reserved embedding ID 0 for `<unk>` in every field.
- Retained separate eight-component supervision masks.
- Masked `-100` targets are not passed to embeddings.

## Verified evidence

- Ten approved Day 20 references successfully encoded.
- TRAIN/validation/test counts: 8/1/1.
- Vocabulary sizes including `<unk>`: `(5, 4, 5, 6, 5)`.
- Four negative/unknown-handling tests passed.
- Historical adapter accepted encoded `[1, 5]` IDs.
- Adapter produced exactly zero at initialization.
- Compute device: `cuda`.
- NVIDIA RTX 3050 4 GB GPU used for the small adapter test.

## Research limitations

- This is an offline gold-reference diagnostic encoder.
- A non-oracle source of reasoning inputs at inference is
  not established.
- Composite values containing `uncertain` are categorical
  representations, not verified gripper labels.
- All ten gripper supervision masks remain false.
- No dataset-wide reasoning annotations were created.
- No full pretrained SmolVLA GPU run occurred in Block 2.

## Gate status

- G5: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Source integrity

- `experiments/day24/02_verify_five_field_encoder.py`: `3840f94681397e24ab0c744b3bcc3d1430a0a71bcdd7bada36a52fce80eeb139`
- `outputs/day24/02_five_field_encoder_verification.json`: `e1d9c1d3ef8509f38ccc73b65ebe854ab2b9e847634ea9e92eaa747d743e4403`
- `src/reasoning/semantic_encoder.py`: `e29ea55218fd5d4e403a3db69a16a2c4346af1c28198f9fce03a715d087b944d`
