# Day 24 Block 1 — Semantic Annotation and Adapter Audit

Starting baseline: `9fbcdba`.

## Verified scope

- Ten researcher-approved Day 20 reference annotations.
- TRAIN: 8; validation: 1; test: 1.
- The five semantic fields remain `(q, e, rho, u, g)`.
- `rho` contains subject, relation, and reference.
- `u` contains arm intention and gripper intention.
- The existing historical adapter accepts `[batch_size, 5]` IDs.

## TRAIN-only observed composite categories

- `q`: 4 categories
- `e`: 3 categories
- `rho`: 4 categories
- `u`: 5 categories
- `g`: 4 categories

The corresponding candidate category strings and distributions
are preserved in the JSON evidence artifact.

## Mask and provenance restrictions

- All eight TRAIN gripper intentions are `uncertain` and masked.
- One TRAIN reference additionally masks each of q, e,
  u-arm, and g.
- `-100` is a loss-ignore index, not an embedding input ID.
- Composite `u` remains one semantic field, not an invented sixth.
- Unknown or masked values require an explicit encoding policy.

## Essential leakage boundary

TRAIN-only references determine candidate vocabularies.
Held-out category coverage was inspected only; neither validation
nor test annotations were used to construct vocabularies.
No dataset-wide reasoning supervision has been established.

Critically, gold reasoning annotations available during offline
reference review must **not** be assumed available as inputs at
robot inference time. Any eventual deployment or evaluation
must define a valid, non-oracle source of reasoning inputs.

## Research decision

A five-field composite categorical representation is a
**candidate design**, not yet an approved or implemented encoder.
Implementation and negative tests belong to later Day 24 blocks.

Day 24 Block 1 requires no GPU computation. The reported
4 GB RTX 3050 is available for suitable later experiments.

- G5: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
