# Day 17 Block 3 — Synthetic Grouped Splitting

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Starting checkpoint:** `f11cf88`.

## Objective

Implement and independently verify a proposed
trajectory-level leakage-control procedure before
accessing a validated demonstration dataset.

## Implemented approach

A connected-component grouping protocol was
tested using synthetic timestep metadata.

Grouping relationships comprise:

- Common original episode identity.
- Shared recording or rollout lineage.
- Task-specific initialization identity.
- Declared duplicate-data family.
- Augmentation ancestry.

Grouping is transitive: related source records
must remain in the same partition.

## Independently verified evidence

The fixture contains 66 artificial timestep
records and 22 artificial episodes.

An independent graph-traversal implementation
reconstructed all 16 linked groups.

The deterministic illustration assigns eleven
groups to training, two to validation, and three
to testing.

Row-order independence passed.

All 53 deliberately corrupted negative cases
were rejected.

Six historical research-source fingerprints
matched the stored provenance manifest.

## Scientific limitations

These are synthetic unit tests, not partitions
of actual LIBERO expert demonstrations.

The synthetic allocation quotas do not establish
optimal real-dataset split proportions.

Shared initialization grouping may be overly
conservative for unrelated real demonstrations.
Its meaning must be audited before use.

The current design does not establish task-held-out
generalization, balanced task distributions,
duplicate detection performance on real data,
or independently validated episode identities.

No real expert demonstrations were partitioned,
and no real reasoning annotations were accepted.

G3 remains UNVERIFIED, as do G1, G2 and G4–G7.

Additional model inferences: zero.

Additional adapter training steps: zero.

Additional simulator actions: zero.

The original university Word form remains unchanged.

## Next research requirement

Acquire and independently audit genuine episode
identifiers, action/observation histories, lineage,
task identities, and temporal provenance before
applying the grouping protocol to real trajectories.

**Block 3:** Independently verified; Git
checkpoint pending when this note was prepared.
