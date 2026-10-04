# Day 17 Block 3 — Trajectory-Safe Split Protocol

**Scheduled research date:** October 2, 2026.

**Actual catch-up preparation:** October 5, 2026.

**Starting commit:** `f11cf88`.

## Objective

Design a reproducible grouped partitioning procedure
for a future, validated expert-demonstration dataset.

This block uses only synthetic metadata to test
the design; it does not partition LIBERO expert data.

## Proposed partition unit

A source-related group is indivisible.

Link records transitively by:

1. Original episode identity.
2. Source rollout or recording lineage.
3. Shared task-specific initialization identity.
4. A declared duplicate-data family.
5. Augmentation ancestry.

The transitive closure of these links is the
partition unit. Grouping by initialization can be
overly conservative for independent real rollouts
and must be reviewed for the actual dataset.

A linked group must never cross train, validation,
and test partitions.

## Identity and provenance requirements

Real data must provide verified dataset, task,
source episode and timestep identifiers.

If lineage, duplication or initialization metadata
is missing or ambiguous, quarantine affected
records instead of presuming independence.

A shared numeric seed does not, by itself,
prove duplicate episodes; record its exact
relationship to the simulator initialization
and rollout lineage.

## Illustrative deterministic allocation

Synthetic groups are ordered by SHA-256 of a
versioned salt and stable group identifier.

Only the synthetic example uses fixed group quotas:

- Training: 11 groups.
- Validation: 2 groups.
- Test: 3 groups.

These quotas do not define recommended statistical
proportions for the eventual real dataset.

Grouped assignment does not guarantee class,
task, scene or difficulty balance.

For task-held-out evaluation, enforce task
exclusivity separately and check interactions
with lineage/duplicate groups.

## Temporal and annotation leakage

No adjacent frames or actions from a single
source episode may cross partitions.

Reasoning labels for timestep t must distinguish
decision-time evidence from retrospective
outcomes that occur after t.

Future states can be outcome-supervision targets
under a carefully specified training protocol,
but must not be presented as already observed
decision-time inputs.

All annotation vocabulary and object grounding
rules remain subject to human review.

## Synthetic fixture

The fixture contains 66 artificial timestep rows,
22 artificial episodes, and 16 linked groups.

It deliberately includes cloned source episodes,
shared-initialization pairs and duplicate-family
pairs to exercise grouping logic.

There are no RGB pixels, expert actions, success
labels, or accepted reasoning annotations in
the synthetic metadata.

The assigned train/validation/test labels are
unit-test outputs only, not real dataset splits.

## Scientific boundaries

The inspected LIBERO dataset directory contained
no demonstration files at the Block 2 audit.

We have not verified a complete expert
trajectory dataset or episode metadata.

G1–G7 remain unverified, including G3.

No model inference, adapter training,
or simulator execution occurred.

The original UESTC Word form remains unchanged.

**Status:** Proposed synthetic split protocol;
independent verification pending.
