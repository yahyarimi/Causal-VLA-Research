# Day 17 — Consolidated Research Progress

**Thesis:** Improving Causal Reasoning–Action
Faithfulness in Vision–Language–Action Models
for Robotic Manipulation.

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Research checkpoint before closure:** `9d2006e`.

**Scope:** Annotation methodology, existing-data
feasibility, synthetic split design, and evidence audit.

## Executive summary

Day 17 established a tested methodological foundation
for a proposed five-field reasoning annotation and
trajectory-safe data preparation workflow.

The work did not establish real ground-truth reasoning
annotations, a validated LIBERO expert-demonstration
dataset, successful manipulation trajectories,
or trained reasoning-conditioned model improvements.

The five reasoning components remain:

- q: current subtask or stage.
- e: target entity.
- rho: spatial relation.
- u: action intention, including gripper intention.
- g: expected resulting state.

Gripper intention is not a sixth field.

## Block 1 — Reasoning annotation contract

A versioned JSON Schema Draft 2020-12 contract and
annotation guidelines were prepared.

The schema passed standards validation. Five valid
synthetic annotation cases passed, and 53 of 53
deliberately invalid cases were rejected.

The vocabulary remains provisional. No real LIBERO
annotation was independently accepted.

Git commit: `0526459`.

## Block 2 — LIBERO data feasibility

Five archived LIBERO-Spatial initial-state
observations were inspected.

The archives provide dual RGB camera images,
end-effector state, gripper positions, instructions,
and task/initialization metadata.

Ten static LIBERO-Spatial BDDL task files and
twenty initialization files were identified.

The inspected demonstration-data directory was
empty. This is a scoped observation and does not
prove that demonstrations are unavailable elsewhere.

Forty-five of 45 deliberate audit corruptions
were rejected.

Expert demonstration trajectories and reviewed
five-field annotation labels were not established.

Git commit: `f11cf88`.

## Block 3 — Synthetic leakage-control protocol

A grouping procedure linked records by episode
identity, source lineage, task-specific initialization
identity, duplicate family, and augmentation ancestry.

The synthetic fixture contained 66 timestep records,
22 artificial episodes, and 16 linked groups.

Independent graph reconstruction and row-order
invariance checks passed.

The illustrative 11/2/3 train/validation/test
allocation applies to groups of synthetic records
only. It does not establish real-dataset splits.

Fifty-three of 53 deliberately corrupted cases
were rejected.

Git commit: `9d2006e`.

## Consolidated independent evidence

Previously recorded independent negative tests:

- Block 1: 53/53 rejected.
- Block 2: 45/45 rejected.
- Block 3: 53/53 rejected.
- Total: 151/151 rejected.

These are structural, provenance, and integrity
tests. They are not independent robot trials,
task success rates, or measurements of learned
reasoning faithfulness.

## Remaining scientific requirements

**G1 — Field semantics: UNVERIFIED.**
The meaning of task stages, entities, spatial
relations, intentions, and expected states
requires expert review and coordinate conventions.

**G2 — Ground-truth annotations: UNVERIFIED.**
Obtain real demonstrations and independently
review a task-specific annotation sample,
including adjudication of disagreements.

**G3 — Leakage-safe real splits: UNVERIFIED.**
Audit actual episode, task, lineage, duplicate,
and augmentation identifiers before applying
the partitioning procedure.

**G4 — Native training loss: UNVERIFIED.**
Confirm that the model's authentic training
pathway can supervise the proposed conditioning.

**G5 — Parameter isolation: UNVERIFIED.**
Establish controlled trainable parameters,
frozen components, and optimization records.

**G6 — Controls and metrics: UNVERIFIED.**
Specify meaningful lexical/semantic controls,
reasoning-action faithfulness measures,
task completion and repeated-seed evaluation.

**G7 — Compute and safety: UNVERIFIED.**
Verify resource budgets, checkpoint integrity,
reproducible execution, and experiment safeguards.

No gate should be marked verified merely because
a methodological unit test passed.

## Recommended next research sequence

First, identify an authoritative and usable
LIBERO expert-demonstration source, with format,
license, task coverage, and provenance recorded.

Second, inspect episode-level observations,
expert actions, timestamps, and task identifiers
without changing the original files.

Third, validate task-specific entity grounding,
spatial coordinate frames and a human review
procedure for the five annotation fields.

Fourth, apply and independently audit leakage-safe
splits to real episode metadata.

Finally, establish native training integration,
parameter-isolation checks and controlled
robot-task evaluations before claiming model
improvement.

## Research-integrity statement

Real expert-demonstration episodes verified: 0.

Accepted real reasoning annotations: 0.

Actual demonstration dataset splits: none.

New model inference executions: 0.

New adapter optimization steps: 0.

New simulator actions: 0.

All seven training-readiness gates remain unverified.

The original UESTC midterm Word form was not
modified or submitted.

**Closure status:** This summary is a generated
research draft pending Block 4 independent
verification and final Git checkpoint.
