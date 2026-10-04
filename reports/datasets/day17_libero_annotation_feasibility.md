# Day 17 Block 2 — LIBERO Annotation Feasibility

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

**Scheduled research date:** October 2, 2026.

**Actual catch-up preparation:** October 5, 2026.

**Starting Git checkpoint:** `0526459`.

**Status:** Data-interface feasibility audit;
independent verification and Git checkpoint pending.

## 1. Objective

Assess whether currently accessible LIBERO sources support
the five-field reasoning annotation contract.

This is a source-availability and observation-interface
investigation, not a completed expert-demonstration
annotation study.

## 2. Available experimental resources

- LIBERO source installation located: True.
- LIBERO-Spatial BDDL files inspected: 10.
- LIBERO-Spatial initialization files inspected: 20.
- Existing LIBERO dataset directory: True.
- Dataset-root files inspected: 0.
- Candidate demonstration containers in that root: 0.
- Other candidate data archives in that root: 0.
- Dataset scan incomplete: False.

File presence or an extension alone is not proof that
a file contains suitable expert demonstrations.

No demonstration has been opened or validated here.

The source-tree scan is bounded and does not prove
that suitable demonstrations are absent elsewhere.

## 3. Archived observations

Five existing LIBERO-Spatial initial-state archives
were inspected with NumPy and `allow_pickle=False`.

Each contains:

- Agent-view RGB image: 256 x 256 x 3.
- Wrist RGB image: 256 x 256 x 3.
- End-effector position: 3 values.
- End-effector orientation quaternion: 4 values.
- Gripper joint positions: 2 values.
- A task instruction.
- Task ID, state ID, seed and warm-up metadata.

These are five archived initial observations from
one task, not five independently labeled expert
manipulation trajectories.

The inspected archives do not contain verified
expert-action trajectories or reviewed reasoning labels.

## 4. Reasoning-field feasibility

| Field | Assessment | Principal limitation |
|---|---|---|
| `q` | requires manual semantic review | No verified timestep-level subtask labels or expert trajectory stage boundaries. |
| `e` | requires object grounding | No validated alignment between entity identifiers and visible object instances. |
| `rho` | requires coordinate frame validation | No approved coordinate-frame semantics or independently verified object poses. |
| `u` | expert action ground truth unverified | Observed gripper position is not expert gripper intention; expert action pairs have not been identified. |
| `g` | requires temporal semantic review | Intended results must be distinguished from future observed outcomes. |

Gripper intention remains a component of the
existing `u` field; it is not a sixth field.

## 5. Temporal leakage and data provenance

The archived observations provide task and state
identifiers but do not establish demonstration
episode identifiers or expert action histories.

A future training dataset must explicitly preserve
episode membership and time ordering. Repeated
frames or transitions from one episode must not
cross training, validation and test partitions.

Expected outcomes cannot be treated as
already-observed future states when assessing
decision-time reasoning.

Static BDDL goal definitions do not automatically
provide reviewed timestep-level reasoning labels.

## 6. Scientific interpretation

The existing observation interface provides a
useful basis for studying candidate annotation
sources, but it does not establish a validated
five-field reasoning dataset.

A separate expert-demonstration source and
independent semantic annotation review are required
before making claims about ground-truth reasoning.

## 7. Next actions

1. Verify the actual expert-demonstration source,
   format, license and provenance.
2. Inspect demonstration episode/action/observation
   structure without modifying it.
3. Establish task-specific object grounding and
   spatial coordinate conventions.
4. Define human annotation and adjudication rules.
5. Design trajectory-grouped data partitions.
6. Verify the native policy training pathway before
   real adapter training.

## 8. Research integrity

All seven training-readiness gates remain unverified.

Additional pretrained-model inferences: 0.

Additional adapter-training steps: 0.

Additional simulator actions: 0.

The original UESTC midterm Word form was not modified.

**Conclusion:** Observation-level annotation feasibility
is partially established; validated reasoning labels
and expert demonstration trajectories remain unverified.
