# Day 17 Block 1 — Reasoning Annotation Guidelines

**Scheduled:** October 2, 2026.

**Actual preparation:** October 5, 2026.

**Status:** Proposed research schema, not a verified
annotation dataset or a completed readiness gate.

## 1. Objective

Define a provisional annotation contract for reasoning
associated with robotic manipulation actions.

An annotation describes what can be justified from
the task instruction, visual observation, robot state,
and available history at timestep t.

Do not use future outcomes to label current-step
reasoning as though they were already observed.

## 2. The five-field representation

The existing representation is:

r_t = (q_t, e_t, rho_t, u_t, g_t).

### q — Current subtask

Proposed values include approach, align, grasp,
transport, place, verify, and unknown.

Annotators must justify the selected stage from
available task and observation evidence.

### e — Target entity

Use a scene-local entity identifier with evidence
that it refers to the intended manipulation target.

An entity identifier is not automatically grounded
merely because it appears in an annotation file.

Use null when the target cannot be established.

### rho — Spatial relationship

Record the relation together with its reference
entity when a reference object is required.

Relationships such as left_of and right_of require
a specified coordinate frame and viewpoint policy
before they can be treated as comparable labels.

Use none or unknown when appropriate.

### u — Intended action

Record both motion intention and gripper intention
within this field.

Gripper intention is not a separate sixth field.

The intended gripper state must be distinguished
from a measured, already executed gripper action.

### g — Expected resulting state

Record the intended result of the action using
information available at annotation time.

Do not infer g from the actual future trajectory
during an evaluation intended to test prediction
faithfulness.

## 3. Temporal grounding and provenance

Each record must identify its dataset, episode,
current timestep, scene-local entities, and
available evidence references.

Each evidence reference must be associated with
a source kind and timestep.

Evidence from a later timestep must be rejected
by the forthcoming semantic validator.

Evidence identifiers must be unique within a
record; references must resolve to known evidence.

All annotation fields require evidence references.

These metadata checks cannot by themselves prove
that the underlying images or descriptions support
the assigned label.

## 4. Review and uncertainty

The categories are proposed vocabulary values,
not ground-truth labels.

Unknown or unavailable information should be
recorded explicitly rather than guessed.

Review status and the identities of reviewers must
be recorded. Accepted annotations require genuine,
traceable external review evidence; setting a
status flag does not establish that evidence.

Model-assisted or heuristic labels require
separate validation before supervised training.

The synthetic example bundled with this contract
does not come from LIBERO, and its object labels
are artificial.

## 5. Cross-field consistency requirements

The independent validator must check:

- Exactly five reasoning fields.
- No sixth gripper field.
- Valid vocabulary and field types.
- Existing scene-local target and reference IDs.
- Resolved and nonfuture evidence references.
- Unique evidence and entity identifiers.
- Coherent unknown and missing-reference use.
- Compatible motion/gripper intentions.
- Review status and provenance consistency.
- Explicit rejection of future-information flags.

These structural safeguards do not establish
semantic correctness or inter-annotator agreement.

## 6. Readiness and research limitations

G1 field semantics remains UNVERIFIED.

G2 ground-truth annotations remains UNVERIFIED.

G3 trajectory-safe data splits remains UNVERIFIED.

G4 native training-loss integration remains UNVERIFIED.

G5 parameter isolation remains UNVERIFIED.

G6 controls and metrics remains UNVERIFIED.

G7 compute and safety remains UNVERIFIED.

No actual LIBERO annotations have been accepted.

No pretrained inference, policy training, or
simulator actions are performed in this block.

## 7. Next validation step

Implement an independent Python validator that
enforces referential, temporal, and cross-field
constraints not expressible in the basic schema.

Test deliberately corrupted examples in memory.

Keep annotation schema development distinct from
semantic review of real demonstrations.
