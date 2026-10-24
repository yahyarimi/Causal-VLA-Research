# Day 39 — Block 1: Reconstruction Provenance

## Research Objective

Investigate whether the original LIBERO demonstration
contains reproducible scene, asset and initialization
information for future SmolVLA evaluation.

This block used offline source and dataset inspection.
No simulator, robot actions, training or checkpoint
inference was executed.

## 1A — Original Reconstruction Payload

The original `demo_0` episode includes:

- `init_state`: 92 float64 elements, all finite.
- `model_file`: embedded MuJoCo XML, 99,549 bytes.
- `num_samples`: 98.

The embedded XML parses successfully with root `mujoco`
and model name `base`.

Syntactic parsing does not prove simulator loadability.

## 1B — External Assets and Restoration Source

The original XML contains 93 external file references:
79 meshes and 14 textures.

Original absolute paths reference earlier development
machines and do not resolve directly on this system.

Local LIBERO and robosuite source contains state
restoration methods, including:

- `reset_from_xml_string`
- `sim.reset`
- `sim.set_state_from_flattened`
- `sim.forward`

These operations were inspected, not executed.

## 1C — Relative Asset Path Provenance

All 93 original XML references have local files at
matching relative paths within the expected asset families.

There are 88 unique local candidate files and five
repeated references.

An exact relative path alone does not establish
historical byte identity with the original author.

No XML rewriting or asset substitution was performed.

## 1D — Asset Integrity and State Dataset

All 88 unique local assets retained their Day 39
fingerprints upon reinspection.

The recorded episode includes:

- `states`: [98,92], float64
- `robot_states`: [98,9], float64
- `actions`: [98,7], float64

No expert action values were read.

Original dataset-creation and environment-wrapper source
provides evidence of how flattened simulator states
are collected and restored.

## 1E — Initialization Continuity

The original dataset-creation source specifies
`init_idx = 0` and records:

`init_state = states[init_idx]`

Direct offline comparison established:

- `init_state` shape [92].
- `states[0]` shape [92].
- Exact numerical equality: TRUE.
- Byte-for-byte equality: TRUE.
- Different elements: ZERO.
- Maximum absolute difference: 0.0.

Both share SHA-256:

`eb4424a030c4d5215a3f12882f933fe8b6429635a9aecc13be096083d529e97b`

This confirms recorded initial-state continuity, not
successful MuJoCo restoration.

## Unresolved Scientific Questions

1. Is the missing alternate BDDL definition equivalent
   to the HDF5-referenced local BDDL?
2. Are installed assets identical to the original
   author-side assets?
3. Can the recorded XML load correctly under the
   installed simulation dependency versions?
4. What is the exact structure of the 92-element
   flattened simulator-state representation?
5. Can the initial state be restored without changing
   the original task, cameras, controller or physics?
6. Can SmolVLA observations and output actions be
   integrated without unsupported transformations?

No affirmative answers are asserted for these questions.

## Research Decision

Block 1 is closed as an offline provenance audit.

The next research stage should study dependency and
environment compatibility without performing rollout.

- Live LIBERO rollout: NOT AUTHORIZED
- Runtime action adapter: NOT AUTHORIZED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Task success: NOT EVALUATED
