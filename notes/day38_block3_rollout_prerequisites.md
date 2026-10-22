# Day 38 Block 3 — Rollout Prerequisites and Reproducibility

## Objective

Determine which components of the recorded LIBERO-to-SmolVLA
observation and environment contract are reproducible locally.

All Block 3 experiments were offline audits. No closed-loop
simulator evaluation or policy training was performed.

## Environment Inventory

Two separate Conda environments were identified:

- `smolvla_local`: LeRobot and pretrained model dependencies.
- `causal_vla`: LIBERO, robosuite and MuJoCo dependencies.

Package installation metadata does not establish that these
environments can operate together in one evaluation process.

## Original Demonstration

The recorded source is the LIBERO spatial black-bowl task,
episode `demo_0`, timestep 19.

Its observation schema includes:

- `agentview_rgb`: [98,128,128,3]
- `eye_in_hand_rgb`: [98,128,128,3]
- `ee_states`: [98,6]
- `gripper_states`: [98,2]
- `ee_pos`: [98,3]
- `ee_ori`: [98,3]
- `joint_states`: [98,7]

The source action dataset shape is [98,7].
No expert action values were read in Block 3.

## Verified Local Observation Mapping

The original local tensor-construction source maps:

- agentview_rgb -> observation.images.image
- eye_in_hand_rgb -> observation.images.image2
- concat(ee_states, gripper_states) -> observation.state

The local external image operation comprises:

1. uint8 HWC image to float32 CHW tensor.
2. Divide by 255.
3. Bilinear resize 128x128 to 256x256.
4. 180-degree spatial flip.

An isolated synthetic-fixture test verified the functions
and exact tensor parity across two local bundle producers.

The installed SmolVLA model also defines a separate
resize-with-padding target of 512x512, followed by an
image-value transformation to [-1,1].

These findings reproduce the LOCAL inference implementation.
They do not establish original checkpoint training-image
provenance or live camera semantics.

## BDDL Provenance

The HDF5 metadata references the locally available BDDL:

`pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`

The environment configuration instead references:

`pick_the_akita_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`

The exact alternate file was not located.

The available BDDL's language field refers to the Akita
black bowl. Its object, initialization and goal sections
identify `akita_black_bowl_1` and its placement on `plate_1`.

This is compatible with the general recorded task description
but does NOT prove equivalence to the missing BDDL definition.

No filename substitution is authorized by this audit.

## Reconstruction Artifacts

The original episode includes:

- init_state: float64 array descriptor with shape [92]
- model_file: scalar HDF5 object-type attribute descriptor
- num_samples: scalar int64 attribute descriptor

Only descriptors were inspected, not the attribute contents.

The object-type attribute's HDF5 storage size is not
evidence of the embedded model XML length.

These assets may help a later reconstruction study, but
runtime state restoration has not been verified.

## Remaining Blockers

- Missing alternate BDDL equivalence verification
- Recorded environment reconstruction unverified
- Recorded initial-state restoration unverified
- Live camera alignment unverified
- Cross-environment runtime integration unverified
- Controller calibration unverified
- Original checkpoint training provenance unverified
- Canonical tokenizer identity unverified
- Non-oracle reasoning generator unverified
- Global policy input enforcement unverified
- Global adapter enforcement unverified

## Explicit Research Restrictions

- Simulator action execution: NONE
- Task success evaluation: NONE
- Runtime action adapter: NOT AUTHORIZED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Conclusion

Block 3 closes as an offline reproducibility audit.

The local observation pipeline is verified, while exact
environment reconstruction remains an unresolved prerequisite.

A future experiment must not equate availability of local
assets with successful runtime environment reconstruction.

Day 38 Block 4 should consolidate findings and establish
the next research decision without authorizing rollout.
