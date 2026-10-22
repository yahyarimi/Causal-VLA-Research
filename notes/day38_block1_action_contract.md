# Day 38 Block 1 — SmolVLA and LIBERO Action Contract

## Objective

Determine the source-level action selection behavior of the
saved SmolVLA policy and the controller metadata associated
with the exact recorded LIBERO observation.

## Source-Level SmolVLA Findings

- Checkpoint `chunk_size`: 50
- Checkpoint `n_action_steps`: 1
- Checkpoint action feature dimension: 7
- `predict_action_chunk()` generates an action sequence.
- `select_action()` uses a queue limited by `n_action_steps`.
- Under this configuration, online selection retains one
  action from each generated chunk before requesting another.

These are verified source-level observations, not evidence
of a successful live LIBERO rollout.

## Recorded Demonstration

- Dataset: LIBERO spatial
- Task: Pick up the black bowl between the plate and the
  ramekin and place it on the plate
- Episode: `demo_0`
- Timestep: 19
- Recorded action dataset: `[98,7]`
- Original demonstration: located under
  `~/msc_thesis/data/libero/datasets/libero_spatial/`

No expert action values were accessed.

## Recorded Controller

The saved environment metadata reports:

- Robot: Panda
- Controller type: OSC_POSE
- Delta control: enabled
- Controller input limits: -1 to +1
- Six controller output limits:
  translation +/-0.05, rotation +/-0.5
- Control frequency: 20 Hz

The first six channels are structurally consistent with
OSC_POSE arm commands. The seventh channel is structurally
consistent with a gripper command. Its precise convention
and runtime transformations remain unverified.

The metadata alone does not establish the installed
robosuite controller's clipping, scaling, or execution
behavior.

## Reproducibility Details

- Recorded cameras: robot0_eye_in_hand and agentview
- Recorded image resolution: 128x128
- Checkpoint input image resolution: 256x256
- Two different BDDL filename references occur in
  the saved demonstration metadata.

Image transformation provenance and BDDL runtime
compatibility require further investigation.

## Preserved Diagnostic Failures

The investigation preserved the original unsuccessful
Block 1C and Block 1E scripts.

1. Block 1C failed because a relative filename was
   mistaken for a complete path.
2. Block 1D resolved the original HDF5 location.
3. Block 1E failed because an ordinary BDDL path was
   passed to JSON decoding.
4. The initial Block 1F retry failed because the Git
   allowlist omitted the earlier Block 1E script.
5. Corrected Block 1F completed the metadata audit.

These are experiment-implementation issues, not
evidence of a failed VLA policy or robot controller.

## Block 2 Research Questions

1. What transformations does the installed OSC_POSE
   controller apply to each of its six arm inputs?
2. How are input limits and output limits enforced?
3. What are the Panda gripper's accepted inputs,
   polarity, and clipping behavior?
4. What should happen to the 22 Day 37 seventh-channel
   predictions with absolute magnitude above 1?
5. Which transformations, if any, are required between
   SmolVLA outputs and the LIBERO action interface?
6. How should an online evaluation preserve
   `n_action_steps=1`?

## Scientific Restrictions

- Physical action units: UNVERIFIED
- Controller clipping/scaling implementation: UNVERIFIED
- Gripper command convention: UNVERIFIED
- Model-to-controller calibration: UNVERIFIED
- BDDL reconstruction compatibility: UNVERIFIED
- LIBERO task success: NOT EVALUATED
- Non-oracle reasoning generation: UNVERIFIED
- Global policy-input enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
