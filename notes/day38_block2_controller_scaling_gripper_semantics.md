# Day 38 Block 2 — Controller Scaling and Gripper Semantics

## Objective

Investigate whether checkpoint-unnormalized SmolVLA action
predictions are consistent with the controller contract
recorded in the original LIBERO demonstration.

The work is an offline source and numerical audit.
No robot or simulator actions were executed.

## Source Provenance

LIBERO source is available under `third_party/LIBERO`.

Robosuite source was found in the separate `causal_vla`
Conda environment, not in the active `smolvla_local`
environment.

Relevant local source:

- `robosuite/controllers/base_controller.py`
- `robosuite/controllers/osc.py`
- `robosuite/robots/single_arm.py`
- `robosuite/robots/manipulator.py`
- `robosuite/models/grippers/panda_gripper.py`
- `robosuite/environments/base.py`
- `robosuite/environments/robot_env.py`

## Recorded OSC_POSE Controller Contract

The HDF5 demonstration metadata reports:

- Robot: Panda
- Controller: OSC_POSE
- Control mode: delta
- Impedance mode: fixed
- Arm input bounds: [-1, 1]
- Translation output bounds: +/-0.05
- Orientation output bounds: +/-0.5
- Environment control frequency: 20 Hz

The installed controller's `scale_action()` method first
clips its input and then applies an affine mapping.

For this symmetric recorded configuration:

- Translation delta = 0.05 * clip(input, -1, 1)
- Orientation delta = 0.5 * clip(input, -1, 1)

The method was tested with isolated synthetic fixtures.
These are controller goal-input transformations, not
measured end-effector displacements.

## Panda Gripper

`PandaGripper.format_action()` uses the sign of its
input to update an internal two-component gripper state.
The update is cumulative and internally clipped.

The documented input polarity is:

- Negative: open
- Positive: close

Installed source defines an increment parameter of 0.01.
This is not a measured physical jaw displacement.

The command's magnitude does not change the sign-based
increment in the tested source fixture.

## Robot Action Routing

The local source establishes:

1. The LIBERO environment forwards actions into robosuite.
2. RobotEnv dispatches each robot's action.
3. SingleArm splits arm and gripper components.
4. Arm goals are updated when `policy_step=True`.
5. The controller computes torques.
6. Gripper processing occurs separately and is not
   protected by the arm-goal policy-step guard.

The environment contains an internal simulation loop
that repeatedly calls the robot control path.

The recorded frequency is 20 Hz, while the installed
source defines a 0.002-second simulation timestep.
These imply a nominal 25 internal iterations per
environment action if the installed defaults are used.

The actual running simulator configuration and actuator
trajectory have not been verified.

## Day 37 Prediction Compatibility

Saved postprocessed action shape: [1, 50, 7].

Per-channel count of values outside [-1,1]:

- Arm channels 0-5: 0 each
- Gripper channel 6: 22

The first selected action has gripper value:

`-1.0089353322982788`

It violates the documented lower input bound.

In an offline counterfactual, clipping the full chunk to
[-1,1] would change 22 gripper values and no arm values.
All 50 gripper command signs would remain unchanged.

The maximum absolute counterfactual adjustment was
0.02162790298461914.

The actual model predictions were NOT modified.

This comparison does not authorize a runtime clipping
adapter or demonstrate simulator compatibility.

## Implications for Online Evaluation

The checkpoint specifies:

- `chunk_size=50`
- `n_action_steps=1`

The normal source-level policy selection mechanism
therefore retains one action from a newly predicted
chunk, rather than executing the complete 50-step chunk.

A future rollout must respect this distinction.

## Remaining Scientific Limitations

- Actual runtime substep count: UNVERIFIED
- Physical gripper response: UNVERIFIED
- Controller compatibility: UNVERIFIED
- Model-to-controller action calibration: UNVERIFIED
- Runtime input adapter: NOT AUTHORIZED
- BDDL reconstruction compatibility: UNVERIFIED
- Image preprocessing provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global policy input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- LIBERO success: NOT EVALUATED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Next Block

Day 38 Block 3 will examine reproducibility and
rollout prerequisites, including dependency separation,
recorded camera handling, BDDL compatibility, and
required safeguards for any future simulator evaluation.

This is preparation only, not rollout authorization.
