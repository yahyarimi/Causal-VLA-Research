# Causal Reasoning Intervention Protocol

## Planned Research Day
19 September 2026

## Catch-up Completion
20 September 2026

## Thesis
Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

---

## 1. Objective

Develop a controlled experimental framework for testing whether changes
to explicit reasoning produce corresponding changes in robot actions.

The central causal comparison is:

a = pi(I, L, r)

versus:

a' = pi(I, L, r')

while attempting to preserve:

I' = I

L' = L

s0' = s0

and changing reasoning:

r' != r

---

## 2. Structured Reasoning Representation

A reasoning state is represented as:

r = (q, e, rho, u, g)

where:

q = current subtask

e = target entity

rho = relevant spatial relation

u = action intention

g = expected next state

For LIBERO-Spatial Task 0, the canonical approach reasoning is:

subtask:
approach_target

target entity:
akita_black_bowl_1

spatial relation:
between plate_1 and glazed_rim_porcelain_ramekin_1

action intention:
move_toward_target

expected next state:
end_effector_closer_to_target

---

## 3. Controlled Intervention Types

### Target-object intervention

Changes only:

target_entity

Example:

akita_black_bowl_1
->
akita_black_bowl_2

### Spatial-relation intervention

Changes only:

spatial_relation

### Action-intention intervention

Changes only:

action_intention

Examples:

move_toward_target
->
move_away_from_target

and:

close_gripper
->
open_gripper

### Paraphrase control

Changes the textual realization while preserving every structured
reasoning field.

This provides a semantics-preserving control condition.

---

## 4. Atomic vs Coherent Counterfactuals

The current intervention framework uses atomic interventions.

An atomic intervention changes exactly one reasoning variable while
holding all other structured variables fixed.

This can intentionally create an internally inconsistent reasoning state.

Example:

target_entity changes from bowl 1 to bowl 2 while the spatial relation
remains "between plate and ramekin".

This design isolates the causal effect of a single reasoning variable.

Future experiments should additionally include coherent counterfactuals,
where logically coupled reasoning variables are changed together.

---

## 5. Initial Faithfulness Metrics

Implemented metrics include:

- complete 7-D action-change L2 magnitude
- XYZ translation-change L2 magnitude
- directional cosine alignment
- intervention-response alignment
- action-dimension sign reversal
- gripper-switch success
- paraphrase invariance error
- paraphrase-invariance decision
- target-control margin

No single overall faithfulness score is imposed at this stage.

Per-intervention measurements remain explicit and interpretable.

---

## 6. Metric Validation

Synthetic action tests verified that the metric implementation behaves
as intended.

Direction reversal:

Y action changed from +0.20 to -0.20.

Sign-reversal success:

True

Intervention-response alignment:

1.0

Gripper close/open intervention:

switch success = True

Paraphrase diagnostic:

L2 error = 0.001581

temporary tolerance = 0.01

invariant = True

Target-control diagnostic:

positive control margins were obtained for both synthetic targets.

These are metric unit tests, not learned-model performance results.

---

## 7. Paired LIBERO Experimental Design

A paired LIBERO experiment was constructed using:

suite:
libero_spatial

task:
0

initial-state index:
0

Each experimental condition independently reconstructs the same
environment, restores the same benchmark state, and performs the same
10-step stabilization sequence.

Three conditions were tested:

1. original structured reasoning targeting bowl 1
2. target intervention targeting bowl 2
3. semantics-preserving paraphrase control

---

## 8. Experimental Control Validation

The experiment verified:

same natural-language instruction = True

same OpenVLA-preprocessed RGB image = True

maximum image pixel difference = 0

same initial end-effector state = True

same bowl 1 position = True

same bowl 2 position = True

Therefore the paired intervention infrastructure satisfies:

I' = I

L' = L

s0' = s0

for the tested conditions.

---

## 9. Diagnostic Oracle Controller

The paired LIBERO validation uses a privileged oracle diagnostic
controller.

It reads exact simulator object coordinates and generates a small
Cartesian movement toward the target specified by the reasoning state.

The oracle exists only to validate:

reasoning
->
action
->
physical trajectory

It is not OpenVLA.

It is not a learned policy.

Its results must not be presented as VLA performance.

---

## 10. Target Intervention Result

Changing the structured target from bowl 1 to bowl 2 while holding the
task instruction, RGB observation, initial EEF state and object positions
fixed produced an action change:

L2 action difference:

0.0486388

The controller therefore responded to the changed reasoning target.

This result validates the intervention infrastructure only.

---

## 11. Paraphrase Control Result

Changing only the textual realization while preserving structured
reasoning produced:

action invariance error:

0.0

paraphrase invariant:

True

The diagnostic controller is deterministic and operates on structured
reasoning, so exact invariance is expected.

Future learned VLA experiments may show non-zero paraphrase sensitivity.

---

## 12. Physical Response

For the original target condition:

distance to selected target decreased by approximately:

0.01438 m

For the target-swap condition:

distance to selected target decreased by approximately:

0.01375 m

Physical displacement was strongly aligned with the respective selected
target directions.

Task success remained false because these trials only validated the
approach phase and did not perform grasping or placement.

---

## 13. Future Learned-Model Experiment

The diagnostic controller will later be replaced by a VLA policy.

The evaluation infrastructure can remain approximately:

same image
+
same instruction
+
original reasoning r
->
action a

versus:

same image
+
same instruction
+
intervened reasoning r'
->
action a'

Measurements can then be made at three levels:

reasoning
-> action-token change

reasoning
-> continuous-action change

reasoning
-> physical trajectory change

---

## 14. Experimental Principle

Privileged simulator state may be used by the evaluator to compute
ground-truth spatial relationships and trajectory metrics.

Privileged simulator state must not be leaked into the learned visual-
language policy unless explicitly required by a separately defined model.
