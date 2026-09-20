# Reproducible Multi-Trial Causal Evaluation Protocol

## Date
20 September 2026

## Thesis
Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

---

## 1. Objective

Develop a reusable evaluation harness capable of running controlled
reasoning interventions across multiple LIBERO benchmark initial states.

The intended experimental comparison is:

(I, L, s0, r) -> a -> trajectory

versus:

(I, L, s0, r') -> a' -> trajectory'

while preserving:

I' = I

L' = L

s0' = s0

and changing the reasoning condition.

---

## 2. Canonical Trial Representation

A model-independent TrialRecord schema was implemented.

Each trial records:

- experiment identity
- LIBERO task and initial-state ID
- experimental condition
- intervention type
- policy name
- language instruction
- reasoning text
- target entity
- image hash
- initial end-effector position
- full 7-D action
- physical end-effector displacement
- target distance before and after execution
- distance reduction
- action-target alignment
- physical-target alignment
- target-control margin
- task success

The schema is independent of the policy implementation and can later
store results from OpenVLA and proposed models.

---

## 3. Multi-State Experiment

The infrastructure was validated using:

task suite:
libero_spatial

task ID:
0

initial-state IDs:
0, 1, 2, 3, 4

conditions:
- original
- target_swap
- paraphrase_control

conditions per state:
3

total rollouts:
15

wait steps:
10

action steps:
10

model image resolution:
224 x 224

diagnostic action magnitude:
0.12

---

## 4. Diagnostic Policy

The experiment uses:

privileged_oracle_diagnostic_only

The diagnostic controller reads exact simulator object coordinates and
moves toward the target specified by the structured reasoning state.

This controller exists only to validate the experimental infrastructure.

It is:

- not OpenVLA
- not a learned model
- not a research baseline
- not evidence of learned reasoning faithfulness

---

## 5. Paired Experimental Controls

For every initial state, the original, target-swap and paraphrase
conditions were reconstructed independently.

The harness verified:

- identical task instruction
- identical processed RGB image
- maximum paired pixel difference = 0
- identical initial end-effector position
- identical bowl 1 position
- identical bowl 2 position

All five initial states passed all paired-control assertions.

Therefore, within each paired experiment:

I' = I

L' = L

s0' = s0

while the reasoning condition can be changed independently.

---

## 6. Trial-Level Results

All 15 expected rollouts completed.

Condition counts:

original:
5

target_swap:
5

paraphrase_control:
5

All five benchmark initial states produced valid structured records.

---

## 7. Target-Intervention Response

Changing the target entity from bowl 1 to bowl 2 produced a non-zero
action response in all five tested states.

Target-action change L2:

mean:
0.0483364

standard deviation:
0.0046761

minimum:
0.0408848

maximum:
0.0556633

The diagnostic non-zero target-action response rate was:

1.0

This verifies that the multi-trial evaluation pipeline detects a
reasoning-dependent action change.

---

## 8. Physical Trajectory Response

The reasoning-induced action difference also propagated to the physical
robot trajectory.

Target physical-trajectory change L2:

mean:
0.00533769 m

standard deviation:
0.00044173 m

minimum:
0.00477040 m

maximum:
0.00613160 m

Therefore the infrastructure can measure effects at both:

reasoning -> action

and:

reasoning -> physical trajectory

levels.

---

## 9. Paraphrase Control

The semantics-preserving paraphrase produced:

mean action error:
0.0

mean physical trajectory error:
0.0

diagnostic exact paraphrase invariance rate:
1.0

Exact invariance is expected because the diagnostic oracle operates on
the structured reasoning state rather than its textual realization.

A learned VLA must not be assumed to show exact invariance.

---

## 10. Condition-Level Physical Behavior

Original condition:

mean distance reduction:
0.0143163 m

mean physical-target alignment:
0.995547

Target-swap condition:

mean distance reduction:
0.0138011 m

mean physical-target alignment:
0.998156

Paraphrase condition:

identical to the original condition under the deterministic diagnostic
controller.

The high alignment values are expected from the privileged oracle and
must not be interpreted as model performance.

---

## 11. Task Success

Task success rate was:

0.0

for all conditions.

This is expected because the experiment executes only a short target-
approach trajectory.

It does not attempt:

- grasp execution
- object transport
- object placement
- complete LIBERO task success

Task success is therefore not an appropriate performance measure for
this diagnostic experiment.

---

## 12. Experimental Hierarchy

The evaluation framework distinguishes:

### Trial level

One task, one benchmark state and one reasoning condition.

### Paired intervention level

Original and intervened conditions from the same controlled state.

### Condition level

Aggregate behavior across multiple benchmark states.

### Future model level

Comparison among:

- OpenVLA baseline
- reasoning-conditioned VLA
- proposed causal-faithfulness method
- ablation models

---

## 13. Threshold Policy

The current 1e-8 comparison threshold is used only to distinguish exact
deterministic equality from a non-zero response.

It is not a final causal-faithfulness threshold.

Future learned-model thresholds should be calibrated using:

- action-token quantization
- inference variability
- simulator variability
- repeated trials
- empirical null distributions
- intervention type

---

## 14. Research Significance

The following reusable experimental pipeline is now operational:

task
+
benchmark initial state
+
observation
+
instruction
+
reasoning condition
->
policy
->
7-D action
->
robot trajectory
->
faithfulness metrics
->
structured trial record
->
aggregate analysis

The diagnostic policy can later be replaced by OpenVLA without changing
the fundamental evaluation structure.
