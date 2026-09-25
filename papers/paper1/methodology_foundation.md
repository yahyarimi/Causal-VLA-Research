# Paper 1 — Methodology Foundation

## Working Research Direction

Controlled Evaluation of Reasoning–Action Faithfulness in
Stochastic Vision–Language–Action Models for Robotic Manipulation

Status: working methodology document, not final manuscript title.

---

## 1. Motivation

Vision–Language–Action models map visual observations and language
instructions to robot actions. However, observing that an action changes
after changing language or an intermediate explanation is not sufficient
to establish reasoning–action faithfulness.

Action-generating VLA models can contain stochastic sampling mechanisms.
In such systems, two action predictions may differ even when the semantic
reasoning condition has not changed.

Therefore, stochastic action variation must be experimentally controlled
before action differences can be attributed to a reasoning intervention.

---

## 2. Core Problem

The central experimental question is:

Does changing a defined reasoning variable produce an appropriate change
in robot action while irrelevant or semantics-preserving changes leave
the action comparatively invariant?

The desired causal comparison is:

a = pi(I, L, r, epsilon)

versus

a' = pi(I, L, r', epsilon)

where:

- I is the visual and robot-state observation;
- L is the task instruction;
- r is the explicit reasoning state;
- epsilon is the action-sampling noise;
- a is the predicted robot action.

Within a paired reasoning intervention:

- I is held fixed;
- L is held fixed unless the experiment explicitly studies language;
- epsilon is held fixed;
- only the selected reasoning component is changed.

This allows the measured action difference to be interpreted as a
response to the intervention rather than uncontrolled sampling noise.

---

## 3. Explicit Reasoning State

The reasoning state is represented as:

r_t = (q_t, e_t, rho_t, u_t, g_t)

where:

- q_t: current subtask or stage;
- e_t: target entity;
- rho_t: relevant spatial relation;
- u_t: intended action;
- g_t: expected resulting state.

The representation is structured so that individual semantic components
can be manipulated independently when experimentally appropriate.

---

## 4. Intervention Taxonomy

### 4.1 Target-Entity Intervention

Change:

e_t -> e'_t

while holding other fields fixed.

Purpose:

Measure whether the policy action changes consistently with a different
target object.

---

### 4.2 Spatial-Relation Intervention

Change:

rho_t -> rho'_t

Examples may include reversing or replacing a spatial relation.

Purpose:

Measure directional and spatial sensitivity of the resulting action.

---

### 4.3 Action-Intention Intervention

Change:

u_t -> u'_t

Purpose:

Measure whether action generation follows a changed manipulation
intention.

---

### 4.4 Gripper-Intention Intervention

Change the reasoning component governing open/close manipulation
intention.

Purpose:

Measure whether the gripper action responds appropriately.

---

### 4.5 Expected-State Intervention

Change:

g_t -> g'_t

Purpose:

Evaluate whether the policy action is sensitive to a changed intended
future state.

---

### 4.6 Paraphrase Control

Change the linguistic expression while preserving the intended meaning.

Expected behavior:

The predicted action should remain comparatively invariant.

This provides a negative/control intervention against which semantic
reasoning interventions can be compared.

---

## 5. Atomic and Coherent Interventions

Two intervention families will be distinguished.

### Atomic interventions

Exactly one reasoning field is modified while all others are frozen.

These experiments provide strong variable isolation but may deliberately
create combinations that are not fully semantically coherent.

They are treated as controlled diagnostic interventions rather than
natural demonstrations.

### Coherent coupled interventions

Multiple reasoning fields are changed together when semantic coherence
requires the change.

These interventions test whether results observed under atomic
diagnostics also hold under realistic reasoning changes.

Atomic and coherent interventions must not be conflated in analysis.

---

## 6. Stochasticity Control

SmolVLA uses flow-matching action generation.

The experimental protocol explicitly supplies the action-sampling noise
tensor.

Paired causal comparisons use the same sampling tensor:

epsilon_A = epsilon_B

The September 25 baseline established:

- exact fixed-noise action reproducibility in 5/5 states;
- mean sampling-noise action L2 difference of 0.2244174957;
- mean fixed-noise cross-state action L2 difference of 0.1155330740.

For this five-state experiment and the tested noise tensors, the mean
sampling-noise variation was approximately 1.94245 times the mean
cross-state variation under fixed noise.

This motivates fixed-noise pairing as a required control.

This result is limited to the evaluated task, state sample, checkpoint,
and noise tensors and must not be generalized to all VLA behavior.

---

## 7. Learned-Policy Baseline Validation

The evaluation infrastructure has established:

- five reproducible LIBERO-Spatial physical initial states;
- genuine pretrained SmolVLA inference;
- exact fixed-noise reproducibility across 5/5 states;
- 25 genuine learned closed-loop simulator actions;
- measurable EEF motion in 25/25 control steps;
- identical offline and live-bridge first actions in 5/5 states under
  identical observation and noise;
- explicit recording of raw model actions and environment-clipped
  actions;
- stable measured CPU inference latency.

These results establish evaluation infrastructure and experimental
controls.

They do not establish causal reasoning faithfulness.

---

## 8. Proposed Metrics

### 8.1 Action L2

||a' - a||_2

Measures total action-vector sensitivity.

---

### 8.2 Translation L2

||a'_{xyz} - a_{xyz}||_2

Measures translational sensitivity.

---

### 8.3 Rotation L2

||a'_{rot} - a_{rot}||_2

Measures rotational sensitivity.

---

### 8.4 Direction Alignment

Measures whether action displacement changes in the direction expected
from the intervention.

Raw magnitude alone is insufficient because a large action difference
may still be semantically incorrect.

---

### 8.5 Target-Control Margin

Compares response magnitude to a meaningful target intervention against
response magnitude under a semantics-preserving control.

A useful conceptual form is:

M_target =
D(target intervention)
-
D(paraphrase control)

where D is an appropriate action-distance measure.

---

### 8.6 Gripper Response

Measures whether gripper behavior changes appropriately under an
intervention that changes gripper intention.

---

### 8.7 Paraphrase Invariance

Measures the degree to which action remains stable under
semantics-preserving language variation.

---

### 8.8 Task Success

Full task success will be evaluated separately from short-horizon action
sensitivity.

Short diagnostic rollouts must not be presented as full benchmark
success evaluation.

---

## 9. Experimental Control Requirements

Every paired causal comparison should record:

- task ID;
- initial state ID;
- exact observation artifact or validated reconstruction;
- instruction;
- factual reasoning state;
- counterfactual reasoning state;
- intervention type;
- sampling-noise seed and/or tensor hash;
- raw model action;
- executed environment action;
- clipping information;
- action-level metrics;
- physical response when executed.

This ensures traceability and reproducibility.

---

## 10. Claims Currently Supported

Current experiments support the following statements:

1. SmolVLA can be integrated with LIBERO for genuine learned closed-loop
   inference on the available local hardware.

2. Explicitly supplied flow-matching noise produces exact repeated
   actions under identical archived observations in the five tested
   initial states.

3. Sampling-noise changes can produce substantial action variation.

4. In the evaluated five-state experiment, the measured mean
   sampling-noise action variation exceeded the mean pairwise
   cross-state variation measured with fixed noise.

5. Offline archived-observation inference and live closed-loop inference
   produced exactly identical first actions in all five tested states
   when observation and sampling noise were identical.

6. The resulting infrastructure is suitable for controlled paired
   intervention experiments.

---

## 11. Claims NOT Yet Supported

The current evidence does not yet support claims that:

- standard pretrained SmolVLA is causally reasoning-faithful;
- standard pretrained SmolVLA is causally reasoning-unfaithful;
- reasoning interventions improve task success;
- the proposed reasoning-conditioned model outperforms the baseline;
- the measured five-state stochasticity relation generalizes to other
  tasks or checkpoints;
- five-step rollouts constitute a full LIBERO benchmark evaluation.

These questions require subsequent experiments.

---

## 12. Next Experimental Requirement

The next major requirement is to introduce an independently manipulable
reasoning input into the learned-policy pathway.

The target form is:

pi(I, L, r, epsilon)

rather than the current standard policy:

pi(I, L, epsilon)

Once this interface exists, factual and counterfactual reasoning states
can be paired under identical observations and identical sampling noise.

Only then can the central causal reasoning–action faithfulness
experiments begin.

---

## 13. Role Within the Thesis

Paper 1 focuses primarily on measurement and controlled diagnosis.

The broader thesis then progresses toward:

Paper 1:
Controlled measurement and diagnostic methodology.

Paper 2:
Reasoning-conditioned architecture and training method for improving
reasoning–action faithfulness.

Paper 3:
Generalization, robustness, ablation, and broader evaluation.

This organization is provisional and each paper must retain a genuinely
distinct scientific contribution rather than artificially splitting one
study into multiple manuscripts.
