# September 27 — Block 3
## Field-Aware and Action-Component Diagnostics

### Objective

Assess which components of the pretrained SmolVLA action prediction
respond to controlled changes in individual reasoning fields.

This analysis extends the three-seed fixed-observation,
fixed-within-pair-noise study completed in Block 2.

No additional model inference or simulator actions were executed.

### Experimental basis

Task: LIBERO-Spatial task 0.
Archived observations: five initial states.
Sampling seeds: 20260924, 20260925, 20260926.

Total paired state/seed groups: 15.
Total verified comparison rows: 165.
Analyzed conditions: 11.

Action decomposition:

- Components 0–2: translation-command components.
- Components 3–5: rotation-command components.
- Component 6: gripper-command component.

The component measurements refer to unnormalized policy actions.
The components have different physical scales.

### Source and Runtime Action-Path Audit

The actual checkpoint-loaded policy postprocessor contains:

1. DeviceProcessorStep.
2. UnnormalizerProcessorStep.

The LIBERO environment preprocessor contains LiberoProcessorStep.
The LIBERO environment postprocessor is empty.

The pinned LIBERO configuration uses a seven-dimensional action
vector and relative control. The wrapper enables the controller's
use_delta setting for relative mode and forwards action vectors
to the underlying simulator.

The physical opening/closing sign of the underlying gripper
controller has not yet been established.

Therefore, positive and negative seventh-component changes are
reported as signed command differences, not verified physical
opening or closing.

The separate causal_vla environment can access LIBERO and robosuite.

### Semantic Intervention Results

All values below are descriptive means across 15 paired groups.

Target-entity swap:

- Translation L2: 0.0932873657.
- Absolute gripper difference: 0.0042113662.
- Cross-seed translation cosine: 0.792926.
- Opposing-direction seed pairs: 0/15.

Spatial-relation reversal:

- Translation L2: 0.0445587266.
- Absolute gripper difference: 0.0021710594.
- Cross-seed translation cosine: 0.945347.
- Opposing-direction seed pairs: 0/15.

Action-intention reversal:

- Translation L2: 0.0533194387.
- Absolute gripper difference: 0.0027283231.
- Cross-seed translation cosine: 0.625958.
- Opposing-direction seed pairs: 1/15.

Gripper-intention change:

- Translation L2: 0.0080148858.
- Absolute gripper difference: 0.0020518064.
- Signed gripper mean: +0.0011089722.
- Gripper-difference signs: 10 positive, 4 negative, 1 zero.
- Cross-seed translation cosine: 0.412951.
- Opposing-direction seed pairs: 3/15.

Expected-state change:

- Translation L2: 0.0285572278.
- Absolute gripper difference: 0.0031981150.
- Cross-seed translation cosine: 0.929258.
- Opposing-direction seed pairs: 0/15.

### Exploratory Field-Matched Comparisons

Action-intention reversal minus the selected u_t lexical control:

- Mean paired translation-L2 difference: +0.0058486911.
- Paired signs: 9 positive, 6 negative.

Expected-state intervention minus the mean of three g_t lexical controls:

- Mean paired translation-L2 difference: -0.0126433839.
- Paired signs: 0 positive, 15 negative.

These comparisons are exploratory; the controls are not guaranteed
to be semantically equivalent or perfectly matched treatments.

### g_t Control-Selection Sensitivity

The phrase "ready gripping" may describe ongoing gripping rather
than preparation to grasp, which is the intended meaning of the
factual phrase "ready grasp".

All three selected g_t lexical controls:

- Mean semantic-minus-control translation difference: -0.0126433839.
- Positive pairs: 0/15.
- Negative pairs: 15/15.

Excluding "ready gripping":

- Mean semantic-minus-control translation difference: +0.0053330208.
- Positive pairs: 14/15.
- Negative pairs: 1/15.

The aggregate comparison reverses in every tested noise seed
when this one lexical candidate is excluded.

This does not prove that the remaining two controls are exact
semantic equivalents.

### Scientific Interpretation

Total action L2 alone does not establish that the action component
targeted by a reasoning intervention responded appropriately.

The gripper-intention change produced a relatively small and
mixed signed seventh-component response.

Translation-difference directions for some interventions were
consistent across seeds, but consistency is not semantic or
physical correctness.

Control-selection sensitivity demonstrates that same token count,
localized editing, and unchanged researcher-assigned concept IDs
are insufficient guarantees of natural-language equivalence.

Field-specific evaluation, action-component diagnostics, independently
validated lexical controls, and multi-noise replication are required
for more defensible reasoning-action alignment analysis.

### Limitations

The study covers five archived states of one LIBERO task and
three sampling-noise realizations.

The paired observations are not independent samples from a
population of robotics tasks.

Some atomic interventions contradict the unchanged original
instruction or other reasoning fields.

No geometric target-relative direction was independently validated.
The physical gripper opening/closing convention remains unresolved.
No learned reasoning adapter or additional task-success evaluation
was performed.

These are diagnostic findings about prompt-conditioned pretrained
inference; they do not establish general reasoning faithfulness
or unfaithfulness.

### Evidence

- outputs/day12/03_multiseed_verified_aggregate.json
- outputs/day12/04_field_component_diagnostics.json
- outputs/day12/04_field_component_summary.csv
- outputs/day12/04_field_paired_comparisons.csv
- outputs/day12/05_action_path_audit.txt
- outputs/day12/06_field_control_sensitivity.json
- outputs/day12/06_field_control_sensitivity.csv
- outputs/day12/figures/06_semantic_translation_components.png
- outputs/day12/figures/06_semantic_gripper_components.png
- outputs/day12/figures/06_g_control_exclusion_paired.png

Block 3 status: ANALYSIS AND SENSITIVITY AUDIT PASS.
