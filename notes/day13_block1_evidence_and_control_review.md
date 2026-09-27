# September 28 — Block 1
## Evidence Integrity and Intervention-Control Review

### Quality-gate correction

The September 27 final manuscript quality-gate output was initially
committed with a failing exact-phrase assertion.

On September 28, the validator was repaired to use the manuscript's
actual qualification and normalized text matching.

The quantitative validator and corrected final quality gate both
passed. The original committed failure remains in Git history.

No archived model predictions or scientific measurements were changed.

### Confirmed experimental interface

The current reasoning tuple is

    r_t = (q_t, e_t, rho_t, u_t, g_t).

The experimental code compiles this tuple into ordinary task text
for the pretrained SmolVLA policy.

This is not an independently learned reasoning input.

The compact tokenization protocol is constrained by SmolVLA's
48-token configuration. Earlier audits established that the selected
compact interventions remained visible after tokenization.

The original paraphrase uses 46 active tokens versus 45 for the
factual prompt. The five selected surface controls were constructed
to match the factual token length.

### Intervention and control review

Target-entity swap:
An atomic e_t edit; potentially conflicts with the original
instruction that still identifies the black bowl.

Spatial-relation reversal:
An atomic rho_t edit; potentially conflicts with the retained
instruction and target description.

Action-intention reversal:
An atomic u_t edit; potentially conflicts with the retained
instruction and expected resulting state.

Gripper-intention change:
A change to the gripper-related portion of u_t. It is not a
separately learned sixth reasoning field.

Expected-state change:
An atomic g_t edit; may conflict with the retained instruction
and the unchanged action intention.

Surface q_t control, "advance":
Token-length matching and preservation of the researcher-assigned
concept ID do not independently prove meaning preservation.

Surface u_t control, "advance gripper open":
The same semantic-equivalence limitation applies.

Surface g_t control, "prepared grasp":
Requires independent semantic review.

Surface g_t control, "ready gripping":
Potentially expresses ongoing gripping rather than readiness
to grasp. Retain in the historical record and flag as ambiguous.

Surface g_t control, "grasp ready":
Requires independent semantic review.

### Frozen interpretation

The three-seed semantic-versus-surface ordering is not stable.

The expected-state field-level comparison changes sign when
"ready gripping" is excluded from its control set.

These are descriptive diagnostic results, not evidence of general
causal reasoning faithfulness or unfaithfulness.

### Requirements for the revised protocol

1. Preserve all original observations, predictions and noise records.
2. Separate atomic text edits from semantically coherent interventions.
3. Validate proposed lexical equivalence independently of concept IDs.
4. Audit token visibility for every newly introduced prompt.
5. Use matched observations and identical noise within action pairs.
6. Distinguish response magnitude from target-relative correctness.
7. Preserve the distinction between pretrained text conditioning
   and a genuinely learned reasoning-conditioning pathway.

No revised-control model inference has yet been performed.

### Block 1 evidence

- outputs/day13/01_quality_gate_correction_audit.txt
- outputs/day12/07_manuscript_evidence_validation.txt
- outputs/day12/08_final_paper_quality_gate.txt
- experiments/day12/07_final_paper_quality_gate.py
- experiments/day11/01_reasoning_interface_preflight.py
- experiments/day12/02_multiseed_reasoning_inference.py
- notes/day12_block3_field_component_analysis.md
