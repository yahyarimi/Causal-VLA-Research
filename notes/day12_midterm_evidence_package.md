# MSc Midterm Evidence Package

Prepared: September 27, 2026
Target review date: October 1, 2026

Thesis:
Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation

Status: Working research evidence package.

## Research Aim

Investigate how intermediate reasoning about task stage, target,
spatial relations, intended action, and expected state can be
made more consistent with robot action generation.

The present stage focuses on validating the pretrained VLA
evaluation environment and establishing controlled diagnostics.

The learned reasoning-conditioned method remains to be implemented
and evaluated separately.

## Completed Engineering Work

A genuine pretrained SmolVLA model was integrated with LIBERO
using a persistent inference bridge across the CPU inference and
simulation environments.

The implementation supports two-camera visual observations,
robot-state input, action prediction, and simulator execution.

Earlier evidence includes 25 learned simulator actions with
measurable end-effector movement in all 25 recorded steps.

These are short feasibility rollouts, not a completed full-task
benchmark evaluation.

## Experimental Control Established

Five archived LIBERO-Spatial initial observations were retained.

Fixed-observation, fixed-noise repeated prediction was established
in all five original tested states.

The earlier mean alternate-noise action L2 was 0.2244174957;
the corresponding fixed-noise cross-state mean was 0.1155330740.

This motivated matching sampling noise within every subsequent
factual/counterfactual comparison.

## September 26–27 Diagnostic Experiments

Compact structured reasoning text was introduced through the
pretrained policy's existing task-text interface.

The reasoning fields were:

    (subtask, target, spatial relation, action intention,
     expected resulting state).

This is deterministic prompt construction; it is not a separately
trained reasoning pathway.

The September 27 independent archival audit passed 22/22 checks.

Two additional sampling-noise seeds produced 130 genuine new
inferences and 110 verified comparison records, including
10/10 exact factual repeats.

Combining all three seeds produced 165 intervention/control
comparisons over 15 state/seed groups.

Combined first-action L2 means:

- Five semantic interventions: 0.0459959472.
- Five same-length lexical controls: 0.0418104334.
- Original token-length-unmatched paraphrase: 0.1201834280.

The semantic-versus-lexical ordering changed across seeds.

## Field-Aware Evidence

Action differences were decomposed into translation, rotation,
and the seventh gripper-command component.

The gripper-intention intervention yielded mean absolute
seventh-component change 0.0020518064, with a mixture of
positive, negative, and zero signed differences.

The physical opening/closing convention was not verified,
so signed differences are not reported as successful gripper
opening or closing.

The expected-state comparison also demonstrated lexical-control
selection sensitivity:

- all three g_t controls: -0.0126433839;
- excluding "ready gripping": +0.0053330208.

These are descriptive paired translation-L2 differences.
They are not statistical proof of faithfulness or unfaithfulness.

## Existing Evidence and Location

| Evidence | Project-relative location |
|---|---|
| Original methodology foundation | papers/paper1/methodology_foundation.md |
| September 27 methods/results draft | papers/paper1/preliminary_methods_results_2026-09-27.md |
| Independent archival audit | outputs/day12/01_archived_evidence_audit.json |
| Verified three-seed results | outputs/day12/03_multiseed_verified_aggregate.json |
| Component-level results | outputs/day12/04_field_component_diagnostics.json |
| Action-processing audit | outputs/day12/05_action_path_audit.txt |
| Lexical-control sensitivity | outputs/day12/06_field_control_sensitivity.json |
| Existing closed-loop feasibility note | notes/day09_midterm_evidence.md |
| Claim–evidence ledger | notes/paper1/claim_evidence_ledger.md |

Associated diagnostic figures are located under
outputs/day12/figures/.

## What Is Established

The pretrained-model execution environment is operational.

Explicit paired-noise control is implemented and tested.

Real pretrained action predictions are sensitive to controlled
reasoning-text and surface-form changes.

The relative magnitudes vary across sampling seeds, and some
conclusions are sensitive to lexical-control selection.

A traceable analysis and audit record is available.

## What Remains Open

The independently learned reasoning-conditioned pathway has
not yet been implemented.

The current experiments do not establish improved causal
reasoning–action faithfulness.

Independent semantic validation of lexical controls is needed.

Physical direction and gripper-command semantics need validation.

Broader tasks, coherent interventions, learned-model ablations,
and full closed-loop success measurements remain future work.

## Immediate Research Plan

September 28–29:
Finalize remaining Paper 1 controls and begin implementing
the actual learned reasoning-conditioning method.

September 30:
Consolidate the working Paper 1 draft and current evidence.

October 1:
Present the research progress, completed infrastructure,
verified diagnostics, unresolved limitations, and next
implementation milestones in the midterm review materials.

This plan describes research targets, not confirmed administrative
approvals or completed future results.

## September 28 — Subsequent Research Progress

The intervention protocol has been revised and a historical
13-condition registry independently verified.

The first five-field trainable reasoning adapter has also
passed synthetic gradient and integration-hook tests.

Actual pretrained-checkpoint integration and real demonstration
training remain outstanding.

Evidence:
notes/day13_block4_research_consolidation.md
papers/paper1/adapter_methods_addendum_2026-09-28.md
