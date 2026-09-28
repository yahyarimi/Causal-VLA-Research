# October 1 Midterm — Evidence Snapshot

**Prepared:** September 29, 2026.
**Purpose:** Supervisor-facing progress evidence for the planned
October 1 research review.

This is a preparation document. It does not claim that the
October 1 review or the September 30 manuscript draft has
already been completed.

## Research direction

Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

The current implementation work investigates a separately
supplied reasoning representation within SmolVLA's action
generation pathway.

## Verified September 29 progress

| Work package | Evidence | Current status |
|---|---|---|
| Original-instruction pretrained baseline | Two exactly matching, independently reset first-action predictions | Verified |
| Zero-initialized adapter integration | Actual state-projection hook; original prediction preserved | Verified |
| Fixed nonzero probe integration | Actual pretrained prediction changes under adapter activation | Verified |
| Single-field ID sensitivity | Only `e_t` ID changed under fixed probe parameters | Observed |
| Reproducibility | Exact probe repeat and restored baseline | Verified |
| Cross-block provenance | Observation, noise and checkpoint fingerprints agree | Verified |

The independently recomputed first-action L2 differences are:

- Adapter activation, normalized: **0.534454846213**
- Single-field ID change, normalized: **0.542338997084**
- Adapter activation, postprocessed: **0.146366214769**
- Single-field ID change, postprocessed: **0.161583914040**

The cross-block audit records 11 actual pretrained-checkpoint
first-action inferences, 16 previously passed independent
negative-test cases, and 11 fingerprinted evidence files.

No adapter training or simulator actions occurred in these
September 29 experiments.

## What the current results establish

A zero-initialized adapter can be temporarily integrated into
the real pretrained policy while exactly preserving the
original prediction.

A fixed, untrained nonzero adapter can affect the policy's
first action. Changing one categorical input under unchanged
adapter parameters also affects that prediction in the tested
configuration.

These results establish technical conditioning-pathway
feasibility and controlled action sensitivity.

## Important limitations

The current categorical identifiers are synthetic probes,
not independently validated semantic annotations.

No adapter has yet been trained on real demonstrations.

These results do not establish improved causal
reasoning–action faithfulness, robotic task success, or
generalization.

September 29's experiments used one archived state and one
archived noise tensor, with only the first action reported.

Historical text-compiled reasoning experiments must remain
distinguishable from these original-instruction experiments.

## Next methodological decisions

1. Define and independently review the five-field reasoning
   vocabulary and annotation guidelines.
2. Specify a supervised training-data interface and leakage-safe
   train/validation/test separation.
3. Fix the adapter optimization objective, the frozen pretrained
   parameter contract, and negative controls before training.
4. Evaluate held-out reasoning/action consistency and action
   predictions across multiple states and fixed noise seeds.
5. Evaluate closed-loop robot performance separately, if a
   suitable simulator protocol is established.

These are proposed next steps, not completed outcomes.

## Material for the review

Methods/results addendum:

`papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md`

Prior implementation addendum:

`papers/paper1/adapter_methods_addendum_2026-09-28.md`

Consolidated evidence:

`outputs/day14/08_crossblock_evidence_audit.json`

Technical notes:

- `notes/day14_block1_original_instruction_baseline.md`
- `notes/day14_block2_zero_adapter_integration.md`
- `notes/day14_block3_fixed_probe_sensitivity.md`

The cross-block source fingerprints and saved-artifact
verification results should accompany any numerical claims
in the midterm presentation.
