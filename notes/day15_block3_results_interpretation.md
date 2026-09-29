# Day 15 — Block 3: Preliminary Results and Scientific Discussion

Date: September 30, 2026

## Objective

Reconstruct the preliminary Paper 1 results from archived
experimental records, prepare the results and discussion manuscript,
and independently verify numerical and scientific claims.

## Work completed

Generated the preliminary results and discussion draft, recomputed
metrics report, and twelve-source SHA-256 evidence manifest.

Independently reconstructed all 165 historical first-action
comparison vectors across five archived states and three
sampling-noise seeds.

Verified fifteen expected-state lexical-control pairs and all four
recorded September 29 real-checkpoint action measurements.

The two experimental pathways remain separate:

1. Historical reasoning-conditioned task-text diagnostics.
2. Original-instruction, separately supplied adapter experiments.

Earlier short-horizon simulator feasibility evidence remains a
third, separately described evidence category.

## Principal historical finding

The combined semantic-intervention mean first-action L2 is
0.0459959472. The combined same-length surface-control mean is
0.0418104334. Their descriptive difference is +0.0041855138.

The semantic-minus-surface ordering changes across the three
tested noise seeds, so stable separation is not established.

For the expected-state translation comparison, retaining all
three lexical controls produces a mean paired contrast of
-0.0126433839, with 0/15 positive pairs.

Excluding the potentially meaning-changing 'ready gripping'
control produces +0.0053330208, with 14/15 positive pairs.

This demonstrates sensitivity to control selection. It does
not prove independent semantic equivalence of the remaining
controls or establish population-level statistical significance.

## Real-checkpoint technical results

The original-instruction baseline repeats exactly.

Zero-adapter and restored-baseline first actions preserve the
original reference prediction.

The fixed, untrained nonzero probe yields independently
recomputed normalized first-action L2 differences of
0.534454846213 for activation and 0.542338997084 for the
single categorical-ID change.

Corresponding postprocessed first-action distances are
0.146366214769 and 0.161583914040.

These are technical sensitivity measurements, not demonstrated
semantically correct object responses or learned causal
reasoning-action faithfulness.

Eleven real-checkpoint first-action inferences were recorded
on September 29, with zero adapter-training steps and zero
simulator actions during those experiments.

## Separate simulation evidence

Earlier experiments recorded 25 genuine learned-policy
short-horizon simulator actions. A recorded five-step rollout
did not achieve task success.

These data must not be pooled with offline first-action
diagnostics or presented as full LIBERO benchmark results.

## Independent verification

All twelve source fingerprints, 165 historical action vectors,
fifteen lexical-control paired groups, and four real-checkpoint
action measurements passed independent checks.

Fourteen deliberate in-memory corruption/rejection tests passed.

An initial generator failure concerned a Python generator passed
to len(). An initial verifier failure concerned a variable used
outside its scope. Both implementation errors were corrected.
Their original failure logs were retained for traceability.

Neither correction changed the historical evidence.

## Scientific boundaries

The results are descriptive repeated paired measurements from
five archived states of one task. The observations are not
165 independent robot trials.

Action differences alone do not establish causal faithfulness,
physically appropriate direction, or task success.

The adapter has not been trained or independently semantically
validated. No improved held-out generalization is claimed.

## Evidence

- papers/paper1/results_discussion_draft_2026-09-30.md
- outputs/day15/07_results_recomputed_metrics.json
- outputs/day15/07_results_source_manifest.json
- outputs/day15/08_results_verification.txt
- outputs/day15/07_results_generation_initial_failure.txt
- outputs/day15/08_results_verification_initial_failure.txt

## Next stage

Block 4 will consolidate the paper's preliminary sections,
perform an independent cross-section consistency review,
update the midterm evidence tracker, and close the day's
research with a clean Git checkpoint.
