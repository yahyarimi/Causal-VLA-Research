# October 1 Research Catch-up — Day 16 Closure Evidence Review

**Scheduled research date:** October 1, 2026.

**Actual catch-up preparation date:** October 2, 2026.

**Status:** Block 4 evidence-review draft, pending independent
verification, documentation, and Git checkpoint.

## 1. Completed research checkpoints

- Block 1, midterm evidence audit: `73ccffa`.
- Block 2, UESTC research narrative: `d11b139`.
- Block 3, adapter training/evaluation protocol: `c573e77`.

All three commits were verified as consecutive and present
on the synchronized local and remote-tracking main branch.

## 2. Consolidated historical first-action evidence

The archived intervention records contain 165 comparisons
from five states, three sampling-noise seeds, and eleven
conditions per paired state/seed group.

There are 15 paired groups; the 165 records are not
165 independent robotic trajectories or tasks.

The independently recomputed mean first-action L2
difference for semantic conditions is
0.0459959472.

The corresponding surface-control mean is
0.0418104334.

For the expected-state translation comparison, the
contrast against three lexical controls is
-0.0126433839,
with 0/15 positive groups.

When the potentially meaning-changing 'ready gripping'
control is excluded, the contrast becomes
+0.0053330208,
with 14/15 positive groups.

The reversal emphasizes sensitivity to control semantics.
It does not establish a general improvement in causal
reasoning–action faithfulness.

## 3. Distinct pretrained-checkpoint experiments

The archived real-checkpoint experiments comprise:

- Two original-baseline first-action inferences.
- Three zero-adapter integration inferences.
- Six untrained fixed-probe inferences.

This is eleven recorded historical inferences across
three distinct experiments, not eleven inferences
within the fixed-probe experiment alone.

Zero-adapter baseline preservation, restoration, and
fixed-probe repeatability were independently reconciled.

The normalized fixed-probe activation difference was
0.534454846213.

The normalized synthetic reasoning-ID change difference was
0.542338997084.

These experiments used an untrained fixed probe.
The categorical input meanings remain unvalidated.

## 4. Midterm research materials

The existing UESTC student working documents are:

- `reports/midterm/2026-10-01_catchup_evidence_audit.md`
- `reports/midterm/2026-10-01_catchup_research_sections.md`

The original university Word form remains unchanged
and excluded from ordinary Git staging.

No qualifying publication entry, completed supervisor
review, committee evaluation, signed approval, or official
university submission has been established by these audits.

## 5. Adapter training protocol

The verified training protocol is:

`notes/day16_block3_adapter_training_protocol.md`

It preserves the five reasoning fields
`(q, e, rho, u, g)`, with gripper intention within `u`.

Seven training-readiness gates remain unverified.
In particular, a semantically reviewed annotation dataset,
leakage-safe demonstration splits, and gradient integration
with the real policy's native training objective have not
yet been established.

The historical toy optimization and real frozen-probe
tests do not constitute completed real-policy adapter training.

## 6. Cross-block independent verification

- Block 1: 21/21 negative tests passed.
- Block 2: 20/20 negative tests passed.
- Block 3: 29/29 negative tests passed.

These are 70 research-integrity negative tests across
three prior blocks; they are not 70 robot trials.

All applicable historical source manifests and
the Block 1–3 provenance records were rechecked.

## 7. Next research execution priorities

First, obtain reviewable definitions and annotation
guidelines for all five reasoning fields.

Second, establish and inspect suitable labeled
demonstrations and trajectory-grouped data splits.

Third, inspect the installed SmolVLA training loss,
prove gradient connectivity to the adapter, and
verify backbone freezing with a bounded smoke test.

Fourth, predeclare the relevant baseline, ablation,
shuffled-label and semantic consistency controls.

Only after the relevant readiness gates pass should
real pretrained-policy adapter training begin.

Held-out and closed-loop manipulation evaluations
must be reported separately from first-action diagnostics.

## 8. Status and remaining approval boundaries

No new pretrained inference, adapter training, or
simulator execution occurred during this review.

No new evidence of improved learned causal faithfulness,
held-out generalization, or benchmark task success
was generated.

The report records actual catch-up preparation
on October 2 rather than claiming research execution
on October 1.

**Block 4 status:** Prepared for independent verification;
the final documentation and Git checkpoint remain pending.
