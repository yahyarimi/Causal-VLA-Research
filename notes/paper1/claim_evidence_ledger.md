# Paper 1 Claim–Evidence Ledger

## Supported

### Fixed-noise reproducibility
Evidence:
- 5/5 LIBERO-Spatial states produced exact repeated actions under
  identical observation and explicit noise.

### Sampling stochasticity is experimentally relevant
Evidence:
- mean alternate-noise action L2 = 0.2244174957
- std = 0.0181541067
- five tested states

### Cross-state controlled baseline
Evidence:
- fixed-noise pairwise cross-state action L2 mean = 0.1155330740
- 10 state pairs

### Offline/live inference equivalence
Evidence:
- exact first-action agreement = 5/5 states
- maximum absolute difference = 0.0

### Learned closed-loop feasibility
Evidence:
- 25 genuine learned simulator actions
- EEF motion observed in 25/25 actions
- mean EEF step displacement = 0.0039014554 m

## Not Yet Supported

- causal reasoning faithfulness of SmolVLA;
- causal reasoning unfaithfulness of SmolVLA;
- superiority of a reasoning-conditioned architecture;
- reasoning-induced improvement in task success;
- population-level claim that sampling noise dominates observation/state
  changes;
- full LIBERO task-success performance from five-step rollouts.

## Required Next Evidence

- explicit reasoning-conditioned inference path;
- factual/counterfactual reasoning pairs;
- identical observation and fixed sampling noise across each pair;
- target intervention results;
- spatial-relation intervention results;
- action-intention intervention results;
- gripper-intention intervention results;
- paraphrase invariance controls;
- multi-state aggregation.

## September 26 — Tokenization and Surface-Control Evidence

### Supported

- The initial verbose reasoning serialization can hide intended
  interventions because SmolVLA language preprocessing limits the
  sequence to 48 tokens.

- Compact reasoning serialization preserved all six tested intervention
  differences after tokenization.

- Five-state reasoning-conditioned inference used identical explicit
  flow-matching noise and achieved exact factual repeats in 5/5 states.

- Across 25 semantic intervention-state pairs, the selected original
  paraphrase produced a larger action L2 difference than every semantic
  intervention.

- Same-length lexical controls were subsequently constructed to remove
  the original 45-versus-46-token confound.

- Twelve candidate controls preserved total token count while changing
  at most two localized token positions.

- Five selected same-length controls were evaluated across five states
  with 35 new model inferences.

- Cross-run factual reproduction was exact in 5/5 states.

- Within-run factual reproduction was exact in 5/5 states.

- Matched lexical-control global action L2 mean:
  0.0504610305.

- Semantic-intervention global action L2 mean:
  0.0409065803.

- State-level semantic mean was below matched lexical-control mean in
  5/5 tested states.

- Surface-control effects were heterogeneous. Therefore the evidence
  supports lexical sensitivity, not a universal claim that surface
  changes always dominate semantic interventions.

### Not Supported

- General reasoning unfaithfulness of SmolVLA.

- Perfect semantic equivalence of every lexical control.

- A claim that every lexical/surface change produces a larger response
  than every semantic intervention.

- Generalization beyond the tested LIBERO-Spatial task-0 states.

- Improved task success from explicit reasoning conditioning.

- A learned independent reasoning channel or reasoning adapter.

### Current Defensible Claim

Under fixed archived observation and identical flow-matching noise,
localized same-length lexical changes can produce action perturbations
comparable to or larger than structured semantic interventions. This
demonstrates non-trivial surface-form sensitivity that cannot be
explained solely by token-count or downstream token-position shifts.

## September 27 — Independent Evidence Integrity Audit

An independent audit of the archived September 26 experiments
completed 22 checks with zero failures.

The audit independently reproduced:

- Block 3 aggregate semantic-intervention measurements.
- Block 3 aggregate paraphrase measurements.
- The 25 archived Block 4 surface-control action comparisons.
- The matched-control group-level measurements.
- Block 3 factual repeats across five initial states.
- Block 2-to-Block 3 state-0 action agreement across nine conditions.

Audit result:

22/22 PASS.

Archival qualification:

Block 4 factual-repeat action vectors were not separately saved, so
their reported repeat flags could not be independently reconstructed
from the Block 4 JSON alone.

Recorded noise fingerprints were consistent, but the complete noise
tensor was not archived.

Subsequent experiments will explicitly save these controls.

## September 27 — Three-Seed Replication and Claim Revision

This evidence extends and qualifies the September 26 single-seed
matched lexical-control finding.

Ten additional state/seed groups were completed and independently
verified:

- 130 action records
- 110 recomputed action comparisons
- 10 exact factual repeats
- complete archived noise tensors for the two new seeds

Combining the original seed and two new seeds produced 165 paired
comparison rows.

Combined mean action L2:

- semantic interventions: 0.0459959472
- matched lexical controls: 0.0418104334
- original paraphrase: 0.1201834280

The semantic-minus-matched-lexical difference by seed was:

- 20260924: -0.0095544502
- 20260925: +0.0174442101
- 20260926: +0.0046667815

Therefore the previous five-state ordering does not generalize
across these three sampling-noise realizations.

REVISED SUPPORTED CLAIM:

Under fixed archived observation and identical explicit sampling
noise within each pair, localized same-length lexical changes produce
non-trivial action perturbations across multiple noise realizations.
Their relative magnitude compared with structured semantic
interventions depends on sampling noise and the intervention used.

NOT SUPPORTED:

- A universal semantic-versus-lexical sensitivity ordering.
- A statistically established population-level difference.
- General reasoning unfaithfulness.
- Generalization across LIBERO tasks or robot embodiments.
- Improved task success.
- An independently learned reasoning-conditioned policy.

The original paraphrase uses 46 active tokens instead of the factual
prompt's 45 and remains a separate, token-length-unmatched control.

This three-seed evidence supersedes broader interpretations based
only on the September 26 single-seed comparison.

## September 27 — Field-Aware Diagnostics and Control Validity

SUPPORTED:

Across 15 paired state/seed groups, changing individual reasoning
fields produces intervention-dependent action-component responses.

The gripper-intention intervention produced a mean absolute
seventh-component difference of 0.0020518064, with signed
responses of 10 positive, 4 negative, and 1 zero.

Several translation-difference patterns exhibit cross-seed
directional consistency. This represents response reproducibility,
not independently verified task correctness.

The g_t lexical-control comparison is sensitive to candidate
selection. The semantic-minus-control mean changes from
-0.0126433839 with all three controls to +0.0053330208 after
excluding the potentially meaning-changing "ready gripping".

Consequently, the all-three-control aggregate must not be used
as an unquestioned semantic-equivalence baseline.

NOT SUPPORTED:

- Total action L2 alone proves reasoning-action alignment.
- Same-length lexical controls are necessarily semantically equivalent.
- Signed seventh-component differences establish physical opening
  or closing without verifying the controller convention.
- Cross-seed directional consistency proves target-relative correctness.
- Results establish general reasoning faithfulness or unfaithfulness.
- The offline experiment measures closed-loop task success.

The checkpoint-loaded postprocessor performs device conversion
and action unnormalization. The LIBERO environment postprocessor
is empty, and its configured control mode is relative.

The physical gripper sign convention remains an open verification item.

Evidence:
notes/day12_block3_field_component_analysis.md
outputs/day12/04_field_component_diagnostics.json
outputs/day12/06_field_control_sensitivity.json
outputs/day12/05_action_path_audit.txt

## September 27 — Manuscript Consolidation

A dated preliminary Paper 1 methods/results draft and an October 1
midterm evidence package have been prepared.

The manuscript uses the actual current interface:

    pi_pretrained(I, C(L, r), epsilon)

It does not describe the deterministic prompt compiler as an
independently learned reasoning input.

All three seed-group comparison rows, all five semantic action-component
rows, and the g_t control-selection sensitivity were cross-checked
against archived machine-readable evidence.

The original three-control result and the exclusion sensitivity
result are both retained.

The findings remain preliminary diagnostic results, not evidence
of a trained faithfulness-improving architecture, general task-level
faithfulness, or improved full-task benchmark success.

Manuscript:
papers/paper1/preliminary_methods_results_2026-09-27.md

Midterm package:
notes/day12_midterm_evidence_package.md

Validation:
outputs/day12/07_manuscript_evidence_validation.txt
outputs/day12/08_final_paper_quality_gate.txt

## September 28 — Quality-Gate Correction and Control Review

The September 27 final quality-gate output was originally committed
with a failed manuscript exact-phrase check.

The assertion was corrected on September 28. The quantitative
manuscript validator and final quality gate were rerun successfully.

This corrected result supersedes the failed validation status,
without modifying the underlying experimental measurements.

The historical failure remains traceable in Git history.

The existing surface-control concept IDs are researcher-assigned
metadata, not independent proof of semantic equivalence.

"Ready gripping" remains an ambiguous historical control.
Other proposed surface controls also require independent
meaning-preservation review before stronger causal comparisons.

Current interventions operate through serialized task text.
A separately learned reasoning-conditioning pathway remains
future implementation work.

Evidence:
notes/day13_block1_evidence_and_control_review.md
outputs/day13/01_quality_gate_correction_audit.txt
outputs/day12/08_final_paper_quality_gate.txt


## September 28 — Revised Protocol Registry

A revised historical-condition registry passed structural validation
and independent negative-input testing.

Thirteen existing conditions were registered. Five are atomic
semantic interventions. Four lexical candidates remain provisional,
and "ready gripping" remains an ambiguous lexical probe.

Three atomic semantic edits contain 46 active tokens, versus 45
for the factual text. This token-length difference is retained as
an experimental qualification.

No lexical candidate has independently verified meaning
preservation. No coherent coupled intervention has independent
scene-validity approval.

The current evidence establishes protocol integrity, not improved
reasoning-action faithfulness.

Evidence:
notes/day13_block2_protocol_v2.md
outputs/day13/02_protocol_v2_historical_registry.json
outputs/day13/03_protocol_v2_independent_verification.txt


## September 28 — Initial Trainable Adapter Prototype

Implemented an independent five-field categorical reasoning
encoder and verified synthetic state-projection conditioning.

Two synthetic tests established baseline preservation,
finite gradients, trainability, conditional output variation,
and unchanged frozen stand-in model parameters.

The real pretrained checkpoint has not yet been integrated
with this prototype.

Supported claim:
A separately trainable reasoning-conditioning component has
been implemented and validated on synthetic tensors.

Not yet supported:
Successful full-checkpoint integration, improved causal
reasoning-action faithfulness, or robotics task performance.

Evidence:
notes/day13_block3_learned_adapter_prototype.md
outputs/day13/04_learned_adapter_synthetic_test.json
outputs/day13/05_independent_adapter_audit.json

## September 28 — Daily Scientific Consolidation

Supported: A separately trainable five-field categorical
adapter has passed two synthetic engineering tests.

Not supported: Successful full-checkpoint adapter integration,
real robotics training, improved causal reasoning-action
faithfulness, or improved benchmark task success.

The next evidence requirement is an exact-baseline-preserving
real-checkpoint integration test under a fixed archived
observation, unchanged instruction, and explicit fixed noise.

Evidence:
notes/day13_block4_research_consolidation.md
papers/paper1/adapter_methods_addendum_2026-09-28.md


## September 29 — Original-Instruction Real-Checkpoint Baseline

Supported claim:
An actual pretrained SmolVLA first-action baseline was generated
under an archived observation, original instruction, and explicit
fixed noise. Two separately reset predictions were exactly equal.

Independent verification passed, including four negative tests.

Not supported:
Learned reasoning conditioning, adapter integration, improvement
over the historical compiled-prompt experiment, robotic task
success, or improved causal reasoning-action faithfulness.

This baseline must remain separate from the September 27
reasoning-compiled prompt-sensitivity measurements.

Evidence:
notes/day14_block1_original_instruction_baseline.md
outputs/day14/01_real_checkpoint_baseline.json
outputs/day14/02_real_checkpoint_baseline_verification.txt


## September 29 — Real-Checkpoint Zero-Adapter Integration

Supported claim:
A zero-initialized, separately specified reasoning adapter
was attached to the actual pretrained SmolVLA state-conditioning
pathway. Its prediction exactly preserved the previously
verified original-instruction baseline.

The hook was invoked once during the conditioned forward pass.
The original prediction was restored after removing the hook.

Nine integration acceptance checks passed, followed by five
independent negative/rejection tests.

Not yet supported:
Nonzero reasoning-dependent prediction sensitivity, adapter
training on real demonstrations, improved causal reasoning-action
faithfulness, or improved robotics task performance.

Evidence:
notes/day14_block2_zero_adapter_integration.md
outputs/day14/03_zero_adapter_real_integration.json
outputs/day14/04_zero_adapter_integration_verification.txt


## September 29 — Real-Checkpoint Conditioning Sensitivity

Supported claim:
A deterministic, separately supplied nonzero reasoning
adapter altered actual pretrained SmolVLA first-action
predictions under fixed archived inputs.

Changing only the e_t categorical ID while retaining the
same adapter parameters also changed the prediction.

The experiment retained exact fixed-probe reproducibility
and baseline restoration.

An independent verifier recomputed the reported sensitivity
metrics and passed seven invalid-report rejection tests.

Not supported:
The categorical ID change has independently validated
semantic meaning; the adapter has learned from real
demonstrations; causal reasoning-action faithfulness has
improved; robotic task success or generalization has improved.

Scope:
One archived observation, one noise tensor, six inference
conditions, and first-action predictions only.

Evidence:
notes/day14_block3_fixed_probe_sensitivity.md
outputs/day14/05_fixed_probe_adapter_preflight.json
outputs/day14/06_real_fixed_probe_inference.json
outputs/day14/07_real_fixed_probe_verification.txt

## September 29 — Consolidated Real-Checkpoint Evidence

Supported claim:
The original-instruction pretrained baseline is repeatable;
zero-adapter integration preserves the first action exactly;
and a fixed untrained nonzero adapter produces measurable
action sensitivity under an isolated categorical-ID change.

The consolidated audit independently rechecked source hashes
and saved action metrics across the September 29 experiments.

Scope:
Eleven real-checkpoint first-action predictions; one archived
observation; one fixed noise array; no adapter training; no
simulator execution.

Not supported:
Independently validated semantics of synthetic reasoning IDs,
learned causal reasoning-action faithfulness, improved robotic
task success, or generalization.

Evidence:
papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md
reports/midterm/2026-10-01_evidence_snapshot.md
outputs/day14/08_crossblock_evidence_audit.json

## September 30 — Paper 1 Manuscript Architecture and Evidence Map

**Evidence status:** Preliminary manuscript architecture and
source-to-claim mapping; not a submitted publication.

The seven mapped claims cover fixed-noise controls, historical
three-seed prompt diagnostics, separate short-horizon simulator
feasibility, synthetic adapter implementation, original-instruction
real-checkpoint baseline, zero-adapter identity preservation,
and fixed untrained probe sensitivity.

Source files and their SHA-256 fingerprints are recorded in:

`outputs/day15/01_manuscript_evidence_map.json`

The independent verification record is:

`outputs/day15/02_manuscript_map_verification.txt`

Scientific boundaries: historical prompt interventions and
separate adapter inputs are different experimental interfaces;
the fixed probe is untrained and uses synthetic identifiers;
short-horizon simulator execution does not establish full-task
benchmark success or improved reasoning-action faithfulness.

The relationship between the historical gripper-intention
intervention and the five-field representation must be documented
explicitly in the methodology draft.

## September 30 — Verified Paper 1 Methodology Draft

**Status:** Preliminary, independently verified methodology draft;
not a submitted publication or demonstrated trained-model improvement.

Evidence:

- `papers/paper1/methodology_draft_2026-09-30.md`
- `outputs/day15/04_methodology_source_manifest.json`
- `outputs/day15/05_methodology_verification.txt`

The methodology preserves the distinction between historical
reasoning-compiled prompt diagnostics and separately supplied
adapter-conditioning experiments.

The historical `gripper_intention_change` condition edits `u_t`;
it is not a sixth reasoning field.

The adapter's technical integration, zero-output identity, and
frozen nonzero categorical-input sensitivity are supported by
archived real-checkpoint experiments.

The fixed probe remains untrained and its categorical IDs are
not independently semantically validated. No improvement in
causal reasoning-action faithfulness, generalization, or full
benchmark task success is claimed.

The methodology manifest records the 17 supporting source-file
fingerprints at the Block 2 writing checkpoint. The earlier
Block 1 evidence-map fingerprint remains a historical snapshot.

## September 30 — Independently Verified Paper 1 Results

**Status:** Descriptive preliminary results; independently
reconstructed from archived evidence. Not a submitted publication
or a trained-adapter performance demonstration.

Primary manuscript:
`papers/paper1/results_discussion_draft_2026-09-30.md`

Numerical evidence:
`outputs/day15/07_results_recomputed_metrics.json`

Source fingerprint manifest:
`outputs/day15/07_results_source_manifest.json`

Independent verification:
`outputs/day15/08_results_verification.txt`

Historical evidence: 165 first-action comparisons from
15 paired state/seed groups. The combined semantic-minus-surface
mean is +0.0041855138; its ordering changes across seeds.

The expected-state comparison is -0.0126433839 using all
three lexical controls and +0.0053330208 after excluding
'ready gripping'. This is a control-selection sensitivity
result, not proof of independently validated paraphrases.

Separate frozen-adapter technical evidence supports exact
zero-output baseline preservation and measured first-action
sensitivity to a synthetic categorical input change.

No supervised adapter learning, semantic causal faithfulness,
held-out generalization, or benchmark success has been
demonstrated by those tests.

Earlier 25 simulator actions remain separate feasibility evidence.

The Block 3 source manifest fingerprints twelve fixed research
sources. Earlier checkpoint manifests are preserved unchanged.

## September 30 — Integrated Preliminary Manuscript

**Status:** Independently reviewed integrated preliminary
manuscript, not a submitted publication or demonstrated
trained-adapter performance improvement.

Integrated document:
`papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`

Evidence and provenance:
`outputs/day15/10_consolidation_manifest.json`

Independent cross-section review:
`outputs/day15/11_integrated_manuscript_review.txt`

Both previously verified manuscript sections were embedded
completely. The consolidation review passed eight source-file
fingerprints, the earlier 17-source and 12-source manifests,
165 historical comparisons, 15 lexical-control pairs, four
real-checkpoint action measurements, and 14 negative tests.

The historical task-text diagnostics and original-instruction
adapter tests remain distinct. Previous short-horizon simulator
evidence is reported separately.

A trained reasoning-conditioned policy has not yet been
demonstrated to improve causal faithfulness, generalization,
or full-task benchmark performance.

The October 1 midterm snapshot has a dated September 30
preparation addendum; no review or submission outcome
is asserted.

## Day 16 Block 1 — October 1 Catch-up Midterm Evidence

**Scheduled:** October 1, 2026.

**Performed:** October 2, 2026.

**Claim:** UESTC midterm preparation has an independently
verified audit of the completed research and its limitations.

**Evidence:**
`reports/midterm/2026-10-01_catchup_evidence_audit.md`

**Machine-readable audit:**
`outputs/day16/01_midterm_evidence_audit.json`

**Independent verification:**
`outputs/day16/02_midterm_evidence_verification.txt`

**Supported scope:** 165 historical first-action comparison
records (15 paired state/seed groups), control-selection
sensitivity, technical frozen-adapter conditioning evidence,
four checkpoint sensitivity measurements, and 21/21
negative/rejection tests.

**Limitations:** No trained-adapter improvement, held-out
generalization, validated synthetic reasoning semantics,
or benchmark task-success improvement established.

**Administrative boundary:** No proposal-approval date,
credit approval, evaluator decision, signature, meeting
completion, or official submission inferred from the
research evidence.

**Original form:** Preserved locally; not committed.

## Day 16 Block 2 — Midterm Research Narrative

**Scheduled date:** October 1, 2026.

**Actual research preparation:** October 2, 2026.

**Claim:** A source-grounded student-authored UESTC
midterm research narrative has been drafted and independently
verified, but is not an approved or submitted form.

**Evidence draft:**
`reports/midterm/2026-10-01_catchup_research_sections.md`

**Source manifest:**
`outputs/day16/04_midterm_sections_manifest.json`

**Independent review:**
`outputs/day16/05_midterm_sections_verification.txt`

**Verified scope:** Research-progress descriptions, historical
first-action diagnostics, lexical-control sensitivity,
untrained conditioning-pathway evidence, technical limitations,
and planned training/evaluation methodology.

**Integrity:** Six source fingerprints and 20/20 deliberate
negative tests passed.

**Limitations:** No trained-adapter causal-faithfulness
improvement, held-out generalization, or benchmark
task-success improvement established.

**Publication and administration:** No qualifying publication,
supervisor approval, completed committee evaluation,
or official university submission verified.

**Original university form:** Preserved locally, unchanged,
and excluded from ordinary Git staging.

## Day 16 Block 3 — Adapter Training Protocol

**Scheduled research date:** October 1, 2026.

**Actual preparation:** October 2, 2026.

**Claim:** A reproducible adapter-training and evaluation
protocol has been developed and independently checked.

**Protocol:**
`notes/day16_block3_adapter_training_protocol.md`

**Manifest:**
`outputs/day16/07_adapter_training_protocol_manifest.json`

**Independent verification:**
`outputs/day16/08_adapter_training_protocol_verification.txt`

**Implementation foundation:** Existing learned adapter,
fixed probe, toy-training test, and real-checkpoint
baseline/identity/sensitivity records.

**Experimental denominator:** Two baseline, three
zero-adapter, and six fixed-probe historical inferences.

**Integrity:** Thirteen source fingerprints verified
and 29/29 deliberate negative tests passed.

**Readiness:** Seven unverified gates covering
field semantics, annotations, splits, native loss,
parameter isolation, controls, and compute.

**Unsupported conclusions:** Real pretrained-policy
adapter training completed; improved learned causal
faithfulness; held-out generalization; improved
closed-loop task success.

**New research execution:** Zero model inferences,
zero adapter-training steps, and zero simulator actions.

**Administrative boundary:** This protocol is separate
from the original university midterm form and does
not imply university review or approval.

## Day 16 Block 4 — Independent Closure Reconciliation

**Scheduled research date:** October 1, 2026.

**Actual catch-up execution:** October 2, 2026.

**Claim:** The October 1 catch-up's four research
blocks have been reconciled through a source-grounded
closure audit and an independent review.

**Closure report:**
`reports/midterm/2026-10-01_catchup_closure_evidence_review.md`

**Closure provenance:**
`outputs/day16/10_catchup_closure_manifest.json`

**Independent review:**
`outputs/day16/11_catchup_closure_verification.txt`

**Verified historical evidence:** 165 first-action
comparison records in 15 paired groups; eleven
archived model inferences across baseline (2),
zero-adapter (3), and untrained fixed-probe (6)
experiments.

**Integrity checks:** Eighteen closure-source
fingerprints and 41/41 Block 4 negative tests
passed, with 70 previous tests confirmed.

**Interpretation boundary:** First-action sensitivity
is not proof of learned causal faithfulness or
successful robotic task execution.

**Training status:** Seven readiness gates remain
unverified; no new training or simulator execution.

**Administrative boundary:** No publication,
supervisor review, university approval, or official
midterm submission has been verified.

**Chronology:** Scheduled October 1 work was
prepared and reviewed October 2.

## Day 17 Block 1 — Verified Annotation Contract

**Scheduled research date:** October 2, 2026.

**Actual work date:** October 5, 2026.

**Claim:** A proposed five-field reasoning
annotation contract was implemented and passed
structural, standards-level, and research-integrity
verification.

**Schema:**
`schemas/reasoning/day17_annotation_v1.schema.json`

**Guidelines:**
`notes/day17_block1_annotation_guidelines.md`

**Manifest:**
`outputs/day17/01_annotation_contract_manifest.json`

**Independent verification:**
`outputs/day17/02_annotation_contract_verification.txt`

**Evidence:** Five valid synthetic examples,
53/53 rejected negative cases, and 6/6 matching
research-source fingerprints.

**Interpretation:** These results verify the
annotation format and selected consistency rules,
not actual reasoning correctness for LIBERO.

**Outstanding:** Expert-reviewed field semantics,
real grounded annotations, agreement studies,
trajectory-safe splits, and pretrained-model
training integration.

**Readiness:** All seven gates remain unverified.

**Experimental execution:** No additional model
inferences, training steps, or simulator actions.

## Day 17 Block 2 — Independently Verified LIBERO Feasibility

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Supported claim:** Five archived LIBERO-Spatial
initial states and static task assets were examined
to assess annotation feasibility.

**Evidence sources:**
`outputs/day17/04_libero_feasibility_audit.json`

**Supervisor-facing report:**
`reports/datasets/day17_libero_annotation_feasibility.md`

**Independent verification:**
`outputs/day17/05_libero_feasibility_verification.txt`

**Results:** 9/9 source fingerprints, five inspected
observation archives, ten BDDL task files, twenty
initialization files, and 45/45 rejected negative
test cases.

**Limitations:** The inspected demonstration
directory contained zero files. The audit did not
establish any verified expert trajectory dataset,
real semantic annotation, or episode-safe split.

**Fields:** The five proposed fields
`q, e, rho, u, g` remain subject to semantic
and provenance review.

**Readiness:** All seven gates remain unverified.

**Execution:** No new pretrained inference,
adapter training, or simulator actions.

## Day 17 Block 3 — Verified Synthetic Grouped Splitting

**Scheduled research date:** October 2, 2026.

**Actual execution:** October 5, 2026.

**Supported claim:** A synthetic, provenance-aware
trajectory-grouping procedure was independently
reconstructed and tested.

**Fixture:** `examples/day17/synthetic_episode_groups_v1.json`

**Protocol:** `notes/day17_block3_trajectory_split_protocol.md`

**Manifest:** `outputs/day17/07_split_design_manifest.json`

**Independent verification:** `outputs/day17/08_split_design_verification.txt`

**Results:** 66 synthetic timestep records,
22 artificial episodes, 16 transitive groups,
deterministic illustrative group allocation
of 11/2/3, row-order independence, and 53/53
rejected deliberate corruptions.

**Limitations:** No genuine LIBERO demonstration
dataset was split; no real annotations were
adjudicated; no actual episode-safe partitions
have been validated.

**Readiness:** G1–G7 remain unverified,
including G3.

**Execution:** Zero additional model inference,
adapter training steps, or simulator actions.

## Day 17 Block 4 — Independently Verified Research Closure

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Supported claim:** Day 17's annotation-contract,
LIBERO-feasibility and synthetic-splitting work was
consolidated into an independently checked research
closure.

**Supervisor-readable report:** `reports/daily/2026-10-02_closure_summary.md`

**Closure manifest:** `outputs/day17/10_day17_closure_manifest.json`

**Independent verification:** `outputs/day17/11_day17_closure_verification.txt`

**Evidence:** Twelve historical source fingerprints;
151/151 previous recorded negative-test rejections;
56/56 additional closure negative-test rejections;
207/207 cumulative Day 17 integrity checks.

**Interpretation:** Research methods, provenance
and documentation were checked. These are not
robot trials or evidence of improved policy results.

**Limitations:** No verified real expert episodes,
accepted real reasoning labels, validated
real-data splits, or task-success results.

**Readiness:** G1–G7 remain unverified.

**Experimental activity:** Zero additional model
inference, training steps or simulator actions.

**Original university form:** Unchanged.

## Day 18 Block 1 — Verified LIBERO Demonstration Source Audit

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 6–7, 2026.

**Evidence:** Local LIBERO checkout pinned at
`8f1084e3132a39270c3a13ebe37270a43ece2a01`;
official downloader identified; four suite identifiers verified;
13/13 independent negative tests rejected.

**Important limitation:** HDF5 format was not established.
No local expert demonstration files were verified.

**Readiness:** G1–G7 remain unverified.

**Experimental activity:** Zero downloads, installs, inference,
training, or simulator actions.

## Day 18 Block 2 — Verified Real LIBERO-Spatial Demonstrations

**Scheduled research date:** October 3, 2026.

**Evidence:** 10 pinned LIBERO-Spatial HDF5 files; 500
demonstration episodes; 62,250 aligned timesteps; 500/500
terminal reward=1 and done=1; consistent 7-D actions.

**Action interpretation:** OSC_POSE metadata is verified.
The final binary action component is the preserved non-pose
control channel consistent with gripper control. Its open/close
sign convention remains unresolved.

**Reasoning labels:** 0 accepted.

**Real episode-safe splits:** not yet verified.

**Readiness:** G1–G7 remain unverified.

**Model activity:** zero inference, training and simulator rollout.

## Day 18 Block 3 — Verified Real Transition Contract

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 7, 2026.

**Starting checkpoint:** `d6c7e5f`.

**Verified evidence:** 500 real LIBERO-Spatial demonstration
episodes, 62,250 timesteps and 61,750 valid within-episode
one-step transitions.

**Transition unit:**

`observation_t -> expert_action_t -> observation_(t+1)`

with no cross-episode transitions.

**Reasoning representation:** exactly `(q,e,rho,u,g)`.

`u` includes gripper intention; no sixth gripper field is allowed.

**Future-state constraint:** `observation_(t+1)` may supervise or
evaluate `g` offline but must not be exposed as current-time
policy input.

**Action contract:** 7-D actions; indices 0–5 are associated with
OSC pose control and index 6 is the preserved final control
channel consistent with gripper control.

The `-1/+1` open/close sign convention remains unresolved.

**Accepted real reasoning annotations:** 0.

**Real episode-safe split:** not yet created or verified.

**Independent integrity verification:** 10/10 negative tests
correctly rejected.

**Readiness:** G1–G7 remain unverified.

**Model activity:** zero inference, adapter training and simulator
rollout.

## Day 18 Block 4 — Readiness Assessment and Closure

**Scheduled research date:** October 3, 2026.

**Actual catch-up execution:** October 7, 2026.

**Verified cumulative Day 18 evidence:** 10 LIBERO-Spatial HDF5
files, 500 real demonstration episodes, 62,250 timesteps and
61,750 valid within-episode transitions.

**Reasoning contract:** exactly `(q,e,rho,u,g)`.

**Accepted real reasoning annotations:** 0.

**Verified real episode-safe split:** no.

**Gripper semantics:** final action channel is consistent with
gripper control; the `-1/+1` open/close sign mapping remains
unverified.

**Independent Block 4 integrity verification:** 12/12 attempted
invalid promotions or contract violations were rejected.

**Readiness result:** G1–G7 remain UNVERIFIED.

**Training readiness:** FALSE.

**Model activity:** zero inference, adapter training and simulator
rollout.

**Day 18:** CLOSED without promoting unsupported claims.

## Day 19 - Five-Field Semantic Protocol and G1 Verification

**Scheduled research date:** October 4, 2026.

**Actual catch-up closure:** October 10, 2026.

**Evidence basis:** real LIBERO-Spatial trajectory contract from Day 18,
30 verified real transition evidence packets across all 10 spatial tasks,
120 source-matched RGB images, and visual protocol review across eight
semantic/integrity dimensions.

**Reasoning schema:** exactly `(q,e,rho,u,g)`.

`u` includes gripper intention. No sixth reasoning field is allowed.

**G1 decision:** VERIFIED.

The verified scope is field semantics only: q, e, rho, u, and g have
distinct, operational, evidence-grounded definitions usable for real
annotation work.

**Ground truth:** 0 accepted real five-field reasoning annotations.

**G2-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Outstanding action-semantic limitation:** action[6] is consistent with
the gripper-control channel, but its `-1/+1` open/close sign convention
remains unresolved.

**Future-state safeguard:** observation_(t+1) may be used for offline
review of g but must not be exposed as current-time policy input.

**Experimental activity:** zero model inference, adapter training, and
simulator rollout.

## Day 20 - First Accepted Real Five-Field Annotations and G2 Verification

**Scheduled research date:** October 5, 2026.

**Actual catch-up closure:** October 13, 2026.

**Evidence basis:** 10 selected real LIBERO-Spatial transitions spanning
10 tasks, protocol-compliant five-field candidate annotations, bounded
same-episode evidence review, 10/10 review passes, and explicit researcher
approval of all 10 annotations.

**Reasoning schema:** exactly `(q,e,rho,u,g)`.

**Accepted real annotations:** 10.

The accepted scope is limited to the selected Day 20 pilot transitions;
no dataset-wide annotation claim is made.

**G1 Field Semantics:** VERIFIED.

**G2 Ground-Truth Annotations:** VERIFIED.

**G3-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Uncertainty integrity:** the ambiguous task04 record retains uncertainty,
and all gripper intentions remain uncertain because the action[6] -1/+1
open/close sign convention remains unresolved.

**Future-state safeguard:** observation_(t+1) was used only for offline
consistency review and must not be exposed as current-time policy input.

**Experimental activity:** zero model inference, adapter training, and
simulator rollout.

## Day 21 - Leakage-Safe Episode Splits and G3 Verification

**Scheduled research date:** October 6, 2026.

**Actual catch-up closure:** October 14, 2026.

**Evidence basis:** complete reconstruction of 500 real LIBERO-Spatial
episodes and 61,750 valid within-episode transitions; deterministic
episode-level SHA256 split; independent source reconstruction;
exhaustive episode/transition overlap checks; and 12/12 rejected
leakage/integrity corruption tests.

**Split unit:** complete demonstration episode.

**Episode split:** 400 train / 50 validation / 50 test.

**Transition split:** 49,510 train / 6,167 validation / 6,073 test.

**Leakage:** zero episode overlap and zero transition overlap.

**Accepted annotation inheritance:** 8 train / 1 validation / 1 test,
with no annotation-specific episode reassignment.

**G1 Field Semantics:** VERIFIED.

**G2 Ground-Truth Annotations:** VERIFIED.

**G3 Leakage-Safe Splits:** VERIFIED.

**G4-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Experimental activity:** zero model inference, adapter training, and
simulator rollout.
