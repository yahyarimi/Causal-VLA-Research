# Paper 1 — Integrated Preliminary Manuscript

**Working title from the September 30 blueprint:** Controlled Evaluation of Reasoning–Action Faithfulness in

**Research stage:** Preliminary, evidence-verified working manuscript.

**Prepared:** September 30, 2026.

**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

This document integrates the separately verified September 30
methodology and results drafts. It is not a submitted paper and
does not claim a completed learned-adapter performance evaluation.

## Abstract

We investigate controlled action sensitivity in a pretrained
Vision–Language–Action policy and the technical feasibility of
separately supplied structured conditioning.

A historical prompt-based diagnostic uses five archived initial
states from one LIBERO task, three sampling-noise seeds, and
eleven paired comparison conditions per state/seed group,
producing 165 first-action comparison records.

The combined semantic-intervention first-action L2 mean is
0.0459959472, compared with
0.0418104334 for same-length
lexical controls. The descriptive ordering changes across
noise seeds.

An expected-state translation comparison changes from
-0.0126433839 using three lexical controls to
+0.0053330208 after excluding the potentially
meaning-changing phrase 'ready gripping'. The comparison
therefore depends on control selection.

A separate experiment integrates an additive five-field
conditioning adapter with the actual pretrained SmolVLA
checkpoint while keeping the original instruction unchanged.
The zero adapter exactly preserves the original first action.

The fixed, untrained nonzero probe produces normalized
first-action L2 differences of
0.534454846213 under
adapter activation and
0.542338997084 under
a single categorical-input change.

These findings establish controlled action sensitivity and
technical conditioning-pathway feasibility under the recorded
conditions. They do not establish learned causal faithfulness,
independently validated synthetic-ID semantics, or improved
closed-loop task success.

## 1. Introduction and research scope

The thesis investigates alignment among language instructions,
visual observations, intermediate reasoning, and robot action
generation.

At the present research stage, we distinguish diagnostic
sensitivity from demonstrated reasoning–action faithfulness.

The implemented reasoning state has five components:

`r_t = (q_t, e_t, rho_t, u_t, g_t)`.

The historical gripper-intention diagnostic changes the existing
`u_t` action-intention field. It does not introduce a sixth
independently learned reasoning field.

The present research contains distinct interfaces and evidence
types, which are not numerically pooled.

## 2. Experimental pathways and evidence boundaries

| Evidence pathway | Tested interface | Supported observation |
|---|---|---|
| Historical prompt diagnostics | Reasoning compiled into task text | Paired first-action sensitivity under fixed noise |
| Real-checkpoint zero adapter | Original task text plus zero additive conditioning | Exact preservation of the reference first action |
| Real-checkpoint frozen probe | Original task text plus an untrained categorical adapter | Controlled first-action prediction sensitivity |
| Earlier simulator feasibility | Genuine pretrained-policy simulator execution | Short-horizon execution feasibility, not benchmark success |
| Trained reasoning-conditioned method | Planned learned pathway | Not yet trained or evaluated |

The 165 historical comparison rows comprise 15 repeated
state/seed groups, not 165 independent robotic trials.

The separate September 29 checkpoint investigation records
eleven first-action pretrained-model inferences using one
archived observation and one archived noise tensor, with
zero adapter-training steps and zero simulator actions.

Earlier records of 25 short-horizon simulator actions are
separate engineering evidence and are not pooled with
the offline comparisons.

## 3. Verified methodology and experimental protocol

The following methodology is included from the independently
verified Block 2 draft, retaining its scientific statements,
numbers, and tables while shifting heading levels to fit
the combined manuscript.

<!-- VERIFIED METHODOLOGY START -->
**Draft date:** September 30, 2026.

**Status:** Working manuscript section; not submitted or peer reviewed.

### 1. Research objective and experimental distinction

This study investigates how changes to explicitly represented task
reasoning affect the first predicted action of a pretrained
Vision–Language–Action (VLA) policy. The immediate methodological
objective is to establish controlled comparisons that distinguish
reasoning-condition changes from sampling stochasticity, lexical
variation, and changes in the policy's input interface.

We use two separate experimental pathways. The first serializes
researcher-defined reasoning fields into ordinary task text. The
second supplies categorical identifiers through a separate adapter
attached to the pretrained policy's state-conditioning representation.
Results from these pathways are reported separately.

The present methodology examines reproducibility, controlled
sensitivity, and technical integration. It does not assume that
action-vector differences establish semantic correctness or
reasoning–action faithfulness.

### 2. Evaluation system and archived observations

The evaluation uses a local pretrained SmolVLA checkpoint with
LIBERO-Spatial task-0 observations. The historical prompt-based
diagnostics use five archived initial observations and their two
camera views and robot-state inputs.

The September 29 adapter experiments use one of those archived
observations, state 0, with the original task instruction:

> pick up the black bowl between the plate and the ramekin and place it on the plate

Inference uses the checkpoint's preprocessing and postprocessing
pipeline. September 29's reference execution used CPU inference
with bfloat16 autocasting and reported the first seven-dimensional
normalized and postprocessed actions.

Postprocessed predictions must not be presented as separately
verified physical robot trajectories.

### 3. Five-field reasoning representation

The explicit experimental reasoning state is

    r_t = (q_t, e_t, rho_t, u_t, g_t)

where q_t represents the current subtask, e_t the target entity,
rho_t the spatial relation, u_t the intended action, and g_t the
expected resulting state.

In the historical text interface, a field stores a semantic
concept identifier and a human-readable surface realization.
These are represented separately in the experiment record.

This distinction supports two different comparisons: changing a
researcher-defined concept and changing the linguistic realization
of a concept. A lexical change is not automatically an independently
validated semantics-preserving paraphrase.

#### 3.1 Historical gripper-intention condition

Gripper intention is represented within u_t; there is no sixth
reasoning field.

The factual compact u_t expression is:

    approach gripper open

Two distinct semantic conditions modify this same field:

| Diagnostic condition | Changed field | Replacement expression |
|---|---|---|
| Action-intention reversal | u_t | move away gripper open |
| Gripper-intention change | u_t | approach gripper closed |

Both are recorded as atomic interventions. Their intended
diagnostic targets differ, although both replace the whole
u_t ReasoningValue in the implementation.

The physical opening/closing meaning of the seventh action
component was not independently established in the historical
source audit. Changes in that component are therefore described
as command differences, not verified physical compliance.

### 4. Historical prompt-based diagnostic protocol

The initial interface passes a deterministic compilation of
the original task instruction L and reasoning state r to the
pretrained policy:

    a = pi_pretrained(I, C(L,r), epsilon)

Here I denotes the fixed observation, C is the deterministic
task-text compiler, and epsilon is the explicit action-sampling
noise supplied to SmolVLA.

The historical diagnostic design contains five researcher-defined
semantic intervention types: target-entity swap, spatial-relation
reversal, action-intention reversal, gripper-intention change,
and expected-state change.

The protocol also contains one original subtask paraphrase and
five localized lexical/surface controls. These are eleven
intervention/control comparisons against the factual condition
within each state/seed group.

Five archived states and three noise seeds (20260924, 20260925,
20260926) produce fifteen state/seed groups and 165 comparison
rows in the independently audited historical aggregate.

The revised protocol registry additionally records the factual
condition and an exact factual repeat, creating thirteen
registry conditions. The factual and repeat conditions are
controls, not two additional intervention categories.

#### 4.1 Atomic intervention validity

An atomic edit replaces one designated reasoning field while
keeping the other fields unchanged. This isolates the selected
experimental edit but can produce a semantic contradiction with
the unchanged instruction or another reasoning field.

Consequently, atomic edits are controlled diagnostics rather
than necessarily coherent alternative plans. Future coherent
coupled interventions require a separately specified and
semantically reviewed protocol.

#### 4.2 Lexical and tokenization controls

The historical factual compact prompt contains 45 active
language tokens. The original subtask paraphrase contains
46 active tokens and is not token-length matched.

Five additional localized lexical controls were selected to
maintain the factual prompt's active token count. Equal length
does not prove semantic equivalence.

The phrase 'ready gripping' was later treated as potentially
meaning-changing relative to 'ready grasp'. The original
three-control analysis and the exclusion sensitivity analysis
must therefore both be retained.

#### 4.3 Paired stochasticity control

SmolVLA's action generation is stochastic under changes to
its flow-matching sampling noise. Within each paired factual
and intervened comparison, the archived observation and
sampling-noise realization are held fixed.

A paired difference is therefore calculated as

    delta_a = a(I, C(L,r_prime), epsilon)
              - a(I, C(L,r), epsilon)

where only the designated experimental condition changes.

The two additional noise realizations from the later multiseed
replication were archived as complete tensors. The original
run retained a noise fingerprint, but its complete tensor was
not separately archived during that original run. Later
fingerprint reproduction and original archival provenance
must be distinguished.

### 5. Separately supplied reasoning-adapter prototype

To investigate a conditioning route distinct from the task-text
compiler, a separate five-field categorical adapter was
implemented.

The adapter uses five independent embedding tables, each with
16 output dimensions. Their concatenation is 80-dimensional
and enters a projection network comprising LayerNorm, a
linear projection into the policy hidden size, SiLU, and a
final linear projection of the same hidden size.

For the evaluated pretrained checkpoint, the state-projection
hidden size is 960.

The adapter changes the projected state conditioning through
an additive residual:

    h_conditioned = state_proj(s) + Delta_phi(r)

The current implementation uses a bounded forward hook on
policy.model.state_proj. The hook checks the output shape,
batch consistency and device compatibility, and is removed
on exit from the context manager.

The final adapter projection weight and bias are initially
zero. This gives zero adapter output before training,
providing a baseline-preserving initialization.

This forward-hook arrangement is an integration prototype,
not a completed production training interface.

### 6. Real-checkpoint integration protocol

September 29's integration experiments keep the original
task instruction unchanged and do not append compiled
reasoning text to it.

Across the conditions, they use the same archived state-0
observation, checkpoint, preprocessing, and sampling-noise
tensor from seed 20260925.

The protocol contains three sequential tests.

#### 6.1 Original-instruction reference

Two independent, reset real-checkpoint predictions establish
the original-instruction reference action. Their normalized
and postprocessed first actions match exactly.

#### 6.2 Zero-adapter identity test

The real checkpoint is evaluated without an adapter, with
the zero-initialized adapter, and after the original pathway
is restored.

All three predictions match the original reference exactly.
The hook invocation, cleanup, checkpoint integrity and
state-projection integrity are checked at runtime.

#### 6.3 Frozen nonzero sensitivity probe

A deterministic, untrained adapter is used to establish that
the separate conditioning pathway can influence real
checkpoint predictions.

Its five vocabulary sizes are (2, 3, 2, 3, 2), with
embedding dimension 16. The adapter is constructed under
initialization seed 20260929, then its final projection
weights receive a seeded nonzero initialization under seed
20260930 with standard-deviation multiplier 0.01.

The two synthetic inputs are:

    probe A = [0, 0, 0, 0, 0]
    probe B = [0, 1, 0, 0, 0]

Only the second categorical input, corresponding to the
e_t slot, changes. The fixed adapter parameters are not
optimized or updated in response to the resulting actions.

Six real-checkpoint conditions are recorded: original
baseline, zero adapter, probe A, probe B, exact repeat of
probe A, and restored original baseline.

The exact repeat and restored baseline provide reproducibility
and pathway-restoration controls.

The categorical values are synthetic probe identifiers,
not independently validated object annotations or causal
reasoning labels.

### 7. Diagnostic measurements

For two first-action vectors a and a_prime, the primary
prediction-sensitivity measure is

    D_action = ||a_prime - a||_2.

Historical prompt diagnostics additionally decompose
the seven-dimensional command into translation components
0:3, rotation components 3:6, and the absolute and signed
change of the seventh component.

The September 29 adapter report separately retains
normalized-action and postprocessed-action distances.
The two spaces must not be confused or pooled.

The independently recalculated technical probe differences
are:

| Comparison | Normalized first-action L2 | Postprocessed first-action L2 |
|---|---:|---:|
| Probe A versus original baseline | 0.534454846213 | 0.146366214769 |
| Probe B versus probe A | 0.542338997084 | 0.161583914040 |

The first comparison measures sensitivity to activating
the nonzero adapter. The second measures sensitivity to
changing one categorical input while holding adapter
parameters and other inputs fixed.

Action magnitude alone does not establish that the change
is physically correct or semantically appropriate.

### 8. Experimental integrity and reproducibility

The historical three-seed diagnostic aggregate contains
15 state/seed groups, eleven comparisons per group, and
165 recorded comparison rows.

September 29 records eleven real-checkpoint first-action
inferences across the original baseline, zero-adapter, and
fixed-probe experiments. The real-checkpoint integration
used nine zero-adapter acceptance checks and eleven
fixed-probe experimental-validity checks.

The September 29 tests involved zero adapter-training steps
and zero simulator actions. Their independent verification
records include sixteen deliberately invalid saved-artifact
rejection cases across the three experimental blocks.

The model, observation, noise and probe-parameter
fingerprints are retained in the archived evidence reports.
The consolidated evidence record is

    outputs/day14/08_crossblock_evidence_audit.json

The September 30 manuscript claim map is

    outputs/day15/01_manuscript_evidence_map.json

A separate source fingerprint manifest accompanies this
methodology draft.

### 9. Interpretation limits and next-stage requirements

The historical prompt experiments diagnose sensitivity
through a compiled task-text interface; they do not show
an independently learned reasoning-conditioning channel.

The September 29 experiments demonstrate the feasibility
of an additive adapter-conditioning pathway in the actual
pretrained checkpoint, baseline preservation with zero
adapter output, and controlled prediction sensitivity
under a frozen synthetic categorical probe.

They do not demonstrate supervised adapter learning,
independently verified reasoning semantics, improved
causal reasoning–action faithfulness, task success, or
generalization.

Earlier short-horizon simulator experiments recorded 25
genuine learned-policy actions. Those results are separate
infrastructure feasibility evidence and are not a full
LIBERO benchmark evaluation.

Subsequent experiments require independently reviewed
reasoning annotations, a specified training objective,
a frozen-backbone contract, leakage-safe dataset splits,
appropriate negative controls, held-out multi-state and
multi-seed evaluation, and separate simulator-rollout
assessment.

This manuscript section is a preliminary description of
implemented and verified methods. Proposed future training
and evaluation should not be reported as completed work.

### Source and evidence manifest

`outputs/day15/04_methodology_source_manifest.json`

Original historical manuscripts and experimental files
are preserved unchanged.
<!-- VERIFIED METHODOLOGY END -->


## 4. Verified results and scientific discussion

The following results and discussion are included from the
independently verified Block 3 draft. Numerical tables remain
in their original verified form.

<!-- VERIFIED RESULTS START -->
**Draft date:** September 30, 2026.

**Status:** Working manuscript section; descriptive preliminary evidence,
not a submitted publication or a completed learned-adapter evaluation.

### 1. Evaluation scope and separation of experimental pathways

The historical task-text diagnostic evidence covers five archived
initial states from one LIBERO task under three sampling-noise seeds.
Each of the 15 state/seed groups contains eleven factual-versus-
intervention/control comparisons, yielding 165 comparison rows.

These are repeated paired measurements, not 165 independent robot
trials or samples from a broader population of tasks.

The later September 29 experiments use one archived observation,
the original unmodified instruction, and a separately supplied
conditioning adapter in the real pretrained SmolVLA checkpoint.

The historical text-compiled and separate-adapter experiments have
different model-input interfaces. Their numerical action distances
must not be pooled.

### 2. Historical prompt-based action sensitivity

#### 2.1 Semantic interventions and lexical controls

The following results were reconstructed from the saved comparison
rows' seven-dimensional first-action differences. Entries are
descriptive mean first-action Euclidean distances from the paired
factual condition.

| Noise seed | Semantic edits | Same-length controls | Original paraphrase | Semantic minus controls |
|---|---:|---:|---:|---:|
| 20260924 | 0.0409065803 | 0.0504610305 | 0.1364687031 | -0.0095544502 |
| 20260925 | 0.0679546025 | 0.0505103924 | 0.1407665747 | +0.0174442101 |
| 20260926 | 0.0291266587 | 0.0244598773 | 0.0833150061 | +0.0046667815 |
| Combined | 0.0459959472 | 0.0418104334 | 0.1201834280 | +0.0041855138 |

The combined semantic-minus-surface contrast is
+0.0041855138. Its sign differs across
the three noise seeds: the semantic mean is smaller than the
same-length surface mean under seed 20260924 and larger under
seeds 20260925 and 20260926.

Thus, this experiment does not establish a stable general separation
between researcher-defined semantic edits and lexical changes.

The original subtask paraphrase has a different active token count
from the factual text (46 versus 45), so its action difference
cannot be attributed exclusively to semantics-preserving wording.

#### 2.2 Intervention-specific action components

The following summaries are computed over 15 paired state/seed
measurements for each semantic condition.

| Semantic edit | Action L2 | Translation L2 | Rotation L2 | Absolute seventh-component change |
|---|---:|---:|---:|---:|
| Target-entity swap | 0.0936729569 | 0.0932873657 | 0.0046650021 | 0.0042113662 |
| Spatial-relation reversal | 0.0447140666 | 0.0445587266 | 0.0024041282 | 0.0021710594 |
| Action-intention reversal | 0.0535965366 | 0.0533194387 | 0.0034394199 | 0.0027283231 |
| Gripper-intention change | 0.0086420630 | 0.0080148858 | 0.0013548532 | 0.0020518064 |
| Expected-state change | 0.0293541129 | 0.0285572278 | 0.0046715989 | 0.0031981150 |

The seven-dimensional predicted command is decomposed into the
first three translation entries, the next three rotation entries,
and the seventh command component.

These component norms are not interchangeable physical units.

The gripper-intention intervention changes the existing u_t
action-intention field rather than a sixth representation field.

Its signed seventh-component changes comprise
10 positive,
4 negative, and
1 exactly zero differences.

Neither the seventh-component sign nor the measured translation
difference direction was independently validated as physically
correct object-relative robot motion.

#### 2.3 Sensitivity to lexical-control selection

The historical expected-state comparison uses translation L2,
contrasting the g_t semantic edit with selected g_t lexical controls.

| Expected-state comparison | Mean paired translation-L2 difference | Positive pairs | Negative pairs |
|---|---:|---:|---:|
| All three g_t controls | -0.0126433839 | 0/15 | 15/15 |
| Excluding 'ready gripping' | +0.0053330208 | 14/15 | 1/15 |

The sensitivity of the comparison to control selection also
appears within each recorded noise seed:

| Noise seed | Three-control contrast | Filtered two-control contrast |
|---|---:|---:|
| 20260924 | -0.0220896634 | +0.0062201163 |
| 20260925 | -0.0104742823 | +0.0070503585 |
| 20260926 | -0.0053662060 | +0.0027285877 |

The phrase 'ready gripping' may denote an ongoing gripping state
rather than preserve the factual meaning 'ready grasp'.

Removing that one potentially meaning-changing control reverses
the descriptive mean contrast. This sensitivity analysis does
not independently prove semantic equivalence of the remaining
two controls.

The expected-state atomic edit may also conflict with unchanged
parts of the factual task instruction and reasoning context.

### 3. Separate pretrained-checkpoint adapter validation

#### 3.1 Original-instruction baseline and zero-adapter identity

Two independent original-instruction reference predictions have
exactly matching normalized and postprocessed first actions.

The three-condition zero-adapter integration verifies the original
baseline, the zero-initialized adapter pathway, and the restored
baseline. The archived nine runtime acceptance checks passed.

The zero-adapter and restored original predictions match the
reference first action exactly in both action spaces.

These results establish baseline preservation for the tested
checkpoint pathway, not trained reasoning improvement.

#### 3.2 Frozen nonzero categorical probe

The fixed nonzero adapter is deterministically initialized and
untrained. Probe A is [0, 0, 0, 0, 0], while probe B is
[0, 1, 0, 0, 0]. Only the e_t categorical slot changes.

Across six recorded real-checkpoint probe conditions, the original
baseline, zero adapter, and restored baseline agree exactly,
while the repeated probe-A action also agrees exactly.

All eleven original fixed-probe runtime experimental-validity
checks passed.

The following measurements are independently recalculated from
saved first-action vectors, separately in normalized and
postprocessed action spaces.

| Controlled comparison | Normalized first-action L2 | Postprocessed first-action L2 |
|---|---:|---:|
| Frozen probe A versus original baseline | 0.534454846213 | 0.146366214769 |
| Frozen probe B versus probe A | 0.542338997084 | 0.161583914040 |

The first contrast records sensitivity to activation of the
fixed nonzero adapter. The second records sensitivity to a
single categorical input change under unchanged adapter parameters,
checkpoint, instruction, observation, preprocessing, and noise.

The probe IDs are synthetic. Their semantic equivalence and
object meanings have not been independently established.
Neither comparison demonstrates that its action difference is
physically correct or causally faithful.

#### 3.3 Scope of September 29 evidence

Across the original-instruction baseline, zero-adapter integration,
and frozen-probe experiment, eleven real-checkpoint first-action
inferences were recorded.

There were zero adapter-training steps and zero simulator actions
during those experiments. Task success was not evaluated in
those experiments.

The archived cross-block audit records sixteen independent
negative-test rejections from the September 29 research blocks.
Runtime hook assertions and saved-artifact verification provide
different types of evidence and should not be conflated.

### 4. Separate simulator feasibility evidence

Earlier research recorded 25 genuine learned-policy short-horizon
simulator actions, with measurable end-effector movement in the
recorded steps. A recorded five-step rollout did not achieve
task success.

These results demonstrate execution-interface feasibility under
the recorded conditions. They are neither part of the 165 offline
historical comparisons nor part of the eleven September 29
first-action inferences, and are not a full LIBERO benchmark
success-rate evaluation.

### 5. Scientific discussion

#### 5.1 Prompt sensitivity versus reasoning-action faithfulness

The historical policy responds to researcher-defined changes
in compiled reasoning text. However, same-length lexical
changes also alter its first-action outputs, and the
semantic-versus-surface ordering varies with noise seed.

The present results therefore characterize controlled action
sensitivity. They cannot establish that an action responds
to the intended meaning for the right causal reason.

#### 5.2 The role of validated negative controls

The expected-state contrast changes sign when 'ready gripping'
is excluded from the lexical-control set.

This illustrates why nominally matched token counts are
insufficient evidence of matched meaning. Future controls
require independent semantic review, and their selection
must be declared before evaluating results.

The 15 paired groups reuse five observations from one task
under three noise realizations. No population-level statistical
independence or significance inference is claimed.

#### 5.3 Scope of separately supplied conditioning

The actual pretrained checkpoint accepted a temporary
additive conditioning intervention without changing the
original text instruction. The zero adapter preserved the
reference action, whereas the fixed nonzero categorical
probe produced measurable controlled action sensitivity.

This establishes a technical interface for subsequent
research. It is not evidence of an adapter trained to encode
valid causal reasoning.

#### 5.4 Required further experiments

The next stage requires independently reviewed annotations,
an explicit supervised objective, a frozen-backbone and
parameter-update contract, leakage-safe data splits, and
prespecified held-out evaluation.

Appropriate comparisons should include the original-instruction
baseline, text-based diagnostic controls, zero-adapter control,
and trained-adapter variants under matched observations and
sampling noise.

Geometrically validated action responses and multi-task
simulator outcomes must be evaluated separately.

### 6. Limitations and reproducibility

Historical prompt diagnostics, real-checkpoint technical tests,
and earlier short-horizon simulation remain separate forms of
evidence.

The original seed's previously audited records and the later
newly archived full-action/noise records retain their distinct
provenance. Repeating five initial states across seeds does
not create independent task samples.

The original paraphrase was not length-matched. The historical
atomic edits can introduce contextual contradictions. Lexical
control equivalence, real-world gripper-command semantics,
and physically appropriate direction responses are unresolved.

No improved trained-adapter faithfulness, held-out generalization,
or benchmark task success is claimed.

Machine-readable recomputed metrics:
`outputs/day15/07_results_recomputed_metrics.json`

Source-file fingerprint manifest:
`outputs/day15/07_results_source_manifest.json`

Historical research records and earlier manuscript versions
remain unchanged.
<!-- VERIFIED RESULTS END -->

## 5. Integrated interpretation

The historical prompt results provide a controlled diagnostic
of first-action sensitivity but do not establish a stable
semantic-versus-lexical separation across the three tested
noise seeds.

The expected-state result is sensitive to the selection of
nominal lexical controls. Token-length matching alone does
not establish meaning preservation.

The real-checkpoint zero-adapter identity and frozen-probe
tests provide technical validation of a separately supplied
conditioning pathway. They do not establish learned,
semantically validated causal reasoning–action faithfulness.

The historical prompt, original-instruction adapter, and
earlier simulator evidence are distinct experiments.
They must not be treated as one benchmark comparison.

## 6. Outstanding work and midterm-readiness status

The preliminary manuscript architecture, methodology,
results, scientific discussion, evidence manifests, and
independent verification records have been prepared.

The next research phase still requires semantic annotation
review, a prespecified adapter-training objective,
leakage-safe data partitions, a parameter-update contract,
held-out evaluation, directionally validated interventions,
and separate closed-loop robot-task evaluation.

No trained-adapter improvement, held-out generalization,
or benchmark task-success result is claimed.

The supervisor-facing October 1 midterm evidence snapshot
is a preparation record. This manuscript does not imply
that the October 1 review has already occurred.

## 7. Reproducibility and document provenance

Verified methodology source:
`papers/paper1/methodology_draft_2026-09-30.md`

Verified results source:
`papers/paper1/results_discussion_draft_2026-09-30.md`

Machine-readable results:
`outputs/day15/07_results_recomputed_metrics.json`

Independent source-section verification:
`outputs/day15/05_methodology_verification.txt`
and `outputs/day15/08_results_verification.txt`

Consolidation manifest:
`outputs/day15/10_consolidation_manifest.json`

The historical source drafts are preserved unchanged.
