# Paper 1 — Methods and Preliminary Results

Working title:
Controlled Evaluation of Reasoning–Action Faithfulness in Stochastic
Vision–Language–Action Models for Robotic Manipulation

Draft date: September 27, 2026

Status: Preliminary research manuscript. Not a submitted paper.
The present experiments diagnose pretrained prompt-conditioned inference;
they do not evaluate a separately learned reasoning–action architecture.

## 1. Research Question

An action difference after changing an explicit reasoning statement does
not, by itself, establish that a vision–language–action (VLA) policy
faithfully follows that reasoning statement. Action generation can also
respond to stochastic sampling noise, lexical formulation, tokenization,
and contradictions between the original task instruction and the
intervened reasoning fields.

We investigate how individual researcher-defined reasoning-field
interventions affect a pretrained VLA policy's first predicted action
under controlled observations and paired action-sampling noise.

The current work establishes measurement and diagnostic controls.
It does not yet demonstrate improved reasoning–action faithfulness.

## 2. Model Interface and Reasoning Representation

The target reasoning representation is

    r_t = (q_t, e_t, rho_t, u_t, g_t),

where q_t denotes the current subtask, e_t the target entity, rho_t
the relevant spatial relation, u_t the intended action, and g_t the
expected resulting state.

For the current diagnostic experiment, these fields are stored
separately in the experiment code and compiled into task text using
a deterministic compact prompt compiler C.

The actual experimental interface is

    a = pi_pretrained(I, C(L, r), epsilon),

where I denotes the archived visual and robot-state observation,
L the original task instruction, and epsilon the flow-matching
action-sampling noise.

Importantly, pretrained SmolVLA has not acquired a separately trained
or architecturally independent reasoning input in this experiment.

The longer-term target interface is

    a = pi_learned(I, L, r, epsilon).

The learned interface and its training objective remain future work.

## 3. Evaluation System

The diagnostic data consist of five archived initial observations of
LIBERO-Spatial task 0. Each observation includes the two camera views
and corresponding robot-state information supplied to the policy.

The experiments use genuine pretrained SmolVLA inference and the
checkpoint-loaded preprocessing and postprocessing pipeline.

Runtime inspection verified that the policy postprocessor contains
DeviceProcessorStep followed by UnnormalizerProcessorStep. The LIBERO
environment postprocessor is empty.

The resulting archived seven-dimensional actions are unnormalized
policy predictions. They must not be confused with independently
validated physical robot responses.

The pinned LIBERO environment is configured for relative control.
The underlying physical gripper opening/closing sign convention was
not established by the current source audit.

## 4. Experimental Protocol

### 4.1 Baseline stochasticity and reproducibility

An earlier five-state experiment established exact repeated first
actions in 5/5 tested states when the observation and explicit
sampling-noise tensor were identical.

For that experiment, mean alternate-noise action L2 was
0.2244174957, whereas mean fixed-noise cross-state action L2 was
0.1155330740 across ten state pairs.

These are descriptive findings from the particular evaluated
checkpoint, task, states, and noise tensors; they are not general
statements about all stochastic VLA models.

The evidence motivates explicit fixed-noise pairing for subsequent
reasoning-field comparisons.

### 4.2 Atomic text-field interventions

The original task instruction is retained and the compact serialized
reasoning text is edited one designated field at a time.

Five semantic intervention conditions are analyzed:

- target-entity swap;
- spatial-relation reversal;
- action-intention reversal;
- gripper-intention change;
- expected-state change.

An original subtask paraphrase and five localized, same-token-length
surface controls provide additional diagnostic comparisons.

Atomic editing isolates a text field but can create semantic
contradictions with the unchanged base instruction or other fields.
Accordingly, these are prompt interventions, not isolated
interventions on a learned internal causal variable.

### 4.3 Tokenization and lexical controls

The compact factual prompt contains 45 active tokens under the
evaluated language preprocessing. The original paraphrase uses
46 active tokens and is therefore not token-length matched.

Five additional localized lexical controls were selected to maintain
the factual prompt's active token count. Equal length does not
establish semantic equivalence.

The candidate "ready gripping" was subsequently identified as
potentially meaning-changing relative to "ready grasp". Both
the original three-control analysis and an exclusion sensitivity
analysis are retained.

### 4.4 Paired-noise and multi-seed replication

Within each state/seed group, the factual and intervened prompt
conditions use the same archived observation and the same explicit
sampling-noise realization.

Three sampling-noise seeds are analyzed:

    20260924, 20260925, 20260926.

There are five archived states for each seed, giving 15 state/seed
groups. Eleven intervention/control comparisons per group produce
165 comparison rows.

The two additional seeds contribute 130 genuine new inference
records, 110 independently recomputed comparisons, and 10/10
exact factual repeats.

Complete noise tensors were archived for the two additional seeds.
The original seed has a recorded noise fingerprint, but its earlier
complete tensor was not archived; this distinction is retained as
an evidence-provenance limitation.

## 5. Diagnostic Measures

For a factual first action a and an intervened first action a':

    D_action = ||a' - a||_2

    D_translation = ||a'_[0:3] - a_[0:3]||_2

    D_rotation = ||a'_[3:6] - a_[3:6]||_2

    D_gripper = |a'_6 - a_6|

We also retain the signed seventh-component difference and
descriptively compare the cosine similarity of translation
difference vectors across sampling seeds for the same state
and intervention.

These metrics measure differences in predicted action commands.
Translation, rotation, and gripper components have different
scales and should not be interpreted as directly interchangeable
physical quantities.

A cross-seed cosine measures consistency of the intervention
response direction, not geometric correctness relative to a
target object.

## 6. Preliminary Results

### 6.1 Semantic and matched-surface action responses

The following values are means of first-action L2 differences,
aggregated across the five archived states within each seed.

| Noise seed | Five semantic interventions | Five same-length surface controls | Original paraphrase | Semantic minus surface |
|---|---:|---:|---:|---:|
| 20260924 | 0.0409065803 | 0.0504610305 | 0.1364687031 | -0.0095544502 |
| 20260925 | 0.0679546025 | 0.0505103924 | 0.1407665747 | +0.0174442101 |
| 20260926 | 0.0291266587 | 0.0244598773 | 0.0833150061 | +0.0046667815 |
| Combined | 0.0459959472 | 0.0418104334 | 0.1201834280 | +0.0041855138 |

The semantic-versus-surface descriptive ordering changes between
seeds. Thus, the original single-seed ordering cannot be presented
as stable across the three tested noise realizations.

Localized same-length lexical changes nevertheless produce
non-trivial action perturbations. The original paraphrase is a
separate 46-token control and cannot isolate lexical effects from
its one-token length difference.

The combined means are descriptive. The five states of one task
and repeated noise measurements do not constitute independent
samples from a population of robotics tasks.

### 6.2 Field-aware action-component responses

The following component means use the 15 state/seed groups.

| Semantic intervention | Translation L2 | Rotation L2 | Absolute seventh-component change |
|---|---:|---:|---:|
| Target-entity swap | 0.0932873657 | 0.0046650021 | 0.0042113662 |
| Spatial-relation reversal | 0.0445587266 | 0.0024041282 | 0.0021710594 |
| Action-intention reversal | 0.0533194387 | 0.0034394199 | 0.0027283231 |
| Gripper-intention change | 0.0080148858 | 0.0013548532 | 0.0020518064 |
| Expected-state change | 0.0285572278 | 0.0046715989 | 0.0031981150 |

For the gripper-intention condition, the signed seventh-component
changes comprise ten positive, four negative, and one zero
difference. The small mixed response does not, on its own,
demonstrate physical compliance with the changed intention.

Some translation-difference directions are relatively consistent
across the tested seeds. Such consistency is reproducibility of
the action response, not proof of target-relative correctness.

### 6.3 Sensitivity to lexical-control selection

We compare the expected-state semantic intervention's translation
L2 with the mean translation L2 of selected g_t surface controls.

| Comparison | Mean paired semantic-minus-control difference | Positive pairs | Negative pairs |
|---|---:|---:|---:|
| All three g_t controls | -0.0126433839 | 0/15 | 15/15 |
| Excluding "ready gripping" | +0.0053330208 | 14/15 | 1/15 |

The descriptive comparison reverses when the potentially
meaning-changing phrase is excluded. The reversal appears in
the mean of each tested seed.

This is a sensitivity analysis, not proof that the remaining
two control phrases are exact semantic equivalents. It illustrates
why independently validated paraphrases are important for a
reasoning–action diagnostic protocol.

## 7. Separate Closed-Loop Feasibility Evidence

Earlier infrastructure experiments executed 25 genuine learned
simulator actions, with measurable end-effector movement in all
25 recorded steps.

A five-step short-horizon rollout in the midterm evidence did
not achieve task success.

These experiments demonstrate an operational learned-policy
execution bridge. They are separate from the offline paired-action
diagnostics above and cannot be treated as full LIBERO benchmark
success-rate measurements.

## 8. Limitations

The study covers five archived states from one task and three
sampling-noise realizations. There is no established
population-level uncertainty estimate.

The current reasoning fields enter through a deterministic text
compiler, not through an independently learned reasoning module.

Atomic prompts may conflict with the retained task instruction.

Some nominal lexical controls lack independently validated
meaning preservation.

The original paraphrase is not token-length matched.

Action-difference magnitudes and cross-seed consistency do not
establish physically appropriate response directions.

The underlying gripper-command sign remains an open verification
item, and offline prediction differences do not establish
closed-loop task success.

The original September 26 surface-control run did not separately
archive all factual-repeat vectors or its complete noise tensor.
The later two-seed replication improved that archival practice.

## 9. Interpretation and Next Research Stage

The present diagnostic evidence demonstrates that intervention
effects depend on sampling noise, prompt wording, action component,
and the validity of the selected lexical controls.

Consequently, reasoning–action faithfulness should not be inferred
from raw action L2 alone.

The next stage is to build and test a separately manipulable,
learned reasoning-conditioned policy path and evaluate it against
these frozen diagnostic controls. Coherent coupled interventions,
geometrically validated responses, broader task coverage, and
closed-loop outcomes are needed before stronger faithfulness or
performance claims can be considered.

No such learned-model improvement is claimed here.

## 10. Reproducibility and Evidence Pointers

Primary aggregate:
outputs/day12/03_multiseed_verified_aggregate.json

Component diagnostics:
outputs/day12/04_field_component_diagnostics.json

Control-selection sensitivity:
outputs/day12/06_field_control_sensitivity.json

Processing trace:
outputs/day12/05_action_path_audit.txt

Independent archival audit:
outputs/day12/01_archived_evidence_audit.json

Research interpretation:
notes/day12_block3_field_component_analysis.md

Original methodology:
papers/paper1/methodology_foundation.md

All paths above are relative to the project root.

## September 28 — Implementation Status Addendum

A first separately trainable five-field reasoning adapter has
been implemented and validated on synthetic tensors.

The actual pretrained checkpoint has not yet been tested with
this adapter. The September 27 diagnostic results remain
unchanged and must not be reinterpreted as learned-adapter results.

See:
papers/paper1/adapter_methods_addendum_2026-09-28.md
