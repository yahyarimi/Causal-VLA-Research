# Paper 1 — Preliminary Results and Scientific Discussion

**Draft date:** September 30, 2026.

**Status:** Working manuscript section; descriptive preliminary evidence,
not a submitted publication or a completed learned-adapter evaluation.

## 1. Evaluation scope and separation of experimental pathways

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

## 2. Historical prompt-based action sensitivity

### 2.1 Semantic interventions and lexical controls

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

### 2.2 Intervention-specific action components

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

### 2.3 Sensitivity to lexical-control selection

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

## 3. Separate pretrained-checkpoint adapter validation

### 3.1 Original-instruction baseline and zero-adapter identity

Two independent original-instruction reference predictions have
exactly matching normalized and postprocessed first actions.

The three-condition zero-adapter integration verifies the original
baseline, the zero-initialized adapter pathway, and the restored
baseline. The archived nine runtime acceptance checks passed.

The zero-adapter and restored original predictions match the
reference first action exactly in both action spaces.

These results establish baseline preservation for the tested
checkpoint pathway, not trained reasoning improvement.

### 3.2 Frozen nonzero categorical probe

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

### 3.3 Scope of September 29 evidence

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

## 4. Separate simulator feasibility evidence

Earlier research recorded 25 genuine learned-policy short-horizon
simulator actions, with measurable end-effector movement in the
recorded steps. A recorded five-step rollout did not achieve
task success.

These results demonstrate execution-interface feasibility under
the recorded conditions. They are neither part of the 165 offline
historical comparisons nor part of the eleven September 29
first-action inferences, and are not a full LIBERO benchmark
success-rate evaluation.

## 5. Scientific discussion

### 5.1 Prompt sensitivity versus reasoning-action faithfulness

The historical policy responds to researcher-defined changes
in compiled reasoning text. However, same-length lexical
changes also alter its first-action outputs, and the
semantic-versus-surface ordering varies with noise seed.

The present results therefore characterize controlled action
sensitivity. They cannot establish that an action responds
to the intended meaning for the right causal reason.

### 5.2 The role of validated negative controls

The expected-state contrast changes sign when 'ready gripping'
is excluded from the lexical-control set.

This illustrates why nominally matched token counts are
insufficient evidence of matched meaning. Future controls
require independent semantic review, and their selection
must be declared before evaluating results.

The 15 paired groups reuse five observations from one task
under three noise realizations. No population-level statistical
independence or significance inference is claimed.

### 5.3 Scope of separately supplied conditioning

The actual pretrained checkpoint accepted a temporary
additive conditioning intervention without changing the
original text instruction. The zero adapter preserved the
reference action, whereas the fixed nonzero categorical
probe produced measurable controlled action sensitivity.

This establishes a technical interface for subsequent
research. It is not evidence of an adapter trained to encode
valid causal reasoning.

### 5.4 Required further experiments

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

## 6. Limitations and reproducibility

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
