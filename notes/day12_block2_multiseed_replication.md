# September 27 — Block 2
## Multi-Seed Reasoning and Lexical Sensitivity Replication

### Objective

Examine whether the September 26 findings persist across additional
flow-matching noise realizations.

The experimental comparison holds the archived observation and noise
tensor constant within every factual/intervention pair. Only the
reasoning-conditioned model-task text changes.

### Experimental design

Model: pretrained SmolVLA, CPU.
Task: LIBERO-Spatial, task 0.
Archived observations: states 0–4.

Original noise seed: 20260924.
New noise seeds: 20260925 and 20260926.

Each new seed/state group contains 13 model inferences:

- factual reasoning
- five semantic interventions
- original paraphrase control
- five same-length localized lexical controls
- factual repeat

No new simulator actions were executed.

### Independent verification

New state/seed groups verified: 10/10.
New action records verified: 130/130.
New action comparisons independently recomputed: 110/110.
New factual repeats independently verified: 10/10.

Combined three-seed comparison rows: 165.

The two new noise tensors were archived as NumPy files. Every new
group archives factual and repeated action vectors, normalized and
postprocessed actions, observation fingerprints, token fingerprints,
and noise fingerprints.

### Per-seed descriptive results

Seed 20260924:

- Semantic mean action L2: 0.0409065803
- Matched lexical-control mean: 0.0504610305
- Original paraphrase mean: 0.1364687031
- Semantic minus matched lexical: -0.0095544502
- States with semantic mean below lexical mean: 5/5

Seed 20260925:

- Semantic mean action L2: 0.0679546025
- Matched lexical-control mean: 0.0505103924
- Original paraphrase mean: 0.1407665747
- Semantic minus matched lexical: +0.0174442101
- States with semantic mean below lexical mean: 0/5

Seed 20260926:

- Semantic mean action L2: 0.0291266587
- Matched lexical-control mean: 0.0244598773
- Original paraphrase mean: 0.0833150061
- Semantic minus matched lexical: +0.0046667815
- States with semantic mean below lexical mean: 1/5

### Combined descriptive results

Semantic mean action L2: 0.0459959472.
Matched lexical-control mean action L2: 0.0418104334.
Original paraphrase mean action L2: 0.1201834280.

Semantic minus matched lexical mean: +0.0041855138.

### Combined condition means

Semantic interventions:

- Target-entity swap: 0.0936729569
- Spatial-relation reversal: 0.0447140666
- Action-intention reversal: 0.0535965366
- Gripper-intention change: 0.0086420630
- Expected-state change: 0.0293541129

Original paraphrase:

- Subtask paraphrase: 0.1201834280

Token-matched lexical controls:

- q_t advance: 0.0364865741
- u_t advance gripper open: 0.0476732822
- g_t prepared grasp: 0.0255455004
- g_t ready gripping: 0.0778858281
- g_t grasp ready: 0.0214609821

### Scientific interpretation

The relative group-level ordering of semantic and matched lexical
action sensitivity changes with the noise realization.

The original single-seed finding that the matched lexical-control
mean exceeds the semantic-intervention mean in all five states does
not generalize to the other two tested seeds.

However, non-zero sensitivity to same-length localized lexical
changes persists across all three tested noise realizations.

The original 46-token paraphrase has a larger response than the
semantic-intervention group mean under all three seeds. Because it
differs from the factual prompt in sequence length, it must remain
separate from the matched lexical-control analysis.

The combined semantic-minus-matched-lexical group mean is a
descriptive statistic. It is not a statistical significance result,
a population-level effect estimate, or evidence of universal
semantic dominance.

### Limitations

Only five archived initial observations from one LIBERO task and
three noise realizations were examined.

These are repeated paired measurements, not independent observations
from a broad task distribution.

Semantic interventions differ in their fields and meanings, and the
five lexical controls are not interchangeable matched treatments.

Holding an experimenter's semantic concept ID constant does not prove
perfect natural-language equivalence.

The experiments evaluate prompt-conditioned pretrained inference,
not a separately trained reasoning module.

No new closed-loop task-success experiment was conducted.

### Next investigation

Perform field-aware and action-component-aware analysis, including
translation, rotation, and gripper responses.

Retain state/seed pairing and examine intervention-specific
consistency rather than relying only on pooled group means.

Block 2: INDEPENDENT VERIFICATION PASS.
