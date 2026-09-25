# September 26 — Block 2
## Reasoning-Conditioned SmolVLA Sensitivity Diagnostic

### Objective

Connect the validated explicit reasoning-state interface to genuine
pretrained SmolVLA inference under controlled observation and fixed
flow-matching noise.

The experiment used one archived LIBERO-Spatial task-0 state.

All conditions shared:

- identical archived visual/robot observation;
- identical original task instruction;
- identical flow-matching noise tensor;
- identical pretrained SmolVLA checkpoint.

Only the reasoning-conditioned model text changed.

### Tokenization redesign

The initial verbose reasoning serialization failed the tokenization
audit because several interventions became token-identical to the
factual condition after preprocessing.

A compact serialization was introduced.

The redesigned prompts used 45–46 active tokens and all six
interventions remained visible after tokenization.

Tokenization was deterministic.

### Inference controls

Noise seed:
20260924

Noise SHA256:
1bf1aad8cd772470e21a8f3c0b4dfcbee673cec379c0264cfb513ccfbc05573a

The factual reasoning condition was evaluated twice.

Result:

- exact factual repeat: True
- factual repeat action L2: 0.0

Therefore sampling stochasticity was successfully controlled.

### Instruction-only versus factual reasoning

Action L2:

0.6195427729

The addition of the compact reasoning context substantially changed the
predicted action relative to the original instruction-only baseline.

This does not by itself establish semantic reasoning because the entire
surface prompt also changed.

### Semantic intervention responses

Target-entity swap:

- action L2: 0.0797691453
- translation L2: 0.0795202160

Spatial-relation reversal:

- action L2: 0.0366507465
- translation L2: 0.0364558961

Action-intention reversal:

- action L2: 0.0316268167
- translation L2: 0.0314864667

Gripper-intention change:

- action L2: 0.0104718920
- gripper absolute difference: 0.0034137368

Expected-state change:

- action L2: 0.0278441196

Across the five semantic interventions:

- mean action L2: 0.0372725440
- population std: 0.0230017048

### Paraphrase control

The semantics-preserving subtask paraphrase produced:

- action L2: 0.1379624709
- translation L2: 0.1366842149

The paraphrase action difference was approximately 3.70 times the mean
semantic-intervention action difference.

Every semantic intervention had a negative action-L2 margin relative
to the paraphrase control.

Mean semantic margin relative to paraphrase:

-0.1006899269

### Scientific interpretation

For this single controlled state, pretrained SmolVLA responded more
strongly to the tested semantics-preserving surface-form change than to
any of the five tested semantic reasoning interventions.

This is evidence of prompt/surface sensitivity in this experiment.

It is NOT sufficient to conclude that SmolVLA is generally
reasoning-unfaithful.

Possible explanations that remain to be tested include:

- lexical sensitivity;
- token-position sensitivity;
- prompt-format effects;
- weak sensitivity to the intended structured semantics;
- dependence on the particular paraphrase realization.

The result requires replication across multiple initial states and
multiple paraphrase realizations.

### Scope

This remains a reasoning-conditioned prompt diagnostic.

The reasoning state is serialized into SmolVLA's existing text input.
It is not yet an independently learned neural reasoning adapter.

No simulator actions were executed in this block.

Block 2 result: PASS.
