# September 26 — Block 4
## Token-Matched Surface-Control Analysis

### Objective

Determine whether the large surface-form sensitivity observed in Blocks
2 and 3 could be explained primarily by token-count changes or downstream
token-position shifts.

The original paraphrase control changed the language sequence from 45 to
46 active tokens. Block 4 therefore searched for concept-preserving
lexical variants with exactly the same total token count as the factual
reasoning prompt.

### Candidate audits

The initial paraphrase audit tested 11 q_t variants.

Only one candidate satisfied the preferred same-length criterion:

- approach -> advance
- active tokens: 45
- changed tokens: 1
- changed position: 21

An extended audit then examined q_t, u_t, and g_t.

Results:

- candidates tested: 32
- preferred same-length controls: 12
- <=2-token localized controls: 12

This established multiple lexical controls without changing overall
sequence length.

### Selected controls

Five controls were pre-selected across three reasoning fields:

1. q_t:
   approach -> advance
   changed tokens: 1

2. u_t:
   approach gripper open -> advance gripper open
   changed tokens: 1

3. g_t:
   ready grasp -> prepared grasp
   changed tokens: 1

4. g_t:
   ready grasp -> ready gripping
   changed tokens: 1

5. g_t:
   ready grasp -> grasp ready
   changed tokens: 2

All selected model inputs contained exactly 45 active tokens.

### Experimental controls

Five archived LIBERO-Spatial task-0 states were evaluated.

The same explicit flow-matching noise tensor used in Block 3 was
reconstructed.

Noise SHA256:

1bf1aad8cd772470e21a8f3c0b4dfcbee673cec379c0264cfb513ccfbc05573a

New model inferences:

35

Cross-run factual reproduction:

5 / 5 exact

Within-run factual repeat:

5 / 5 exact

These results confirm reproducibility across the Block-3 and Block-4
experiments.

### Aggregate results

Matched surface-control action L2:

- global mean: 0.0504610305
- population std: 0.0347077485

Block-3 semantic intervention action L2:

- global mean: 0.0409065803

Difference:

semantic mean - matched surface mean:

-0.0095544502

State-level comparison:

- semantic mean > matched surface mean: 0 / 5
- semantic mean < matched surface mean: 5 / 5

### Individual surface controls

q_t: advance

- mean action L2: 0.0510894826
- std: 0.0069504490

u_t: advance gripper open

- mean action L2: 0.0366259783
- std: 0.0054561319

g_t: prepared grasp

- mean action L2: 0.0295901774
- std: 0.0069150613

g_t: ready gripping

- mean action L2: 0.1118680559
- std: 0.0269518904

g_t: grasp ready

- mean action L2: 0.0231314583
- std: 0.0050709018

### Scientific interpretation

The token-length confound does not fully explain the surface-sensitivity
phenomenon.

Even when total language-token count was fixed and lexical changes were
localized to one or two tokens, the mean matched surface-control response
was slightly larger than the mean semantic-intervention response in all
five tested states.

However, the surface-control effects were heterogeneous.

One g_t lexical variant, "ready gripping", produced substantially larger
action changes than the other controls. Other matched lexical controls
produced smaller or comparable effects relative to semantic
interventions.

Therefore the evidence does NOT justify claiming that all surface-form
changes dominate semantic reasoning changes.

A defensible interpretation is that pretrained SmolVLA exhibits
non-trivial lexical/surface sensitivity that persists after controlling
for sequence length and downstream token-position shifts.

These controls are best described as concept-preserving lexical controls.
The experimenter's semantic concept ID is held fixed, but perfect
natural-language semantic equivalence between every phrase is not
established.

This remains a prompt-conditioned diagnostic and not evidence that a
separate learned reasoning module is faithful or unfaithful.

Block 4 result: PASS.
