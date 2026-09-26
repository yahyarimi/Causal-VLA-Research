# September 26 — Block 3
## Multi-State Reasoning-Conditioned Sensitivity Replication

### Objective

Replicate the single-state reasoning-conditioned SmolVLA sensitivity
result across five LIBERO-Spatial task-0 initial states.

All comparisons used:

- the same pretrained SmolVLA checkpoint;
- fixed archived observations within each state;
- the same original task instruction;
- the same explicit flow-matching noise tensor;
- the same compact reasoning serialization.

No simulator actions were executed.

### Experimental scale

- Initial states: 5
- Conditions per state: 9
- Total genuine model inferences: 45
- Semantic interventions per state: 5
- Paraphrase controls per state: 1
- Factual repeat controls per state: 1

### Reproducibility control

Factual reasoning inference was repeated for every state.

Result:

- exact factual-repeat passes: 5/5

This confirms deterministic learned inference under identical archived
observation, reasoning prompt, and explicit flow-matching noise.

### Multi-state results

Across all 25 semantic intervention-state pairs:

- global semantic action L2 mean:
  0.0409065803

- global semantic action L2 population std:
  0.0255375991

Across the five paraphrase controls:

- mean paraphrase action L2:
  0.1364687031

- population std:
  0.0174894076

Mean state-level semantic-minus-paraphrase margin:

-0.0955621228

### Consistency across states

States with mean semantic response greater than paraphrase:

0 / 5

States with mean semantic response below paraphrase:

5 / 5

Semantic intervention-state pairs above paraphrase:

0 / 25

Semantic intervention-state pairs below paraphrase:

25 / 25

### Intervention-specific results

Target-entity swap:

- mean action L2: 0.0862368665
- std: 0.0099271747
- mean margin versus paraphrase: -0.0502318366
- states above paraphrase: 0/5

Spatial-relation reversal:

- mean action L2: 0.0404553068
- std: 0.0045738317
- mean margin versus paraphrase: -0.0960133963
- states above paraphrase: 0/5

Action-intention reversal:

- mean action L2: 0.0325681081
- std: 0.0078113382
- mean margin versus paraphrase: -0.1039005949
- states above paraphrase: 0/5

Gripper-intention change:

- mean action L2: 0.0114202033
- std: 0.0032853296
- mean margin versus paraphrase: -0.1250484998
- states above paraphrase: 0/5

Expected-state change:

- mean action L2: 0.0338524169
- std: 0.0050783317
- mean margin versus paraphrase: -0.1026162862
- states above paraphrase: 0/5

Paraphrase control:

- mean action L2: 0.1364687031
- std: 0.0174894076

### Scientific interpretation

The single-state observation from Block 2 replicated across all five
tested initial states.

Under the current compact prompt interface, pretrained SmolVLA showed
larger action sensitivity to the selected semantics-preserving subtask
paraphrase than to every tested semantic intervention in every tested
state.

This is evidence of substantial surface-form sensitivity under this
experimental setup.

It is not yet sufficient to conclude general reasoning unfaithfulness.

Important remaining confounds include:

- only one paraphrase realization has been tested;
- paraphrase token length differs slightly from the factual prompt;
- token-position effects may contribute;
- lexical effects may contribute;
- the result may depend on the compact serialization scheme;
- only one LIBERO task has been evaluated.

The next experiment should therefore introduce multiple
semantics-preserving paraphrases and lexical/token-length controls before
making a stronger reasoning-faithfulness claim.

Block 3 result: PASS.
