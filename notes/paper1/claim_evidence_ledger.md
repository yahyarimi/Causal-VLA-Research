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
