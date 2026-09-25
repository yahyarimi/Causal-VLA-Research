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
