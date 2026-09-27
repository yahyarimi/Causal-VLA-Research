# September 28 — Block 3
## Initial Learned Reasoning-Conditioning Prototype

### Research motivation

The earlier diagnostic experiments compiled researcher-defined
reasoning fields into ordinary pretrained SmolVLA task text.

The next research stage requires a separately manipulable and
trainable reasoning representation.

### Proposed architecture

The reasoning state contains five categorical components:

    r_t = (q_t, e_t, rho_t, u_t, g_t)

A separate reasoning encoder computes:

    z_r = f_phi(r_t)

The proposed initial integration modifies the existing projected
robot-state embedding:

    h_s = state_proj(s_t)
    h_s_conditioned = h_s + z_r

The conditioned embedding is intended to enter SmolVLA's
prefix-processing pathway.

### Implemented prototype

Created:

    src/reasoning/learned_state_adapter.py

The prototype contains five field-embedding layers and a
small projection network.

Its final projection is zero-initialized to preserve the
unconditioned output before adapter training.

A temporary forward hook provides an experimental injection
mechanism for a state-projection module.

The hook is removed when its context ends, including following
exceptions.

The categorical vocabulary is currently a synthetic interface
prototype, not a finalized dataset-derived ontology.

### Synthetic verification

A first synthetic test verified:

- exact baseline preservation before adapter training;
- finite nonzero adapter gradients;
- no gradients in frozen downstream parameters;
- changed downstream predictions under changed reasoning IDs
  after synthetic optimization;
- exact repetition under identical inputs;
- restoration of the original baseline after hook removal.

A separate independent audit additionally verified:

- rejection of invalid categorical input shapes and IDs;
- hook cleanup after an exception and forward failure;
- gradients reaching the final projection;
- gradients reaching field embeddings after optimization begins;
- unchanged frozen parameter values;
- reduction in synthetic training loss;
- source-level identification of the proposed SmolVLA injection site.

These observations establish synthetic interface feasibility.

### Scientific limitations

The actual SmolVLA checkpoint was not loaded for these tests.

The adapter has not been integrated into genuine SmolVLA
first-action prediction.

No real demonstration dataset was used for adapter training.

No evidence of improved causal reasoning-action faithfulness,
robotic task performance, or generalization is claimed.

The current forward-hook approach is an integration prototype,
not the finalized production training architecture.

### Next implementation requirement

1. Load the pinned pretrained checkpoint on CPU.
2. Establish exact baseline preservation with the zero adapter.
3. Pass the five reasoning IDs independently of language tokens.
4. Verify the hook is invoked in the real prefix pathway.
5. Compare fixed-observation, fixed-noise predictions.
6. Determine the training data and objective before optimization.
7. Measure resource requirements before attempting GPU training.

### Evidence

- experiments/day13/03_test_learned_reasoning_adapter.py
- experiments/day13/04_independent_adapter_audit.py
- outputs/day13/04_learned_adapter_synthetic_test.json
- outputs/day13/04_learned_adapter_synthetic_test.txt
- outputs/day13/05_independent_adapter_audit.json
- outputs/day13/05_independent_adapter_audit.txt
