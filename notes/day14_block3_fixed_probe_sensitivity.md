# September 29 — Block 3
## Real-Checkpoint Reasoning-Input Sensitivity

### Objective

Determine whether a separately supplied nonzero reasoning
representation can influence actual pretrained SmolVLA
predictions without modifying the original task instruction.

### Experimental configuration

The experiment reused the independently verified Block 1
original-instruction baseline.

Observation: archived LIBERO-Spatial task-0 state-0.

Noise: archived seed 20260925.

Execution: CPU with bfloat16 autocasting.

Policy: actual local pretrained SmolVLA checkpoint.

Output: first seven-dimensional action only.

The same observation, preprocessing, original instruction,
noise tensor, and pretrained parameters were used throughout.

### Fixed adapter

The adapter was deterministically initialized and remained
untrained.

Adapter parameter SHA-256:

7f14caeacecc9ae8d2a569a434d45f5618ad36077672b06b43f48ce3c146e3dd

Two categorical reasoning inputs were tested:

A: [0, 0, 0, 0, 0]

B: [0, 1, 0, 0, 0]

Only the e_t categorical ID was changed.

These IDs are synthetic probes, not independently validated
semantic representations of physical entities.

### Prespecified conditions

A: Unmodified pretrained policy.

Z: Zero-initialized adapter.

P: Fixed nonzero adapter with reasoning IDs A.

Q: Same fixed adapter with reasoning IDs B.

R: Exact repeat of P.

C: Original policy after hook removal.

All six predictions were independently reset.

### Verified results

Normalized adapter-activation L2:
0.534454846213

Normalized one-field ID-change L2:
0.542338997084

Postprocessed adapter-activation L2:
0.146366214769

Postprocessed one-field ID-change L2:
0.161583914040

The baseline, zero-adapter, and restored-baseline predictions
matched the archived Block 1 reference exactly.

The fixed-probe A repeat was exact.

All recorded preprocessed input fingerprints matched.

All eleven original experimental-validity checks passed.

### Independent verification

A separate verifier reopened the archived inputs, checked
saved fingerprints, reconstructed the fixed untrained adapter,
and recomputed all four reported action differences.

Seven deliberately invalid in-memory reports were rejected.

The independent verifier performed no additional pretrained
model inference or adapter training.

Runtime hook behavior and in-memory parameter integrity
remain supported by the execution-time assertions and their
saved records, rather than a second pretrained-model run.

### Supported conclusion

The real pretrained policy responds to an independently
supplied, nonzero reasoning-adapter representation.

Changing one categorical reasoning input while holding
adapter parameters and model inputs fixed also changes
the first-action prediction in this tested configuration.

### Scientific limitations

This is an untrained technical conditioning probe.

The experiment does not establish semantic correctness,
causal reasoning-action faithfulness, improved task
performance, or generalization.

Only one observation, one noise tensor, and first-action
predictions were examined.

The nonzero adapter was initialized for pathway testing;
its action differences must not be interpreted as the
effect of a learned causal reasoning mechanism.

### Next research requirement

Develop the actual reasoning-ID vocabulary and supervised
training-data interface.

Specify the adapter training objective, frozen-parameter
contract, validation split, and evaluation criteria.

Real demonstration-based training and held-out testing
remain outstanding.

### Evidence

- src/reasoning/fixed_probe_adapter.py
- experiments/day14/05_fixed_probe_adapter_preflight.py
- experiments/day14/06_real_fixed_probe_inference.py
- experiments/day14/07_verify_real_fixed_probe.py
- outputs/day14/05_fixed_probe_adapter_preflight.json
- outputs/day14/06_real_fixed_probe_inference.json
- outputs/day14/07_real_fixed_probe_verification.txt
