# September 29 — Block 2
## Real-Checkpoint Zero-Adapter Integration

### Objective

Verify that the separately defined reasoning adapter can be
attached to the actual pretrained SmolVLA state-conditioning
pathway without altering the original policy prediction.

### Experimental configuration

The experiment reused the Block 1 original-instruction baseline,
archived LIBERO-Spatial task-0 state-0, and archived noise seed
20260925.

The checkpoint ran on CPU with bfloat16 autocasting.

The adapter received five separately supplied categorical
reasoning IDs. No reasoning text was appended to the original
instruction.

The adapter projected its representation into the existing
960-dimensional state-conditioning pathway.

Its final projection remained zero-initialized.

### Real-checkpoint conditions

A: Unmodified pretrained policy.

B: Identical policy with a temporary zero-initialized reasoning
adapter attached to policy.model.state_proj.

C: Original policy after the adapter hook was removed.

The policy state was reset before each independently prepared
prediction.

### Results

All three conditions produced first-action vectors exactly
matching the independently verified Block 1 baseline.

The adapter hook was invoked exactly once in condition B.

The input fingerprints and original-instruction token
fingerprints were identical across conditions.

Hook cleanup was verified.

The checkpoint weight-file fingerprint and recorded in-memory
state-projection fingerprint were unchanged.

All nine real-checkpoint integration acceptance checks passed.

### Independent verification

A separate verifier recomputed available source and saved-action
fingerprints and compared the three recorded outputs against
the Block 1 reference.

Five deliberately corrupted in-memory reports were rejected.

The verifier independently reconstructed the small
zero-initialized adapter and confirmed its zero output.

It did not reload or rerun the pretrained checkpoint.

### Supported conclusion

A separately specified reasoning adapter can be inserted
temporarily into the actual pretrained SmolVLA conditioning
pathway while preserving its original prediction exactly
when the adapter's output is zero.

### Limitations

The experiment did not train the adapter.

It did not test nonzero reasoning-dependent conditioning.

It did not demonstrate improved causal reasoning-action
faithfulness or robotic task success.

The independent verifier relies on the execution report for
runtime hook invocation and in-memory parameter snapshots.

### Next research gate

Conduct a separately labeled technical sensitivity experiment
using a controlled nonzero adapter.

Keep the observation, original instruction, initial noise,
preprocessing, and pretrained parameters unchanged.

Distinguish adapter activation from reasoning-ID sensitivity.

Do not interpret artificially initialized conditioning
weights as a learned robotics method.

### Evidence

- experiments/day14/03_zero_adapter_real_integration.py
- experiments/day14/04_verify_zero_adapter_integration.py
- outputs/day14/03_zero_adapter_real_integration.json
- outputs/day14/03_zero_adapter_real_integration.txt
- outputs/day14/04_zero_adapter_integration_verification.txt
