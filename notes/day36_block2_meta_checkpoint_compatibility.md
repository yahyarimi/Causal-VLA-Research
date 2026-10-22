# Day 36 Block 2 — SmolVLA Meta-Architecture Compatibility

**Experiment recorded:** 2026-10-22T21:18:26.618509+08:00

**Starting commit:** `a063cc7`

## Objective

Construct the installed SmolVLA policy architecture
on PyTorch's meta device and independently compare
its parameter names and tensor shapes against the
788 entries in the local LIBERO checkpoint.

This investigation does not load checkpoint tensor
payloads or execute policy inference.

## Model Construction

- Installed implementation: `SmolVLAPolicy`
- Model construction: **PASSED**
- Model state_dict creation: **PASSED**
- Original VLM identifier:
  `HuggingFaceTB/SmolVLM2-500M-Instruct`
- Architecture configuration: local backbone assets
- Pretrained VLM weight loading: disabled
- Observed model state_dict device counts: `{'meta': 788}`

The experiment used a meta-device context to avoid
allocating the checkpoint's actual tensor payloads.

## Checkpoint Architecture Comparison

| Measurement | Result |
|---|---|
| Model state_dict entries | 788 |
| Checkpoint tensor entries | 788 |
| Missing model keys | 0 |
| Unexpected checkpoint keys | 0 |
| Parameter shape mismatches | 0 |
| Complete key/shape agreement | PASS |

All 788 parameter names and shapes matched.

Checkpoint header SHA-256:
`a29961e0eddb59562ae91632088caba2b15a07364e27b8bb64fefb0bd25b3b74`

Installed model source SHA-256:
`37b1d56f37510732a087cf5c32c05cd15d6234201a3f002f108ec4c53438cc7d`

## Scientific Interpretation

The meta-constructed SmolVLA architecture matches
the local checkpoint's tensor keys and shapes exactly.

This is stronger evidence than static source inspection
or checking checkpoint tensor naming patterns alone.

However, the result applies to the tested configuration
with local backbone configuration assets and pretrained
VLM weight loading disabled.

**It does not prove that the checkpoint payloads load
correctly or that the instantiated model will produce
valid actions.**

Checkpoint/model dtype differences, actual checkpoint
deserialization, CPU/GPU memory consumption, and
inference-time activations require further testing.

## Remaining Restrictions

- Architecture key/shape matching: VERIFIED
- Full checkpoint weight loading: UNVERIFIED
- Model inference: NOT EXECUTED
- Robot action generation: NOT PERFORMED
- Canonical tokenizer identity: UNVERIFIED
- Complete policy input schema: UNVERIFIED
- Global inference boundary enforcement: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Runtime instruction authenticity: UNVERIFIED
- Oracle-free runtime dataflow: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Next Research Activity

Block 3 should assess safe checkpoint loading and
unconditioned SmolVLA action-generation feasibility.

Before policy inference:

1. Confirm available RAM and GPU memory.
2. Establish a memory-limited checkpoint load strategy.
3. Preserve the five-tensor inference-input boundary.
4. Inspect policy-specific action-selection requirements.
5. Keep oracle reasoning, expert future actions, reward
   labels, and adapter conditioning outside inference.

The next result must distinguish successful weight loading
from successful action generation.
