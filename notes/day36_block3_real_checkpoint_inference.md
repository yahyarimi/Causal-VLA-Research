# Day 36 Block 3 — Real Checkpoint Loading and SmolVLA Inference

**Checkpoint experiment:** 2026-10-22T21:25:25.956096+08:00

**Inference experiment:** 2026-10-22T21:31:05.688999+08:00

**Git baseline:** `3bd90ae`

## Research Objective

Test whether the locally available SmolVLA checkpoint
can be loaded into the matching policy architecture
and used to generate an actual action chunk from a
recorded LIBERO observation.

The experiment is a genuine pretrained-model
inference pilot, not a robotic rollout or
reasoning–action faithfulness evaluation.

## Experiment A — Actual Checkpoint Loading

The checkpoint was deserialized and assigned to a
meta-constructed `SmolVLAPolicy` using strict
`load_state_dict(..., assign=True)`.

Results:

| Check | Result |
|---|---|
| Checkpoint tensor payload loaded | PASS |
| Strict parameter assignment | PASS |
| Tensor entries | 788 |
| CPU-resident model state entries | 788 |
| BF16 entries | 746 |
| FP32 entries | 42 |
| Five selected projection tensors finite | PASS |
| Policy evaluation mode | Enabled |

The checkpoint-loading experiment reported a peak
process RSS of approximately
758 MiB.

Peak RSS is a process-specific observation; it
is not a guarantee of full resident model memory
or future GPU memory requirements.

## Experiment B — Actual Unconditioned Inference

The independent pilot:

1. Constructed SmolVLA using the local backbone configuration.
2. Strictly loaded the real checkpoint weights.
3. Reconstructed the recorded LIBERO observation.
4. Executed the existing CPU preprocessing pipeline.
5. Submitted only five allowlisted tensors.
6. Invoked the real `predict_action_chunk()` method.
7. Validated the returned numeric action tensor.

### Result

**Real unconditioned policy inference: PASSED**

| Measurement | Value |
|---|---|
| Method | `predict_action_chunk()` |
| Action chunk shape | `[1, 50, 7]` |
| Tensor dtype | `torch.float32` |
| Device | CPU |
| Minimum value | -2.10272002 |
| Maximum value | 2.55798554 |
| L2 norm | 17.98305702 |
| Peak process RSS | 1,791 MiB |

First seven flattened action predictions:

`[0.883180558681488, 0.7732707262039185, -0.8105270266532898, -1.1076055765151978, -0.5794469118118286, -0.03498847037553787, -0.9622268080711365]`

These are numeric outputs of the pretrained policy.
They are not established as calibrated, unnormalized,
physically valid, safe, or successful robot commands.

## Input and Task Provenance

The input contained the five previously tested
observation/language tensors:

- Two RGB camera observations.
- Eight-dimensional robot state.
- Language token IDs.
- Language attention mask.

The test used a recorded LIBERO episode and a
diagnostic task instruction.

The task string was specified in the pilot code;
independent live-runtime instruction authenticity
was not verified.

The local tokenizer was used, but its exact canonical
pretrained identity remains unverified.

No dataset normalization statistics were supplied
to the preprocessing/postprocessing factory.

The tested inference call excluded future expert actions,
gold reasoning, reward labels, and reasoning-adapter
conditioning.

Global policy-input enforcement remains unverified.

## Scientific Interpretation

Block 3 advances the project from architectural
compatibility to **successful pretrained policy
weight loading and actual action generation**.

However, a finite action tensor alone does not
demonstrate correct manipulation behavior.

No actions were executed in LIBERO or on hardware.
No environment success metric was measured.
No comparison with expert actions was performed.
No reasoning–action faithfulness improvement
was demonstrated.

## Current Gate Decision

| Requirement | Status |
|---|---|
| Checkpoint architecture keys and shapes | VERIFIED |
| Strict checkpoint weight loading | VERIFIED |
| Actual CPU unconditioned policy inference | VERIFIED IN PILOT |
| Finite action chunk `[1,50,7]` | VERIFIED |
| Canonical tokenizer provenance | UNVERIFIED |
| Action scaling and calibration | UNVERIFIED |
| LIBERO rollout performance | NOT EVALUATED |
| Runtime instruction authenticity | UNVERIFIED |
| Non-oracle reasoning generator | UNVERIFIED |
| Live causal availability | UNVERIFIED |
| Oracle-free global runtime dataflow | UNVERIFIED |
| Global input enforcement | UNVERIFIED |
| Global adapter enforcement | UNVERIFIED |
| Adapter conditioning | DENIED |
| G5/G6/G7 | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |
| Learned training | NOT PERFORMED |

## Next Research Priorities

1. Verify tokenizer and dataset normalization assumptions.
2. Inspect inference-time preparation and postprocessing.
3. Determine whether the returned actions require unnormalization.
4. Establish a reproducible recorded-observation inference baseline.
5. Integrate a controlled LIBERO rollout without oracle inputs.
6. Evaluate action validity and task success independently.
7. Keep reasoning-adapter conditioning denied until
   the scientific gates are satisfied.

## Evidence Fingerprints

- Checkpoint-loading script SHA-256:
  `155e7d7a5ad07d6dc28dabfb1a6a0cd4df0879ac11535d25cc7ed2af6474e5b2`
- Checkpoint-loading JSON SHA-256:
  `4c35bce498584b1b4534fced0259dc4e53fc9d68ef74bcf8eee8a26fed7bdcd1`
- Inference-pilot script SHA-256:
  `3f44ab33bb79ebab41bfd58548f137c757c74ef82bfab673482a5fc9428261b3`
- Inference-pilot JSON SHA-256:
  `a930b3eaaff618fc566097139597271e146e0a6933b6403bd47d89d77fd2775c`
