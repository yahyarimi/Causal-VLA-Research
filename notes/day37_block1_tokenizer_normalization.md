# Day 37 Block 1 — Tokenizer and Normalization Validation

**Experiment date:** 2026-10-22

**Baseline commit:** `9a65a1b`

## Research Objective

Investigate the tokenizer, state normalization and
action postprocessing requirements of the SmolVLA
checkpoint previously used for genuine CPU inference.

This block does not execute the policy or robot.

## 1. Local Tokenizer Assets

Local tokenizer files were inventoried and fingerprinted
with SHA-256.

Original configured VLM:

`HuggingFaceTB/SmolVLM2-500M-Instruct`

The local GPT2Tokenizer loaded with a vocabulary
of 49,280 entries.

The tokenizer's canonical pretrained identity
remains UNVERIFIED. File hashes alone do not
prove official checkpoint provenance.

## 2. Policy Normalization Configuration

The original SmolVLA configuration declares:

| Feature | Normalization |
|---|---|
| VISUAL | IDENTITY |
| STATE | MEAN_STD |
| ACTION | MEAN_STD |

The processor pipeline contains a NormalizerProcessorStep.

The action postprocessor contains:

1. UnnormalizerProcessorStep
2. DeviceProcessorStep

No authenticated checkpoint-associated dataset
normalization statistics were identified by the
bounded file search.

A missing result from this bounded search is not
proof that the statistics do not exist elsewhere.

## 3. Correcting the Postprocessor Input Type

The first synthetic probe incorrectly passed
a dictionary to the postprocessor.

It failed because the installed postprocessor
expects PolicyAction.

The corrected experiment established that
PolicyAction is an alias of torch.Tensor in
the installed LeRobot version.

## 4. Typed No-Statistics Experiment

A synthetic float32 tensor of shape [1,50,7]
was passed to the postprocessor with
dataset_stats=None.

Result:

- Typed postprocessor execution: PASS
- Output shape: [1,50,7]
- Finite output: PASS
- Output unchanged: TRUE
- Maximum absolute difference: 0.0

This establishes identity behavior in the tested
no-statistics scenario only.

## 5. Explicit Artificial Statistics

The diagnostic used artificial action means:

`[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]`

Artificial action standard deviations:

`[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]`

The resulting postprocessor output matched:

`action * artificial_std + artificial_mean`

Maximum observed deviation: **0.0**.

This verifies the implemented transformation in the
tested synthetic case. The artificial statistics are
NOT checkpoint-associated training statistics and
must NOT be substituted into actual LIBERO evaluation.

## 6. Tokenizer Newline Test

- Plain recorded instruction: 19 tokens
- Same instruction with trailing newline: 20 tokens
- Newline changes token IDs: TRUE
- The newline tokenization extends the plain sequence: TRUE

This explains the observed token-count change in
the tested local tokenizer pipeline.

## 7. Scientific Interpretation

Day 36 established successful pretrained SmolVLA
inference, producing a finite action chunk [1,50,7].

Day 37 Block 1 demonstrates that action
unnormalization can be a non-identity transformation
when statistics are supplied.

Therefore, the earlier finite predictions
must not yet be interpreted as properly scaled
LIBERO robot commands.

Correct state normalization, action unnormalization,
statistics provenance, and action units remain
to be established.

## 8. Remaining Restrictions

- Canonical tokenizer identity: UNVERIFIED
- Authentic training normalization statistics: UNVERIFIED
- Actual LIBERO action calibration: UNVERIFIED
- Global policy input enforcement: UNVERIFIED
- Runtime instruction authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## 9. Next Research Activity

Block 2 should trace the actual LeRobot normalization
statistics contract, identify the checkpoint's intended
state/action statistics, and inspect how processed actions
are converted into LIBERO control inputs.

Do not conduct a task-success evaluation using
invented normalization statistics.

## Evidence SHA-256

- Initial audit script:
  `b1c6c906431267380e49ab9c9e5b81bea643f237e781ab514307408cae4b15cd`
- Initial audit JSON:
  `4970a464b0611f139a42481aa35d8c217ee45fe1cc7483b8e1ae93f2e0312775`
- Typed probe script:
  `0ad60056c3fac3df5332db8bf7b034c85f7602e8aaa7ba5500146087a385e091`
- Typed probe JSON:
  `861b574aabe618ce412fde98ba0588c004cf7d7a32ad7a1a6a1d4d9afddb5b80`
