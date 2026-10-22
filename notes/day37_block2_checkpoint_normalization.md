# Day 37 Block 2 — Checkpoint Normalization and Processor Restoration

**Research date:** 2026-10-22

**Starting commit:** `a869145`

## Objective

Identify the SmolVLA checkpoint's saved state/action
normalization statistics, execute the relevant transformations,
and verify that directly restored processor pipelines agree
with factory-reconstructed CPU processors.

No policy model inference, LIBERO rollout, reasoning adapter,
optimizer, or training was executed during this block.

## 1. Initial Statistics Search

The initial search located no filename-matching statistics JSON,
YAML, or NPZ files.

However, direct inspection of the checkpoint directory
revealed processor-specific Safetensors files.

This corrected the earlier incomplete asset search.

## 2. Saved Processor Artifacts

- `policy_preprocessor.json`
- `policy_postprocessor.json`
- `policy_preprocessor_step_5_normalizer_processor.safetensors`
- `policy_postprocessor_step_1_unnormalizer_processor.safetensors`

The manifests reference the corresponding serialized
normalization state files.

The original preprocessor manifest targets CUDA and the
original Hugging Face backbone identifier.

Offline CPU restoration used only the necessary device
and local-tokenizer-path overrides.

## 3. Saved Normalization Statistics

| Statistic | Shape |
|---|---|
| observation.state.mean | [8] |
| observation.state.std | [8] |
| action.mean | [7] |
| action.std | [7] |

All values were finite, and standard deviations were positive.

All four saved statistics matched exactly between
the preprocessor and postprocessor Safetensors files.

The configured normalization contract is:

- VISUAL: IDENTITY
- STATE: MEAN_STD
- ACTION: MEAN_STD

The statistics are checkpoint-packaged and referenced by
saved processor manifests.

The original training-dataset statistics-generation
provenance remains independently unverified.

## 4. Factory Pipeline Execution

A CPU-reconstructed preprocessor using the saved statistics
normalized the real recorded LIBERO state.

The measured output matched:

`(state - saved_mean) / (saved_std + eps)`

The synthetic-action postprocessor output matched:

`action * saved_std + saved_mean`

Maximum observed formula difference: 0.0 in both tests.

## 5. First Restoration Diagnostic and Correction

The serialized preprocessor and postprocessor both loaded.

However, the first verification expected each restored statistic
to be a torch.Tensor and stopped when it encountered
a NumPy ndarray.

A separate diagnostic confirmed that all eight restored
statistic occurrences (four in each pipeline) were NumPy
arrays that converted to tensors without changing their
numerical values.

Every converted value matched its saved checkpoint tensor
exactly.

The original failure has been preserved in evidence.

## 6. Restored Preprocessor Numerical Parity

The serialized preprocessor was executed on the recorded
LIBERO observation and task instruction.

It produced outputs exactly equal to the factory pipeline
for these five tensors:

- observation.images.image: [1,3,256,256]
- observation.images.image2: [1,3,256,256]
- observation.state: [1,8]
- observation.language.tokens: [1,20]
- observation.language.attention_mask: [1,20]

All comparisons passed with exact tensor equality.

## 7. Second Diagnostic and Corrected Postprocessor Contract

The first postprocessor parity attempt passed a raw action tensor
to the saved pipeline and failed because the serialized pipeline
expected an environment-transition dictionary.

That failed diagnostic was preserved.

The corrected test supplied:

`{"action": synthetic_action}`

The restored pipeline returned a dictionary containing an
unnormalized `action` tensor.

The restored and factory postprocessors then produced exactly
identical float32 action tensors of shape [1,50,7].

- Restored/factory maximum absolute difference: 0.0
- Saved mean/std formula maximum difference: 0.0
- Synthetic input correctly identified: TRUE

## 8. Research Interpretation

Block 2 establishes numerical restoration and parity of
the checkpoint-associated preprocessing and action
postprocessing pipelines under the tested offline CPU conditions.

This is an essential correction to the Day 36 baseline,
which generated finite actions without supplying checkpoint
normalization statistics.

It does not establish that the original training dataset
can be reconstructed, that the canonical tokenizer has been
independently authenticated, or that generated actions
have correct LIBERO physical/control semantics.

A genuine full-model inference experiment using the
checkpoint's saved preprocessing and postprocessing
remains the next necessary step.

## 9. Scientific Gates

| Requirement | Status |
|---|---|
| Saved processor artifact association | VERIFIED |
| Saved normalization tensor dimensions | VERIFIED |
| Pre/post saved statistics equality | VERIFIED |
| Restored NumPy statistics equality | VERIFIED |
| Real-observation preprocessing parity | VERIFIED IN TEST |
| Synthetic action-postprocessing parity | VERIFIED IN TEST |
| Original training-dataset provenance | UNVERIFIED |
| Canonical tokenizer identity | UNVERIFIED |
| Correct LIBERO action calibration | UNVERIFIED |
| Normalized pretrained-model inference | NOT YET TESTED |
| LIBERO task success | NOT EVALUATED |
| Non-oracle reasoning generator | UNVERIFIED |
| Global input enforcement | UNVERIFIED |
| Adapter conditioning | DENIED |
| G5/G6/G7 | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |

## 10. Block 3 Priorities

1. Load the genuine pretrained SmolVLA checkpoint.
2. Restore the saved CPU-compatible input processor.
3. Use only the five previously allowlisted tensors.
4. Generate a genuine action chunk without oracle inputs.
5. Restore and apply saved action postprocessing.
6. Compare raw and unnormalized predictions numerically.
7. Do not execute actions or infer task success from their values.
8. Preserve G5/G6/G7 and adapter-conditioning restrictions.

## Evidence SHA-256

- `02`: `fa5d3121c7aac9a9c8d131d7110a41e92c1d210677f1bb1f563b39da9d82611a`
- `02b`: `dd2ac199e672f0ad9a6240640fb45d9d8215d3572cb6339f6ab0609096503fbe`
- `02c`: `24271acbea202967a33bd61349a969b09a1fe6a6af8c93a086034d4cd6bb97a2`
- `02d`: `a426dc8dbddee8777e7c503e33b10e0b6450a1be13509362a4a523b2321a2301`
- `02e`: `197135cc20a74d0a79719262501468e9c943a280dc021ac6cde6476161032ffe`
- `02f`: `3f9cb15a666e07a8eb573605b56d6c7417c527ec4ec5642887d6df59d37535f5`
- `02g`: `12b28782649ab9dd16ce8c52b27c20ff88f3194de5b65b96da5a85ec6747c82b`
