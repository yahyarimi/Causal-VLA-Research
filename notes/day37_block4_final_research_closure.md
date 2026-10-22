# Day 37 Block 4 — Final Scientific Closure

**Research date:** 2026-10-22

**Closure recorded:** 2026-10-22T22:49:26.287214+08:00

**Starting commit:** `f57d7a4`

## Completed Work

Day 37 completed four research blocks:

1. Tokenizer and normalization audit.
2. Checkpoint statistics and serialized processor restoration.
3. Real checkpoint-normalized SmolVLA policy inference.
4. Final evidence verification and research reporting.

## Verified Milestones

- Saved checkpoint processor artifacts: VERIFIED
- State mean/std statistics: VERIFIED
- Action mean/std statistics: VERIFIED
- Serialized CPU processor restoration: VERIFIED IN TEST
- Preprocessor output parity: VERIFIED IN TEST
- Action postprocessor parity: VERIFIED IN TEST
- Actual pretrained normalized inference: VERIFIED IN PILOT
- Strict model loading: 788 tensor entries
- Raw action tensor: [1,50,7]
- Postprocessed action tensor: [1,50,7]
- Independent unnormalization formula error: 0.0
- Maximum raw/postprocessed difference: 1.95511353

## Restrictions

- Original training-dataset provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- Physical/control action semantics: UNVERIFIED
- LIBERO rollout: NOT EXECUTED
- Task success: NOT EVALUATED
- Reasoning–action faithfulness improvement: NOT VERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Day 38 Direction

Inspect and validate LIBERO action-space semantics
and action-chunk execution before controlled rollout.

## Evidence Fingerprints

- `day36`: `63d58e4ebe92c5a9048096c5bce366bfbaf5b3acfae0001c280e0e23b2aa1944`
- `block1`: `4970a464b0611f139a42481aa35d8c217ee45fe1cc7483b8e1ae93f2e0312775`
- `block1_typed`: `861b574aabe618ce412fde98ba0588c004cf7d7a32ad7a1a6a1d4d9afddb5b80`
- `block2_assets`: `dd2ac199e672f0ad9a6240640fb45d9d8215d3572cb6339f6ab0609096503fbe`
- `block2_factory`: `24271acbea202967a33bd61349a969b09a1fe6a6af8c93a086034d4cd6bb97a2`
- `block2_restored`: `197135cc20a74d0a79719262501468e9c943a280dc021ac6cde6476161032ffe`
- `block2_input`: `3f9cb15a666e07a8eb573605b56d6c7417c527ec4ec5642887d6df59d37535f5`
- `block2_output`: `12b28782649ab9dd16ce8c52b27c20ff88f3194de5b65b96da5a85ec6747c82b`
- `block3_preflight`: `edf86519e43cfb9fed0edfbc352f4e4b1c95551a3a9bd5bf2e8d69299d07899d`
- `block3_inference`: `6b92f5f67746d354978c421e80b83de3a9e23754521d64656277d21978a3fadf`
- `block3_audit`: `24cebd7b1b2d0d6d7f5985dc319a8a32ca1277cbdecd02431f0916aaedf1e3f1`
