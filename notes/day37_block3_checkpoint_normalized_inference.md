# Day 37 Block 3 — Genuine Checkpoint-Normalized SmolVLA Inference

**Experiment date:** 2026-10-22

**Starting commit:** `074aa4a`

## Research Objective

Demonstrate that the genuinely pretrained SmolVLA
policy can generate action predictions from a recorded
LIBERO observation after restoring the checkpoint's
saved preprocessing and postprocessing pipelines.

No robot actions were executed and no task success
was evaluated.

## Preflight

Verified the successful Day 36 model-inference baseline,
the Day 37 checkpoint-statistics discoveries, and the
saved/factory processor numerical parity results.

## Real Model Execution

An isolated offline CPU subprocess:

1. Constructed the verified SmolVLA model architecture.
2. Strictly loaded all 788 checkpoint tensor entries.
3. Restored the serialized preprocessor.
4. Restored the serialized postprocessor.
5. Loaded the recorded LIBERO visual and state observation.
6. Executed checkpoint-packaged state normalization.
7. Selected only the five allowed inference tensors.
8. Invoked the genuine `predict_action_chunk()` method.
9. Generated a finite raw action tensor [1,50,7].
10. Applied the restored checkpoint action postprocessor.
11. Generated a finite postprocessed action tensor [1,50,7].

### Recorded model output

| Measurement | Raw | Postprocessed |
|---|---:|---:|
| Shape | [1,50,7] | [1,50,7] |
| Minimum | -2.08141732 | -1.01755714 |
| Maximum | 2.52483249 | 1.02162790 |
| L2 norm | 18.47360257 | 9.31966189 |

Maximum raw-to-postprocessed absolute difference:

**1.95511353**

Peak recorded subprocess RSS:

**1790 MiB**

## Independent Formula Verification

The original checkpoint's saved mean/std tensors
were loaded independently of the inference subprocess.

For every one of the 350 action values,
the saved postprocessed result agreed numerically with:

`raw_action * checkpoint_action_std + checkpoint_action_mean`

Maximum independently recomputed formula difference:

**0.0000000000**

## Action Channel Diagnostics

The seven output columns are referred to by dimension
index only, as the precise robot-control meanings and
units have not yet been independently established.

| Index | Raw minimum | Raw maximum | Post minimum | Post maximum |
|---|---:|---:|---:|---:|
| 0 | -1.96068 | 2.52483 | -0.59507 | 0.90992 |
| 1 | -0.54924 | 0.57092 | -0.12102 | 0.30290 |
| 2 | -1.96640 | 2.27319 | -0.96489 | 0.92058 |
| 3 | -1.70749 | 1.97830 | -0.06647 | 0.07818 |
| 4 | -2.08142 | 0.82700 | -0.12630 | 0.05807 |
| 5 | -0.74638 | 0.81106 | -0.06342 | 0.05801 |
| 6 | -0.96911 | 1.07259 | -1.01756 | 1.02163 |

These ranges are diagnostic observations, not
proof of correct action units, physical feasibility,
or LIBERO control compatibility.

## Scientific Interpretation

Day 36 established genuine model action generation
without checkpoint-associated normalization statistics.

Day 37 Block 3 now establishes genuine policy inference
with the checkpoint's saved state normalization and
action unnormalization, under the tested offline CPU setup.

This is stronger evidence of correct checkpoint
inference-pipeline execution.

It is not a demonstration of successful robotic
manipulation or improved reasoning-action faithfulness.

## Outstanding Scientific Restrictions

- Original training-dataset provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- Physical action units/control semantics: UNVERIFIED
- LIBERO action calibration: UNVERIFIED
- Live instruction authenticity: UNVERIFIED
- LIBERO task success: NOT EVALUATED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Global policy-input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Next Research Priorities

1. Review the LIBERO action-space interface and control semantics.
2. Establish the meaning and units of each predicted action dimension.
3. Investigate action-chunk temporal execution; the policy
   generates 50 steps but is configured with n_action_steps=1.
4. Reproduce normalized action predictions using controlled seeds.
5. Integrate a controlled observation-only LIBERO rollout
   only after action-interface compatibility is verified.
6. Keep reasoning-adapter conditioning disabled until
   the relevant causal and non-oracle gates pass.

## Evidence SHA-256

- Preflight evidence: `edf86519e43cfb9fed0edfbc352f4e4b1c95551a3a9bd5bf2e8d69299d07899d`
- Normalized inference evidence: `6b92f5f67746d354978c421e80b83de3a9e23754521d64656277d21978a3fadf`
- Checkpoint saved action statistics: `7008ba73c73887e5a7e631d478de9563ec5a0c51b7f0327f2530d7326c4b039e`
