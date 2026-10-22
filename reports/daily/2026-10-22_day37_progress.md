# MSc Thesis Advisor Progress — Day 37

**Date:** 2026-10-22

**Research topic:** Improving Causal Reasoning–Action
Faithfulness in Vision–Language–Action Models for
Robotic Manipulation

## Research Focus

Validated the checkpoint-specific preprocessing and
action postprocessing used by the pretrained SmolVLA
policy, then executed real normalized CPU inference.

## Completed Experiments

**1. Normalization investigation**

Confirmed that SmolVLA uses mean/std normalization
for robot states and predicted actions.

**2. Checkpoint processor restoration**

Identified and restored the checkpoint's saved
preprocessor, postprocessor, and normalization tensors.

The eight-dimensional state statistics and
seven-dimensional action statistics were consistent
between the saved processors.

The restored pipelines produced numerically identical
outputs to the factory-reconstructed processors
under the tested CPU inputs.

**3. Actual model inference**

Strictly loaded all 788 pretrained model tensor
entries and ran `predict_action_chunk()` on a
recorded LIBERO observation after applying the
saved normalization pipeline.

Generated finite raw and postprocessed action
chunks of shape **[1,50,7]**.

An independent audit verified all 350 predicted
values in each array and confirmed the checkpoint's
saved action-unnormalization transformation.

Maximum raw-to-postprocessed difference:
**1.955114**

Peak CPU process RSS:
**1790 MiB**

## Main Result

**Genuine pretrained SmolVLA inference with the
checkpoint's saved preprocessing and postprocessing
has been successfully demonstrated.**

This advances the work beyond Day 36, when the
policy generated actions without checkpoint-specific
normalization statistics.

## Current Limitations

The generated actions have not been executed inside
LIBERO, and task success has not been evaluated.

Action units, controller compatibility, tokenizer
provenance and non-oracle reasoning generation
remain unverified.

Adapter conditioning is disabled.
G5/G6/G7 remain unverified.
Training readiness is false.
Optimizer steps remain zero.

## Next Steps

Investigate LIBERO's seven-dimensional action-space
contract, controller scaling and clipping behavior,
gripper semantics, and action-chunk execution rules.

After these conditions are established, prepare
a controlled and reproducible LIBERO rollout.

No causal reasoning–action faithfulness improvement
is claimed at the current stage.
