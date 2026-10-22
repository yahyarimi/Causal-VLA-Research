# MSc Thesis Advisor Progress — Day 36

**Date:** 2026-10-22

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation

## Research Focus

Investigated whether the local pretrained SmolVLA
checkpoint could generate genuine actions from
recorded LIBERO-Spatial visual, robot-state and
language observations.

## Completed Work

**Inference input preparation:** Executed SmolVLA
CPU preprocessing and verified a local strict
five-tensor input boundary. Ten tests successfully
rejected malformed or unapproved inputs.

**Architecture verification:** Constructed SmolVLA
on the PyTorch meta device and compared its state_dict
against the local checkpoint. All 788 parameter keys
and shapes matched.

**Model loading:** Successfully loaded and strictly
assigned all 788 actual checkpoint tensor payloads
to the CPU model.

**Actual policy inference:** Invoked the real
`predict_action_chunk()` method with the recorded
LIBERO observation and produced a finite float32
action tensor of shape **[1,50,7]**.

The CPU inference subprocess reported a peak RSS
of approximately **1,791 MiB**.

## Main Result

**Genuine unconditioned SmolVLA policy inference
was successfully demonstrated.**

This establishes the feasibility of generating
pretrained-model action predictions in the local
environment.

It does not yet establish correctness of the actions,
valid normalization, or success in a LIBERO rollout.

## Current Limitations

- Canonical tokenizer provenance: UNVERIFIED
- Action normalization and scaling: UNVERIFIED
- Task success: NOT EVALUATED
- Live instruction authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global input enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Next Steps

Verify action postprocessing and normalization,
establish reproducible observation-to-action
inference, then integrate controlled LIBERO
rollouts to assess actual manipulation performance.

The reasoning–action faithfulness component will
be introduced only after its independent causal
and non-oracle evidence requirements are satisfied.
