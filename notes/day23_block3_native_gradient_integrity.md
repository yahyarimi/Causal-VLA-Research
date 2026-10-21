# Day 23 — Block 3: Native Gradient and Weight Integrity

## Repository baseline

- Starting commit: `c7857b1`
- Branch: `main`
- Experiments: Day 23 scripts 04, 05 and 06

## Research objective

Verify that a project-local reasoning adapter can receive gradients
from the actual pretrained SmolVLA native flow-matching action loss,
while the pretrained policy remains frozen and unchanged.

No optimizer step or learned training was authorized.

## Experimental input

- Approved TRAIN packet: `task00_demo_0_slot1_t0019`
- Observation: real current-time LIBERO image and robot state
- Expert action chunk: 50 steps with 7 action dimensions
- Native action representation: padded to 32 dimensions
- Fixed flow-matching noise seed: 220709
- Fixed flow-matching time: 0.5
- Runtime: CPU, with a guarded subprocess
- Auxiliary adapter input: five historical diagnostic categorical IDs

The historical categorical IDs are **not** an approved encoding
of the Day 20 annotations.

## Experiment 04: Real state-projection diagnostic

The real checkpoint's `model.state_proj` tensors were reconstructed
without loading the complete pretrained model.

A controlled scalar probe established:

- Exact identity at zero-adapter initialization
- Nonzero final adapter-layer gradients
- Zero upstream adapter gradients at initialization
- No frozen state-projection parameter gradients
- Unchanged projection values
- Temporary hook removal

This diagnostic did **not** use the native flow-matching loss.

## Experiment 05: Native-loss adapter gradients

The full pretrained checkpoint and genuine native action objective
were used with real LIBERO observations and expert actions.

- Native flow-matching loss: 0.450864136219
- Adapter final-weight gradient norm:
  5.470762729645
- Adapter final-bias gradient norm:
  0.558316409588
- Frozen pretrained parameter gradients: absent
- Temporary adapter hook: removed
- Optimizer steps: zero
- Learned training: none

Native-loss gradient connectivity was verified for the
tested historical diagnostic adapter configuration.

## Experiment 06: Full in-memory parameter integrity

The same native forward/backward experiment was repeated.
All named pretrained parameters were fingerprinted
before and after backward.

- Pretrained parameter tensors: 788
- Pretrained parameter elements: 604,934,176
- Algorithm: SHA-256
- Before: `e85a01a9b1a4872667913f4f00d41343c5942027df006318c4de0a0f9eeec1cf`
- After: `e85a01a9b1a4872667913f4f00d41343c5942027df006318c4de0a0f9eeec1cf`
- Fingerprints identical: YES

This is evidence that the in-memory pretrained parameters
were unchanged throughout the tested backward experiment.
It is not evidence of checkpoint save/reload or an optimizer update.

## Controls and limitations

- The state-projection scalar test must not be described
  as native action-loss gradient evidence.
- Experiments 05 and 06 used native flow-matching loss.
- The adapter's real Day 20 semantic categorical encoding
  remains unverified.
- Nonzero native-loss gradients demonstrate computational
  connectivity, not improved robotic performance or
  causal reasoning–action faithfulness.
- No optimizer updates, learned checkpoints, or training
  outcomes were produced.
- Additional G5 gate review is still required.

## Evidence files

- `outputs/day23/04_real_projection_gradient_diagnostic.json`
- `outputs/day23/05_native_loss_adapter_gradient.json`
- `outputs/day23/06_native_loss_full_weight_integrity.json`
- `outputs/day23/05_native_loss_adapter_gradient.txt`
- `outputs/day23/06_native_loss_full_weight_integrity.txt`

## Gate status

- Block 3 native-gradient test: PASSED
- Block 3 full in-memory weight integrity: PASSED
- G5 overall: **UNVERIFIED**
- Training readiness: **FALSE**

Block 3 may be closed after the evidence is committed
and pushed. G5 final review belongs to Block 4.
