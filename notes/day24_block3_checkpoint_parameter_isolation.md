# Day 24 Block 3 — Adapter Checkpoint and Parameter Isolation

Starting Git commit: `a104e13`.

## Experimental configuration

- Five semantic fields: `(q, e, rho, u, g)`.
- TRAIN-derived categorical vocabulary sizes: `(5, 4, 5, 6, 5)`.
- Eight approved TRAIN reference annotations available.
- All TRAIN gripper labels remain uncertain and masked.
- Compute: NVIDIA GeForce RTX 3050 Laptop GPU.
- Device: `cuda`.
- Reported GPU memory: 3770 MiB total.

## Checkpoint verification

- Saved and reloaded a zero-initialized adapter using safetensors.
- All initial parameter tensors matched exactly after reload.
- The zero-initialized adapter output was preserved exactly.
- A deliberately modified adapter parameter was serialized.
- The synthetic nonzero output survived exact checkpoint reload.
- Three negative tests passed: missing parameter, incompatible
  parameter shape, and changed checkpoint bytes.
- Temporary checkpoint files were cleaned automatically.

## Parameter isolation

- Tested a frozen 32-to-960 linear surrogate projection.
- The frozen surrogate received no gradients.
- The adapter's final projection received synthetic gradients.
- Tested model parameters remained unchanged without updates.
- No optimizer was created or stepped.

## Scientific limitations

- Synthetic parameter changes are **not learned updates**.
- The synthetic gradient objective is **not native action loss**.
- No full pretrained SmolVLA model was loaded in this block.
- Day 23 separately verified native-loss diagnostic adapter
  gradients and complete pretrained-parameter integrity.
- No trained adapter checkpoint has been validated.
- No approved non-oracle reasoning input source exists yet.
- Offline gold-reference inputs must not be silently used
  as if they were available during deployment.
- No model-performance or causal-faithfulness improvement
  has been demonstrated by these tests.

## Gate decision

- Initialized checkpoint round-trip: **VERIFIED**.
- Synthetic nonzero checkpoint round-trip: **VERIFIED**.
- Frozen-surrogate isolation: **VERIFIED**.
- Learned adapter checkpoint round-trip: **UNVERIFIED**.
- G5 overall: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.

## Evidence integrity

- Script SHA-256: `da569b48e84903e29b8eb8f9f97bb2b5f47d7557a557abe09c7f0a8a7c1e6a25`.
- JSON SHA-256: `5f92c379df375fd7d422c3b3f71a7ac20ab787efbe0e2e567bc89df0ba17b533`.
- Initial parameter fingerprint: `e23277cadef98ce1d2fcee74861efc8df5ed14c8eb49f98b3bda21d20ac0d2f6`.
- Synthetic parameter fingerprint: `1e651fa24b0b268cbd9011663b9420c20907142b5aac2912cc0e5fdede911467`.
- Initial checkpoint SHA-256: `82e1c8e7c15377795cf018be990487a7777c6713b155e7c3d4f4a0cfcc0ad6fc`.
