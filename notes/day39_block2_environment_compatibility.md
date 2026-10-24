# Day 39 — Block 2: Environment and Dependency Compatibility

## Research Objective

Assess whether the existing SmolVLA inference and LIBERO
simulation environments provide a feasible foundation for
future integration without altering their installed packages.

This block used dependency inspection, isolated import
tests, and synthetic-only communication experiments.

No real LIBERO rollout, trained action adapter, simulator
action execution, or model training was performed.

## Step 2A — Dependency Inventory

Two independent environments were confirmed:

- smolvla_local: Python 3.12.13
- causal_vla: Python 3.10.13

The environments have substantially different packages,
including versions of PyTorch, Transformers and NumPy.

This establishes differences, not incompatibility.

## Step 2B — Declared Dependency Requirements

The selected distributions were audited using installed
requirement metadata.

Both environments showed zero unsatisfied applicable
requirements under the performed checks.

This does not establish complete compatibility of every
installed package, optional extra or native library.

## Step 2C — Isolated Runtime Imports

Six isolated import probes succeeded:

- torch
- transformers
- lerobot
- numpy
- mujoco
- robosuite

The imports were tested in their respective environments.

Successful imports do not establish an integrated
SmolVLA-LIBERO runtime.

## Step 2D — Synthetic Two-Process Exchange

A deterministic stub demonstrated bidirectional exchange
between Python 3.10 and Python 3.12.

The synthetic protocol represented:

- Two camera tensors, each [3,256,256].
- One eight-dimensional robot state.
- One [1,50,7] synthetic action chunk.
- One selected action step.
- Fingerprints and strict packet structure.

Nine malformed packets were rejected.

The synthetic actions were never dispatched to a simulator.

## Step 2E — Protocol Integrity Diagnostics

Nine further malformed observation and action packets
were rejected.

However, the existing stateless prototype accepted:

1. A repeated previously accepted action packet.
2. An observation with swapped camera payloads.

The deterministic stub returned an unchanged action
fingerprint after camera swapping.

This establishes limits of the synthetic protocol and stub.
It does not prove the behavior of pretrained SmolVLA.

## Interpretation

The two-process architecture is technically plausible,
and selected dependency imports and synthetic serialization
have been verified.

However, shape checks, fingerprints and nominal controller
bounds are insufficient to establish semantic observation
identity, stateful replay prevention or causal
observation-action correspondence.

No deployment or runtime action adapter is authorized.

## Outstanding Work

- Stateful replay protection.
- Semantic camera identity binding.
- Observation-to-action provenance and sequence binding.
- Message authenticity and cross-process timing.
- LIBERO BDDL and initialization equivalence.
- MuJoCo environment reconstruction.
- Runtime controller calibration.
- Verified causal reasoning-action research gates.

## Scientific Decision

Block 2 is closed as an offline compatibility and
synthetic-protocol investigation.

Continue evidence gathering without executing a live
LIBERO rollout.

- G5/G6/G7: UNVERIFIED.
- Runtime action adapter: NOT AUTHORIZED.
- Adapter conditioning: DENIED.
- Live LIBERO rollout: NOT AUTHORIZED.
- Task success: NOT EVALUATED.
- Training readiness: FALSE.
- Optimizer steps: ZERO.
