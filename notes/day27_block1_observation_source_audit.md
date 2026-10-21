# Day 27 Block 1 — Observation-Source Ownership Audit

Starting commit: `83c74ea`.

## Objective

Identify real data-reading code and distinguish it from
caller-supplied metadata and tensors.

## Verified Source-Level Findings

- An existing experiment directly opens LIBERO HDF5 files.
- Camera observations and robot states are indexed at `t`.
- Expert action chunks are separate supervised targets.
- Dataset selection uses annotation-derived task-file and
  episode identifiers.
- Task instructions originate from offline annotation records.
- Existing inference inputs are checked against a known schema.
- Existing temporal claims and payload hashes are self-attested.

## Trust Boundaries

### Direct LIBERO reader

The source code demonstrates a direct HDF5-reading pathway.

It does not establish independent ownership of the underlying
dataset bytes or their original acquisition provenance.

A future reader can bind returned tensors to a specific open
HDF5 file and read operation, but this must be implemented
and tested rather than assumed.

### Caller-supplied tensors

Passing schema checks does not authenticate input origin.

Self-attested episode IDs, timestamps and hashes can all
be reproduced by a caller who controls the payload.

### Runtime robot sensors

An authenticated live capture pathway was not identified.

### Gold annotations and expert actions

Gold reasoning is restricted to offline reference use.
Expert action chunks are supervised training targets,
not permissible inference-time reasoning inputs.

## Day 27 Block 2 Requirements

- Implement a controlled, read-only LIBERO observation reader.
- Verify requested task file, episode and timestep.
- Bind diagnostics to the actual HDF5 read operation.
- Keep caller-supplied metadata distinct from reader-produced
  observation evidence.
- Reject unapproved dataset paths and input fields.
- Avoid accessing future observations, expert actions and gold
  reasoning labels in the inference-input reader.
- Do not claim original dataset authenticity merely because
  an HDF5 read and local fingerprint match.
- Keep adapter conditioning denied.

## Gate Status

- Dataset-origin authentication: **UNVERIFIED**.
- Live sensor authentication: **UNVERIFIED**.
- Physical capture timestep: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.
