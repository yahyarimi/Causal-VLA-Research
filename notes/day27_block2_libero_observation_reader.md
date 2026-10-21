# Day 27 Block 2 — Controlled LIBERO Observation Reader

Starting Git commit: `86190cd`.

## Objective

Implement and test a controlled, read-only source-bound
reader for current-timestep LIBERO-Spatial observations.

## Verified Results

- Opened a real local LIBERO-Spatial HDF5 TRAIN episode.
- Selected episode `demo_0`, timestep `19`.
- Read two camera frames and two robot-state arrays.
- Associated the receipt with the selected dataset file,
  episode, timestep, and locally computed payload hashes.
- Confirmed deterministic fingerprints on repeated reads.
- Passed twelve negative tests.
- Rejected invalid paths, episodes, and timesteps.
- Kept expert actions, rewards, dones, and gold reasoning
  outside the reader's returned observations.

## Scientific Interpretation

The reader establishes a reproducible relationship between
the returned arrays and the local HDF5 read operation.

This is stronger evidence of local data access than
caller-supplied observation dictionaries alone.

However, a locally generated SHA-256 receipt is not an
independent authentication of the original dataset.
The receipt is not cryptographically signed or anchored
to an externally trusted acquisition record.

The current implementation also does not establish a
security guarantee against malicious concurrent changes
to filesystem paths or underlying dataset files.

No claim is made about live sensor capture, actual physical
capture time, or the authenticity of downstream tensors.

The test harness used approved TRAIN annotation metadata
to choose a test transition. That annotation metadata
was not supplied to the observation reader.

## Remaining Work

- Evaluate receipt-to-policy-input consistency.
- Examine filesystem race and source-substitution risks.
- Verify isolation when converting observations to
  model-ready tensors.
- Continue denying all unverified reasoning sources.
- Do not authorize learned training prematurely.

## Gate Status

- Local HDF5 read consistency: **VERIFIED**.
- Original dataset authenticity: **UNVERIFIED**.
- Live sensor provenance: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.

## Artifact Integrity

- Reader SHA-256: `e4c77ff2a62618110357360ba5eddb73392c8e8e51d6deb14fd706e9b60744bb`.
- Test SHA-256: `08d26b44c92a7aeb39a0597e57d537304d00a09cced950f60a70aa5c1462c1cb`.
- Evidence SHA-256: `ddd7c73636d249a8590a707618ca9c512f2b8786a3aa755eb9b6b13cd7f63d4c`.

Day 27 Block 3 will investigate source-to-tensor
continuity and GPU adapter isolation.
