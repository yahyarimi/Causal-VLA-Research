# Day 26 Block 3 — GPU Temporal Adapter Safety

Starting Git commit: `290a250`.

## Objective

Test whether the new temporal adapter guard rejects
unauthorized reasoning inputs while preserving the
tested projection and adapter parameters.

## Implementation

- Added a fail-closed temporal adapter contextmanager.
- Connected it to the Day 26 self-attested provenance checks.
- Executed diagnostics on an RTX 3050 CUDA device.
- Used a small frozen projection and reasoning adapter.
- Performed no optimizer or training operation.

## Verified experimental results

- All fourteen guarded-interface tests passed.
- Future and stale timestep claims were rejected.
- Cross-episode and incorrect-role claims were rejected.
- Modified image, robot-state, and task payloads were rejected.
- Expert-action and gold-reasoning injections were rejected.
- Externally supplied reasoning IDs were denied.
- A forged image with recomputed matching self-attested
  metadata remained unauthorized.
- Projection outputs remained exactly unchanged.
- Projection and adapter parameters remained unchanged.
- No unexpected forward hooks or gradients were introduced.

## Interpretation

The tests demonstrate fail-closed behavior within the
new guarded temporal adapter interface.

They do not authenticate actual camera capture origin,
physical timestep, or instruction provenance.

Matching payload hashes and claimed timestamps establish
internal consistency only. A caller controlling both the
payload and the metadata can generate consistent forgeries.

The historical direct prototype hook is not globally
disabled by this interface. Full SmolVLA inference
integration was not tested during this block.

## Scientific restrictions

- Authenticated sensor origin: **UNVERIFIED**.
- Actual timestep provenance: **UNVERIFIED**.
- Validated non-oracle reasoning generator: **UNVERIFIED**.
- Global adapter integration safety: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5: **UNVERIFIED**.
- G6: **UNVERIFIED**.
- G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.

## Evidence integrity

- Guard SHA-256: `cd21de6a0ee60ee538b617d748bf8fcd953c36e58ab4fa22e3375ec531dc7c5e`.
- Test SHA-256: `f044dc3614ce9b09461ad5daeafa4ca78e08613df29960433a371713cfba12f9`.
- Evidence SHA-256: `385704e57ba7902502a5d67c614515e07dbc2d7cbf56aee2c40a9544c56ef50a`.

Block 4 must consolidate the final gate review,
daily research report, and advisor-ready progress update.
