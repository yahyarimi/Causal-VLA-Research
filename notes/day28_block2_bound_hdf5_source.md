# Day 28 Block 2 — Descriptor-Bound LIBERO Source

**Catch-up reporting date:** 2026-10-13

**Actual execution record:** 2026-10-22T14:53:57.985184+08:00

**Starting Git commit:** `f0e2e80`

The catch-up date is an administrative reporting label.
The experiment was not backdated to October 13, 2026.

## Objective

Test an opened-file-descriptor approach for local LIBERO
HDF5 observations and inspect task-instruction metadata
without granting unverified inference authority.

## Verified Results

- Opened a TRAIN HDF5 file relative to an opened directory.
- Used Linux `O_NOFOLLOW` protections.
- Passed an existing file object to HDF5.
- Recorded opened-file device and inode identities.
- Read current observations from episode `demo_0`,
  timestep `19`.
- Confirmed local repeated-read consistency.
- Identified the HDF5 `problem_info.language_instruction`.
- Found exact text agreement with the offline annotation.
- Passed all seventeen negative tests.
- Tested symbolic-link rejection in a temporary directory.

## Source Security Interpretation

Opening the HDF5 source through a previously opened file
descriptor reduces exposure to pathname substitution
between separate pathname checks and file opening.

The approach does not independently authenticate the
dataset's original acquisition or eliminate every form
of concurrent modification or filesystem race.

The source reader and receipt do not provide a signed
or independently trusted dataset provenance record.

## Instruction Metadata Interpretation

The HDF5 `problem_info` attribute contains a language
instruction matching the offline approved reference.

This verifies agreement between two local records;
it does not establish authentic runtime instruction
provenance or authorize conditioning on that metadata.

Instruction metadata remains separate from the returned
observation arrays. Expert actions and gold reasoning
are excluded from the source reader.

## Research Restrictions

- Original dataset authenticity: **UNVERIFIED**.
- Actual physical capture time: **UNVERIFIED**.
- Runtime instruction provenance: **UNVERIFIED**.
- Complete filesystem race protection: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.

## Artifact Integrity

- Reader SHA-256: `75f3c85157e8e02ae8c815295cb242fc9486fdf3af80fa74408dc6ec49669232`.
- Test SHA-256: `5576f3bf4d6cf93a49f7831a75f1077908ed2b7c2fee57213c1c16c73096d651`.
- Evidence SHA-256: `c70df5b604eec705b95f7758e00affb9f27fd0c4079193d7c08e15acf4fb7f3e`.

Day 28 Block 3 will investigate source-bound tensor
continuity and guarded GPU isolation.
