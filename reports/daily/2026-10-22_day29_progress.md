# MSc Thesis Progress — Day 29

**Reporting date:** 2026-10-22

**Research topic:** Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Completed Work

Implemented a local observation–instruction consistency
contract linking LIBERO-Spatial observations and HDF5
instruction metadata from the same descriptor-bound source.

Verified continuity from the local record to
SmolVLA-shaped image and robot-state tensors.

## Experimental Results

- 25 observation–instruction negative tests passed.
- 21 instruction–tensor negative tests passed.
- 6 GPU adapter guard tests passed.
- Tested projection output and adapter parameters unchanged.
- Expert actions and gold reasoning excluded from inference
  observation data.

## Current Limitations

Local agreement is not proof of independent dataset
authenticity or authenticated runtime task instructions.

Non-oracle reasoning generation, full SmolVLA inference
integration and global adapter safety remain unverified.

No learned training was performed.

## Next Research Direction

Develop a trusted runtime instruction boundary and assess
global adapter-hook bypass risks before attempting
reasoning-conditioned policy inference.

## Gate Status

**G5/G6/G7:** UNVERIFIED

**Training readiness:** FALSE

**Optimizer steps:** ZERO
