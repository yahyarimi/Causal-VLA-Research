# Day 19 Block 3 — Real-Transition Protocol Validation Pilot

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `ec0ce25`.

## Purpose

This block constructs real LIBERO evidence packets for testing the
five-field semantic annotation protocol.

It does **not** generate or accept reasoning labels.

## Pilot design

The pilot uses all 10 LIBERO-Spatial task files.

For this first controlled protocol test:

- one fixed real episode (`demo_0`) is selected per task;
- three transitions are selected from each episode;
- sampling locations are approximately 20%, 50%, and 80% through
  the episode;
- therefore 30 real transition evidence packets are produced.

These positions provide temporal coverage only.

They must not be interpreted as approach/grasp/transport/place
stage labels.

## Evidence packet contents

Each packet contains:

- task-level language instruction;
- current agent-view image;
- current eye-in-hand image;
- current end-effector state;
- current gripper state;
- current joint state;
- the recorded 7-D expert action;
- next-step observations;
- reward and done values;
- provenance information and hashes.

The RGB arrays are exported as stored in the HDF5 files without
semantic interpretation or geometric transformation.

## Annotation state

Every reasoning field remains unset:

`q = null`

`e = null`

`rho = null`

`u = null`

`g = null`

Therefore these are evidence packets, not annotations.

Candidate annotations: **0**.

Accepted annotations: **0**.

Human-reviewed annotations: **0**.

## Integrity rules

The language instruction remains task-level context only.

Temporal sampling position is not a semantic stage label.

The next observation is offline review evidence only and cannot
become current policy input.

Gripper intention remains inside `u`.

No sixth reasoning field is permitted.

The raw `-1/+1` final action channel is not mapped to open/close
because that sign convention remains unresolved.

## Readiness

G1–G7 remain **UNVERIFIED** after packet construction.

Training readiness remains **FALSE**.

No model inference, training, or simulator rollout occurred.
