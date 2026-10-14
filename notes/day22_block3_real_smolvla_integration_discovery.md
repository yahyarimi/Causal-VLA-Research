# Day 22 Block 3 — Real SmolVLA Integration Discovery

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `86c2b7b`.

## Purpose

Identify the real local SmolVLA loading path and define the smallest
project-side verification strategy for G4.

## Native pathway

The real SmolVLA source still exposes the verified sequence:

`prefix -> suffix -> joint VLM/expert forward -> action projection -> native MSE`

The native action-loss equation will not be rewritten.

## Integration strategy

The preferred verification strategy is project-side instrumentation:

1. load an already available local pretrained SmolVLA checkpoint;
2. execute the native policy forward;
3. temporarily capture the real `prefix_out` representation from the
   existing joint VLM/expert forward;
4. evaluate the project-local five-field reasoning head;
5. combine it additively with the untouched native action loss;
6. test backward only;
7. perform no optimizer step.

This avoids modifying the third-party SmolVLA source for the G4 proof.

## Selected local checkpoint candidate

`/home/abbayahayya/msc_thesis/checkpoints/smolvla_libero`

This discovery artifact does not claim the candidate is usable until the
next verification actually loads it successfully.

## Current scientific boundary

No model weights were loaded.

No SmolVLA forward pass occurred.

No native SmolVLA loss was computed.

No real-prefix reasoning loss was computed.

No backward or optimizer step occurred.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED pending real forward verification.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
