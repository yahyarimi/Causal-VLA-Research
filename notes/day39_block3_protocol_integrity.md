# Day 39 — Block 3: Synthetic Protocol Integrity

## Research objective

Investigate whether an offline, synthetic observation–action
protocol can enforce session continuity, reject certain replay
attempts and identify inconsistent state histories.

The work does not evaluate real robotic task performance or
SmolVLA causal reasoning–action faithfulness.

## Experimental results

| Step | Scope | Negative tests |
|---|---|---:|
| 3A | Single-session replay, nonce, camera-role and action binding | 15 |
| 3B | Interleaved multi-session sequencing and binding | 20 |
| 3C | Cross-process state restoration and rollback diagnostics | 13 |
| 3D | Snapshot version/reference continuity | 14 |
| 3E | Synthetic state-transition history integrity | 15 |
| **Total** | **Synthetic-only investigations** | **77** |

All 77 recorded negative tests rejected their specified invalid
conditions.

## Step 3A — Stateful fixture validation

One synthetic session rejected replayed observation and action
packets, mismatched identifiers, action-bound violations and
swapped camera roles against a trusted test fixture.

These tests do not authenticate physical cameras or actual
policy observations.

## Step 3B — Multi-session sequence integrity

Two synthetic sessions were interleaved. Four synthetic
actions were accepted once, while stale and cross-session
packet substitutions were rejected.

This establishes fixture behavior within one in-memory
validator, not correctness under concurrent production use.

## Step 3C — Cross-process restoration

Synthetic session snapshots were transferred between fresh
Python 3.10 and Python 3.12 processes. Restoration from the
latest state preserved tested replay rejections.

An older valid snapshot permitted acceptance of an action
already consumed in a later state.

Thus, correct restoration does not establish rollback
resistance or durable storage.

## Step 3D — Version-reference checking

A coordinator-supplied synthetic version and digest detected
stale or divergent snapshots while the reference remained
current.

When both snapshot and reference were rolled back, the older
pair was accepted.

No independently trusted monotonic counter or authenticated
reference was established.

## Step 3E — Transition-history integrity

Eight synthetic events across two sessions were checked for
legal transition ordering, predecessor fingerprints,
session state, and observation-action correspondence.

Fifteen malformed or inconsistent histories were rejected.

A fully rewritten but internally consistent event chronology
was rejected against the original head reference, but accepted
when a matching replacement reference was supplied.

Therefore, hash-chain consistency is not proof of authentic
historical events.

## Interpretation and limitations

Block 3 supports the feasibility of synthetic state-machine
validation and cross-interpreter serialization, but does not
establish production security or real robotic causality.

The protocol has not verified independent trusted anchors,
rollback-resistant persistence, concurrent writers, production
nonce freshness, source-authenticated camera identities, or
actual observation-to-action provenance.

Real LIBERO BDDL equivalence, simulator restoration,
camera/state continuity, model-controller calibration and
SmolVLA-LIBERO runtime integration remain unresolved.

## Research decision

Block 3 may be closed as an offline synthetic protocol
investigation. Further work should return to primary
robotics integration provenance and causal evaluation
requirements without authorizing live action dispatch.

- G5/G6/G7: UNVERIFIED.
- Global policy-input enforcement: UNVERIFIED.
- Global adapter enforcement: UNVERIFIED.
- Runtime action adapter: NOT AUTHORIZED.
- LIBERO rollout: NOT AUTHORIZED.
- Adapter conditioning: DENIED.
- Task success: NOT EVALUATED.
- Training readiness: FALSE.
- Optimizer steps: ZERO.
