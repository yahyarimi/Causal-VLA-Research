# Day 15 — Block 2: Methodology and Experimental Protocol

Date: September 30, 2026

## Objective

Prepare a preliminary manuscript-quality methodology section
based on the implemented source code, historical diagnostics,
and verified real-checkpoint evidence.

## Research work completed

Created the methodology draft and a manifest containing the
SHA-256 fingerprints of 17 supporting source files.

Documented two distinct experimental pathways:

1. Historical reasoning-conditioned task-text compilation.
2. Separately supplied five-field adapter conditioning.

The historical prompt experiments cover five initial states,
three sampling-noise seeds, 15 state/seed groups, and 165
intervention/control comparison rows.

The September 29 real-checkpoint experiments record eleven
first-action inferences, with no adapter training or simulator
actions during those experiments.

## Resolved representation detail

The implemented state contains exactly five reasoning fields:

    r_t = (q_t, e_t, rho_t, u_t, g_t)

Gripper intention is represented within u_t.

The factual compact expression is 'approach gripper open'.
The gripper-intention intervention changes it to
'approach gripper closed', whereas action-intention reversal
changes it to 'move away gripper open'.

Both interventions replace the u_t ReasoningValue. Neither
introduces a sixth independent reasoning field.

## Implemented adapter

Five independent embedding tables produce 16 dimensions per
field. Their 80-dimensional concatenation passes through
LayerNorm, a linear layer, SiLU, and a final linear projection
into the tested checkpoint's 960-dimensional state-conditioning
representation.

The final projection is initialized to zero. The integration
uses a temporary state-projection forward hook with guaranteed
cleanup upon exiting its context manager.

The later fixed nonzero probe is deterministic and untrained.
Its synthetic categorical IDs have not undergone independent
semantic validation.

## Independent verification

Seventeen source fingerprints passed.

The independently verified implementation checks covered the
five-field representation, intervention mapping, adapter
architecture, experimental scope, frozen probe, first-action
measurements, and manuscript scientific limitations.

All ten deliberate in-memory rejection tests passed.

An initial verifier failure arose from an overly literal
Markdown whitespace-matching helper. The verifier was
corrected without changing the methodology manuscript or
underlying evidence, and the original failure log was preserved.

## Scientific boundaries

Prediction differences are not proof of physically appropriate
action direction or improved causal reasoning-action faithfulness.

No supervised adapter training, held-out learned-model
improvement, or full benchmark success is claimed.

The 25 earlier short-horizon simulator actions remain separate
infrastructure feasibility evidence.

## Evidence

- papers/paper1/methodology_draft_2026-09-30.md
- outputs/day15/04_methodology_source_manifest.json
- outputs/day15/04_methodology_generation.txt
- outputs/day15/05_methodology_verification.txt
- outputs/day15/05_methodology_verification_initial_failure.txt

## Next stage

Block 3 will consolidate the results and scientific discussion.
Historical prompt sensitivity, adapter engineering validation,
and outstanding training experiments must remain distinguishable.
