# Paper 1 — September 28 Implementation Addendum

Status: Preliminary engineering methodology, not a new
robotics-performance result.

## Motivation

The existing pretrained diagnostic pathway serializes
researcher-defined reasoning fields into ordinary task text:

    a = pi_pretrained(I, C(L, r), epsilon)

This interface allows prompt-sensitivity measurements but does
not provide an independently learned reasoning input.

## Proposed trainable interface

The next-stage target is:

    a = pi_theta_phi(I, L, r, epsilon)

The existing policy is parameterized by theta, while phi denotes
a separately trainable reasoning-conditioning component.

For an initial implementation, the structured reasoning state
contains five categorical fields:

    r = (q, e, rho, u, g)

Each field receives a separate learned embedding. Their
concatenation is processed by a small projection network to
produce z_r.

The proposed injection is:

    h_s_conditioned = state_proj(s) + z_r

This modifies the existing state-conditioning representation
while leaving the original instruction tokens conceptually
separate from the reasoning-field input.

## Current implementation status

The project contains the first adapter implementation and
temporary state-projection hook.

The final adapter projection is initialized to zero.

Synthetic tests confirmed baseline preservation, trainability,
conditional downstream output variation, frozen stand-in model
integrity, and hook cleanup.

## Outstanding validation

Integration with the actual pretrained SmolVLA checkpoint
remains untested.

Training with real demonstrations, physical action-direction
validation, coherent reasoning interventions, held-out task
evaluation, and full closed-loop evaluation remain future work.

The synthetic tests do not establish an improvement in
reasoning-action faithfulness.

## Reproducibility

Implementation:
src/reasoning/learned_state_adapter.py

Synthetic test:
outputs/day13/04_learned_adapter_synthetic_test.json

Independent audit:
outputs/day13/05_independent_adapter_audit.json

Daily interpretation:
notes/day13_block4_research_consolidation.md
