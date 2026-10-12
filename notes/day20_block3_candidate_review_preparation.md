# Day 20 Block 3 - Candidate Annotation Review Preparation

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution:** October 13, 2026.

**Starting checkpoint:** `2dc79d6`.

## Purpose

Prepare the ten real five-field candidate annotations for independent
evidence review before any ground-truth acceptance.

## Review evidence

Each candidate receives a dedicated review page containing:

- two preceding same-episode observations (`t-2`, `t-1`);
- the candidate/current observation at `t`;
- the next observation at `t+1` for offline review only;
- both agent-view and eye-in-hand RGB images;
- the recorded expert action at `t`;
- reward and done at `t`;
- candidate `(q,e,rho,u,g)`;
- field confidence;
- candidate-generation evidence notes;
- explicit independent-review questions.

## Future-state safeguard

`t+1` is shown only to evaluate whether the expected state `g` and
other candidate interpretations are consistent with what followed.

It is not current-time policy input and was not used as candidate
generation evidence.

## Annotation status

Candidate annotations: **10**.

Accepted ground-truth annotations: **0**.

All gripper intentions remain `uncertain`.

The action[6] `-1/+1` open-close sign convention remains unresolved.

No candidate is automatically accepted.

## Gate status

G1 Field Semantics: **VERIFIED**.

G2 Ground-Truth Annotations: **UNVERIFIED**.

G3-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, training, or simulator rollout occurred.
