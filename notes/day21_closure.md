# Day 21 Closure

**Scheduled research date:** October 6, 2026.

**Actual closure date:** October 14, 2026.

Day 21 established the verified real train/validation/test split.

The split uses complete demonstration episodes as indivisible units.

Global split:

- train: 400 episodes / 49,510 transitions;
- validation: 50 episodes / 6,167 transitions;
- test: 50 episodes / 6,073 transitions.

All 500 episodes and all 61,750 valid transitions are represented
exactly once.

Episode overlap is zero.

Transition overlap is zero.

The split is deterministically reproducible from the pinned SHA256
procedure and seed.

The 10 accepted real annotations inherit their source episode split:

- train: 8;
- validation: 1;
- test: 1.

No annotation-specific episode reassignment occurred.

G1 — Field Semantics: **VERIFIED**.

G2 — Ground-Truth Annotations: **VERIFIED**.

G3 — Leakage-Safe Splits: **VERIFIED**.

G4-G7 remain **UNVERIFIED**.

Training readiness remains **FALSE**.

No model inference, learned-adapter training, or simulator rollout
occurred during Day 21.
