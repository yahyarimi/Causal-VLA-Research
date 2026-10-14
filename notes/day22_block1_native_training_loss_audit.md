# Day 22 Block 1 — Native SmolVLA Training/Loss Audit

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `2dfc285`.

## Purpose

Locate the actual SmolVLA/LeRobot source used in the current
environment before designing any reasoning-loss integration.

This block is static/read-only source inspection.

## Environment

- Python executable: `/home/abbayahayya/miniconda3/envs/smolvla_local/bin/python`
- LeRobot importable: `True`
- LeRobot version: `0.6.1`

## Primary SmolVLA source candidate

`/home/abbayahayya/msc_thesis/third_party/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py`

The source contains a forward definition, action-related code,
and loss-related code requiring detailed semantic tracing before
any modification is justified.

## Training-loop candidates

- `/home/abbayahayya/msc_thesis/third_party/lerobot/src/lerobot/scripts/lerobot_train.py`
- `/home/abbayahayya/msc_thesis/project/experiments/day22/01_audit_native_smolvla_training_path.py`
- `/home/abbayahayya/msc_thesis/project/experiments/day13/03_test_learned_reasoning_adapter.py`
- `/home/abbayahayya/msc_thesis/project/experiments/day13/04_independent_adapter_audit.py`
- `/home/abbayahayya/msc_thesis/third_party/lerobot/src/lerobot/policies/vqbet/vqbet_utils.py`

## Scientific status

This discovery pass does not yet establish the exact native loss
semantics or the exact reasoning-supervision integration point.

No model weights were loaded.

No forward pass was executed.

No loss was numerically computed.

No backward pass or optimizer step occurred.

No SmolVLA source was modified.

## Gate status

G1: VERIFIED.

G2: VERIFIED.

G3: VERIFIED.

G4 Native Training Loss: UNVERIFIED.

G5-G7: UNVERIFIED.

Training readiness: FALSE.
