# Day 33 Block 1 — Non-Oracle Reasoning and Inference Audit

**Audit recorded:** 2026-10-22T18:30:15.511708+08:00

**Starting Git commit:** `907477c`

## Research Objective

Inspect the available reasoning and policy-inference
interfaces to distinguish existing representations
from a genuine non-oracle inference-time generator.

The broader MSc thesis investigates causal
reasoning–action faithfulness in robotic manipulation.

## Research Baseline

Day 32 closed with 129 passing negative tests.
Runtime instruction authentication, global adapter
enforcement and full SmolVLA integration remained
unverified.

## Source Audit

- Tracked Python files: **237**
- Runtime/source modules: **30**
- Experiment modules: **207**
- Parsing failures: **ZERO**
- Selected reasoning and inference modules inspected:
  **10**

## Existing Relevant Components

### Reasoning Representations

`src/reasoning/learned_state_adapter.py`
contains reasoning-ID validation, embedding operations
and the reviewed state-projection adapter interface.

Reasoning IDs used in prototype tests are not proof
of genuine inference-time reasoning generation.

### Reasoning Loss

`src/causal_vla/reasoning_loss.py`
contains reasoning-head and loss-related interfaces.

Their presence does not establish a trained
non-oracle reasoning predictor.

### Policy Interfaces

`src/policies/vla_policy_interface.py`
contains policy abstractions and mock policies.

`src/policies/openvla_policy.py`
contains OpenVLA-related policy abstractions.

These are relevant to future integration inspection,
but this audit did not demonstrate live SmolVLA inference.

### Authorization Boundaries

The previously implemented inference-source,
temporal provenance and centralized adapter
authorization boundaries remain present.

## Static Source Findings

- Reasoning-ID lexical matches: **26**
- Reasoning-generator lexical matches: **2**
- Oracle-reference lexical matches: **8**
- Static `select_action` calls in source modules:
  **0**
- Static `from_pretrained` calls in source modules:
  **0**
- Static `generate_reasoning` calls in source modules:
  **0**
- Static `register_forward_hook` calls in source modules:
  **1**
- Static central authorization call sites:
  **3**

Keyword matches and static call-site inventories
are discovery evidence, not complete data-flow proofs.

An absent call in a tracked source file does
not establish that dynamic calls or installed
external library functionality are absent.

## Source-Level Oracle Risk

Possible leakage categories requiring verification:

- Offline gold reasoning or reference annotations.
- Expert demonstration actions.
- Future observations or robot states.
- Evaluation outcomes and success signals.
- Unauthenticated task instructions.
- Predicted outputs derived from future information.

This audit found source-level terminology relevant
to some categories, but did not establish executable
leakage or prove an oracle-free runtime pipeline.

## Non-Oracle Reasoning Requirements

A future reasoning generator must use only information
causally available at the point of inference.

Permissible candidates may include current images,
current robot state and appropriately sourced task
instructions, subject to separate verification.

Offline reasoning labels, future data and
demonstration actions must not become inference inputs.

Reasoning tensor shape, vocabulary, dtype and device
must be verified independently of source trust.

Tensor compatibility alone is insufficient
to authorize adapter conditioning.

## Scientific Restrictions

- Non-oracle reasoning generator: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

This was a read-only source audit. It did not
load a model or run a research-training experiment.

## Evidence Integrity

- Audit script SHA-256: `614167f30e8dc0be147659e1e2b802fc680b140c591512fcabcdab74bf5582ac`
- Structured evidence SHA-256: `40b4c0498572726ac6f66faadfa8695fcaf1ca5237a57bee1b0fe9227fe17195`

## Day 33 Block 2 Direction

Develop a non-oracle reasoning-source contract
that classifies input origin and causal availability.

Reject offline gold labels, expert actions,
future information and unsupported generator claims.

Keep all authorization interfaces fail-closed;
a source contract must not pretend to generate
reasoning predictions or permit adapter injection.

Investigate real inference feasibility separately.
