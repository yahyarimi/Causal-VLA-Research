# Day 33 Block 2 — Non-Oracle Reasoning Source Contract

**Experiment executed:** 2026-10-22T18:34:51.958191+08:00

**Starting Git commit:** `7a44601`

## Research Objective

Develop a diagnostic reasoning-source contract that
distinguishes locally consistent LIBERO observations
from genuine inference-time reasoning generation.

This research supports the MSc thesis:

*Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.*

## Implementation

Created:

`src/reasoning/non_oracle_reasoning_source.py`

The module includes:

- `DiagnosticReasoningSourceClaim`
- `DiagnosticReasoningSourceDecision`
- `build_local_diagnostic_reasoning_claim`
- `audit_local_diagnostic_reasoning_source`
- `require_non_oracle_reasoning_source`
- `require_reasoning_conditioning_from_source`

The contract reuses the existing instruction-acquisition
boundary and remains deny-by-default.

## Real Dataset Evidence

The experiment reopened a local LIBERO-Spatial
TRAIN observation:

- Episode: `demo_0`
- Timestep: `19`
- Instruction SHA-256:
  `0a91f8c396de41e282d3640365a14df8f0090791bbf2c2eb917423f4779752a9`
- Observation SHA-256:
  `662a1a56f025b46d3299dc1ec3867547004ba80bdf05252e269e8cdbcce65a19`
- Local binding SHA-256:
  `d193ac853f2946b32e81b70dc7098eb1c0d1562aa02c4be9cbad68ae3b61ebe8`

These values agree with earlier local evidence.

Matching local records do not establish a
trusted live robot instruction source.

## Negative-Path Verification

**79 reasoning-source negative tests passed.**

The test categories covered:

- 32 untrusted reasoning-content cases.
- 15 unsupported authentication and causal-availability assertions.
- 16 direct source, episode and fingerprint substitutions.
- 9 contaminated instruction-acquisition claims.
- 7 additional malformed-source and authorization denials.

The experiment rejected unsupported reasoning
inputs involving offline gold annotations,
expert actions, future information,
evaluation feedback, and caller-supplied
reasoning or generator claims.

## Adapter Regression Verification

**Four CPU adapter regression tests passed.**

The reviewed boundaries were:

1. Central adapter authorization.
2. Historical direct adapter injection.
3. Guarded inference adapter injection.
4. Guarded temporal adapter injection.

The tested projection and adapter parameters
remained unchanged.

No tested forward-hook registration attempts occurred.

**Total Block 2 negative tests: 83 passed.**

## Scientific Interpretation

The implemented contract separates diagnostic
source consistency from verified reasoning generation.

It does not implement a genuine inference-time
reasoning predictor.

It does not establish live causal availability
or oracle-free data flow across a complete policy.

It does not verify full SmolVLA inference integration
or global adapter enforcement.

The current experiments do not demonstrate
improved robotic manipulation performance or
causal reasoning-action faithfulness.

## Research Gates

- Local diagnostic consistency:
  **VERIFIED IN TESTED SCOPE**
- Source negative tests: **79 PASSED**
- Adapter regression tests: **4 PASSED**
- Total Block 2 negative tests: **83 PASSED**
- Live causal availability: **UNVERIFIED**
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

## Artifact Integrity

- Contract SHA-256: `c12e31ebf08e547f68bdec432157af97c92ac4a2d57bd241550d732736cfc4bc`
- Experiment SHA-256: `af440e36fb5d31138b365a9bd9de0424bc352e8a1d3f9442cfa9766416a56ac4`
- Evidence SHA-256: `57fc7b3f25976d412fa9a3bec6f600eaacbf0dd5ec6882f9dd96dcafb6fc8a2b`

## Next Research Activity

Day 33 Block 3 will investigate CUDA reasoning
tensor compatibility and SmolVLA inference
feasibility without promoting tensor validity
into source trust or adapter authorization.
