# MSc Thesis Advisor Progress Summary — Day 33

**Reporting date:** 2026-10-22

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Focus

Investigated non-oracle reasoning-source requirements
and CUDA compatibility of the existing
reasoning-adapter prototype.

## Work Completed

Audited 237 tracked Python files to identify
reasoning representations, available policy interfaces
and potential inference-time data dependencies.

Implemented a diagnostic-only reasoning-source contract
that rejects unsupported generator claims, offline
reasoning labels, expert actions, future observations
and caller-supplied authorization assertions.

Reopened a real LIBERO-Spatial TRAIN observation
and verified recorded observation tensor values
after transfer to CUDA.

## Experimental Results

- **79 reasoning-source negative tests passed on CPU.**
- **4 CPU adapter regression tests passed.**
- **79 reasoning-source rejection tests repeated in Block 3.**
- **19 CUDA adapter negative tests passed.**
- **181 recorded passing negative test cases in total.**

The repeated tests are counted as separate executions,
not independent security guarantees.

The isolated CUDA experiment verified:

- Reasoning-ID tensor shape: `[1, 5]`
- Projection output shape: `[1, 960]`
- Adapter output shape: `[1, 960]`

The tested projection and adapter parameters
remained unchanged.

## Main Finding

The new contract separates diagnostic reasoning
source consistency from actual non-oracle
inference-time reasoning generation.

Tensor compatibility was demonstrated,
but no genuine reasoning generator or
reasoning-conditioned SmolVLA inference was verified.

## Important Limitations

No full SmolVLA checkpoint was loaded.

Installed LeRobot metadata reported
0 SmolVLA-related Python paths;
this does not prove the package is unavailable.

No improvement in manipulation task success
or causal reasoning–action faithfulness
has yet been demonstrated in these experiments.

The runtime instruction provenance and
global adapter-enforcement requirements
remain unresolved.

## Recommended Next Research Direction

Inspect the actual installed LeRobot package
layout and SmolVLA inference interfaces.

Then identify a feasible non-oracle reasoning
prediction pathway using only causally
available observations and legitimate
task information.

Preserve adapter denial until the
necessary source, integration and research
gate requirements are independently met.

## Research Gate Status

- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Oracle-free inference data flow: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
