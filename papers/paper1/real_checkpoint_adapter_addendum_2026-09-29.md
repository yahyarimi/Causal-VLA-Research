# Paper 1 — September 29 Real-Checkpoint Adapter Addendum

**Status:** Preliminary methods and technical validation evidence.
**Prepared:** September 29, 2026.

This document supplements, rather than replaces,
`adapter_methods_addendum_2026-09-28.md`.

## 1. Research question and technical objective

The thesis studies whether intermediate reasoning representations
can be connected to robot action generation without relying solely
on reasoning text appended to a natural-language task instruction.

The immediate engineering objective was to establish a separately
supplied reasoning-adapter pathway within the actual pretrained
SmolVLA policy and test whether that pathway could affect action
predictions under controlled inputs.

This stage is an integration and sensitivity demonstration,
not a demonstration of learned causal reasoning-action faithfulness.

## 2. Conditioning interface

The existing prototype accepts five categorical reasoning-field
identifiers and projects their combined representation into the
SmolVLA state-conditioning dimension.

For the tested pretrained checkpoint, the projected dimension
is 960.

Conceptually, the intervention is additive:

    h_state_conditioned = h_state + Delta_theta(r)

where `h_state` is the original projected state representation,
`r` contains five categorical identifiers, and `Delta_theta`
is the separately specified adapter output.

The integration uses a temporary hook on
`policy.model.state_proj`. The hook is removed after each
conditioned inference.

The natural-language instruction was held unchanged. No
reasoning text was appended to it in these experiments.

## 3. Reproducible experimental setup

The experiments reused:

- Archived LIBERO-Spatial task-0 state-0 observation.
- The original task instruction without compiled reasoning.
- Archived flow-matching noise seed 20260925.
- A single unchanged local pretrained SmolVLA checkpoint.
- Existing LIBERO and pretrained policy preprocessing.
- CPU execution with bfloat16 autocasting.
- The first seven-dimensional normalized and postprocessed
  action as the reported model output.

Archived noise-array SHA-256:

`e79d607fd829d99b2e308088cd3260b4fcef71f34c2e9b5b9db0c8c386f4079c`

Each inference condition was preceded by policy reset and
independent input preprocessing.

Eleven actual pretrained-checkpoint first-action inferences
were recorded across Blocks 1–3.

No adapter-training steps or simulator actions occurred.

## 4. Three-stage technical validation

### 4.1 Original-instruction baseline

Two separately reset predictions from the actual pretrained
checkpoint produced exactly identical first actions.

The archived observation and noise fingerprints were verified,
and a separate saved-artifact checker rejected four invalid
reports.

This establishes the reference output for later comparisons.

### 4.2 Zero-initialized adapter integration

Three conditions were evaluated: unmodified checkpoint,
checkpoint with a zero-initialized adapter, and restored
unmodified checkpoint.

All three first-action predictions matched the Block 1
reference exactly.

The adapter hook was invoked once during the conditioned run,
then removed. Nine execution-time acceptance checks passed;
the subsequent independent saved-artifact verifier rejected
five invalid reports.

This establishes baseline preservation under zero adapter
output in the tested real-checkpoint configuration.

### 4.3 Fixed, nonzero conditioning probe

An untrained probe was initialized deterministically.
Its parameters were frozen before the full-checkpoint
experiment and were not modified in response to results.

Probe parameter SHA-256:

`7f14caeacecc9ae8d2a569a434d45f5618ad36077672b06b43f48ce3c146e3dd`

The two categorical inputs were:

- Input A: `[0, 0, 0, 0, 0]`
- Input B: `[0, 1, 0, 0, 0]`

Only the categorical `e_t` identifier differed.

The six prespecified conditions were: unmodified baseline,
zero adapter, fixed nonzero probe A, fixed nonzero probe B,
exact repeat of probe A, and restored unmodified baseline.

The adapter parameters, archived observation, task instruction,
preprocessing, initial noise, and pretrained policy parameters
were fixed across the nonzero input comparison.

## 5. Preliminary quantitative findings

The action differences were calculated as Euclidean distances
between corresponding first-action vectors.

| Controlled comparison | Normalized action L2 | Postprocessed action L2 |
|---|---:|---:|
| Nonzero adapter A versus original baseline | 0.534454846213 | 0.146366214769 |
| Nonzero adapter B versus nonzero adapter A | 0.542338997084 | 0.161583914040 |

The first comparison measures sensitivity to adapter activation.
The second measures sensitivity to changing one categorical input
under the same fixed adapter parameters.

The nonzero probe A repeat was exact.

The baseline, zero-adapter, and restored-baseline predictions
matched the original reference exactly.

Eleven Block 3 experimental-validity checks passed. A separate
saved-artifact verifier reconstructed the small probe, recomputed
all four action metrics, and rejected seven deliberately
corrupted reports.

Across the three blocks, 16 independent negative-test cases
were recorded as passed.

## 6. Interpretation and validity boundaries

The results support technical feasibility of separately
supplied conditioning in the actual SmolVLA action pathway.

They also demonstrate prediction sensitivity to a prespecified
single-field categorical input change under the tested,
deterministically initialized adapter.

They do not show that the synthetic categorical values represent
independently verified physical entities or causal explanations.

The adapter was not trained on robot demonstrations. No evidence
of improved semantic correctness, learned causal
reasoning-action faithfulness, closed-loop success, or
generalization is claimed from these experiments.

The evidence concerns one archived observation, one archived
noise tensor, and first-action predictions.

Execution-time assertions support hook invocation and
runtime parameter integrity. Independent saved-artifact checks
can recompute recorded file and action fingerprints, but cannot
retrospectively reproduce an in-memory hook invocation.

The historical reasoning-compiled prompt experiments remain a
different experimental condition and should not be treated as
numerically identical to the original-instruction baseline.

## 7. Next methodology requirements

The next study must define a semantically reviewed reasoning-field
vocabulary and a reproducible data-labeling interface.

It must specify the adapter-training objective, parameter-freezing
contract, data splits, optimization configuration, held-out
metrics, and negative controls before examining test results.

A learning experiment should compare original-instruction
baseline, appropriate text-based controls, zero-adapter control,
and trained-adapter conditions under matched observations and
noise. Its reasoning-field interventions require semantic
validation rather than merely different numeric IDs.

Multi-state and multi-seed evaluation and actual simulator
rollouts must be reported separately from first-action
prediction sensitivity.

## 8. Evidence and reproducibility

The authoritative consolidated record is:

`outputs/day14/08_crossblock_evidence_audit.json`

Primary source reports:

- `outputs/day14/01_real_checkpoint_baseline.json`
- `outputs/day14/03_zero_adapter_real_integration.json`
- `outputs/day14/05_fixed_probe_adapter_preflight.json`
- `outputs/day14/06_real_fixed_probe_inference.json`

Independent verification records:

- `outputs/day14/02_real_checkpoint_baseline_verification.txt`
- `outputs/day14/04_zero_adapter_integration_verification.txt`
- `outputs/day14/07_real_fixed_probe_verification.txt`

The historical September 28 implementation addendum remains
unchanged.
