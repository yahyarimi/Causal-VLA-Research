"""
September 29 — Block 4 documentation generation.

Generates a Paper 1 addendum and an October 1 midterm evidence
snapshot from the audited September 29 reports.

Does not modify historical experiments or earlier paper addenda.
Safe to rerun when generated documents remain identical.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day14"

AUDIT_PATH = OUT / "08_crossblock_evidence_audit.json"
BASELINE_PATH = OUT / "01_real_checkpoint_baseline.json"
ZERO_PATH = OUT / "03_zero_adapter_real_integration.json"
PREFLIGHT_PATH = OUT / "05_fixed_probe_adapter_preflight.json"
PROBE_PATH = OUT / "06_real_fixed_probe_inference.json"

PAPER_PATH = (
    ROOT
    / "papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md"
)

MIDTERM_PATH = (
    ROOT
    / "reports/midterm/2026-10-01_evidence_snapshot.md"
)

DAILY_PATH = ROOT / "reports/daily/2026-09-29.md"
LEDGER_PATH = ROOT / "notes/paper1/claim_evidence_ledger.md"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def write_new_or_identical(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = content.rstrip() + "\n"

    if path.exists():
        existing = path.read_text(encoding="utf-8")

        if existing != content:
            raise RuntimeError(
                f"Existing document differs. Review manually: {path}"
            )

        print("Verified existing:", path.relative_to(ROOT))
        return

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)

    print("Created:", path.relative_to(ROOT))


def append_section_once(path, heading, section):
    if not path.is_file():
        raise FileNotFoundError(path)

    existing = path.read_text(encoding="utf-8")

    if heading in existing:
        if existing.count(heading) != 1:
            raise RuntimeError(
                f"Duplicate section heading found: {heading}"
            )

        print("Section already present:", heading)
        return

    revised = existing.rstrip() + "\n\n" + section.strip() + "\n"

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(revised, encoding="utf-8")
    temporary.replace(path)

    print("Updated:", path.relative_to(ROOT))


audit = read_json(AUDIT_PATH)
baseline = read_json(BASELINE_PATH)
zero = read_json(ZERO_PATH)
preflight = read_json(PREFLIGHT_PATH)
probe = read_json(PROBE_PATH)

assert audit["schema_version"] == "day14_crossblock_evidence_audit_v1"
assert audit["full_checkpoint_first_action_inferences_recorded"] == 11
assert audit["adapter_training_steps_recorded"] == 0
assert audit["simulator_actions_recorded"] == 0

assert audit["baseline_repeats_exact"] is True
assert audit["zero_adapter_identity_preserved"] is True
assert audit["fixed_probe_repeat_exact"] is True
assert audit["restored_baseline_exact"] is True

assert audit["adapter_trained_on_demonstrations"] is False
assert audit["reasoning_id_semantics_independently_validated"] is False
assert audit["robotic_task_success_evaluated_today"] is False

assert len(zero["checks"]) == 9
assert len(probe["checks"]) == 11
assert all(zero["checks"].values())
assert all(probe["checks"].values())

assert (
    preflight["adapter_parameter_sha256"]
    == probe["adapter_parameter_sha256_before"]
    == probe["adapter_parameter_sha256_after"]
    == audit["probe_parameter_sha256"]
)

# Verify the evidence map still matches the files on disk.
for relative_path, expected_hash in audit["evidence_file_sha256"].items():
    source = ROOT / relative_path

    assert source.is_file(), f"Missing audited evidence: {relative_path}"
    assert sha256_file(source) == expected_hash, (
        f"Audited evidence changed: {relative_path}"
    )

metrics = audit["sensitivity_measurements"]

for name, value in metrics.items():
    assert np.isclose(
        value,
        probe["diagnostics"][name],
        rtol=0,
        atol=1e-12,
    ), f"Metric mismatch: {name}"

activation = metrics["normalized_probe_activation_l2"]
id_change = metrics["normalized_reasoning_id_change_l2"]
physical_activation = metrics["postprocessed_probe_activation_l2"]
physical_id_change = metrics["postprocessed_reasoning_id_change_l2"]

probe_hash = audit["probe_parameter_sha256"]
noise_hash = audit["source_noise_array_sha256"]

paper = f"""# Paper 1 — September 29 Real-Checkpoint Adapter Addendum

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

`{noise_hash}`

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

`{probe_hash}`

The two categorical inputs were:

- Input A: `{probe["reasoning_ids_a"]}`
- Input B: `{probe["reasoning_ids_b"]}`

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
| Nonzero adapter A versus original baseline | {activation:.12f} | {physical_activation:.12f} |
| Nonzero adapter B versus nonzero adapter A | {id_change:.12f} | {physical_id_change:.12f} |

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
"""

midterm = f"""# October 1 Midterm — Evidence Snapshot

**Prepared:** September 29, 2026.
**Purpose:** Supervisor-facing progress evidence for the planned
October 1 research review.

This is a preparation document. It does not claim that the
October 1 review or the September 30 manuscript draft has
already been completed.

## Research direction

Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

The current implementation work investigates a separately
supplied reasoning representation within SmolVLA's action
generation pathway.

## Verified September 29 progress

| Work package | Evidence | Current status |
|---|---|---|
| Original-instruction pretrained baseline | Two exactly matching, independently reset first-action predictions | Verified |
| Zero-initialized adapter integration | Actual state-projection hook; original prediction preserved | Verified |
| Fixed nonzero probe integration | Actual pretrained prediction changes under adapter activation | Verified |
| Single-field ID sensitivity | Only `e_t` ID changed under fixed probe parameters | Observed |
| Reproducibility | Exact probe repeat and restored baseline | Verified |
| Cross-block provenance | Observation, noise and checkpoint fingerprints agree | Verified |

The independently recomputed first-action L2 differences are:

- Adapter activation, normalized: **{activation:.12f}**
- Single-field ID change, normalized: **{id_change:.12f}**
- Adapter activation, postprocessed: **{physical_activation:.12f}**
- Single-field ID change, postprocessed: **{physical_id_change:.12f}**

The cross-block audit records 11 actual pretrained-checkpoint
first-action inferences, 16 previously passed independent
negative-test cases, and 11 fingerprinted evidence files.

No adapter training or simulator actions occurred in these
September 29 experiments.

## What the current results establish

A zero-initialized adapter can be temporarily integrated into
the real pretrained policy while exactly preserving the
original prediction.

A fixed, untrained nonzero adapter can affect the policy's
first action. Changing one categorical input under unchanged
adapter parameters also affects that prediction in the tested
configuration.

These results establish technical conditioning-pathway
feasibility and controlled action sensitivity.

## Important limitations

The current categorical identifiers are synthetic probes,
not independently validated semantic annotations.

No adapter has yet been trained on real demonstrations.

These results do not establish improved causal
reasoning–action faithfulness, robotic task success, or
generalization.

September 29's experiments used one archived state and one
archived noise tensor, with only the first action reported.

Historical text-compiled reasoning experiments must remain
distinguishable from these original-instruction experiments.

## Next methodological decisions

1. Define and independently review the five-field reasoning
   vocabulary and annotation guidelines.
2. Specify a supervised training-data interface and leakage-safe
   train/validation/test separation.
3. Fix the adapter optimization objective, the frozen pretrained
   parameter contract, and negative controls before training.
4. Evaluate held-out reasoning/action consistency and action
   predictions across multiple states and fixed noise seeds.
5. Evaluate closed-loop robot performance separately, if a
   suitable simulator protocol is established.

These are proposed next steps, not completed outcomes.

## Material for the review

Methods/results addendum:

`papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md`

Prior implementation addendum:

`papers/paper1/adapter_methods_addendum_2026-09-28.md`

Consolidated evidence:

`outputs/day14/08_crossblock_evidence_audit.json`

Technical notes:

- `notes/day14_block1_original_instruction_baseline.md`
- `notes/day14_block2_zero_adapter_integration.md`
- `notes/day14_block3_fixed_probe_sensitivity.md`

The cross-block source fingerprints and saved-artifact
verification results should accompany any numerical claims
in the midterm presentation.
"""

daily_heading = "## Block 4 — Cross-Block Consolidation and Writing Preparation"

daily_section = """## Block 4 — Cross-Block Consolidation and Writing Preparation

The September 29 cross-block audit reopened the archived
observation, noise, checkpoint file, and prior experiment reports.

It verified shared provenance and cross-experiment controls,
recomputed the four reported first-action sensitivity metrics,
and checked the previous independent-verification logs.

The audit recorded 11 pretrained-checkpoint first-action
inferences, zero training steps, zero simulator actions,
16 prior passed negative-test cases, and 11 fingerprinted
evidence files.

A separate manuscript addendum and an October 1 midterm
evidence snapshot were prepared from the audited results.

These documents preserve the distinction between demonstrated
technical conditioning feasibility and outstanding supervised
learning and causal-faithfulness evaluation.

Block 4 documentation prepared; final independent document
verification and Git checkpoint remain required.
"""

ledger_heading = "## September 29 — Consolidated Real-Checkpoint Evidence"

ledger_section = """## September 29 — Consolidated Real-Checkpoint Evidence

Supported claim:
The original-instruction pretrained baseline is repeatable;
zero-adapter integration preserves the first action exactly;
and a fixed untrained nonzero adapter produces measurable
action sensitivity under an isolated categorical-ID change.

The consolidated audit independently rechecked source hashes
and saved action metrics across the September 29 experiments.

Scope:
Eleven real-checkpoint first-action predictions; one archived
observation; one fixed noise array; no adapter training; no
simulator execution.

Not supported:
Independently validated semantics of synthetic reasoning IDs,
learned causal reasoning-action faithfulness, improved robotic
task success, or generalization.

Evidence:
papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md
reports/midterm/2026-10-01_evidence_snapshot.md
outputs/day14/08_crossblock_evidence_audit.json
"""

# Check both destination documents before writing either.
for path, content in ((PAPER_PATH, paper), (MIDTERM_PATH, midterm)):
    if path.exists():
        if path.read_text(encoding="utf-8") != content.rstrip() + "\n":
            raise RuntimeError(
                f"Existing destination differs: {path.relative_to(ROOT)}"
            )

write_new_or_identical(PAPER_PATH, paper)
write_new_or_identical(MIDTERM_PATH, midterm)

append_section_once(DAILY_PATH, daily_heading, daily_section)
append_section_once(LEDGER_PATH, ledger_heading, ledger_section)

print()
print("Paper 1 addendum:", PAPER_PATH.relative_to(ROOT))
print("Midterm snapshot:", MIDTERM_PATH.relative_to(ROOT))
print("Audited evidence files checked:", len(audit["evidence_file_sha256"]))
print("PAPER 1 AND MIDTERM DOCUMENT GENERATION: PASS")
