"""
September 30 — Block 2 methodology drafting.

Produces a preliminary Paper 1 methodology section and a
fingerprinted source manifest.

All source evidence remains unchanged.
No model inference, optimization, or simulator execution.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DRAFT = (
    ROOT / "papers/paper1/methodology_draft_2026-09-30.md"
)

MANIFEST = (
    ROOT / "outputs/day15/04_methodology_source_manifest.json"
)

SOURCES = [
    "src/reasoning/reasoning_state.py",
    "src/reasoning/libero_task0_conditions.py",
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/fixed_probe_adapter.py",
    "experiments/day13/01_build_protocol_v2_registry.py",
    "outputs/day12/03_multiseed_verified_aggregate.json",
    "outputs/day12/04_field_component_diagnostics.json",
    "outputs/day12/06_field_control_sensitivity.json",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/05_fixed_probe_adapter_preflight.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day14/08_crossblock_evidence_audit.json",
    "papers/paper1/preliminary_methods_results_2026-09-27.md",
    "papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md",
    "papers/paper1/manuscript_blueprint_2026-09-30.md",
    "outputs/day15/01_manuscript_evidence_map.json",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_text(path):
    return (ROOT / path).read_text(encoding="utf-8")


def source_json(path):
    return json.loads(source_text(path))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def action(record, field):
    vector = np.asarray(record[field], dtype=np.float32)

    require(
        vector.shape == (7,) and np.isfinite(vector).all(),
        "Invalid recorded action vector",
    )

    return vector.astype(np.float64)


def l2(first, second, field):
    return float(
        np.linalg.norm(
            action(first, field) - action(second, field)
        )
    )


def write_new(path, content):
    require(
        not path.exists(),
        "Output already exists; refusing to overwrite: "
        + str(path),
    )

    temporary = path.with_name(path.name + ".tmp")

    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


print("=" * 76)
print("SEPTEMBER 30 — BLOCK 2 METHODOLOGY GENERATION")
print("=" * 76)

# ------------------------------------------------------------
# Verify source availability and protect historical documents.
# ------------------------------------------------------------

for relative_path in SOURCES:
    require(
        (ROOT / relative_path).is_file(),
        "Missing source: " + relative_path,
    )

require(
    not DRAFT.exists() and not MANIFEST.exists(),
    "Block 2 manuscript outputs already exist",
)

reasoning_code = source_text(SOURCES[0])
condition_code = source_text(SOURCES[1])
adapter_code = source_text(SOURCES[2])
fixed_code = source_text(SOURCES[3])

# The implemented representation has exactly five fields.
require(
    all(
        f'"{field}"' in reasoning_code
        for field in ("q_t", "e_t", "rho_t", "u_t", "g_t")
    ),
    "Five-field representation could not be confirmed",
)

# Inspect the actual condition declaration rather than inferring
# a nonexistent separate gripper field.
require(
    re.search(
        r'name="gripper_intention_change",\s*'
        r'kind="semantic",\s*field="u_t"',
        condition_code,
    ) is not None,
    "Gripper intervention is not confirmed as a u_t edit",
)

require(
    re.search(
        r'name="action_intention_reversal",\s*'
        r'kind="semantic",\s*field="u_t"',
        condition_code,
    ) is not None,
    "Action-intention reversal is not confirmed as a u_t edit",
)

for required in (
    'text="approach gripper open"',
    'text="approach gripper closed"',
    'text="move away gripper open"',
):
    require(
        required in condition_code,
        "Missing historical protocol phrase: " + required,
    )

require(
    'nn.LayerNorm(5 * embedding_dim)' in adapter_code
    and 'nn.Linear(5 * embedding_dim, hidden_size)' in adapter_code
    and 'nn.SiLU()' in adapter_code
    and 'nn.init.zeros_(self.projector[-1].weight)' in adapter_code
    and 'nn.init.zeros_(self.projector[-1].bias)' in adapter_code
    and 'state_projection.register_forward_hook' in adapter_code
    and 'handle.remove()' in adapter_code,
    "The documented adapter implementation differs from source code",
)

for required in (
    "VOCAB_SIZES = (2, 3, 2, 3, 2)",
    "EMBEDDING_DIM = 16",
    "FACTUAL_PROBE_IDS = (0, 0, 0, 0, 0)",
    "ENTITY_EDIT_PROBE_IDS = (0, 1, 0, 0, 0)",
    "PROJECTION_WEIGHT_STD = 0.01",
):
    require(
        required in fixed_code,
        "Fixed-probe specification mismatch: " + required,
    )

aggregate = source_json(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

baseline = source_json(
    "outputs/day14/01_real_checkpoint_baseline.json"
)

zero = source_json(
    "outputs/day14/03_zero_adapter_real_integration.json"
)

preflight = source_json(
    "outputs/day14/05_fixed_probe_adapter_preflight.json"
)

probe = source_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

audit = source_json(
    "outputs/day14/08_crossblock_evidence_audit.json"
)

prior_map = source_json(
    "outputs/day15/01_manuscript_evidence_map.json"
)

require(
    aggregate["audit_passed"] is True
    and aggregate["total_seed_state_groups"] == 15
    and aggregate["total_comparison_rows"] == 165
    and len(aggregate["per_condition"]) == 11,
    "Historical experimental scope does not match the manuscript",
)

require(
    len(prior_map["tracks"]) == 2
    and len(prior_map["claims"]) == 7,
    "Verified Block 1 evidence map is incomplete",
)

require(
    baseline["normalized_first_action_exact_repeat"] is True
    and baseline["postprocessed_first_action_exact_repeat"] is True,
    "Original-instruction baseline was not repeatable",
)

require(
    zero["all_checks_passed"] is True
    and len(zero["checks"]) == 9
    and all(zero["checks"].values()),
    "Zero-adapter integration acceptance checks failed",
)

require(
    probe["all_experimental_validity_checks_passed"] is True
    and len(probe["checks"]) == 11
    and all(probe["checks"].values()),
    "Fixed-probe experimental checks failed",
)

require(
    probe["adapter_is_trained"] is False
    and probe["semantic_equivalence_independently_validated"] is False
    and preflight["independent_semantic_validity_established"] is False,
    "The fixed-probe validity boundary changed",
)

require(
    baseline["original_instruction"]
    == zero["original_instruction"]
    == probe["original_instruction"],
    "The September 29 task instruction changed across conditions",
)

require(
    baseline["observation_file_sha256"]
    == zero["observation_file_sha256"]
    == probe["observation_file_sha256"],
    "The September 29 observation differs across conditions",
)

require(
    baseline["noise_array_sha256"]
    == zero["noise_array_sha256"]
    == probe["noise_array_sha256"],
    "The September 29 archived noise differs across conditions",
)

require(
    baseline["checkpoint_weights_sha256"]
    == zero["checkpoint_weights_sha256"]
    == probe["checkpoint_weights_sha256"],
    "The September 29 checkpoint differs across conditions",
)

require(
    preflight["adapter_parameter_sha256"]
    == probe["adapter_parameter_sha256_before"]
    == probe["adapter_parameter_sha256_after"],
    "Untrained fixed probe was not frozen",
)

require(
    (
        baseline["model_inferences"]
        + zero["model_inferences"]
        + preflight["model_inferences"]
        + probe["model_inferences"]
    ) == 11,
    "Unexpected September 29 inference count",
)

require(
    audit["adapter_training_steps_recorded"] == 0
    and audit["simulator_actions_recorded"] == 0,
    "Incorrect September 29 execution scope",
)

require(
    len(probe["records"]) == 6,
    "The saved fixed-probe comparison requires six conditions",
)

a, z, p, q, r, c = probe["records"]

metrics = {
    "normalized_probe_activation_l2": l2(
        p, a, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": l2(
        q, p, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": l2(
        p, a, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": l2(
        q, p, "postprocessed_first_action"
    ),
}

for name, value in metrics.items():
    require(
        np.isclose(
            value,
            audit["sensitivity_measurements"][name],
            atol=1e-12,
            rtol=0,
        ),
        "A saved action measurement could not be reproduced: " + name,
    )

# ------------------------------------------------------------
# Assemble the manuscript draft.
# ------------------------------------------------------------

draft = f"""# Paper 1 — Preliminary Methodology and Experimental Protocol

**Draft date:** September 30, 2026.

**Status:** Working manuscript section; not submitted or peer reviewed.

## 1. Research objective and experimental distinction

This study investigates how changes to explicitly represented task
reasoning affect the first predicted action of a pretrained
Vision–Language–Action (VLA) policy. The immediate methodological
objective is to establish controlled comparisons that distinguish
reasoning-condition changes from sampling stochasticity, lexical
variation, and changes in the policy's input interface.

We use two separate experimental pathways. The first serializes
researcher-defined reasoning fields into ordinary task text. The
second supplies categorical identifiers through a separate adapter
attached to the pretrained policy's state-conditioning representation.
Results from these pathways are reported separately.

The present methodology examines reproducibility, controlled
sensitivity, and technical integration. It does not assume that
action-vector differences establish semantic correctness or
reasoning–action faithfulness.

## 2. Evaluation system and archived observations

The evaluation uses a local pretrained SmolVLA checkpoint with
LIBERO-Spatial task-0 observations. The historical prompt-based
diagnostics use five archived initial observations and their two
camera views and robot-state inputs.

The September 29 adapter experiments use one of those archived
observations, state 0, with the original task instruction:

> {baseline["original_instruction"]}

Inference uses the checkpoint's preprocessing and postprocessing
pipeline. September 29's reference execution used CPU inference
with bfloat16 autocasting and reported the first seven-dimensional
normalized and postprocessed actions.

Postprocessed predictions must not be presented as separately
verified physical robot trajectories.

## 3. Five-field reasoning representation

The explicit experimental reasoning state is

    r_t = (q_t, e_t, rho_t, u_t, g_t)

where q_t represents the current subtask, e_t the target entity,
rho_t the spatial relation, u_t the intended action, and g_t the
expected resulting state.

In the historical text interface, a field stores a semantic
concept identifier and a human-readable surface realization.
These are represented separately in the experiment record.

This distinction supports two different comparisons: changing a
researcher-defined concept and changing the linguistic realization
of a concept. A lexical change is not automatically an independently
validated semantics-preserving paraphrase.

### 3.1 Historical gripper-intention condition

Gripper intention is represented within u_t; there is no sixth
reasoning field.

The factual compact u_t expression is:

    approach gripper open

Two distinct semantic conditions modify this same field:

| Diagnostic condition | Changed field | Replacement expression |
|---|---|---|
| Action-intention reversal | u_t | move away gripper open |
| Gripper-intention change | u_t | approach gripper closed |

Both are recorded as atomic interventions. Their intended
diagnostic targets differ, although both replace the whole
u_t ReasoningValue in the implementation.

The physical opening/closing meaning of the seventh action
component was not independently established in the historical
source audit. Changes in that component are therefore described
as command differences, not verified physical compliance.

## 4. Historical prompt-based diagnostic protocol

The initial interface passes a deterministic compilation of
the original task instruction L and reasoning state r to the
pretrained policy:

    a = pi_pretrained(I, C(L,r), epsilon)

Here I denotes the fixed observation, C is the deterministic
task-text compiler, and epsilon is the explicit action-sampling
noise supplied to SmolVLA.

The historical diagnostic design contains five researcher-defined
semantic intervention types: target-entity swap, spatial-relation
reversal, action-intention reversal, gripper-intention change,
and expected-state change.

The protocol also contains one original subtask paraphrase and
five localized lexical/surface controls. These are eleven
intervention/control comparisons against the factual condition
within each state/seed group.

Five archived states and three noise seeds (20260924, 20260925,
20260926) produce fifteen state/seed groups and 165 comparison
rows in the independently audited historical aggregate.

The revised protocol registry additionally records the factual
condition and an exact factual repeat, creating thirteen
registry conditions. The factual and repeat conditions are
controls, not two additional intervention categories.

### 4.1 Atomic intervention validity

An atomic edit replaces one designated reasoning field while
keeping the other fields unchanged. This isolates the selected
experimental edit but can produce a semantic contradiction with
the unchanged instruction or another reasoning field.

Consequently, atomic edits are controlled diagnostics rather
than necessarily coherent alternative plans. Future coherent
coupled interventions require a separately specified and
semantically reviewed protocol.

### 4.2 Lexical and tokenization controls

The historical factual compact prompt contains 45 active
language tokens. The original subtask paraphrase contains
46 active tokens and is not token-length matched.

Five additional localized lexical controls were selected to
maintain the factual prompt's active token count. Equal length
does not prove semantic equivalence.

The phrase 'ready gripping' was later treated as potentially
meaning-changing relative to 'ready grasp'. The original
three-control analysis and the exclusion sensitivity analysis
must therefore both be retained.

### 4.3 Paired stochasticity control

SmolVLA's action generation is stochastic under changes to
its flow-matching sampling noise. Within each paired factual
and intervened comparison, the archived observation and
sampling-noise realization are held fixed.

A paired difference is therefore calculated as

    delta_a = a(I, C(L,r_prime), epsilon)
              - a(I, C(L,r), epsilon)

where only the designated experimental condition changes.

The two additional noise realizations from the later multiseed
replication were archived as complete tensors. The original
run retained a noise fingerprint, but its complete tensor was
not separately archived during that original run. Later
fingerprint reproduction and original archival provenance
must be distinguished.

## 5. Separately supplied reasoning-adapter prototype

To investigate a conditioning route distinct from the task-text
compiler, a separate five-field categorical adapter was
implemented.

The adapter uses five independent embedding tables, each with
16 output dimensions. Their concatenation is 80-dimensional
and enters a projection network comprising LayerNorm, a
linear projection into the policy hidden size, SiLU, and a
final linear projection of the same hidden size.

For the evaluated pretrained checkpoint, the state-projection
hidden size is 960.

The adapter changes the projected state conditioning through
an additive residual:

    h_conditioned = state_proj(s) + Delta_phi(r)

The current implementation uses a bounded forward hook on
policy.model.state_proj. The hook checks the output shape,
batch consistency and device compatibility, and is removed
on exit from the context manager.

The final adapter projection weight and bias are initially
zero. This gives zero adapter output before training,
providing a baseline-preserving initialization.

This forward-hook arrangement is an integration prototype,
not a completed production training interface.

## 6. Real-checkpoint integration protocol

September 29's integration experiments keep the original
task instruction unchanged and do not append compiled
reasoning text to it.

Across the conditions, they use the same archived state-0
observation, checkpoint, preprocessing, and sampling-noise
tensor from seed 20260925.

The protocol contains three sequential tests.

### 6.1 Original-instruction reference

Two independent, reset real-checkpoint predictions establish
the original-instruction reference action. Their normalized
and postprocessed first actions match exactly.

### 6.2 Zero-adapter identity test

The real checkpoint is evaluated without an adapter, with
the zero-initialized adapter, and after the original pathway
is restored.

All three predictions match the original reference exactly.
The hook invocation, cleanup, checkpoint integrity and
state-projection integrity are checked at runtime.

### 6.3 Frozen nonzero sensitivity probe

A deterministic, untrained adapter is used to establish that
the separate conditioning pathway can influence real
checkpoint predictions.

Its five vocabulary sizes are (2, 3, 2, 3, 2), with
embedding dimension 16. The adapter is constructed under
initialization seed 20260929, then its final projection
weights receive a seeded nonzero initialization under seed
20260930 with standard-deviation multiplier 0.01.

The two synthetic inputs are:

    probe A = [0, 0, 0, 0, 0]
    probe B = [0, 1, 0, 0, 0]

Only the second categorical input, corresponding to the
e_t slot, changes. The fixed adapter parameters are not
optimized or updated in response to the resulting actions.

Six real-checkpoint conditions are recorded: original
baseline, zero adapter, probe A, probe B, exact repeat of
probe A, and restored original baseline.

The exact repeat and restored baseline provide reproducibility
and pathway-restoration controls.

The categorical values are synthetic probe identifiers,
not independently validated object annotations or causal
reasoning labels.

## 7. Diagnostic measurements

For two first-action vectors a and a_prime, the primary
prediction-sensitivity measure is

    D_action = ||a_prime - a||_2.

Historical prompt diagnostics additionally decompose
the seven-dimensional command into translation components
0:3, rotation components 3:6, and the absolute and signed
change of the seventh component.

The September 29 adapter report separately retains
normalized-action and postprocessed-action distances.
The two spaces must not be confused or pooled.

The independently recalculated technical probe differences
are:

| Comparison | Normalized first-action L2 | Postprocessed first-action L2 |
|---|---:|---:|
| Probe A versus original baseline | {metrics["normalized_probe_activation_l2"]:.12f} | {metrics["postprocessed_probe_activation_l2"]:.12f} |
| Probe B versus probe A | {metrics["normalized_reasoning_id_change_l2"]:.12f} | {metrics["postprocessed_reasoning_id_change_l2"]:.12f} |

The first comparison measures sensitivity to activating
the nonzero adapter. The second measures sensitivity to
changing one categorical input while holding adapter
parameters and other inputs fixed.

Action magnitude alone does not establish that the change
is physically correct or semantically appropriate.

## 8. Experimental integrity and reproducibility

The historical three-seed diagnostic aggregate contains
15 state/seed groups, eleven comparisons per group, and
165 recorded comparison rows.

September 29 records eleven real-checkpoint first-action
inferences across the original baseline, zero-adapter, and
fixed-probe experiments. The real-checkpoint integration
used nine zero-adapter acceptance checks and eleven
fixed-probe experimental-validity checks.

The September 29 tests involved zero adapter-training steps
and zero simulator actions. Their independent verification
records include sixteen deliberately invalid saved-artifact
rejection cases across the three experimental blocks.

The model, observation, noise and probe-parameter
fingerprints are retained in the archived evidence reports.
The consolidated evidence record is

    outputs/day14/08_crossblock_evidence_audit.json

The September 30 manuscript claim map is

    outputs/day15/01_manuscript_evidence_map.json

A separate source fingerprint manifest accompanies this
methodology draft.

## 9. Interpretation limits and next-stage requirements

The historical prompt experiments diagnose sensitivity
through a compiled task-text interface; they do not show
an independently learned reasoning-conditioning channel.

The September 29 experiments demonstrate the feasibility
of an additive adapter-conditioning pathway in the actual
pretrained checkpoint, baseline preservation with zero
adapter output, and controlled prediction sensitivity
under a frozen synthetic categorical probe.

They do not demonstrate supervised adapter learning,
independently verified reasoning semantics, improved
causal reasoning–action faithfulness, task success, or
generalization.

Earlier short-horizon simulator experiments recorded 25
genuine learned-policy actions. Those results are separate
infrastructure feasibility evidence and are not a full
LIBERO benchmark evaluation.

Subsequent experiments require independently reviewed
reasoning annotations, a specified training objective,
a frozen-backbone contract, leakage-safe dataset splits,
appropriate negative controls, held-out multi-state and
multi-seed evaluation, and separate simulator-rollout
assessment.

This manuscript section is a preliminary description of
implemented and verified methods. Proposed future training
and evaluation should not be reported as completed work.

## Source and evidence manifest

`outputs/day15/04_methodology_source_manifest.json`

Original historical manuscripts and experimental files
are preserved unchanged.
"""

manifest = {
    "schema_version": "day15_block2_methodology_sources_v1",
    "date": "2026-09-30",
    "block": 2,
    "starting_commit": "8fb050c",
    "draft_path": str(DRAFT.relative_to(ROOT)),
    "source_file_sha256": {
        filename: sha256_file(ROOT / filename)
        for filename in SOURCES
    },
    "verified_historical_scope": {
        "states": 5,
        "noise_seeds": 3,
        "state_seed_groups": 15,
        "comparison_rows": 165,
        "comparison_conditions_per_group": 11,
    },
    "reasoning_fields": [
        "q_t", "e_t", "rho_t", "u_t", "g_t"
    ],
    "gripper_intention_field": "u_t",
    "adapter": {
        "embedding_dim": 16,
        "concatenated_dim": 80,
        "state_hidden_dim": 960,
        "fixed_probe_vocab_sizes": [2, 3, 2, 3, 2],
        "fixed_probe_trained": False,
        "categorical_semantics_validated": False,
    },
    "september_29": {
        "full_checkpoint_first_action_inferences": 11,
        "adapter_training_steps": 0,
        "simulator_actions": 0,
        "action_measurements": metrics,
    },
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

write_new(
    DRAFT,
    draft,
)

write_new(
    MANIFEST,
    json.dumps(manifest, indent=2) + "\n",
)

print("Source files fingerprinted:", len(SOURCES))
print("Historical comparison rows verified:", 165)
print("Five-field / gripper-intention relationship: CONFIRMED")
print("Adapter output dimension:", 960)
print("Real-checkpoint recorded inferences:", 11)
print("New inference/training/simulator actions:", 0)
print("Draft:", DRAFT.relative_to(ROOT))
print("Manifest:", MANIFEST.relative_to(ROOT))
print("SEPTEMBER 30 BLOCK 2 METHODOLOGY GENERATION: PASS")
