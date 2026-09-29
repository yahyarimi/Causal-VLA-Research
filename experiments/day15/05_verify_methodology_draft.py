"""
September 30 — Block 2 independent methodology verification.

Checks the written methodology against source code, archived
experimental records, and independently recalculated first-action
metrics.

All negative tests use in-memory copies. No model inference,
training, simulator execution, or historical-source modification.
"""

import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "outputs/day15/04_methodology_source_manifest.json"
)

DRAFT_PATH = (
    ROOT / "papers/paper1/methodology_draft_2026-09-30.md"
)

EXPECTED_SOURCES = {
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
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(relative_path):
    return json.loads(
        (ROOT / relative_path).read_text(encoding="utf-8")
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def compact(text):
    return " ".join(text.split())


def action(record, field):
    value = np.asarray(record[field], dtype=np.float32)

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid saved first-action vector",
    )

    hash_field = (
        "normalized_action_sha256"
        if field == "normalized_first_action"
        else "postprocessed_action_sha256"
    )

    actual_hash = hashlib.sha256(
        np.ascontiguousarray(value).tobytes()
    ).hexdigest()

    require(
        actual_hash == record[hash_field],
        "Saved first-action fingerprint mismatch",
    )

    return value


def distance(first, second, field):
    delta = (
        action(first, field).astype(np.float64)
        - action(second, field).astype(np.float64)
    )

    return float(np.linalg.norm(delta))


def replace_once(text, old, new):
    # Allow ordinary Markdown whitespace, including line breaks.
    # Require precisely one match to avoid ambiguous modifications.
    pattern = r"\s+".join(
        re.escape(part) for part in old.split()
    )

    matches = list(re.finditer(pattern, text))

    require(
        len(matches) == 1,
        "Negative-test target missing or duplicated: " + old,
    )

    match = matches[0]

    return (
        text[:match.start()]
        + new
        + text[match.end():]
    )


manifest = json.loads(
    MANIFEST_PATH.read_text(encoding="utf-8")
)

draft = DRAFT_PATH.read_text(encoding="utf-8")

reasoning_code = (
    ROOT / "src/reasoning/reasoning_state.py"
).read_text(encoding="utf-8")

conditions_code = (
    ROOT / "src/reasoning/libero_task0_conditions.py"
).read_text(encoding="utf-8")

adapter_code = (
    ROOT / "src/reasoning/learned_state_adapter.py"
).read_text(encoding="utf-8")

probe_code = (
    ROOT / "src/reasoning/fixed_probe_adapter.py"
).read_text(encoding="utf-8")

historical = load_json(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

baseline = load_json(
    "outputs/day14/01_real_checkpoint_baseline.json"
)

zero = load_json(
    "outputs/day14/03_zero_adapter_real_integration.json"
)

preflight = load_json(
    "outputs/day14/05_fixed_probe_adapter_preflight.json"
)

probe = load_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

audit = load_json(
    "outputs/day14/08_crossblock_evidence_audit.json"
)

prior_map = load_json(
    "outputs/day15/01_manuscript_evidence_map.json"
)

require(
    len(probe["records"]) == 6,
    "The archived probe must have six conditions",
)

a, z, p, q, r, c = probe["records"]

calculated = {
    "normalized_probe_activation_l2": distance(
        p, a, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": distance(
        q, p, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": distance(
        p, a, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": distance(
        q, p, "postprocessed_first_action"
    ),
}


def validate(candidate_manifest, candidate_draft):

    # ---------------------------------------------------------
    # A. Source manifest and provenance
    # ---------------------------------------------------------

    require(
        candidate_manifest["schema_version"]
        == "day15_block2_methodology_sources_v1",
        "Incorrect methodology manifest schema",
    )

    require(
        candidate_manifest["date"] == "2026-09-30"
        and candidate_manifest["block"] == 2
        and candidate_manifest["starting_commit"] == "8fb050c",
        "Incorrect Block 2 provenance",
    )

    require(
        candidate_manifest["draft_path"]
        == "papers/paper1/methodology_draft_2026-09-30.md",
        "Incorrect draft path",
    )

    fingerprints = candidate_manifest["source_file_sha256"]

    require(
        set(fingerprints) == EXPECTED_SOURCES,
        "Missing or unexpected methodology sources",
    )

    for relative_path, expected_hash in fingerprints.items():
        path = ROOT / relative_path

        require(
            path.is_file(),
            "Source file missing: " + relative_path,
        )

        require(
            sha256_file(path) == expected_hash,
            "Source fingerprint mismatch: " + relative_path,
        )

    # ---------------------------------------------------------
    # B. Independently inspect implemented representation
    # ---------------------------------------------------------

    fields = ["q_t", "e_t", "rho_t", "u_t", "g_t"]

    require(
        candidate_manifest["reasoning_fields"] == fields,
        "Incorrect reasoning representation",
    )

    for field in fields:
        require(
            f'"{field}"' in reasoning_code,
            "Reasoning field missing from source: " + field,
        )

    require(
        candidate_manifest["gripper_intention_field"] == "u_t",
        "Gripper intention incorrectly mapped",
    )

    for name, field, replacement in (
        (
            "action_intention_reversal",
            "u_t",
            "move away gripper open",
        ),
        (
            "gripper_intention_change",
            "u_t",
            "approach gripper closed",
        ),
    ):
        require(
            re.search(
                rf'name="{name}",\s*'
                rf'kind="semantic",\s*field="{field}"',
                conditions_code,
            ) is not None,
            "Incorrect implementation field for: " + name,
        )

        require(
            f'text="{replacement}"' in conditions_code,
            "Incorrect intervention replacement: " + name,
        )

    require(
        'text="approach gripper open"' in conditions_code,
        "Factual action intention mismatch",
    )

    # ---------------------------------------------------------
    # C. Independently inspect the adapter specification
    # ---------------------------------------------------------

    adapter = candidate_manifest["adapter"]

    require(
        adapter["embedding_dim"] == 16
        and adapter["concatenated_dim"] == 80
        and adapter["state_hidden_dim"] == 960,
        "Incorrect adapter dimensions",
    )

    require(
        adapter["fixed_probe_vocab_sizes"] == [2, 3, 2, 3, 2],
        "Incorrect fixed-probe vocabulary sizes",
    )

    require(
        adapter["fixed_probe_trained"] is False
        and adapter["categorical_semantics_validated"] is False,
        "Untrained or semantic-validity boundary overstated",
    )

    for phrase in (
        "nn.Embedding(size, embedding_dim)",
        "nn.LayerNorm(5 * embedding_dim)",
        "nn.Linear(5 * embedding_dim, hidden_size)",
        "nn.SiLU()",
        "nn.init.zeros_(self.projector[-1].weight)",
        "nn.init.zeros_(self.projector[-1].bias)",
        "state_projection.register_forward_hook(conditioning_hook)",
        "handle.remove()",
    ):
        require(
            phrase in adapter_code,
            "Adapter source-code specification mismatch: " + phrase,
        )

    for phrase in (
        "VOCAB_SIZES = (2, 3, 2, 3, 2)",
        "EMBEDDING_DIM = 16",
        "FACTUAL_PROBE_IDS = (0, 0, 0, 0, 0)",
        "ENTITY_EDIT_PROBE_IDS = (0, 1, 0, 0, 0)",
        "PROJECTION_WEIGHT_STD = 0.01",
    ):
        require(
            phrase in probe_code,
            "Fixed-probe implementation mismatch: " + phrase,
        )

    # ---------------------------------------------------------
    # D. Historical diagnostic protocol
    # ---------------------------------------------------------

    scope = candidate_manifest["verified_historical_scope"]

    require(
        (
            scope["states"],
            scope["noise_seeds"],
            scope["state_seed_groups"],
            scope["comparison_rows"],
            scope["comparison_conditions_per_group"],
        ) == (5, 3, 15, 165, 11),
        "Incorrect historical comparison design",
    )

    require(
        historical["audit_passed"] is True
        and historical["total_seed_state_groups"] == 15
        and historical["total_comparison_rows"] == 165
        and len(historical["per_condition"]) == 11,
        "Historical archived aggregate mismatch",
    )

    require(
        len(prior_map["tracks"]) == 2
        and len(prior_map["claims"]) == 7,
        "Prior independently verified evidence map incomplete",
    )

    # ---------------------------------------------------------
    # E. Actual real-checkpoint evidence
    # ---------------------------------------------------------

    september = candidate_manifest["september_29"]

    require(
        september["full_checkpoint_first_action_inferences"]
        == 11
        == audit["full_checkpoint_first_action_inferences_recorded"],
        "Incorrect real-checkpoint inference total",
    )

    require(
        september["adapter_training_steps"] == 0
        == audit["adapter_training_steps_recorded"],
        "Fabricated September 29 adapter training",
    )

    require(
        september["simulator_actions"] == 0
        == audit["simulator_actions_recorded"],
        "Fabricated September 29 simulator execution",
    )

    require(
        baseline["model_inferences"]
        + zero["model_inferences"]
        + preflight["model_inferences"]
        + probe["model_inferences"]
        == 11,
        "Original reports do not total eleven inferences",
    )

    require(
        baseline["normalized_first_action_exact_repeat"] is True
        and baseline["postprocessed_first_action_exact_repeat"] is True,
        "Original baseline is not exactly reproducible",
    )

    require(
        zero["all_checks_passed"] is True
        and len(zero["checks"]) == 9
        and all(zero["checks"].values()),
        "Zero-adapter integration checks incomplete",
    )

    require(
        probe["all_experimental_validity_checks_passed"] is True
        and len(probe["checks"]) == 11
        and all(probe["checks"].values()),
        "Fixed-probe experiment checks incomplete",
    )

    require(
        probe["adapter_is_trained"] is False
        and probe["semantic_equivalence_independently_validated"] is False,
        "Frozen-probe scope incorrectly described",
    )

    require(
        preflight["adapter_parameter_sha256"]
        == probe["adapter_parameter_sha256_before"]
        == probe["adapter_parameter_sha256_after"],
        "Fixed-probe parameters changed",
    )

    for field in (
        "normalized_first_action",
        "postprocessed_first_action",
    ):
        reference = action(baseline["records"][0], field)

        require(
            all(
                np.array_equal(action(item, field), reference)
                for item in (a, z, c)
            ),
            "Baseline, zero adapter, or restored action mismatch",
        )

        require(
            np.array_equal(action(p, field), action(r, field)),
            "Nonzero probe repeat mismatch",
        )

    require(
        set(september["action_measurements"]) == set(calculated),
        "Incomplete recorded action measurements",
    )

    for name, actual in calculated.items():
        require(
            np.isclose(
                september["action_measurements"][name],
                actual,
                atol=1e-12,
                rtol=0,
            ),
            "Manifest measurement mismatch: " + name,
        )

        require(
            np.isclose(
                audit["sensitivity_measurements"][name],
                actual,
                atol=1e-12,
                rtol=0,
            ),
            "Cross-block audit measurement mismatch: " + name,
        )

    require(
        candidate_manifest["additional_model_inferences"] == 0
        and candidate_manifest["additional_training_steps"] == 0
        and candidate_manifest["additional_simulator_actions"] == 0,
        "Block 2 incorrectly reports additional execution",
    )

    # ---------------------------------------------------------
    # F. Independently check the actual written manuscript
    # ---------------------------------------------------------

    required_headings = [
        "## 1. Research objective and experimental distinction",
        "## 2. Evaluation system and archived observations",
        "## 3. Five-field reasoning representation",
        "### 3.1 Historical gripper-intention condition",
        "## 4. Historical prompt-based diagnostic protocol",
        "### 4.1 Atomic intervention validity",
        "### 4.2 Lexical and tokenization controls",
        "### 4.3 Paired stochasticity control",
        "## 5. Separately supplied reasoning-adapter prototype",
        "## 6. Real-checkpoint integration protocol",
        "### 6.1 Original-instruction reference",
        "### 6.2 Zero-adapter identity test",
        "### 6.3 Frozen nonzero sensitivity probe",
        "## 7. Diagnostic measurements",
        "## 8. Experimental integrity and reproducibility",
        "## 9. Interpretation limits and next-stage requirements",
        "## Source and evidence manifest",
    ]

    for heading in required_headings:
        require(
            candidate_draft.count(heading) == 1,
            "Missing or duplicated manuscript heading: " + heading,
        )

    document = compact(candidate_draft)

    required_statements = [
        "Results from these pathways are reported separately.",
        "Gripper intention is represented within u_t; "
        "there is no sixth reasoning field.",
        "The historical factual compact prompt contains "
        "45 active language tokens.",
        "The original subtask paraphrase contains "
        "46 active tokens and is not token-length matched.",
        "The phrase 'ready gripping' was later treated as "
        "potentially meaning-changing relative to 'ready grasp'.",
        "For the evaluated pretrained checkpoint, the "
        "state-projection hidden size is 960.",
        "The categorical values are synthetic probe identifiers, "
        "not independently validated object annotations or "
        "causal reasoning labels.",
        "The September 29 tests involved zero adapter-training "
        "steps and zero simulator actions.",
        "Those results are separate infrastructure feasibility "
        "evidence and are not a full LIBERO benchmark evaluation.",
        "Proposed future training and evaluation should not "
        "be reported as completed work.",
        "Original historical manuscripts and experimental files "
        "are preserved unchanged.",
    ]

    for statement in required_statements:
        require(
            statement in document,
            "Missing scientific or methodological qualification: "
            + statement,
        )

    require(
        baseline["original_instruction"] in document,
        "Original task instruction differs from archived evidence",
    )

    require(
        "fifteen state/seed groups and 165 comparison rows" in document,
        "Historical comparison count missing from draft",
    )

    expected_rows = [
        (
            "| Probe A versus original baseline | "
            f"{calculated['normalized_probe_activation_l2']:.12f} | "
            f"{calculated['postprocessed_probe_activation_l2']:.12f} |"
        ),
        (
            "| Probe B versus probe A | "
            f"{calculated['normalized_reasoning_id_change_l2']:.12f} | "
            f"{calculated['postprocessed_reasoning_id_change_l2']:.12f} |"
        ),
    ]

    for row in expected_rows:
        require(
            candidate_draft.count(row) == 1,
            "Missing or incorrect methodology measurement row",
        )

    require(
        "probe A = [0, 0, 0, 0, 0]" in document
        and "probe B = [0, 1, 0, 0, 0]" in document,
        "Incorrect categorical intervention description",
    )


def expect_rejection(label, candidate_manifest, candidate_draft):
    try:
        validate(candidate_manifest, candidate_draft)
    except ValueError as error:
        print(f"PASS rejected {label}: {error}")
        return

    raise AssertionError(
        "Invalid methodology artifact accepted: " + label
    )


print("=" * 76)
print("SEPTEMBER 30 — INDEPENDENT BLOCK 2 METHODOLOGY VERIFICATION")
print("=" * 76)

validate(manifest, draft)

print("PASS: all 17 source-file fingerprints")
print("PASS: five-field representation and gripper-intention mapping")
print("PASS: implemented adapter architecture and fixed-probe contract")
print("PASS: historical protocol and experiment counts")
print("PASS: September 29 real-checkpoint scope and controls")
print("PASS: independently recalculated action measurements")
print("PASS: manuscript wording and scientific claim boundaries")

# -------------------------------------------------------------
# Ten in-memory negative/rejection tests
# -------------------------------------------------------------

bad = copy.deepcopy(manifest)
name = sorted(bad["source_file_sha256"])[0]
bad["source_file_sha256"][name] = "0" * 64

expect_rejection(
    "corrupted source fingerprint", bad, draft
)

bad = copy.deepcopy(manifest)
bad["gripper_intention_field"] = "gripper_t"

expect_rejection(
    "invented sixth gripper field", bad, draft
)

bad = copy.deepcopy(manifest)
bad["adapter"]["fixed_probe_trained"] = True

expect_rejection(
    "unsupported trained-probe claim", bad, draft
)

bad = copy.deepcopy(manifest)
bad["verified_historical_scope"]["comparison_rows"] = 166

expect_rejection(
    "incorrect historical comparison count", bad, draft
)

bad = copy.deepcopy(manifest)
bad["september_29"]["adapter_training_steps"] = 1

expect_rejection(
    "fabricated adapter-training step", bad, draft
)

bad = copy.deepcopy(manifest)
bad["september_29"]["action_measurements"][
    "normalized_reasoning_id_change_l2"
] += 0.1

expect_rejection(
    "altered saved action measurement", bad, draft
)

wrong = replace_once(
    draft,
    "Gripper intention is represented within u_t; "
    "there is no sixth reasoning field.",
    "Gripper intention is a separate sixth reasoning field.",
)

expect_rejection(
    "incorrect written reasoning representation",
    manifest,
    wrong,
)

wrong = replace_once(
    draft,
    "Results from these pathways are reported separately.",
    "Results from these pathways are pooled.",
)

expect_rejection(
    "merged historical and adapter experiments",
    manifest,
    wrong,
)

actual_row = (
    "| Probe A versus original baseline | "
    f"{calculated['normalized_probe_activation_l2']:.12f} | "
    f"{calculated['postprocessed_probe_activation_l2']:.12f} |"
)

wrong = replace_once(
    draft,
    actual_row,
    "| Probe A versus original baseline | "
    "0.000000000000 | 0.000000000000 |",
)

expect_rejection(
    "altered methodology numerical table",
    manifest,
    wrong,
)

wrong = replace_once(
    draft,
    "Proposed future training and evaluation should not "
    "be reported as completed work.",
    "Proposed future training and evaluation are completed.",
)

expect_rejection(
    "future research incorrectly presented as completed",
    manifest,
    wrong,
)

print()
print("Historical source fingerprints: 17/17 PASS")
print("Independent methodology negative tests: 10/10 PASS")
print("Additional pretrained-model inferences: 0")
print("Additional adapter-training steps: 0")
print("Additional simulator actions: 0")
print("SEPTEMBER 30 BLOCK 2 INDEPENDENT VERIFICATION: PASS")
