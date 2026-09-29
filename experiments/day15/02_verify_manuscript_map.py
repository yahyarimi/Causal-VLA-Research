"""
September 30, Block 1 — Independent manuscript-map verifier.

All corruption tests operate on in-memory copies. No model inference,
training, simulator execution, or source-document modification.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

MAP_PATH = ROOT / "outputs/day15/01_manuscript_evidence_map.json"

BLUEPRINT_PATH = (
    ROOT / "papers/paper1/manuscript_blueprint_2026-09-30.md"
)

AUDIT_PATH = ROOT / "outputs/day14/08_crossblock_evidence_audit.json"

PROBE_PATH = ROOT / "outputs/day14/06_real_fixed_probe_inference.json"

BASELINE_PATH = ROOT / "outputs/day14/01_real_checkpoint_baseline.json"

PREFLIGHT_PATH = ROOT / "outputs/day14/05_fixed_probe_adapter_preflight.json"

HISTORICAL_PATH = (
    ROOT / "papers/paper1/"
    "preliminary_methods_results_2026-09-27.md"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def array(record, key):
    result = np.asarray(record[key], dtype=np.float32)

    require(
        result.shape == (7,) and np.isfinite(result).all(),
        "Invalid archived action vector",
    )

    hash_key = (
        "normalized_action_sha256"
        if key == "normalized_first_action"
        else "postprocessed_action_sha256"
    )

    actual_hash = hashlib.sha256(
        np.ascontiguousarray(result).tobytes()
    ).hexdigest()

    require(
        actual_hash == record[hash_key],
        "Archived action fingerprint mismatch",
    )

    return result


def distance(first, second, key):
    difference = (
        array(first, key).astype(np.float64)
        - array(second, key).astype(np.float64)
    )

    return float(np.linalg.norm(difference))


def alter_once(text, old, new):
    require(
        text.count(old) == 1,
        "Expected precisely one matching text fragment",
    )

    return text.replace(old, new, 1)


manifest_paths = {
    "papers/paper1/methodology_foundation.md",
    "papers/paper1/preliminary_methods_results_2026-09-27.md",
    "papers/paper1/adapter_methods_addendum_2026-09-28.md",
    "papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md",
    "notes/paper1/claim_evidence_ledger.md",
    "notes/day09_midterm_evidence.md",
    "notes/day12_midterm_evidence_package.md",
    "outputs/day12/01_archived_evidence_audit.json",
    "outputs/day12/03_multiseed_verified_aggregate.json",
    "outputs/day12/04_field_component_diagnostics.json",
    "outputs/day12/05_action_path_audit.txt",
    "outputs/day12/06_field_control_sensitivity.json",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/05_fixed_probe_adapter_preflight.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day14/08_crossblock_evidence_audit.json",
    "reports/midterm/2026-10-01_evidence_snapshot.md",
}

expected_claim_sources = {
    "C01": {
        "papers/paper1/methodology_foundation.md",
        "outputs/day12/01_archived_evidence_audit.json",
    },
    "C02": {
        "papers/paper1/preliminary_methods_results_2026-09-27.md",
        "outputs/day12/03_multiseed_verified_aggregate.json",
        "outputs/day12/06_field_control_sensitivity.json",
    },
    "C03": {
        "notes/day09_midterm_evidence.md",
        "notes/day12_midterm_evidence_package.md",
    },
    "C04": {
        "papers/paper1/adapter_methods_addendum_2026-09-28.md",
    },
    "C05": {
        "outputs/day14/01_real_checkpoint_baseline.json",
        "outputs/day14/08_crossblock_evidence_audit.json",
    },
    "C06": {
        "outputs/day14/03_zero_adapter_real_integration.json",
        "outputs/day14/08_crossblock_evidence_audit.json",
    },
    "C07": {
        "outputs/day14/05_fixed_probe_adapter_preflight.json",
        "outputs/day14/06_real_fixed_probe_inference.json",
        "outputs/day14/08_crossblock_evidence_audit.json",
    },
}

expected_claim_status = {
    "C01": "historical verified diagnostic evidence",
    "C02": "historical preliminary descriptive finding",
    "C03": "separate earlier infrastructure evidence",
    "C04": "synthetic engineering validation",
    "C05": "real-checkpoint technical evidence",
    "C06": "real-checkpoint technical evidence",
    "C07": "real-checkpoint untrained sensitivity evidence",
}

historical_values = {
    "semantic_intervention_mean_l2": 0.0459959472,
    "surface_control_mean_l2": 0.0418104334,
    "original_paraphrase_mean_l2": 0.1201834280,
}

baseline = load_json(BASELINE_PATH)
preflight = load_json(PREFLIGHT_PATH)
probe = load_json(PROBE_PATH)
audit = load_json(AUDIT_PATH)

historical_text = HISTORICAL_PATH.read_text(encoding="utf-8")

data = load_json(MAP_PATH)
blueprint = BLUEPRINT_PATH.read_text(encoding="utf-8")

require(
    len(probe["records"]) == 6,
    "Unexpected fixed-probe condition count",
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


def validate(candidate_map, candidate_blueprint):
    require(
        candidate_map["schema_version"]
        == "day15_manuscript_evidence_map_v1",
        "Unexpected evidence-map schema",
    )

    require(
        candidate_map["date"] == "2026-09-30"
        and candidate_map["block"] == 1
        and candidate_map["starting_checkpoint"] == "f936f66",
        "Incorrect manuscript-map provenance",
    )

    require(
        candidate_map["manuscript_status"]
        == "preliminary_not_submitted",
        "Incorrect manuscript publication status",
    )

    require(
        candidate_map["manuscript_role"]
        == "measurement_and_controlled_diagnosis",
        "Incorrect Paper 1 scope",
    )

    # Source manifest: independently hash actual historical files.
    manifest = candidate_map["source_file_sha256"]

    require(
        set(manifest) == manifest_paths,
        "Source manifest is incomplete or unexpected",
    )

    for relative_path, recorded_hash in manifest.items():
        path = ROOT / relative_path

        require(
            path.is_file(),
            "Missing historical source: " + relative_path,
        )

        require(
            sha256_file(path) == recorded_hash,
            "Historical source fingerprint mismatch: " + relative_path,
        )

    # Each claim must have its expected evidence and retain its status.
    claims = candidate_map["claims"]

    require(
        len(claims) == 7,
        "Incorrect number of mapped claims",
    )

    claim_by_id = {claim["id"]: claim for claim in claims}

    require(
        len(claim_by_id) == len(claims)
        and set(claim_by_id) == set(expected_claim_sources),
        "Claim ID missing or duplicated",
    )

    for claim_id, required_sources in expected_claim_sources.items():
        claim = claim_by_id[claim_id]

        require(
            set(claim["sources"]) == required_sources
            and len(claim["sources"]) == len(required_sources),
            "Incorrect sources for claim " + claim_id,
        )

        require(
            claim["status"] == expected_claim_status[claim_id],
            "Incorrect status for claim " + claim_id,
        )

        require(
            isinstance(claim["boundary"], str)
            and len(claim["boundary"].strip()) >= 35,
            "Missing scientific boundary for claim " + claim_id,
        )

    # Historical measurements must remain in their own track.
    tracks = candidate_map["tracks"]

    require(len(tracks) == 2, "Experimental tracks were merged")

    by_id = {track["id"]: track for track in tracks}

    require(
        len(by_id) == 2
        and set(by_id) == {
            "historical_prompt_diagnostics",
            "separately_supplied_adapter_probe",
        },
        "Incorrect experimental-track identities",
    )

    historical = by_id["historical_prompt_diagnostics"]
    real = by_id["separately_supplied_adapter_probe"]

    require(
        historical["interface"]
        == "pi_pretrained(I, C(L,r), epsilon)",
        "Incorrect historical prompt interface",
    )

    require(
        (
            historical["states"],
            historical["noise_seeds"],
            historical["state_seed_groups"],
            historical["comparison_rows_reported_in_historical_draft"],
        )
        == (5, 3, 15, 165),
        "Historical evaluation-scope mismatch",
    )

    require(
        "165 comparison rows" in historical_text,
        "Historical comparison count not found in original manuscript",
    )

    for name, expected in historical_values.items():
        require(
            np.isclose(
                historical["values_reported_in_historical_draft"][name],
                expected,
                rtol=0,
                atol=1e-12,
            ),
            "Historical numeric mismatch: " + name,
        )

        require(
            f"{expected:.10f}" in historical_text,
            "Historical value absent from original manuscript: " + name,
        )

    # Independently verify real-checkpoint scope and action measurements.
    require(
        real["interface"] == "h_state + Delta_phi(r)",
        "Incorrect adapter interface",
    )

    require(
        real["full_checkpoint_first_action_inferences"] == 11
        == audit["full_checkpoint_first_action_inferences_recorded"],
        "Real-checkpoint inference count mismatch",
    )

    require(
        real["training_steps"] == 0
        == audit["adapter_training_steps_recorded"],
        "Unsupported adapter-training claim",
    )

    require(
        real["simulator_actions"] == 0
        == audit["simulator_actions_recorded"],
        "Unsupported simulator-action claim",
    )

    require(
        real["fixed_probe_trained"] is False
        and real["categorical_semantics_validated"] is False,
        "Untrained probe or synthetic-ID scope overstated",
    )

    require(
        preflight["adapter_parameter_sha256"]
        == probe["adapter_parameter_sha256_before"]
        == probe["adapter_parameter_sha256_after"],
        "Frozen probe parameter fingerprint mismatch",
    )

    for key in ("normalized_first_action", "postprocessed_first_action"):
        reference = array(baseline["records"][0], key)

        require(
            all(
                np.array_equal(array(record, key), reference)
                for record in (a, z, c)
            ),
            "Baseline, zero adapter, or restoration differs",
        )

        require(
            np.array_equal(array(p, key), array(r, key)),
            "Fixed nonzero probe repeat differs",
        )

    require(
        set(real["sensitivity_measurements"]) == set(calculated),
        "Incomplete sensitivity measurements",
    )

    for name, measurement in calculated.items():
        require(
            np.isclose(
                real["sensitivity_measurements"][name],
                measurement,
                rtol=0,
                atol=1e-12,
            )
            and np.isclose(
                audit["sensitivity_measurements"][name],
                measurement,
                rtol=0,
                atol=1e-12,
            ),
            "Independent action measurement mismatch: " + name,
        )

    require(
        candidate_map["additional_model_inferences"] == 0
        and candidate_map["additional_training_steps"] == 0
        and candidate_map["additional_simulator_actions"] == 0,
        "Incorrect Block 1 execution scope",
    )

    # Match the blueprint to the independently verified evidence.
    required_headings = [
        "## Working title",
        "## Proposed manuscript structure",
        "## Research-stage separation",
        "## Historical diagnostic values",
        "## Independently recomputed real-checkpoint probe values",
        "## Protocol issue requiring explicit resolution",
        "## Claim boundaries",
        "## Evidence-map location",
    ]

    for heading in required_headings:
        require(
            candidate_blueprint.count(heading) == 1,
            "Missing or duplicated blueprint heading: " + heading,
        )

    required_rows = [
        (
            "| Adapter activation | "
            f"{calculated['normalized_probe_activation_l2']:.12f} | "
            f"{calculated['postprocessed_probe_activation_l2']:.12f} |"
        ),
        (
            "| One categorical ID change | "
            f"{calculated['normalized_reasoning_id_change_l2']:.12f} | "
            f"{calculated['postprocessed_reasoning_id_change_l2']:.12f} |"
        ),
    ]

    for row in required_rows:
        require(
            candidate_blueprint.count(row) == 1,
            "Incorrect blueprint numerical result row",
        )

    required_boundaries = [
        "They must not be pooled with the original-instruction adapter results.",
        "Its precise mapping to the representation and annotations must",
        "without silently",
        "introducing a sixth independently learned field.",
        "no validated semantics for synthetic IDs",
        "Not supported: demonstrated learning of causal reasoning,",
        "Earlier 25 short-horizon simulator actions are separate",
        "not a full benchmark.",
        "Historical original files are retained unchanged.",
    ]

    for phrase in required_boundaries:
        require(
            phrase in candidate_blueprint,
            "Missing manuscript interpretation boundary: " + phrase,
        )

    for value in historical_values.values():
        require(
            f"{value:.10f}" in candidate_blueprint,
            "Historical result missing from manuscript blueprint",
        )

    require(
        "Eleven first-action pretrained-checkpoint inferences"
        in candidate_blueprint
        and "zero training steps" in candidate_blueprint
        and "zero simulator actions" in candidate_blueprint,
        "Incorrect reported real-checkpoint scope",
    )

    require(
        candidate_map["open_protocol_issue"].startswith(
            "Specify the relationship between the gripper-intention"
        ),
        "Gripper-intention protocol issue omitted",
    )

    require(
        len(candidate_map["unresolved_requirements"]) == 6,
        "Outstanding research requirements missing",
    )


def expect_rejection(label, candidate_map, candidate_blueprint):
    try:
        validate(candidate_map, candidate_blueprint)
    except ValueError as error:
        print("PASS rejected", label + ":", error)
        return

    raise AssertionError("Invalid map/blueprint accepted: " + label)


print("=" * 76)
print("SEPTEMBER 30 — INDEPENDENT MANUSCRIPT MAP VERIFICATION")
print("=" * 76)

validate(data, blueprint)

print("PASS: all 18 historical source-file fingerprints")
print("PASS: all 7 claim-to-evidence mappings")
print("PASS: historical and real-checkpoint tracks remain separate")
print("PASS: historical manuscript values and experimental scope")
print("PASS: independently recomputed real-checkpoint action metrics")
print("PASS: manuscript numerical results and scientific boundaries")

# Nine independent negative tests, all in memory.

corrupt = copy.deepcopy(data)
first_source = sorted(corrupt["source_file_sha256"])[0]
corrupt["source_file_sha256"][first_source] = "0" * 64

expect_rejection(
    "corrupted source fingerprint",
    corrupt,
    blueprint,
)

corrupt = copy.deepcopy(data)
corrupt["claims"] = [
    claim for claim in corrupt["claims"] if claim["id"] != "C07"
]

expect_rejection(
    "missing adapter sensitivity claim",
    corrupt,
    blueprint,
)

corrupt = copy.deepcopy(data)
corrupt["claims"][0]["sources"] = [
    "outputs/day14/06_real_fixed_probe_inference.json"
]

expect_rejection(
    "incorrect claim-to-source reference",
    corrupt,
    blueprint,
)

corrupt = copy.deepcopy(data)
corrupt["tracks"][1]["id"] = "historical_prompt_diagnostics"

expect_rejection(
    "merged experimental-track identities",
    corrupt,
    blueprint,
)

corrupt = copy.deepcopy(data)
corrupt["tracks"][1]["training_steps"] = 1

expect_rejection(
    "fabricated adapter training",
    corrupt,
    blueprint,
)

corrupt = copy.deepcopy(data)
corrupt["tracks"][1]["sensitivity_measurements"][
    "normalized_probe_activation_l2"
] += 0.1

expect_rejection(
    "altered measured action difference",
    corrupt,
    blueprint,
)

original_row = (
    "| Adapter activation | "
    f"{calculated['normalized_probe_activation_l2']:.12f} | "
    f"{calculated['postprocessed_probe_activation_l2']:.12f} |"
)

wrong_blueprint = alter_once(
    blueprint,
    original_row,
    "| Adapter activation | 0.000000000000 | 0.000000000000 |",
)

expect_rejection(
    "altered blueprint results table",
    data,
    wrong_blueprint,
)

wrong_blueprint = alter_once(
    blueprint,
    "They must not be pooled with the original-instruction adapter results.",
    "These measurements are pooled with the adapter results.",
)

expect_rejection(
    "removed experimental-track separation",
    data,
    wrong_blueprint,
)

wrong_blueprint = alter_once(
    blueprint,
    "introducing a sixth independently learned field.",
    "introducing a sixth independently learned field without explanation.",
)

expect_rejection(
    "removed fifth-versus-sixth-field protocol safeguard",
    data,
    wrong_blueprint,
)

print()
print("Historical source fingerprints: 18/18 PASS")
print("Mapped claims: 7/7 PASS")
print("Separate experimental tracks: 2/2 PASS")
print("Independent negative tests: 9/9 PASS")
print("Additional pretrained-model inference: 0")
print("Additional adapter training: 0")
print("Additional simulator actions: 0")
print("SEPTEMBER 30 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
