"""
September 29 — Block 4 cross-block evidence audit.

Reopens original source files and saved reports; recomputes
fingerprints and action comparisons; validates verification logs.

No pretrained policy inference, adapter training, or simulator use.
Does not overwrite historical evidence.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day14"

BASELINE_PATH = OUT / "01_real_checkpoint_baseline.json"
ZERO_PATH = OUT / "03_zero_adapter_real_integration.json"
PREFLIGHT_PATH = OUT / "05_fixed_probe_adapter_preflight.json"
PROBE_PATH = OUT / "06_real_fixed_probe_inference.json"

OBS_PATH = (
    ROOT / "outputs/day10/multistate_observations/task_00_state_00.npz"
)
NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"
WEIGHTS_PATH = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_libero/model.safetensors"
)

DESTINATION = OUT / "08_crossblock_evidence_audit.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def vector(record, key):
    value = np.asarray(record[key], dtype=np.float32)

    require(value.shape == (7,), f"Invalid action shape: {key}")
    require(np.isfinite(value).all(), f"Non-finite action: {key}")

    hash_key = (
        "normalized_action_sha256"
        if key == "normalized_first_action"
        else "postprocessed_action_sha256"
    )

    require(
        sha256_array(value) == record[hash_key],
        f"Saved action fingerprint mismatch: {key}",
    )

    return value


def same_action(first, second, key):
    return bool(np.array_equal(
        vector(first, key),
        vector(second, key),
    ))


def action_l2(first, second, key):
    difference = (
        vector(first, key).astype(np.float64)
        - vector(second, key).astype(np.float64)
    )

    return float(np.linalg.norm(difference))


def valid_hash(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


print("=" * 76)
print("SEPTEMBER 29 — CROSS-BLOCK EVIDENCE AUDIT")
print("=" * 76)

require(
    not DESTINATION.exists(),
    "Existing cross-block report will not be overwritten.",
)

baseline = read_json(BASELINE_PATH)
zero = read_json(ZERO_PATH)
preflight = read_json(PREFLIGHT_PATH)
probe = read_json(PROBE_PATH)

# ------------------------------------------------------------
# 1. Independently reopen and fingerprint source files.
# ------------------------------------------------------------

with np.load(OBS_PATH, allow_pickle=False) as archive:
    instruction = str(archive["task_instruction"].item())

    observation_hashes = {
        name: sha256_array(archive[key])
        for name, key in {
            "agentview": "agentview_image",
            "wrist": "wrist_image",
            "position": "eef_position",
            "quaternion": "eef_quaternion",
            "gripper": "gripper_qpos",
        }.items()
    }

noise = np.load(NOISE_PATH, allow_pickle=False)

require(noise.shape == (1, 50, 32), "Noise shape mismatch")
require(noise.dtype == np.float32, "Noise dtype mismatch")
require(np.isfinite(noise).all(), "Non-finite noise")

actual_observation_hash = sha256_file(OBS_PATH)
actual_noise_hash = sha256_array(noise)
actual_checkpoint_hash = sha256_file(WEIGHTS_PATH)

for name, report in (
    ("baseline", baseline),
    ("zero adapter", zero),
    ("nonzero probe", probe),
):
    require(
        report["observation_file_sha256"] == actual_observation_hash,
        f"{name}: observation file differs",
    )
    require(
        report["observation_fingerprints"] == observation_hashes,
        f"{name}: observation arrays differ",
    )
    require(
        report["noise_array_sha256"] == actual_noise_hash,
        f"{name}: noise differs",
    )
    require(
        report["checkpoint_weights_sha256"] == actual_checkpoint_hash,
        f"{name}: checkpoint differs",
    )
    require(
        report["original_instruction"] == instruction,
        f"{name}: original instruction differs",
    )
    require(
        report["reasoning_compiled_into_task_text"] is False,
        f"{name}: original instruction contaminated",
    )

require(
    baseline["device"] == zero["device"] == probe["device"] == "cpu",
    "Different execution devices",
)

require(
    baseline["autocast_dtype"]
    == zero["autocast_dtype"]
    == probe["autocast_dtype"]
    == "bfloat16",
    "Different autocast configurations",
)

print("PASS: archived observation, noise and checkpoint provenance")
print("PASS: original instruction and execution settings")

# ------------------------------------------------------------
# 2. Recompute Block 1 action reproducibility.
# ------------------------------------------------------------

require(len(baseline["records"]) == 2, "Incorrect baseline records")

for key in ("normalized_first_action", "postprocessed_first_action"):
    require(
        same_action(baseline["records"][0], baseline["records"][1], key),
        "Original baseline repeat is not exact",
    )

reference = baseline["records"][0]

require(
    baseline["normalized_first_action_exact_repeat"] is True,
    "Incorrect normalized baseline status",
)

require(
    baseline["postprocessed_first_action_exact_repeat"] is True,
    "Incorrect postprocessed baseline status",
)

print("PASS: both original-instruction baseline predictions agree")

# ------------------------------------------------------------
# 3. Recompute zero-adapter integration properties.
# ------------------------------------------------------------

require(len(zero["records"]) == 3, "Incorrect zero-adapter records")

require(
    [r["condition_id"] for r in zero["records"]]
    == [
        "A_unmodified",
        "B_zero_initialized_adapter",
        "C_restored_unmodified",
    ],
    "Incorrect zero-adapter condition identity",
)

require(
    [r["hook_invocations"] for r in zero["records"]] == [0, 1, 0],
    "Incorrect recorded zero-adapter hook invocations",
)

for record in zero["records"]:
    for key in ("normalized_first_action", "postprocessed_first_action"):
        require(
            same_action(record, reference, key),
            "Zero-adapter experiment does not preserve baseline",
        )

require(
    all(
        r["input_fingerprints"]
        == zero["records"][0]["input_fingerprints"]
        for r in zero["records"]
    ),
    "Block 2 input fingerprints differ",
)

require(
    len(zero["checks"]) == 9
    and all(value is True for value in zero["checks"].values())
    and zero["all_checks_passed"] is True,
    "Block 2 acceptance results are incomplete",
)

print("PASS: zero-adapter identity and baseline restoration")

# ------------------------------------------------------------
# 4. Recompute real fixed-probe comparison properties.
# ------------------------------------------------------------

require(len(probe["records"]) == 6, "Incorrect probe records")

require(
    [r["condition_id"] for r in probe["records"]]
    == [
        "A_unmodified",
        "Z_zero_adapter",
        "P_fixed_probe_A",
        "Q_fixed_probe_B",
        "R_fixed_probe_A_repeat",
        "C_restored_unmodified",
    ],
    "Incorrect nonzero-probe condition identities",
)

a, z, p, q, r, c = probe["records"]

require(
    [item["hook_invocations"] for item in probe["records"]]
    == [0, 1, 1, 1, 1, 0],
    "Incorrect recorded nonzero-probe hook invocations",
)

require(
    all(
        item["input_fingerprints"] == a["input_fingerprints"]
        for item in probe["records"]
    ),
    "Block 3 preprocessed input fingerprints differ",
)

require(
    a["input_fingerprints"]
    == zero["records"][0]["input_fingerprints"],
    "Block 2 and Block 3 preprocessed inputs differ",
)

require(
    all(
        item["language_token_sha256"]
        == reference["language_token_sha256"]
        for item in zero["records"] + probe["records"]
    ),
    "Cross-block instruction-token mismatch",
)

for key in ("normalized_first_action", "postprocessed_first_action"):
    for record in (a, z, c):
        require(
            same_action(record, reference, key),
            "Block 3 baseline/zero/restored prediction mismatch",
        )

    require(
        same_action(p, r, key),
        "Fixed-probe A repeat is not exact",
    )

require(
    preflight["adapter_parameter_sha256"]
    == probe["adapter_parameter_sha256_before"]
    == probe["adapter_parameter_sha256_after"],
    "Frozen probe parameters do not match preflight",
)

require(
    valid_hash(preflight["adapter_parameter_sha256"]),
    "Malformed frozen-probe fingerprint",
)

require(
    probe["reasoning_ids_a"] == [0, 0, 0, 0, 0]
    and probe["reasoning_ids_b"] == [0, 1, 0, 0, 0],
    "Probe reasoning IDs differ",
)

require(
    probe["changed_categorical_field"] == "e_t",
    "Incorrect field-change metadata",
)

require(
    probe["adapter_is_trained"] is False
    and probe["semantic_equivalence_independently_validated"] is False,
    "Untrained probe incorrectly characterized",
)

require(
    len(probe["checks"]) == 11
    and all(value is True for value in probe["checks"].values())
    and probe["all_experimental_validity_checks_passed"] is True,
    "Block 3 acceptance results are incomplete",
)

calculations = {
    "normalized_probe_activation_l2": action_l2(
        p, a, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": action_l2(
        q, p, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": action_l2(
        p, a, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": action_l2(
        q, p, "postprocessed_first_action"
    ),
}

for name, measured in calculations.items():
    require(
        np.isclose(
            measured,
            probe["diagnostics"][name],
            rtol=0,
            atol=1e-12,
        ),
        f"Independent sensitivity-metric mismatch: {name}",
    )

require(
    probe["diagnostics"]["probe_activation_sensitivity_observed"]
    is (calculations["normalized_probe_activation_l2"] > 0),
    "Incorrect adapter-activation observation flag",
)

require(
    probe["diagnostics"]["reasoning_id_sensitivity_observed"]
    is (calculations["normalized_reasoning_id_change_l2"] > 0),
    "Incorrect categorical-ID sensitivity observation flag",
)

print("PASS: fixed-probe repeat and restored original baseline")
print("PASS: cross-block model-input fingerprints")
print("PASS: frozen adapter and single-field intervention")
print("PASS: four independently recomputed sensitivity measurements")

# ------------------------------------------------------------
# 5. Verify independent-verification log provenance.
# ------------------------------------------------------------

verification_markers = {
    "02_real_checkpoint_baseline_verification.txt": (
        "Negative/rejection tests: 4/4 PASS",
        "INDEPENDENT REAL-CHECKPOINT BASELINE VERIFICATION: PASS",
    ),
    "04_zero_adapter_integration_verification.txt": (
        "Negative/rejection tests: 5/5 PASS",
        "INDEPENDENT ZERO-ADAPTER INTEGRATION VERIFICATION: PASS",
    ),
    "07_real_fixed_probe_verification.txt": (
        "Negative/rejection tests: 7/7 PASS",
        "INDEPENDENT REAL FIXED-PROBE VERIFICATION: PASS",
    ),
}

for filename, markers in verification_markers.items():
    content = (OUT / filename).read_text(encoding="utf-8")

    for marker in markers:
        require(
            marker in content,
            f"Missing verification evidence: {filename}: {marker}",
        )

require(
    "FIXED PROBE ADAPTER PREFLIGHT: PASS"
    in (OUT / "05_fixed_probe_adapter_preflight.txt").read_text(
        encoding="utf-8"
    ),
    "Missing fixed-probe preflight pass marker",
)

print("PASS: prior verification and negative-test log markers")

# ------------------------------------------------------------
# 6. Consolidate counts and establish immutable evidence map.
# ------------------------------------------------------------

model_inferences = sum(
    item["model_inferences"]
    for item in (baseline, zero, preflight, probe)
)

training_steps = sum(
    item["adapter_training_steps"]
    for item in (baseline, zero, preflight, probe)
)

simulator_actions = sum(
    item["simulator_actions"]
    for item in (baseline, zero, preflight, probe)
)

require(model_inferences == 11, "Unexpected full-model inference total")
require(training_steps == 0, "Unexpected adapter training")
require(simulator_actions == 0, "Unexpected simulator actions")

evidence_names = (
    "01_real_checkpoint_baseline.json",
    "01_real_checkpoint_baseline.txt",
    "02_real_checkpoint_baseline_verification.txt",
    "03_zero_adapter_real_integration.json",
    "03_zero_adapter_real_integration.txt",
    "04_zero_adapter_integration_verification.txt",
    "05_fixed_probe_adapter_preflight.json",
    "05_fixed_probe_adapter_preflight.txt",
    "06_real_fixed_probe_inference.json",
    "06_real_fixed_probe_inference.txt",
    "07_real_fixed_probe_verification.txt",
)

evidence_sha256 = {
    str((OUT / name).relative_to(ROOT)): sha256_file(OUT / name)
    for name in evidence_names
}

audit = {
    "schema_version": "day14_crossblock_evidence_audit_v1",
    "date": "2026-09-29",
    "block": 4,
    "source_observation_file_sha256": actual_observation_hash,
    "source_noise_array_sha256": actual_noise_hash,
    "source_checkpoint_weights_sha256": actual_checkpoint_hash,
    "original_instruction": instruction,
    "full_checkpoint_first_action_inferences_recorded": model_inferences,
    "adapter_training_steps_recorded": training_steps,
    "simulator_actions_recorded": simulator_actions,
    "baseline_repeats_exact": True,
    "zero_adapter_identity_preserved": True,
    "fixed_probe_repeat_exact": True,
    "restored_baseline_exact": True,
    "preprocessed_input_fingerprints_agree_across_blocks_2_and_3": True,
    "probe_parameter_sha256": preflight["adapter_parameter_sha256"],
    "adapter_trained_on_demonstrations": False,
    "reasoning_id_semantics_independently_validated": False,
    "robotic_task_success_evaluated_today": False,
    "reported_action_scope": "first_action_only",
    "sensitivity_measurements": calculations,
    "original_runtime_acceptance_checks": {
        "block_2": len(zero["checks"]),
        "block_3": len(probe["checks"]),
    },
    "prior_independent_negative_tests_recorded": {
        "block_1": 4,
        "block_2": 5,
        "block_3": 7,
    },
    "evidence_file_sha256": evidence_sha256,
    "additional_model_inferences_by_this_audit": 0,
    "additional_training_steps_by_this_audit": 0,
}

temporary = DESTINATION.with_suffix(".json.tmp")
temporary.write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8",
)
temporary.replace(DESTINATION)

print()
print("=" * 76)
print("CROSS-BLOCK EVIDENCE SUMMARY")
print("=" * 76)
print("Recorded full-checkpoint inferences:", model_inferences)
print("Recorded adapter training steps:", training_steps)
print("Recorded simulator actions:", simulator_actions)
print("Original acceptance checks: Block 2 = 9, Block 3 = 11")
print("Prior independent rejection tests: 4 + 5 + 7 = 16")
print("Archived evidence files fingerprinted:", len(evidence_sha256))

for name, measurement in calculations.items():
    print(f"{name}: {measurement}")

print()
print("Report:", DESTINATION.relative_to(ROOT))
print("CROSS-BLOCK EVIDENCE AUDIT: PASS")
