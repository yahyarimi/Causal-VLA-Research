"""Day 39 Block 2E — synthetic IPC integrity and replay diagnostics.

Exercise the existing Block 2D synthetic-only workers.
Identify missing stateful replay and camera-identity checks.

No pretrained policy inference, LIBERO/MuJoCo imports,
real dataset values, simulator actions, adapter or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import base64
import copy
import json
import math
import os
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f8e800c"

SCRIPT = (
    "experiments/day39/"
    "02e_audit_protocol_integrity.py"
)

OUTPUT = (
    "outputs/day39/"
    "02e_protocol_integrity_diagnostics.json"
)

WORKER = (
    "experiments/day39/"
    "02d_test_synthetic_two_process_protocol.py"
)

PREVIOUS = {
    "experiments/day39/02_audit_environment_compatibility.py",
    "outputs/day39/02_environment_compatibility_audit.json",
    "experiments/day39/02b_check_dependency_requirements.py",
    "outputs/day39/02b_dependency_requirements.json",
    "experiments/day39/02c_verify_isolated_imports.py",
    "outputs/day39/02c_isolated_import_results.json",
    "experiments/day39/02d_test_synthetic_two_process_protocol.py",
    "outputs/day39/02d_synthetic_two_process_protocol.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


section("DAY 39 BLOCK 2E — PROTOCOL INTEGRITY DIAGNOSTICS")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected research baseline",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Remote synchronization mismatch",
)

require(
    status() == {
        "?? " + p for p in PREVIOUS | {SCRIPT}
    },
    "Unexpected working tree: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

records = {
    "2A": read_json(
        "outputs/day39/02_environment_compatibility_audit.json"
    ),
    "2B": read_json(
        "outputs/day39/02b_dependency_requirements.json"
    ),
    "2C": read_json(
        "outputs/day39/02c_isolated_import_results.json"
    ),
    "2D": read_json(
        "outputs/day39/02d_synthetic_two_process_protocol.json"
    ),
}

expected_statuses = {
    "2A": "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    "2B": "DECLARED_DEPENDENCY_REQUIREMENTS_AUDITED",
    "2C": "ISOLATED_RUNTIME_IMPORT_AUDIT_COMPLETED",
    "2D": "SYNTHETIC_TWO_PROCESS_PROTOCOL_PREFLIGHT_PASSED",
}

for step, record in records.items():
    require(
        record["status"] == expected_statuses[step],
        "Prior experiment incomplete: " + step,
    )

    require(
        record["baseline_commit"] == BASELINE,
        "Unexpected evidence baseline: " + step,
    )

    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer activity: " + step,
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Unexpected adapter authorization: " + step,
    )

    require(
        record["training_readiness"] is False,
        "Unexpected training readiness: " + step,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted",
        )

d = records["2D"]

require(
    d["negative_tests_passed"] == 9,
    "Block 2D negative-test count changed",
)

require(
    d["synthetic_bidirectional_exchange_verified"] is True,
    "Block 2D transfer evidence incomplete",
)

require(
    d["synthetic_stub_only"] is True,
    "Block 2D must use a synthetic stub",
)

require(
    d["live_rollout_authorized"] is False
    and d["action_adapter_authorized"] is False,
    "Execution authorization changed",
)

worker_path = ROOT / WORKER

require(
    worker_path.is_file(),
    "Existing synthetic worker missing",
)

worker_source = worker_path.read_bytes()

ast.parse(
    worker_source.decode("utf-8"),
    filename=str(worker_path),
)

worker_sha256 = sha256(worker_source).hexdigest()

interpreters = {
    name: Path(path)
    for name, path in d["interpreter_paths"].items()
}

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run from smolvla_local",
)

require(
    set(interpreters) == {"smolvla_local", "causal_vla"},
    "Unexpected interpreter inventory",
)

require(
    all(path.is_file() for path in interpreters.values()),
    "Required interpreter missing",
)

print("PASS: Blocks 2A–2D evidence verified")
print("PASS: existing synthetic worker source parses")
print("PASS: both interpreters located")
print("PASS: exact Git scope verified")
print("PASS: scientific restrictions unchanged")


section("1. DEFINE ISOLATED WORKER INVOCATION")


def worker(environment, role, message=None):
    child_env = os.environ.copy()

    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["HF_HUB_OFFLINE"] = "1"
    child_env["TRANSFORMERS_OFFLINE"] = "1"

    result = subprocess.run(
        [
            str(interpreters[environment]),
            "-I",
            "-B",
            str(worker_path),
            "--worker",
            role,
        ],
        cwd=ROOT,
        env=child_env,
        input=(
            None
            if message is None
            else json.dumps(
                message,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    require(
        result.returncode in (0, 2),
        "Unexpected worker termination: "
        + result.stderr[-600:],
    )

    require(
        len(result.stdout) < 4_000_000,
        "Unexpectedly large worker output",
    )

    payload = json.loads(result.stdout)

    require(
        payload["accepted"] is (result.returncode == 0),
        "Inconsistent worker acceptance and exit status",
    )

    return payload


def alter_float32_tensor(packet, tensor_name, index, value):
    changed = copy.deepcopy(packet)
    record = changed["payload"][tensor_name]

    raw = bytearray(
        base64.b64decode(
            record["data"],
            validate=True,
        )
    )

    require(
        0 <= index * 4 <= len(raw) - 4,
        "Invalid synthetic tensor index",
    )

    struct.pack_into("<f", raw, index * 4, value)

    record["data"] = base64.b64encode(
        raw
    ).decode("ascii")

    record["sha256"] = sha256(raw).hexdigest()

    return changed


print("PASS: existing synthetic worker reused unchanged")
print("PASS: no additional target-library imports")
print("PASS: no persistent worker or simulator created")


section("2. ESTABLISH POSITIVE SYNTHETIC CONTROL")

emitted = worker("causal_vla", "emit")

require(
    emitted["accepted"] is True,
    "Synthetic observation emission failed",
)

observation = emitted["packet"]

processed = worker(
    "smolvla_local",
    "infer_stub",
    observation,
)

require(
    processed["accepted"] is True,
    "Synthetic inference stub rejected valid observation",
)

require(
    processed["synthetic_stub_only"] is True
    and processed["model_inference_executed"] is False,
    "Unexpected pretrained inference",
)

action_packet = processed["packet"]

validated = worker(
    "causal_vla",
    "validate",
    action_packet,
)

require(
    validated["accepted"] is True,
    "Valid synthetic action rejected",
)

require(
    validated["simulator_actions_executed"] is False
    and validated["action_dispatch_authorized"] is False,
    "Unexpected execution authorization",
)

print("PASS: baseline synthetic observation accepted")
print("PASS: baseline synthetic action accepted")
print("PASS: simulator action dispatch denied")


section("3. RUN ADDITIONAL OBSERVATION NEGATIVE TESTS")

invalid_observations = {}

# Finite but outside the image's declared [0,1] range.
invalid_observations["camera_out_of_range"] = (
    alter_float32_tensor(
        observation,
        "observation.images.image",
        0,
        1.25,
    )
)

# Finite-value checks must also reject NaNs.
invalid_observations["nonfinite_robot_state"] = (
    alter_float32_tensor(
        observation,
        "observation.state",
        0,
        float("nan"),
    )
)

invalid_observations["missing_robot_state"] = (
    copy.deepcopy(observation)
)

del invalid_observations[
    "missing_robot_state"
]["payload"]["observation.state"]

invalid_observations["incorrect_camera_shape"] = (
    copy.deepcopy(observation)
)

invalid_observations[
    "incorrect_camera_shape"
]["payload"]["observation.images.image"]["shape"] = [
    3, 256, 255
]

invalid_observations["tampered_camera_fingerprint"] = (
    copy.deepcopy(observation)
)

invalid_observations[
    "tampered_camera_fingerprint"
]["payload"]["observation.images.image"]["sha256"] = (
    "0" * 64
)

invalid_observations["incorrect_sequence_number"] = (
    copy.deepcopy(observation)
)

invalid_observations[
    "incorrect_sequence_number"
]["sequence"] = 1

negative_results = {}

for label, message in invalid_observations.items():
    outcome = worker(
        "smolvla_local",
        "infer_stub",
        message,
    )

    require(
        outcome["accepted"] is False,
        "Invalid observation accepted: " + label,
    )

    negative_results[label] = {
        "rejected": True,
        "error_type": outcome.get("error_type"),
        "error_message": outcome.get("error_message"),
    }

    print("PASS: rejected", label)


section("4. RUN ADDITIONAL ACTION NEGATIVE TESTS")

invalid_actions = {}

invalid_actions["out_of_bounds_arm"] = (
    alter_float32_tensor(
        action_packet,
        "action",
        0,
        -1.25,
    )
)

invalid_actions["incorrect_action_sequence"] = (
    copy.deepcopy(action_packet)
)

invalid_actions[
    "incorrect_action_sequence"
]["sequence"] = 1

invalid_actions["missing_dispatch_flag"] = (
    copy.deepcopy(action_packet)
)

del invalid_actions[
    "missing_dispatch_flag"
]["payload"]["dispatch_authorized"]

for label, message in invalid_actions.items():
    outcome = worker(
        "causal_vla",
        "validate",
        message,
    )

    require(
        outcome["accepted"] is False,
        "Invalid action accepted: " + label,
    )

    negative_results[label] = {
        "rejected": True,
        "error_type": outcome.get("error_type"),
        "error_message": outcome.get("error_message"),
    }

    print("PASS: rejected", label)

require(
    len(negative_results) == 9,
    "Expected nine additional negative tests",
)

print("PASS: nine additional malformed packets rejected")


section("5. DIAGNOSE REPLAY AND CAMERA-IDENTITY GAPS")

# This reuses the SAME previously validated response.
# It is a diagnostic of independent, stateless workers.
# The packet is never sent to an action executor.
replayed = worker(
    "causal_vla",
    "validate",
    action_packet,
)

replay_accepted = replayed["accepted"]

print(
    "Repeated action packet accepted:",
    replay_accepted,
)

# Swap the complete camera payloads, including their
# correct hashes. Shape and checksum verification alone
# cannot detect semantic camera identity changes.
swapped = copy.deepcopy(observation)

camera_a = "observation.images.image"
camera_b = "observation.images.image2"

swapped["payload"][camera_a], swapped["payload"][camera_b] = (
    swapped["payload"][camera_b],
    swapped["payload"][camera_a],
)

swapped_result = worker(
    "smolvla_local",
    "infer_stub",
    swapped,
)

swapped_cameras_accepted = swapped_result["accepted"]

print(
    "Swapped-camera observation accepted:",
    swapped_cameras_accepted,
)

# The current protocol has no cryptographic association
# between observation identity and action identity.
# Do not interpret this as proof of any runtime behavior.
if swapped_cameras_accepted:
    same_action = (
        swapped_result["packet"]["payload"]["action"]["sha256"]
        == action_packet["payload"]["action"]["sha256"]
    )
else:
    same_action = False

print(
    "Synthetic stub returned same action fingerprint "
    "after camera swap:",
    same_action,
)

gaps = {
    "stateful_replay_protection":
        "NOT_IMPLEMENTED_OR_VERIFIED",
    "camera_semantic_identity_binding":
        "NOT_IMPLEMENTED_OR_VERIFIED",
    "observation_action_causal_binding":
        "NOT_IMPLEMENTED_OR_VERIFIED",
    "packet_authenticity":
        "NOT_IMPLEMENTED_OR_VERIFIED",
    "runtime_timing_and_deadlines":
        "NOT_EVALUATED",
    "real_environment_runtime_integration":
        "NOT_EVALUATED",
}

require(
    replay_accepted is True,
    "Prototype replay behavior changed; investigate before "
    "relying on earlier findings",
)

require(
    swapped_cameras_accepted is True,
    "Prototype camera-swap behavior changed; investigate",
)

require(
    same_action is True,
    "Synthetic stub behavior unexpectedly changed",
)

print("FINDING: replayed action packet accepted")
print("FINDING: swapped camera payloads accepted")
print("FINDING: synthetic stub unchanged by camera swap")
print("LIMITATION: no stateful replay or camera binding")
print("LIMITATION: no evidence of actual policy behavior")


section("6. RECORD SCIENTIFIC DECISION")

print("Cross-interpreter synthetic exchange: VERIFIED")
print("Additional malformed-packet rejection: VERIFIED")
print("Action-packet replay protection: NOT VERIFIED")
print("Camera semantic identity protection: NOT VERIFIED")
print("Observation-to-action binding: NOT VERIFIED")
print("Real SmolVLA inference: NOT PERFORMED")
print("Real LIBERO environment: NOT CREATED")
print("Integrated runtime compatibility: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 2,
    "substep": "synthetic_protocol_integrity_and_replay_diagnostics",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_PROTOCOL_INTEGRITY_GAPS_DOCUMENTED",
    "prior_protocol_preflight_verified": True,
    "existing_worker_sha256": worker_sha256,
    "synthetic_positive_control_passed": True,
    "additional_negative_tests": negative_results,
    "additional_negative_tests_passed": len(negative_results),
    "repeated_action_packet_accepted": replay_accepted,
    "swapped_camera_payloads_accepted":
        swapped_cameras_accepted,
    "synthetic_stub_action_unchanged_after_camera_swap":
        same_action,
    "unresolved_protocol_gaps": gaps,
    "scientific_decision":
        "Synthetic serialization is demonstrated, but "
        "stateful replay rejection, camera identity, "
        "observation-action binding and actual integration "
        "remain unverified. Do not authorize execution.",
    "real_model_inference_verified_this_step": False,
    "real_simulator_integration_verified": False,
    "runtime_controller_compatibility_verified": False,
    "camera_state_runtime_continuity_verified": False,
    "cross_process_runtime_latency_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "original_bddl_equivalence_verified": False,
    "target_packages_imported_this_step": False,
    "packages_installed_or_modified": False,
    "original_dataset_values_read": False,
    "expert_action_values_read": False,
    "observation_dataset_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported_this_step": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "model_to_controller_calibration_verified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

with (ROOT / OUTPUT).open(
    "x",
    encoding="utf-8",
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + p
        for p in PREVIOUS | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after audit",
)

print("PASS: Block 2E evidence saved")
print("PASS: existing synthetic worker unchanged")
print("PASS: no original demonstration values read")
print("PASS: no pretrained model or simulator execution")
print("PASS: no environment installation or modification")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 2E INTEGRITY AUDIT COMPLETE")
