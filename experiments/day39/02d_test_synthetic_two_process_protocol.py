"""Day 39 Block 2D — synthetic two-process protocol preflight.

Exchange synthetic tensor packets between Python 3.10 and 3.12.
The 'inference' worker is a deterministic stub, NOT SmolVLA.
The 'simulation' worker is a packet validator, NOT LIBERO.

No target-library imports, HDF5 access, checkpoint weights,
simulator construction, robot actions, adapter or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import base64
import binascii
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
    "02d_test_synthetic_two_process_protocol.py"
)
OUTPUT = (
    "outputs/day39/"
    "02d_synthetic_two_process_protocol.json"
)

PREVIOUS = {
    "experiments/day39/02_audit_environment_compatibility.py",
    "outputs/day39/02_environment_compatibility_audit.json",
    "experiments/day39/02b_check_dependency_requirements.py",
    "outputs/day39/02b_dependency_requirements.json",
    "experiments/day39/02c_verify_isolated_imports.py",
    "outputs/day39/02c_isolated_import_results.json",
}

PROTOCOL = "causal-vla-synthetic-ipc"
VERSION = 1
TASK = "SYNTHETIC_PROTOCOL_TEST_ONLY"
IMAGE_SHAPE = [3, 256, 256]
STATE_SHAPE = [8]
ACTION_SHAPE = [1, 50, 7]
IMAGE_KEYS = {
    "observation.images.image",
    "observation.images.image2",
}
OBS_KEYS = IMAGE_KEYS | {"observation.state", "task"}
ACTION_KEYS = {"action", "n_action_steps", "dispatch_authorized"}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        git(
            "status", "--porcelain", "--untracked-files=all"
        ).splitlines()
    )


def pack_tensor(data, shape):
    raw = bytes(data)
    count = math.prod(shape)

    require(
        len(raw) == count * 4,
        "Incorrect synthetic tensor byte length",
    )

    return {
        "dtype": "float32-le",
        "shape": shape,
        "encoding": "base64",
        "sha256": sha256(raw).hexdigest(),
        "data": base64.b64encode(raw).decode("ascii"),
    }


def unpack_tensor(record, shape, require_unit_range=False):
    require(isinstance(record, dict), "Tensor is not an object")

    require(
        set(record) == {
            "dtype", "shape", "encoding", "sha256", "data"
        },
        "Unexpected tensor fields",
    )

    require(record["dtype"] == "float32-le", "Unexpected dtype")
    require(record["shape"] == shape, "Unexpected tensor shape")
    require(record["encoding"] == "base64", "Unexpected encoding")

    encoded = record["data"]
    require(isinstance(encoded, str), "Invalid tensor data")

    expected_bytes = math.prod(shape) * 4

    require(
        len(encoded) <= ((expected_bytes + 2) // 3) * 4,
        "Encoded tensor exceeds expected size",
    )

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid tensor encoding") from exc

    require(len(raw) == expected_bytes, "Incorrect tensor byte count")
    require(
        sha256(raw).hexdigest() == record["sha256"],
        "Tensor SHA256 mismatch",
    )

    values = []
    for (value,) in struct.iter_unpack("<f", raw):
        require(math.isfinite(value), "Nonfinite tensor value")

        if require_unit_range:
            require(
                0.0 <= value <= 1.0,
                "Image value outside [0,1]",
            )

        values.append(value)

    return raw, values


def packet(kind, payload):
    return {
        "protocol": PROTOCOL,
        "version": VERSION,
        "kind": kind,
        "sequence": 0,
        "synthetic": True,
        "payload": payload,
    }


def verify_header(message, kind):
    require(isinstance(message, dict), "Packet is not an object")
    require(
        set(message) == {
            "protocol", "version", "kind",
            "sequence", "synthetic", "payload"
        },
        "Unexpected packet fields",
    )
    require(message["protocol"] == PROTOCOL, "Protocol mismatch")
    require(
        type(message["version"]) is int
        and message["version"] == VERSION,
        "Protocol version mismatch",
    )
    require(message["kind"] == kind, "Packet kind mismatch")
    require(
        type(message["sequence"]) is int
        and message["sequence"] == 0,
        "Unexpected sequence number",
    )
    require(message["synthetic"] is True, "Packet not synthetic")
    require(
        isinstance(message["payload"], dict),
        "Invalid packet payload",
    )


def synthetic_image(marker):
    raw = bytearray(math.prod(IMAGE_SHAPE) * 4)

    struct.pack_into("<f", raw, 0, marker)
    struct.pack_into("<f", raw, 4, 0.5)
    struct.pack_into("<f", raw, len(raw) - 4, 0.75)

    return pack_tensor(raw, IMAGE_SHAPE)


def worker_emit():
    require(
        Path(sys.prefix).name == "causal_vla",
        "Emitter must use causal_vla interpreter",
    )

    state = struct.pack(
        "<8f", 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8,
    )

    message = packet(
        "synthetic_observation",
        {
            "observation.images.image": synthetic_image(0.125),
            "observation.images.image2": synthetic_image(0.875),
            "observation.state": pack_tensor(
                state, STATE_SHAPE
            ),
            "task": TASK,
        },
    )

    return {
        "accepted": True,
        "packet": message,
    }


def worker_inference_stub(message):
    require(
        Path(sys.prefix).name == "smolvla_local",
        "Inference stub must use smolvla_local interpreter",
    )

    verify_header(message, "synthetic_observation")
    payload = message["payload"]

    require(set(payload) == OBS_KEYS, "Observation fields mismatch")
    require(payload["task"] == TASK, "Unexpected synthetic task")

    image_hashes = []
    for name in sorted(IMAGE_KEYS):
        raw, _ = unpack_tensor(
            payload[name],
            IMAGE_SHAPE,
            require_unit_range=True,
        )
        image_hashes.append(sha256(raw).hexdigest())

    require(
        image_hashes[0] != image_hashes[1],
        "Distinct synthetic cameras unexpectedly identical",
    )

    _, state = unpack_tensor(
        payload["observation.state"], STATE_SHAPE
    )
    require(len(state) == 8, "Incorrect state vector length")

    # Synthetic constants only. No pretrained policy inference.
    one_action = [0.125, -0.25, 0.375, 0.0, 0.1, -0.1, -0.75]
    raw = struct.pack("<" + "f" * 350, *(one_action * 50))

    response = packet(
        "synthetic_action_chunk",
        {
            "action": pack_tensor(raw, ACTION_SHAPE),
            "n_action_steps": 1,
            "dispatch_authorized": False,
        },
    )

    return {
        "accepted": True,
        "packet": response,
        "observation_shapes_verified": True,
        "synthetic_stub_only": True,
        "model_inference_executed": False,
    }


def worker_validate_action(message):
    require(
        Path(sys.prefix).name == "causal_vla",
        "Action validator must use causal_vla interpreter",
    )

    verify_header(message, "synthetic_action_chunk")
    payload = message["payload"]

    require(set(payload) == ACTION_KEYS, "Action fields mismatch")
    require(
        type(payload["n_action_steps"]) is int
        and payload["n_action_steps"] == 1,
        "Unexpected selected-action count",
    )
    require(
        payload["dispatch_authorized"] is False,
        "Action dispatch must remain denied",
    )

    _, values = unpack_tensor(payload["action"], ACTION_SHAPE)
    require(len(values) == 350, "Unexpected action element count")

    require(
        all(-1.0 <= value <= 1.0 for value in values),
        "Synthetic action outside nominal controller bounds",
    )

    return {
        "accepted": True,
        "action_shape_verified": True,
        "controller_bounds_fixture_verified": True,
        "simulator_actions_executed": False,
        "action_dispatch_authorized": False,
    }


def execute_worker(role):
    try:
        if role == "emit":
            result = worker_emit()
        else:
            message = json.loads(sys.stdin.read())

            if role == "infer_stub":
                result = worker_inference_stub(message)
            elif role == "validate":
                result = worker_validate_action(message)
            else:
                raise ValueError("Unknown worker role")

        print(json.dumps(result, separators=(",", ":")))
        return 0

    except Exception as exc:
        print(json.dumps({
            "accepted": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:250],
        }))
        return 2


# Worker mode avoids Git and research-file operations.
if len(sys.argv) == 3 and sys.argv[1] == "--worker":
    sys.exit(execute_worker(sys.argv[2]))


section("DAY 39 BLOCK 2D — TWO-PROCESS PROTOCOL PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
)
require(git("branch", "--show-current") == "main", "Wrong branch")
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Remote synchronization mismatch",
)
require(
    status() == {"?? " + name for name in PREVIOUS | {SCRIPT}},
    "Unexpected working-tree scope: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

a = json.loads(
    (ROOT / "outputs/day39/02_environment_compatibility_audit.json")
    .read_text(encoding="utf-8")
)
b = json.loads(
    (ROOT / "outputs/day39/02b_dependency_requirements.json")
    .read_text(encoding="utf-8")
)
c = json.loads(
    (ROOT / "outputs/day39/02c_isolated_import_results.json")
    .read_text(encoding="utf-8")
)

require(
    a["status"] == "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    "Block 2A evidence incomplete",
)
require(
    b["status"] == "DECLARED_DEPENDENCY_REQUIREMENTS_AUDITED",
    "Block 2B evidence incomplete",
)
require(
    c["status"] == "ISOLATED_RUNTIME_IMPORT_AUDIT_COMPLETED",
    "Block 2C evidence incomplete",
)
require(
    c["successful_imports"] == 6
    and c["failed_or_timed_out_imports"] == 0,
    "Six isolated imports have not passed",
)

for record in (a, b, c):
    require(
        record["baseline_commit"] == BASELINE,
        "Prior evidence baseline mismatch",
    )
    require(
        record["optimizer_steps"] == 0
        and record["adapter_conditioning_authorized"] is False,
        "Research restrictions changed",
    )
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate improperly promoted",
        )

interpreters = {
    name: Path(a["environments"][name]["interpreter"])
    for name in ("smolvla_local", "causal_vla")
}

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run parent in smolvla_local",
)
require(
    all(path.is_file() for path in interpreters.values()),
    "One of the existing interpreters is missing",
)

print("PASS: Blocks 2A–2C evidence verified")
print("PASS: Git baseline and exact file scope")
print("PASS: separate Python interpreters available")
print("PASS: scientific restrictions preserved")


def call_worker(environment, role, message=None):
    child_environment = os.environ.copy()
    child_environment["PYTHONDONTWRITEBYTECODE"] = "1"
    child_environment["CUDA_VISIBLE_DEVICES"] = ""
    child_environment["OMP_NUM_THREADS"] = "1"
    child_environment["HF_HUB_OFFLINE"] = "1"

    completed = subprocess.run(
        [
            str(interpreters[environment]),
            "-I", "-B",
            str(ROOT / SCRIPT),
            "--worker", role,
        ],
        input=(
            None if message is None
            else json.dumps(message, separators=(",", ":"))
        ),
        text=True,
        capture_output=True,
        cwd=ROOT,
        env=child_environment,
        timeout=30,
        check=False,
    )

    require(
        completed.returncode in (0, 2),
        "Unexpected worker termination: "
        + completed.stderr[-500:],
    )
    require(
        len(completed.stdout) < 4_000_000,
        "Worker output exceeds protocol size limit",
    )

    result = json.loads(completed.stdout)

    require(
        result["accepted"] is (completed.returncode == 0),
        "Inconsistent child acceptance status",
    )

    return result


section("1. PRODUCE SYNTHETIC OBSERVATION IN PYTHON 3.10")

emitted = call_worker("causal_vla", "emit")

require(emitted["accepted"] is True, "Synthetic emitter failed")

observation = emitted["packet"]
verify_header(observation, "synthetic_observation")

require(
    set(observation["payload"]) == OBS_KEYS,
    "Unexpected observation fields",
)

print("PASS: Python 3.10 emitted synthetic observation")
print("PASS: two cameras, each [3,256,256] float32")
print("PASS: one synthetic eight-dimensional robot state")
print("PASS: protocol version and packet fields verified")


section("2. TRANSFER TO PYTHON 3.12 INFERENCE STUB")

inferred = call_worker(
    "smolvla_local", "infer_stub", observation
)

require(inferred["accepted"] is True, "Synthetic inference stub failed")
require(
    inferred["model_inference_executed"] is False,
    "Unexpected real model inference",
)
require(
    inferred["observation_shapes_verified"] is True,
    "Observation protocol validation failed",
)

action_packet = inferred["packet"]
verify_header(action_packet, "synthetic_action_chunk")

print("PASS: synthetic observation validated across interpreters")
print("PASS: camera tensor hashes and values validated")
print("PASS: 8D synthetic state validated")
print("PASS: synthetic action chunk [1,50,7] generated")
print("PASS: no pretrained policy invoked")


section("3. RETURN ACTION TO PYTHON 3.10 VALIDATOR")

accepted = call_worker(
    "causal_vla", "validate", action_packet
)

require(accepted["accepted"] is True, "Action packet rejected")
require(
    accepted["controller_bounds_fixture_verified"] is True,
    "Synthetic bounds check failed",
)
require(
    accepted["simulator_actions_executed"] is False
    and accepted["action_dispatch_authorized"] is False,
    "Action execution restriction violated",
)

print("PASS: bidirectional serialized packet exchange")
print("PASS: 50x7 synthetic action tensor validated")
print("PASS: nominal [-1,1] bounds checked")
print("PASS: action dispatch remained denied")


section("4. RUN NEGATIVE PROTOCOL TESTS")

def replace_action_bytes(original, index, value):
    altered = copy.deepcopy(original)
    tensor = altered["payload"]["action"]
    raw = bytearray(base64.b64decode(tensor["data"]))

    struct.pack_into("<f", raw, index * 4, value)

    altered["payload"]["action"] = pack_tensor(
        raw, ACTION_SHAPE
    )
    return altered


bad_packets = {}

bad_packets["out_of_bounds_gripper"] = (
    replace_action_bytes(action_packet, 6, -1.125)
)

bad_packets["nonfinite_action"] = (
    replace_action_bytes(action_packet, 0, float("nan"))
)

bad_packets["incorrect_action_shape"] = copy.deepcopy(action_packet)
bad_packets["incorrect_action_shape"]["payload"]["action"][
    "shape"
] = [1, 49, 7]

bad_packets["tampered_fingerprint"] = copy.deepcopy(action_packet)
bad_packets["tampered_fingerprint"]["payload"]["action"][
    "sha256"
] = "0" * 64

bad_packets["unauthorized_dispatch"] = copy.deepcopy(action_packet)
bad_packets["unauthorized_dispatch"]["payload"][
    "dispatch_authorized"
] = True

bad_packets["unexpected_action_field"] = copy.deepcopy(action_packet)
bad_packets["unexpected_action_field"]["payload"][
    "controller_override"
] = True

bad_packets["incorrect_protocol_version"] = copy.deepcopy(action_packet)
bad_packets["incorrect_protocol_version"]["version"] = 2

bad_packets["incorrect_selected_step_count"] = copy.deepcopy(action_packet)
bad_packets["incorrect_selected_step_count"]["payload"][
    "n_action_steps"
] = 2

negative_results = {}

for label, bad in bad_packets.items():
    outcome = call_worker("causal_vla", "validate", bad)

    require(
        outcome["accepted"] is False,
        "Invalid synthetic action was accepted: " + label,
    )

    negative_results[label] = {
        "rejected": True,
        "error_type": outcome["error_type"],
        "error_message": outcome["error_message"],
    }

    print("PASS: rejected", label)

bad_observation = copy.deepcopy(observation)
del bad_observation["payload"]["observation.images.image2"]

obs_rejection = call_worker(
    "smolvla_local", "infer_stub", bad_observation
)

require(
    obs_rejection["accepted"] is False,
    "Missing-camera observation was accepted",
)

negative_results["missing_camera"] = {
    "rejected": True,
    "error_type": obs_rejection["error_type"],
    "error_message": obs_rejection["error_message"],
}

print("PASS: rejected missing_camera")
print("PASS: nine synthetic negative protocol tests")


section("5. RECORD SCIENTIFIC LIMITATIONS")

print("Two-interpreter synthetic serialization: VERIFIED")
print("Synthetic tensor shapes and fingerprints: VERIFIED")
print("Synthetic invalid-packet rejection: VERIFIED")
print("Real SmolVLA inference: NOT PERFORMED")
print("Real LIBERO environment: NOT CREATED")
print("Cross-process runtime timing: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Actual camera/state continuity: UNVERIFIED")
print("Actual model-to-controller calibration: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 2,
    "substep": "synthetic_two_process_protocol_preflight",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "SYNTHETIC_TWO_PROCESS_PROTOCOL_PREFLIGHT_PASSED",
    "prior_isolated_imports_verified": True,
    "interpreter_paths": {
        name: str(path)
        for name, path in interpreters.items()
    },
    "protocol": PROTOCOL,
    "protocol_version": VERSION,
    "synthetic_observation_keys": sorted(OBS_KEYS),
    "synthetic_image_shape": IMAGE_SHAPE,
    "synthetic_state_shape": STATE_SHAPE,
    "synthetic_action_chunk_shape": ACTION_SHAPE,
    "synthetic_selected_action_steps": 1,
    "synthetic_bidirectional_exchange_verified": True,
    "synthetic_fingerprint_validation_verified": True,
    "synthetic_action_bounds_fixture_verified": True,
    "negative_protocol_results": negative_results,
    "negative_tests_passed": len(negative_results),
    "target_packages_imported_this_step": False,
    "synthetic_stub_only": True,
    "real_model_inference_verified_this_step": False,
    "real_simulator_integration_verified": False,
    "runtime_controller_compatibility_verified": False,
    "live_camera_state_continuity_verified": False,
    "cross_process_runtime_latency_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "original_bddl_equivalence_verified": False,
    "packages_installed_or_modified": False,
    "original_dataset_values_read": False,
    "expert_action_values_read": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + p for p in PREVIOUS | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after preflight",
)

print("PASS: synthetic protocol evidence saved")
print("PASS: both Conda environments unchanged")
print("PASS: no target libraries imported in this step")
print("PASS: no pretrained weights or actual model inference")
print("PASS: no simulator creation or action execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 2D SYNTHETIC PROTOCOL PREFLIGHT COMPLETE")
