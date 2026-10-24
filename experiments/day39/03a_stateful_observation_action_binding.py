"""Day 39 Block 3A — synthetic stateful observation-action binding.

Demonstrate:
- Single-use action acceptance
- Observation/action fingerprint correspondence
- Session, sequence and nonce consistency
- Trusted synthetic camera-fixture role consistency
- Negative-test rejection

This is an isolated research fixture, NOT a runtime adapter.
No LIBERO/MuJoCo, checkpoint, inference, robot actions,
training, or original demonstration values are used.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import base64
import copy
import json
import math
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "bf76682"

SCRIPT = (
    "experiments/day39/"
    "03a_stateful_observation_action_binding.py"
)

OUTPUT = (
    "outputs/day39/"
    "03a_stateful_observation_action_binding.json"
)

BLOCK2_CLOSURE = (
    "outputs/day39/"
    "02f_environment_compatibility_closure.json"
)

BLOCK2_INTEGRITY = (
    "outputs/day39/"
    "02e_protocol_integrity_diagnostics.json"
)

PROTOCOL = "causal-vla-synthetic-binding-v1"
SESSION = "SYNTHETIC_SESSION_001"
NONCE = "SYNTHETIC_NONCE_001"
TASK = "SYNTHETIC_FIXTURE_ONLY"

IMAGE_SHAPE = [3, 256, 256]
STATE_SHAPE = [8]
ACTION_SHAPE = [1, 50, 7]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def hash_bytes(data):
    return sha256(data).hexdigest()


def canonical_hash(record):
    payload = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hash_bytes(payload)


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


section("DAY 39 BLOCK 3A — STATEFUL INTEGRITY PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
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
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ) == "?? " + SCRIPT,
    "Unexpected working-tree changes",
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

closure = read_json(BLOCK2_CLOSURE)
integrity = read_json(BLOCK2_INTEGRITY)

require(
    closure["status"]
    == "DAY39_BLOCK2_ENVIRONMENT_COMPATIBILITY_REVIEW_CLOSED",
    "Block 2 closure incomplete",
)

require(
    closure["baseline_commit"] == "9a7dd6b",
    "Unexpected Block 2F evidence baseline",
)

require(
    integrity["status"]
    == "SYNTHETIC_PROTOCOL_INTEGRITY_GAPS_DOCUMENTED",
    "Prior integrity audit incomplete",
)

require(
    integrity["repeated_action_packet_accepted"] is True,
    "Prior replay result missing",
)

require(
    integrity["swapped_camera_payloads_accepted"] is True,
    "Prior camera-swap result missing",
)

for record in (closure, integrity):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer activity",
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized",
    )

    require(
        record["live_rollout_authorized"] is False,
        "Rollout unexpectedly authorized",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate improperly promoted",
        )

print("PASS: Block 2 closing commit verified")
print("PASS: Block 2 evidence verified")
print("PASS: prior replay and camera-swap gaps documented")
print("PASS: exact new research-file scope")
print("PASS: scientific restrictions maintained")


section("1. GENERATE TRUSTED SYNTHETIC FIXTURES")


def image_bytes(marker):
    raw = bytearray(math.prod(IMAGE_SHAPE) * 4)

    struct.pack_into("<f", raw, 0, marker)
    struct.pack_into("<f", raw, 4, 0.5)
    struct.pack_into("<f", raw, len(raw) - 4, 0.75)

    return bytes(raw)


camera_a = image_bytes(0.125)
camera_b = image_bytes(0.875)

state_bytes = struct.pack(
    "<8f",
    0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8,
)

TRUSTED_FIXTURE = {
    "observation.images.image": hash_bytes(camera_a),
    "observation.images.image2": hash_bytes(camera_b),
}

require(
    len(TRUSTED_FIXTURE) == 2,
    "Expected two synthetic camera roles",
)

require(
    len(set(TRUSTED_FIXTURE.values())) == 2,
    "Synthetic cameras must be distinct",
)

print("PASS: two distinct synthetic camera fixtures")
print("PASS: camera shapes [3,256,256]")
print("PASS: one 8D synthetic state")
print("PASS: role-specific fixture fingerprints established")


def make_observation():
    return {
        "protocol": PROTOCOL,
        "session_id": SESSION,
        "sequence": 0,
        "nonce": NONCE,
        "synthetic": True,
        "task": TASK,
        "camera_shapes": {
            name: list(IMAGE_SHAPE)
            for name in TRUSTED_FIXTURE
        },
        "camera_hashes": dict(TRUSTED_FIXTURE),
        "state_shape": list(STATE_SHAPE),
        "state_sha256": hash_bytes(state_bytes),
    }


def action_raw_bytes():
    action = [
        0.125,
        -0.25,
        0.375,
        0.0,
        0.1,
        -0.1,
        -0.75,
    ] * 50

    require(
        len(action) == 350,
        "Unexpected synthetic action count",
    )

    return struct.pack("<350f", *action)


def make_action(observation_hash):
    raw = action_raw_bytes()

    return {
        "protocol": PROTOCOL,
        "session_id": SESSION,
        "sequence": 0,
        "nonce": NONCE,
        "observation_sha256": observation_hash,
        "synthetic": True,
        "action_shape": list(ACTION_SHAPE),
        "action_encoding": "base64",
        "action_data": base64.b64encode(raw).decode("ascii"),
        "action_sha256": hash_bytes(raw),
        "n_action_steps": 1,
        "dispatch_authorized": False,
    }


OBS_FIELDS = set(make_observation())
ACTION_FIELDS = set(make_action("0" * 64))


section("2. IMPLEMENT ISOLATED STATEFUL VALIDATOR")


class SyntheticSessionValidator:
    """Fixture-scoped, one-use protocol validator.

    State is local to this object. It is not a production
    authenticator, hardware controller, or deployed policy gate.
    """

    def __init__(self):
        self.phase = "AWAITING_OBSERVATION"
        self.pending_observation_hash = None
        self.accepted_action = False

    def accept_observation(self, message):
        require(
            self.phase == "AWAITING_OBSERVATION",
            "Unexpected observation or session replay",
        )

        require(
            isinstance(message, dict)
            and set(message) == OBS_FIELDS,
            "Invalid observation structure",
        )

        require(
            message["protocol"] == PROTOCOL,
            "Observation protocol mismatch",
        )

        require(
            message["session_id"] == SESSION,
            "Observation session mismatch",
        )

        require(
            type(message["sequence"]) is int
            and message["sequence"] == 0,
            "Observation sequence mismatch",
        )

        require(
            message["nonce"] == NONCE,
            "Observation nonce mismatch",
        )

        require(
            message["synthetic"] is True
            and message["task"] == TASK,
            "Non-fixture observation",
        )

        require(
            message["camera_shapes"]
            == {
                name: IMAGE_SHAPE
                for name in TRUSTED_FIXTURE
            },
            "Camera shape or role mismatch",
        )

        # The known fixture is an independent, trusted
        # test anchor. Real camera authenticity is unverified.
        require(
            message["camera_hashes"] == TRUSTED_FIXTURE,
            "Synthetic camera-role identity mismatch",
        )

        require(
            message["state_shape"] == STATE_SHAPE,
            "Synthetic state shape mismatch",
        )

        require(
            message["state_sha256"] == hash_bytes(state_bytes),
            "Synthetic state fingerprint mismatch",
        )

        self.pending_observation_hash = canonical_hash(message)
        self.phase = "AWAITING_ACTION"

        return self.pending_observation_hash

    def accept_action(self, message):
        require(
            self.phase == "AWAITING_ACTION"
            and self.accepted_action is False,
            "Action replay or unexpected session phase",
        )

        require(
            isinstance(message, dict)
            and set(message) == ACTION_FIELDS,
            "Invalid action structure",
        )

        require(
            message["protocol"] == PROTOCOL,
            "Action protocol mismatch",
        )

        require(
            message["session_id"] == SESSION,
            "Action session mismatch",
        )

        require(
            type(message["sequence"]) is int
            and message["sequence"] == 0,
            "Action sequence mismatch",
        )

        require(
            message["nonce"] == NONCE,
            "Action nonce mismatch",
        )

        require(
            message["synthetic"] is True,
            "Non-synthetic action prohibited",
        )

        require(
            message["observation_sha256"]
            == self.pending_observation_hash,
            "Action is not bound to pending observation",
        )

        require(
            message["action_shape"] == ACTION_SHAPE,
            "Action shape mismatch",
        )

        require(
            message["action_encoding"] == "base64",
            "Unsupported action encoding",
        )

        require(
            type(message["n_action_steps"]) is int
            and message["n_action_steps"] == 1,
            "Selected-action count mismatch",
        )

        require(
            message["dispatch_authorized"] is False,
            "Action dispatch must remain denied",
        )

        require(
            isinstance(message["action_data"], str)
            and len(message["action_data"]) <= 2000,
            "Invalid encoded action size",
        )

        raw = base64.b64decode(
            message["action_data"],
            validate=True,
        )

        require(
            len(raw) == 350 * 4,
            "Incorrect action byte count",
        )

        require(
            hash_bytes(raw) == message["action_sha256"],
            "Action checksum mismatch",
        )

        values = [
            item[0]
            for item in struct.iter_unpack("<f", raw)
        ]

        require(
            all(
                math.isfinite(value)
                and -1.0 <= value <= 1.0
                for value in values
            ),
            "Nonfinite or out-of-bounds synthetic action",
        )

        self.accepted_action = True
        self.phase = "CLOSED"

        return {
            "accepted": True,
            "consumed_once": True,
            "dispatch_authorized": False,
        }


section("3. RUN POSITIVE OBSERVATION–ACTION TEST")

observation = make_observation()
validator = SyntheticSessionValidator()

observation_hash = validator.accept_observation(observation)
action_packet = make_action(observation_hash)

accepted = validator.accept_action(action_packet)

require(
    accepted["accepted"] is True,
    "Positive synthetic action rejected",
)

require(
    accepted["dispatch_authorized"] is False,
    "Action dispatch unexpectedly authorized",
)

require(
    validator.phase == "CLOSED",
    "Validator failed to close consumed session",
)

print("PASS: synthetic observation accepted")
print("PASS: action bound to observation fingerprint")
print("PASS: session, sequence and nonce validated")
print("PASS: synthetic action accepted exactly once")
print("PASS: dispatch remained denied")


section("4. RUN STATEFUL REPLAY NEGATIVE TESTS")

negative_results = {}


def expect_rejection(label, fn):
    try:
        fn()
    except (
        ValueError,
        KeyError,
        TypeError,
        base64.binascii.Error,
    ) as error:
        negative_results[label] = {
            "rejected": True,
            "error_type": type(error).__name__,
            "reason": str(error)[:180],
        }

        print("PASS: rejected", label)
    else:
        raise RuntimeError(
            "Negative test unexpectedly accepted: " + label
        )


# Reusing the already accepted action must fail.
expect_rejection(
    "replayed_action",
    lambda: validator.accept_action(action_packet),
)

expect_rejection(
    "replayed_observation",
    lambda: validator.accept_observation(observation),
)


def fresh_action_validator():
    session = SyntheticSessionValidator()
    fingerprint = session.accept_observation(make_observation())
    return session, make_action(fingerprint)


def test_mutated_action(label, mutator):
    session, message = fresh_action_validator()
    mutator(message)

    expect_rejection(
        label,
        lambda: session.accept_action(message),
    )


test_mutated_action(
    "wrong_observation_binding",
    lambda message: message.__setitem__(
        "observation_sha256", "0" * 64
    ),
)

test_mutated_action(
    "wrong_action_nonce",
    lambda message: message.__setitem__(
        "nonce", "INCORRECT_NONCE"
    ),
)

test_mutated_action(
    "wrong_action_sequence",
    lambda message: message.__setitem__(
        "sequence", 1
    ),
)

test_mutated_action(
    "wrong_session_id",
    lambda message: message.__setitem__(
        "session_id", "OTHER_SESSION"
    ),
)

test_mutated_action(
    "unauthorized_dispatch",
    lambda message: message.__setitem__(
        "dispatch_authorized", True
    ),
)

test_mutated_action(
    "tampered_action_checksum",
    lambda message: message.__setitem__(
        "action_sha256", "0" * 64
    ),
)


def change_action_value(message, index, new_value):
    raw = bytearray(
        base64.b64decode(
            message["action_data"],
            validate=True,
        )
    )

    struct.pack_into("<f", raw, index * 4, new_value)

    message["action_data"] = (
        base64.b64encode(raw).decode("ascii")
    )

    message["action_sha256"] = hash_bytes(raw)


test_mutated_action(
    "out_of_bounds_gripper",
    lambda message: change_action_value(
        message, 6, -1.25
    ),
)

test_mutated_action(
    "nonfinite_action",
    lambda message: change_action_value(
        message, 0, float("nan")
    ),
)


section("5. TEST TRUSTED SYNTHETIC CAMERA-ROLE BINDING")


def test_mutated_observation(label, mutator):
    session = SyntheticSessionValidator()
    message = copy.deepcopy(observation)
    mutator(message)

    expect_rejection(
        label,
        lambda: session.accept_observation(message),
    )


def swap_cameras(message):
    names = sorted(TRUSTED_FIXTURE)

    message["camera_hashes"][names[0]], (
        message["camera_hashes"][names[1]]
    ) = (
        message["camera_hashes"][names[1]],
        message["camera_hashes"][names[0]],
    )


test_mutated_observation(
    "swapped_camera_roles",
    swap_cameras,
)

test_mutated_observation(
    "missing_camera",
    lambda message: message["camera_hashes"].pop(
        "observation.images.image2"
    ),
)

test_mutated_observation(
    "changed_camera_fingerprint",
    lambda message: message["camera_hashes"].__setitem__(
        "observation.images.image",
        "0" * 64,
    ),
)

test_mutated_observation(
    "wrong_observation_sequence",
    lambda message: message.__setitem__(
        "sequence", 1
    ),
)

test_mutated_observation(
    "wrong_observation_task",
    lambda message: message.__setitem__(
        "task", "OTHER_SYNTHETIC_TASK"
    ),
)

require(
    len(negative_results) == 15,
    "Expected exactly 15 negative tests",
)

print("PASS: 15/15 negative tests rejected")
print("PASS: known synthetic camera swap detected")
print("PASS: replayed action rejected")
print("PASS: observation-action fingerprint mismatch rejected")


section("6. DOCUMENT LIMITATIONS AND SCIENTIFIC GATES")

print("Fixture-scoped replay rejection: VERIFIED")
print("Fixture-scoped observation-action binding: VERIFIED")
print("Fixture-scoped camera-role consistency: VERIFIED")
print("Synthetic nominal action bounds: VERIFIED")

print("Real camera-source authentication: UNVERIFIED")
print("Cryptographic message authentication: NOT IMPLEMENTED")
print("Persistent replay protection across processes: UNVERIFIED")
print("Concurrent session safety: UNVERIFIED")
print("Production nonce freshness: UNVERIFIED")
print("Live observation-action causal faithfulness: UNVERIFIED")
print("Original BDDL task equivalence: UNVERIFIED")
print("Real SmolVLA/LIBERO integration: UNVERIFIED")
print("Policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Runtime action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED BLOCK 3A EVIDENCE")

record = {
    "research_day": 39,
    "block": 3,
    "substep": "stateful_synthetic_observation_action_binding",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_STATEFUL_BINDING_FIXTURE_TESTS_PASSED",
    "prior_block2_closure_verified": True,
    "protocol_name": PROTOCOL,
    "fixture_session": SESSION,
    "fixture_task": TASK,
    "synthetic_image_shape": IMAGE_SHAPE,
    "synthetic_state_shape": STATE_SHAPE,
    "synthetic_action_shape": ACTION_SHAPE,
    "trusted_synthetic_camera_hashes": TRUSTED_FIXTURE,
    "observation_packet_sha256": observation_hash,
    "positive_control_passed": True,
    "action_accepted_once": True,
    "replay_rejected_in_fixture": True,
    "camera_swap_rejected_in_fixture": True,
    "observation_action_hash_binding_verified_in_fixture": True,
    "negative_results": negative_results,
    "negative_tests_passed": len(negative_results),
    "stateful_protocol_verified_in_synthetic_fixture_only": True,
    "real_camera_identity_verified": False,
    "cryptographic_authenticity_verified": False,
    "persistent_replay_protection_verified": False,
    "concurrent_session_safety_verified": False,
    "production_nonce_freshness_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
    "integrated_runtime_compatibility_verified": False,
    "original_bddl_equivalence_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "original_dataset_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "packages_installed_or_modified": False,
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
    json.dump(record, stream, indent=2)
    stream.write("\n")

actual = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

expected = {
    "?? " + SCRIPT,
    "?? " + OUTPUT,
}

require(
    actual == expected,
    "Unexpected research artifact scope: "
    + repr(sorted(actual)),
)

print("PASS: Block 3A structured evidence saved")
print("PASS: exactly two new untracked artifacts")
print("PASS: no simulator, model weights or inference")
print("PASS: no robot actions, optimizer or training")
print("PASS: previous committed research unchanged")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 3A — SYNTHETIC BINDING AUDIT COMPLETE")
