"""Day 39 Block 3B — synthetic multi-session integrity.

Demonstrates:
- Independent interleaved session sequences
- Single-use observation/action correspondence
- Session-specific nonces and observation fingerprints
- Fixture-anchored synthetic camera-role checks
- Rejection of stale, replayed and malformed packets

Not a production protocol or runtime action adapter.
No model weights, HDF5, simulator, actions or training.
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
BASELINE = "61b74d0"

SCRIPT = (
    "experiments/day39/"
    "03b_multisession_sequence_integrity.py"
)

OUTPUT = (
    "outputs/day39/"
    "03b_multisession_sequence_integrity.json"
)

PRIOR = (
    "outputs/day39/"
    "03a_stateful_observation_action_binding.json"
)

PROTOCOL = "causal-vla-synthetic-multisession-v1"
TASK = "SYNTHETIC_MULTISESSION_FIXTURE_ONLY"

SESSIONS = ("fixture-A", "fixture-B")
STEPS_PER_SESSION = 2
IMAGE_SHAPE = [3, 256, 256]
STATE_SHAPE = [8]
ACTION_SHAPE = [1, 50, 7]

OBS_FIELDS = {
    "protocol",
    "session_id",
    "sequence",
    "nonce",
    "synthetic",
    "task",
    "camera_hashes",
    "camera_shapes",
    "state_shape",
    "state_sha256",
}

ACTION_FIELDS = {
    "protocol",
    "session_id",
    "sequence",
    "nonce",
    "synthetic",
    "observation_sha256",
    "action_shape",
    "action_encoding",
    "action_data",
    "action_sha256",
    "n_action_steps",
    "dispatch_authorized",
}

CAMERA_NAMES = (
    "observation.images.image",
    "observation.images.image2",
)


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


def digest_bytes(value):
    return sha256(value).hexdigest()


def canonical_digest(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return digest_bytes(encoded)


def fixture_nonce(session, sequence):
    return f"synthetic-nonce::{session}::{sequence}"


def fixture_camera_hashes(session, sequence):
    return {
        name: digest_bytes(
            (
                f"synthetic-camera::{session}::"
                f"{sequence}::{name}"
            ).encode("utf-8")
        )
        for name in CAMERA_NAMES
    }


def fixture_state_hash(session, sequence):
    return digest_bytes(
        f"synthetic-state::{session}::{sequence}".encode("utf-8")
    )


def make_observation(session, sequence):
    require(session in SESSIONS, "Unknown fixture session")
    require(
        0 <= sequence < STEPS_PER_SESSION,
        "Unsupported fixture sequence",
    )

    return {
        "protocol": PROTOCOL,
        "session_id": session,
        "sequence": sequence,
        "nonce": fixture_nonce(session, sequence),
        "synthetic": True,
        "task": TASK,
        "camera_hashes": fixture_camera_hashes(
            session, sequence
        ),
        "camera_shapes": {
            name: list(IMAGE_SHAPE)
            for name in CAMERA_NAMES
        },
        "state_shape": list(STATE_SHAPE),
        "state_sha256": fixture_state_hash(
            session, sequence
        ),
    }


def make_action(observation):
    session = observation["session_id"]
    sequence = observation["sequence"]

    # Entirely synthetic constants, not policy outputs.
    shift = (
        0.05 if session == "fixture-B" else 0.0
    ) + 0.1 * sequence

    row = [
        0.125 + shift,
        -0.25,
        0.375,
        0.0,
        0.1,
        -0.1,
        -0.75,
    ]

    raw = struct.pack("<350f", *(row * 50))

    return {
        "protocol": PROTOCOL,
        "session_id": session,
        "sequence": sequence,
        "nonce": observation["nonce"],
        "synthetic": True,
        "observation_sha256": canonical_digest(observation),
        "action_shape": list(ACTION_SHAPE),
        "action_encoding": "base64",
        "action_data": base64.b64encode(raw).decode("ascii"),
        "action_sha256": digest_bytes(raw),
        "n_action_steps": 1,
        "dispatch_authorized": False,
    }


class FixtureValidator:
    """In-memory synthetic session-specific validator only."""

    def __init__(self):
        self.sessions = {
            name: {
                "expected_sequence": 0,
                "pending_digest": None,
                "phase": "AWAIT_OBSERVATION",
                "accepted_actions": 0,
            }
            for name in SESSIONS
        }
        self.consumed_actions = set()

    def accept_observation(self, message):
        require(
            isinstance(message, dict)
            and set(message) == OBS_FIELDS,
            "Observation structure mismatch",
        )
        require(
            message["protocol"] == PROTOCOL,
            "Observation protocol mismatch",
        )

        session = message["session_id"]
        require(session in self.sessions, "Unknown session")

        slot = self.sessions[session]

        require(
            slot["phase"] == "AWAIT_OBSERVATION",
            "Unexpected observation phase",
        )
        require(
            type(message["sequence"]) is int
            and message["sequence"] == slot["expected_sequence"],
            "Observation sequence mismatch",
        )

        sequence = message["sequence"]

        require(
            sequence < STEPS_PER_SESSION,
            "Session sequence exhausted",
        )
        require(
            message["nonce"] == fixture_nonce(session, sequence),
            "Observation nonce mismatch",
        )
        require(
            message["synthetic"] is True
            and message["task"] == TASK,
            "Unexpected observation task or mode",
        )
        require(
            message["camera_hashes"]
            == fixture_camera_hashes(session, sequence),
            "Synthetic camera-role identity mismatch",
        )
        require(
            message["camera_shapes"]
            == {
                name: IMAGE_SHAPE
                for name in CAMERA_NAMES
            },
            "Camera shape mismatch",
        )
        require(
            message["state_shape"] == STATE_SHAPE,
            "Robot-state shape mismatch",
        )
        require(
            message["state_sha256"]
            == fixture_state_hash(session, sequence),
            "Robot-state fixture mismatch",
        )

        observation_hash = canonical_digest(message)

        slot["pending_digest"] = observation_hash
        slot["phase"] = "AWAIT_ACTION"

        return observation_hash

    def accept_action(self, message):
        require(
            isinstance(message, dict)
            and set(message) == ACTION_FIELDS,
            "Action structure mismatch",
        )
        require(
            message["protocol"] == PROTOCOL,
            "Action protocol mismatch",
        )

        session = message["session_id"]
        require(session in self.sessions, "Unknown session")

        slot = self.sessions[session]

        require(
            slot["phase"] == "AWAIT_ACTION",
            "Action replay or missing pending observation",
        )

        sequence = slot["expected_sequence"]

        require(
            type(message["sequence"]) is int
            and message["sequence"] == sequence,
            "Action sequence mismatch",
        )
        require(
            message["nonce"] == fixture_nonce(session, sequence),
            "Action nonce mismatch",
        )
        require(
            message["synthetic"] is True,
            "Non-synthetic action rejected",
        )
        require(
            message["observation_sha256"]
            == slot["pending_digest"],
            "Cross-session or stale observation binding",
        )
        require(
            message["action_shape"] == ACTION_SHAPE,
            "Action chunk shape mismatch",
        )
        require(
            message["action_encoding"] == "base64",
            "Action encoding mismatch",
        )
        require(
            type(message["n_action_steps"]) is int
            and message["n_action_steps"] == 1,
            "Selected-action count mismatch",
        )
        require(
            message["dispatch_authorized"] is False,
            "Action dispatch prohibited",
        )

        encoded = message["action_data"]

        require(
            isinstance(encoded, str)
            and len(encoded) <= 2000,
            "Invalid encoded action size",
        )

        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 action") from exc

        require(
            len(raw) == 1400,
            "Incorrect action byte count",
        )
        require(
            digest_bytes(raw) == message["action_sha256"],
            "Action checksum mismatch",
        )

        for (value,) in struct.iter_unpack("<f", raw):
            require(
                math.isfinite(value)
                and -1.0 <= value <= 1.0,
                "Nonfinite or out-of-bounds action",
            )

        action_identity = canonical_digest(message)

        require(
            action_identity not in self.consumed_actions,
            "Previously consumed action",
        )

        self.consumed_actions.add(action_identity)
        slot["accepted_actions"] += 1
        slot["expected_sequence"] += 1
        slot["pending_digest"] = None

        slot["phase"] = (
            "CLOSED"
            if slot["expected_sequence"] == STEPS_PER_SESSION
            else "AWAIT_OBSERVATION"
        )

        return {
            "accepted": True,
            "action_dispatch_authorized": False,
            "session": session,
            "consumed_sequence": sequence,
        }


section("DAY 39 BLOCK 3B — MULTI-SESSION INTEGRITY AUDIT")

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
    "GitHub synchronization mismatch",
)

require(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ) == "?? " + SCRIPT,
    "Unexpected research-file scope",
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

prior = json.loads(
    (ROOT / PRIOR).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "SYNTHETIC_STATEFUL_BINDING_FIXTURE_TESTS_PASSED",
    "Block 3A not verified",
)
require(
    prior["baseline_commit"] == "bf76682",
    "Unexpected Block 3A original baseline",
)
require(
    prior["negative_tests_passed"] == 15,
    "Block 3A negative tests incomplete",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)
require(
    prior["live_rollout_authorized"] is False,
    "Unexpected rollout authorization",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate improperly promoted",
    )

print("PASS: Block 3A closing commit verified")
print("PASS: Block 3A scientific evidence verified")
print("PASS: exact untracked artifact scope")
print("PASS: scientific restrictions preserved")


section("1. TEST INTERLEAVED SYNTHETIC SESSIONS")

validator = FixtureValidator()

observations = {
    (session, seq): make_observation(session, seq)
    for session in SESSIONS
    for seq in range(STEPS_PER_SESSION)
}

actions = {
    key: make_action(obs)
    for key, obs in observations.items()
}

events = [
    ("observation", "fixture-A", 0),
    ("observation", "fixture-B", 0),
    ("action", "fixture-A", 0),
    ("observation", "fixture-A", 1),
    ("action", "fixture-B", 0),
    ("observation", "fixture-B", 1),
    ("action", "fixture-B", 1),
    ("action", "fixture-A", 1),
]

for kind, session, sequence in events:
    if kind == "observation":
        digest = validator.accept_observation(
            observations[(session, sequence)]
        )
        require(
            digest
            == actions[(session, sequence)]["observation_sha256"],
            "Observation/action fingerprint disagreement",
        )
    else:
        result = validator.accept_action(
            actions[(session, sequence)]
        )
        require(
            result["accepted"] is True
            and result["action_dispatch_authorized"] is False,
            "Synthetic action processing failed",
        )

    print(
        "PASS:",
        kind,
        session,
        "sequence",
        sequence,
    )

require(
    all(
        state["phase"] == "CLOSED"
        and state["expected_sequence"] == STEPS_PER_SESSION
        and state["accepted_actions"] == STEPS_PER_SESSION
        for state in validator.sessions.values()
    ),
    "Session completion mismatch",
)

require(
    len(validator.consumed_actions) == 4,
    "Expected four uniquely consumed actions",
)

print("PASS: two sessions interleaved independently")
print("PASS: four synthetic actions accepted once each")
print("PASS: session sequence continuity verified")
print("PASS: zero action dispatches")


section("2. RUN SYNTHETIC NEGATIVE TESTS")

negative = {}


def reject(label, operation):
    try:
        operation()
    except ValueError as exc:
        negative[label] = {
            "rejected": True,
            "error_type": type(exc).__name__,
            "reason": str(exc)[:180],
        }
        print("PASS: rejected", label)
    else:
        raise RuntimeError(
            "Invalid packet was accepted: " + label
        )


def fresh_pending():
    instance = FixtureValidator()
    instance.accept_observation(observations[("fixture-A", 0)])
    instance.accept_observation(observations[("fixture-B", 0)])
    return instance


def reject_modified_action(label, mutate):
    instance = fresh_pending()
    message = copy.deepcopy(actions[("fixture-A", 0)])
    mutate(message)
    reject(label, lambda: instance.accept_action(message))


def reject_modified_observation(label, mutate):
    instance = FixtureValidator()
    message = copy.deepcopy(observations[("fixture-A", 0)])
    mutate(message)
    reject(label, lambda: instance.accept_observation(message))


reject(
    "replayed_consumed_action",
    lambda: validator.accept_action(
        actions[("fixture-A", 0)]
    ),
)

reject(
    "replayed_consumed_observation",
    lambda: validator.accept_observation(
        observations[("fixture-A", 0)]
    ),
)


def future_observation():
    instance = FixtureValidator()
    message = copy.deepcopy(observations[("fixture-A", 1)])
    instance.accept_observation(message)


reject(
    "future_observation_sequence",
    future_observation,
)


def reused_nonce():
    instance = FixtureValidator()
    first = observations[("fixture-A", 0)]
    instance.accept_observation(first)
    instance.accept_action(actions[("fixture-A", 0)])

    second = copy.deepcopy(observations[("fixture-A", 1)])
    second["nonce"] = first["nonce"]
    instance.accept_observation(second)


reject(
    "reused_nonce_next_sequence",
    reused_nonce,
)


def swap_camera_roles(message):
    names = CAMERA_NAMES
    hashes = message["camera_hashes"]
    hashes[names[0]], hashes[names[1]] = (
        hashes[names[1]],
        hashes[names[0]],
    )


reject_modified_observation(
    "swapped_camera_roles",
    swap_camera_roles,
)

reject_modified_observation(
    "tampered_camera_fingerprint",
    lambda message: message["camera_hashes"].__setitem__(
        CAMERA_NAMES[0], "0" * 64
    ),
)

reject_modified_observation(
    "unknown_session_observation",
    lambda message: message.__setitem__(
        "session_id", "unknown-session"
    ),
)

reject_modified_observation(
    "wrong_observation_task",
    lambda message: message.__setitem__(
        "task", "UNEXPECTED_TASK"
    ),
)

reject_modified_observation(
    "unexpected_observation_field",
    lambda message: message.__setitem__(
        "unsafe_override", True
    ),
)

reject_modified_action(
    "wrong_action_observation_binding",
    lambda message: message.__setitem__(
        "observation_sha256", "0" * 64
    ),
)


def cross_session_mutation(message):
    message["session_id"] = "fixture-B"
    message["nonce"] = fixture_nonce("fixture-B", 0)
    # Observation digest is deliberately left bound to A.


reject_modified_action(
    "cross_session_action_binding",
    cross_session_mutation,
)

reject_modified_action(
    "wrong_action_nonce",
    lambda message: message.__setitem__(
        "nonce", "WRONG_NONCE"
    ),
)

reject_modified_action(
    "wrong_action_sequence",
    lambda message: message.__setitem__(
        "sequence", 1
    ),
)

reject_modified_action(
    "unauthorized_dispatch",
    lambda message: message.__setitem__(
        "dispatch_authorized", True
    ),
)

reject_modified_action(
    "tampered_action_checksum",
    lambda message: message.__setitem__(
        "action_sha256", "0" * 64
    ),
)


def modify_action_float(message, index, value):
    raw = bytearray(
        base64.b64decode(
            message["action_data"], validate=True
        )
    )
    struct.pack_into("<f", raw, index * 4, value)
    message["action_data"] = (
        base64.b64encode(raw).decode("ascii")
    )
    message["action_sha256"] = digest_bytes(raw)


reject_modified_action(
    "out_of_bounds_action",
    lambda message: modify_action_float(
        message, 6, -1.25
    ),
)

reject_modified_action(
    "nonfinite_action",
    lambda message: modify_action_float(
        message, 0, float("nan")
    ),
)

reject_modified_action(
    "incorrect_action_shape",
    lambda message: message.__setitem__(
        "action_shape", [1, 49, 7]
    ),
)

reject_modified_action(
    "unsupported_selected_steps",
    lambda message: message.__setitem__(
        "n_action_steps", 2
    ),
)

reject_modified_action(
    "unexpected_action_field",
    lambda message: message.__setitem__(
        "controller_override", True
    ),
)

require(
    len(negative) == 20,
    "Expected exactly twenty negative tests",
)

require(
    all(
        item["rejected"] is True
        for item in negative.values()
    ),
    "One or more negative tests failed",
)

print("PASS: 20/20 synthetic negative tests")
print("PASS: stale and replayed packets rejected")
print("PASS: cross-session binding mismatch rejected")
print("PASS: nonce and sequence violations rejected")
print("PASS: camera-role violations rejected")
print("PASS: unauthorized dispatch rejected")


section("3. ASSESS SCIENTIFIC LIMITATIONS")

print("In-memory multi-session sequencing: VERIFIED")
print("Fixture-scoped replay rejection: VERIFIED")
print("Fixture-scoped cross-session binding: VERIFIED")
print("Fixture-scoped camera-role checks: VERIFIED")
print("Nominal synthetic action bounds: VERIFIED")

print("Cross-process persistent replay store: UNVERIFIED")
print("Process restart recovery: UNVERIFIED")
print("Concurrent/parallel execution safety: UNVERIFIED")
print("Cryptographic source authentication: UNVERIFIED")
print("Production nonce freshness: UNVERIFIED")
print("Real camera identity: UNVERIFIED")
print("Real observation-action causality: UNVERIFIED")
print("SmolVLA-to-LIBERO runtime integration: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE STRUCTURED BLOCK 3B EVIDENCE")

record = {
    "research_day": 39,
    "block": 3,
    "substep": "synthetic_multisession_sequence_integrity",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_MULTISESSION_SEQUENCE_FIXTURE_TESTS_PASSED",
    "prior_block3a_verified": True,
    "protocol": PROTOCOL,
    "synthetic_fixture_only": True,
    "session_count": len(SESSIONS),
    "steps_per_session": STEPS_PER_SESSION,
    "positive_event_count": len(events),
    "positive_action_acceptances": 4,
    "all_fixture_sessions_closed": True,
    "fixture_multisession_sequence_verified": True,
    "fixture_replay_rejection_verified": True,
    "fixture_cross_session_binding_verified": True,
    "fixture_camera_role_binding_verified": True,
    "negative_results": negative,
    "negative_tests_passed": len(negative),
    "persistent_replay_protection_verified": False,
    "restart_recovery_verified": False,
    "parallel_concurrency_safety_verified": False,
    "cryptographic_source_authentication_verified": False,
    "production_nonce_freshness_verified": False,
    "real_camera_identity_verified": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

expected = {
    "?? " + SCRIPT,
    "?? " + OUTPUT,
}

actual = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    actual == expected,
    "Unexpected file scope after audit: "
    + repr(sorted(actual)),
)

print("PASS: Block 3B evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: prior committed research unchanged")
print("PASS: no pretrained model or simulator execution")
print("PASS: no robot actions, adapter or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 3B — MULTI-SESSION AUDIT COMPLETE")
