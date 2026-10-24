"""Day 39 Block 3E — synthetic transition-history integrity.

Verifies deterministic state transitions, observation-action
correspondence, hash-chain continuity, and fixture anchor matching.

Demonstrates that an internally valid rewritten chronology can
be accepted when its reference is also replaced.

No real model, dataset, simulator, actions, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import copy
import json
import os
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "7e53977"

SCRIPT = (
    "experiments/day39/"
    "03e_state_transition_history_integrity.py"
)

OUTPUT = (
    "outputs/day39/"
    "03e_state_transition_history_integrity.json"
)

PRIOR = (
    "outputs/day39/"
    "03d_snapshot_version_continuity.json"
)

ENV_EVIDENCE = (
    "outputs/day39/"
    "02d_synthetic_two_process_protocol.json"
)

PROTOCOL = "synthetic-transition-history-v1"
VERSION = 1
SESSIONS = ("fixture-A", "fixture-B")
STEPS = 2

GENESIS = sha256(
    b"day39-block3e-synthetic-genesis-v1"
).hexdigest()

ENTRY_FIELDS = {
    "index",
    "previous_sha256",
    "event",
    "state",
    "state_sha256",
    "entry_sha256",
}

ANCHOR_FIELDS = {
    "protocol",
    "version",
    "revision",
    "head_sha256",
    "synthetic_fixture_anchor",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def fixture_observation(session, sequence):
    return {
        "session": session,
        "sequence": sequence,
        "nonce": f"synthetic::{session}::{sequence}",
        "camera_A_sha256": digest(
            ["camera-A", session, sequence]
        ),
        "camera_B_sha256": digest(
            ["camera-B", session, sequence]
        ),
        "state_sha256": digest(
            ["state-8D", session, sequence]
        ),
        "synthetic": True,
    }


def fixture_event(kind, session, sequence):
    require(
        kind in ("observation", "action"),
        "Unknown event kind",
    )
    require(session in SESSIONS, "Unknown fixture session")
    require(
        type(sequence) is int and 0 <= sequence < STEPS,
        "Invalid fixture sequence",
    )

    observation_hash = digest(
        fixture_observation(session, sequence)
    )

    result = {
        "kind": kind,
        "session": session,
        "sequence": sequence,
        "nonce": f"synthetic::{session}::{sequence}",
        "observation_sha256": observation_hash,
        "synthetic": True,
    }

    if kind == "action":
        row = [
            0.125, -0.25, 0.375, 0.0,
            0.1, -0.1, -0.75,
        ]
        raw = struct.pack("<350f", *(row * 50))

        result["action_sha256"] = sha256(raw).hexdigest()
        result["dispatch_authorized"] = False

    return result


def initial_state():
    return {
        session: {
            "next_sequence": 0,
            "phase": "EXPECT_OBSERVATION",
            "pending_observation_sha256": None,
        }
        for session in SESSIONS
    }


def apply_event(current, event):
    require(
        isinstance(event, dict),
        "Event is not a dictionary",
    )

    kind = event.get("kind")
    session = event.get("session")
    sequence = event.get("sequence")

    require(session in SESSIONS, "Unexpected event session")
    require(
        type(sequence) is int and 0 <= sequence < STEPS,
        "Unexpected event sequence",
    )

    require(
        event == fixture_event(kind, session, sequence),
        "Event differs from trusted synthetic fixture",
    )

    state = copy.deepcopy(current)
    slot = state[session]

    require(
        slot["next_sequence"] == sequence,
        "Per-session sequence discontinuity",
    )

    if kind == "observation":
        require(
            slot["phase"] == "EXPECT_OBSERVATION",
            "Observation out of order",
        )

        slot["phase"] = "EXPECT_ACTION"
        slot["pending_observation_sha256"] = (
            event["observation_sha256"]
        )

    elif kind == "action":
        require(
            slot["phase"] == "EXPECT_ACTION",
            "Action without pending observation",
        )
        require(
            slot["pending_observation_sha256"]
            == event["observation_sha256"],
            "Observation-action binding mismatch",
        )

        slot["next_sequence"] += 1
        slot["pending_observation_sha256"] = None

        slot["phase"] = (
            "CLOSED"
            if slot["next_sequence"] == STEPS
            else "EXPECT_OBSERVATION"
        )

    else:
        raise ValueError("Unexpected event type")

    return state


def make_history(events):
    state = initial_state()
    history = []
    predecessor = GENESIS

    for index, event in enumerate(events):
        state = apply_event(state, event)

        entry = {
            "index": index,
            "previous_sha256": predecessor,
            "event": copy.deepcopy(event),
            "state": copy.deepcopy(state),
            "state_sha256": digest(state),
        }

        entry["entry_sha256"] = digest(entry)

        history.append(entry)
        predecessor = entry["entry_sha256"]

    return history


def make_anchor(history):
    require(bool(history), "Cannot anchor empty history")

    return {
        "protocol": PROTOCOL,
        "version": VERSION,
        "revision": len(history),
        "head_sha256": history[-1]["entry_sha256"],
        "synthetic_fixture_anchor": True,
    }


def verify_history(history, anchor):
    require(
        isinstance(history, list)
        and 0 < len(history) <= 12,
        "Invalid history length",
    )
    require(
        isinstance(anchor, dict)
        and set(anchor) == ANCHOR_FIELDS,
        "Anchor structure mismatch",
    )

    require(
        anchor["protocol"] == PROTOCOL,
        "Anchor protocol mismatch",
    )
    require(
        type(anchor["version"]) is int
        and anchor["version"] == VERSION,
        "Anchor version mismatch",
    )
    require(
        anchor["synthetic_fixture_anchor"] is True,
        "Anchor not synthetic",
    )
    require(
        type(anchor["revision"]) is int
        and anchor["revision"] == len(history),
        "Anchor revision mismatch",
    )

    current = initial_state()
    predecessor = GENESIS

    for index, entry in enumerate(history):
        require(
            isinstance(entry, dict)
            and set(entry) == ENTRY_FIELDS,
            "Transition entry fields mismatch",
        )
        require(
            type(entry["index"]) is int
            and entry["index"] == index,
            "Global transition index mismatch",
        )
        require(
            entry["previous_sha256"] == predecessor,
            "Transition predecessor mismatch",
        )

        core = {
            key: value
            for key, value in entry.items()
            if key != "entry_sha256"
        }

        require(
            entry["entry_sha256"] == digest(core),
            "Transition entry fingerprint mismatch",
        )

        current = apply_event(current, entry["event"])

        require(
            entry["state"] == current,
            "Recorded state-transition mismatch",
        )
        require(
            entry["state_sha256"] == digest(current),
            "State fingerprint mismatch",
        )

        predecessor = entry["entry_sha256"]

    require(
        anchor["head_sha256"] == predecessor,
        "History head differs from supplied reference",
    )

    require(
        len(history) == 2 * len(SESSIONS) * STEPS,
        "Incomplete synthetic transition history",
    )

    require(
        all(
            slot["phase"] == "CLOSED"
            and slot["next_sequence"] == STEPS
            for slot in current.values()
        ),
        "Fixture sessions not completed",
    )

    return {
        "accepted": True,
        "transitions_verified": len(history),
        "sessions_closed": len(SESSIONS),
        "simulator_actions_executed": False,
    }


def event_schedule(alternative=False):
    if alternative:
        order = [
            ("observation", "fixture-B", 0),
            ("observation", "fixture-A", 0),
            ("action", "fixture-B", 0),
            ("action", "fixture-A", 0),
            ("observation", "fixture-B", 1),
            ("observation", "fixture-A", 1),
            ("action", "fixture-B", 1),
            ("action", "fixture-A", 1),
        ]
    else:
        order = [
            ("observation", "fixture-A", 0),
            ("observation", "fixture-B", 0),
            ("action", "fixture-A", 0),
            ("action", "fixture-B", 0),
            ("observation", "fixture-A", 1),
            ("observation", "fixture-B", 1),
            ("action", "fixture-A", 1),
            ("action", "fixture-B", 1),
        ]

    return [
        fixture_event(kind, session, sequence)
        for kind, session, sequence in order
    ]


def worker_produce():
    history = make_history(event_schedule())

    return {
        "history": history,
        "anchor": make_anchor(history),
        "synthetic_only": True,
        "actions_executed": 0,
    }


def worker_validate(payload):
    try:
        result = verify_history(
            payload["history"],
            payload["anchor"],
        )

        return {
            **result,
            "actions_executed": 0,
        }

    except (ValueError, TypeError, KeyError) as exc:
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "reason": str(exc)[:200],
            "actions_executed": 0,
        }


if len(sys.argv) == 3 and sys.argv[1] == "--worker":
    require(
        sys.argv[2] in ("produce", "validate"),
        "Unknown worker role",
    )

    result = (
        worker_produce()
        if sys.argv[2] == "produce"
        else worker_validate(json.loads(sys.stdin.read()))
    )

    print(json.dumps(result, separators=(",", ":")))
    sys.exit(0)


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


section("DAY 39 BLOCK 3E — TRANSITION HISTORY PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3D closing commit",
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
    "Unexpected artifact scope",
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

prior = json.loads(
    (ROOT / PRIOR).read_text(encoding="utf-8")
)

env_evidence = json.loads(
    (ROOT / ENV_EVIDENCE).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "SYNTHETIC_VERSION_REFERENCE_DIAGNOSTICS_COMPLETED",
    "Block 3D evidence incomplete",
)
require(
    prior["baseline_commit"] == "f5944a2",
    "Unexpected previous evidence baseline",
)
require(
    prior["negative_tests_passed"] == 14,
    "Previous negative tests incomplete",
)
require(
    prior["old_snapshot_accepted_with_rolled_back_reference"]
    is True,
    "Previous rollback limitation not documented",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False
    and prior["live_rollout_authorized"] is False,
    "Scientific restrictions changed",
)
require(
    all(
        prior["gates"][gate] == "UNVERIFIED"
        for gate in ("G5", "G6", "G7")
    ),
    "Scientific gate unexpectedly promoted",
)

interpreters = {
    name: Path(path)
    for name, path in env_evidence["interpreter_paths"].items()
}

require(
    env_evidence["status"]
    == "SYNTHETIC_TWO_PROCESS_PROTOCOL_PREFLIGHT_PASSED",
    "Interpreter provenance incomplete",
)
require(
    set(interpreters) == {"causal_vla", "smolvla_local"},
    "Unexpected environment inventory",
)
require(
    all(path.is_file() for path in interpreters.values()),
    "Required Python interpreter missing",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run in smolvla_local",
)

print("PASS: Block 3D commit and scientific evidence")
print("PASS: both Python interpreters verified")
print("PASS: exact untracked file scope")
print("PASS: research restrictions preserved")


def child(environment, role, payload=None):
    child_env = os.environ.copy()
    child_env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
    })

    process = subprocess.run(
        [
            str(interpreters[environment]),
            "-I", "-B",
            str(ROOT / SCRIPT),
            "--worker",
            role,
        ],
        input=(
            None
            if payload is None
            else json.dumps(
                payload,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
        text=True,
        capture_output=True,
        timeout=30,
        cwd=ROOT,
        env=child_env,
        check=False,
    )

    require(
        process.returncode == 0,
        "Synthetic worker failed: " + process.stderr[-600:],
    )
    require(
        len(process.stdout) < 100000,
        "Unexpected synthetic worker output size",
    )

    result = json.loads(process.stdout)

    require(
        result["actions_executed"] == 0,
        "Unexpected action execution",
    )

    return result


section("1. CONSTRUCT SYNTHETIC TRANSITION HISTORY")

produced = child("causal_vla", "produce")

require(
    produced["synthetic_only"] is True,
    "Expected synthetic-only producer",
)

history = produced["history"]
anchor = produced["anchor"]

require(
    len(history) == 8,
    "Expected eight synthetic transitions",
)
require(
    history[0]["previous_sha256"] == GENESIS,
    "Unexpected genesis fingerprint",
)
require(
    anchor["revision"] == 8,
    "Unexpected anchored revision",
)

print("PASS: eight synthetic transitions produced")
print("PASS: two sessions with two observations/actions each")
print("PASS: predecessor-linked fingerprints")
print("PASS: history generated in Python 3.10")


section("2. VERIFY HISTORY IN SEPARATE PYTHON 3.12 PROCESS")

valid = child(
    "smolvla_local",
    "validate",
    {"history": history, "anchor": anchor},
)

require(
    valid["accepted"] is True
    and valid["transitions_verified"] == 8
    and valid["sessions_closed"] == 2,
    "Positive history verification failed",
)

print("PASS: all eight transitions validated")
print("PASS: deterministic session-state continuity")
print("PASS: synthetic observation-action correspondence")
print("PASS: both synthetic sessions closed")
print("PASS: independent Python 3.12 validation process")


section("3. TEST MALFORMED AND INCONSISTENT HISTORIES")

cases = {}


def add_case(name, altered_history, altered_anchor=None):
    cases[name] = {
        "history": copy.deepcopy(altered_history),
        "anchor": copy.deepcopy(
            anchor if altered_anchor is None else altered_anchor
        ),
    }


def recompute_chain(candidate):
    """Rehash edited entries without fixing their semantics."""
    previous = GENESIS

    for index, entry in enumerate(candidate):
        entry["index"] = index
        entry["previous_sha256"] = previous
        entry["state_sha256"] = digest(entry["state"])

        core = {
            key: value
            for key, value in entry.items()
            if key != "entry_sha256"
        }

        entry["entry_sha256"] = digest(core)
        previous = entry["entry_sha256"]

    return candidate


add_case("missing_first_transition", history[1:])
add_case("missing_last_transition", history[:-1])

broken_parent = copy.deepcopy(history)
broken_parent[2]["previous_sha256"] = "0" * 64
add_case("broken_predecessor", broken_parent)

altered_event = copy.deepcopy(history)
altered_event[0]["event"]["nonce"] = "WRONG_NONCE"
add_case("event_mutation_without_rehash", altered_event)

altered_event_rehashed = recompute_chain(
    copy.deepcopy(altered_event)
)
add_case(
    "event_mutation_with_recomputed_hashes",
    altered_event_rehashed,
    make_anchor(altered_event_rehashed),
)

wrong_state = copy.deepcopy(history)
wrong_state[2]["state"]["fixture-A"][
    "next_sequence"
] = 99
wrong_state = recompute_chain(wrong_state)
add_case(
    "fabricated_state_with_recomputed_hashes",
    wrong_state,
    make_anchor(wrong_state),
)

duplicate_action = copy.deepcopy(history)
duplicate_action[6]["event"] = copy.deepcopy(
    history[2]["event"]
)
duplicate_action = recompute_chain(duplicate_action)
add_case(
    "duplicate_action_with_recomputed_hashes",
    duplicate_action,
    make_anchor(duplicate_action),
)

action_first = copy.deepcopy(history)
action_first[0], action_first[2] = (
    action_first[2], action_first[0]
)
action_first = recompute_chain(action_first)
add_case(
    "action_before_observation",
    action_first,
    make_anchor(action_first),
)

future_sequence = copy.deepcopy(history)
future_sequence[4]["event"]["sequence"] = 2
future_sequence = recompute_chain(future_sequence)
add_case(
    "future_sequence_with_recomputed_hashes",
    future_sequence,
    make_anchor(future_sequence),
)

cross_session = copy.deepcopy(history)
cross_session[2]["event"]["observation_sha256"] = (
    history[3]["event"]["observation_sha256"]
)
cross_session = recompute_chain(cross_session)
add_case(
    "cross_session_observation_binding",
    cross_session,
    make_anchor(cross_session),
)

bad_index = copy.deepcopy(history)
bad_index[3]["index"] = 99
add_case("global_index_discontinuity", bad_index)

bad_anchor_revision = copy.deepcopy(anchor)
bad_anchor_revision["revision"] = 7
add_case(
    "anchor_revision_mismatch",
    history,
    bad_anchor_revision,
)

bad_anchor_digest = copy.deepcopy(anchor)
bad_anchor_digest["head_sha256"] = "0" * 64
add_case(
    "anchor_head_mismatch",
    history,
    bad_anchor_digest,
)

extra_field = copy.deepcopy(history)
extra_field[0]["unsafe_override"] = True
add_case("unexpected_entry_field", extra_field)

bad_protocol_anchor = copy.deepcopy(anchor)
bad_protocol_anchor["protocol"] = "WRONG_PROTOCOL"
add_case(
    "anchor_protocol_mismatch",
    history,
    bad_protocol_anchor,
)

negative_results = {}

for name, payload in cases.items():
    result = child(
        "smolvla_local",
        "validate",
        payload,
    )

    require(
        result["accepted"] is False,
        "Invalid history accepted: " + name,
    )

    negative_results[name] = {
        "rejected": True,
        "error_type": result["error_type"],
        "reason": result["reason"],
    }

    print("PASS: rejected", name)

require(
    len(negative_results) == 15,
    "Expected fifteen negative tests",
)

print("PASS: 15/15 invalid histories rejected")


section("4. TEST COMPLETE CHRONOLOGY REWRITE")

# This alternative preserves per-session event ordering,
# but changes the global interleaving chronology.
#
# The original anchor should reject it. A newly created
# matching anchor can accept it. Neither anchor has an
# independent trusted historical provenance.
alternative = make_history(event_schedule(alternative=True))
alternative_anchor = make_anchor(alternative)

require(
    alternative_anchor["head_sha256"] != anchor["head_sha256"],
    "Expected distinct chronology fingerprints",
)

with_original_reference = child(
    "smolvla_local",
    "validate",
    {
        "history": alternative,
        "anchor": anchor,
    },
)

require(
    with_original_reference["accepted"] is False,
    "Rewritten history accepted under original anchor",
)

with_rewritten_reference = child(
    "smolvla_local",
    "validate",
    {
        "history": alternative,
        "anchor": alternative_anchor,
    },
)

require(
    with_rewritten_reference["accepted"] is True,
    "Internally consistent alternative chronology rejected",
)

print("PASS: rewritten chronology rejected by original anchor")
print("FINDING: alternative history accepted with new anchor")
print("LIMITATION: actual event chronology not authenticated")
print("LIMITATION: full history and reference can be replaced")


section("5. SCIENTIFIC RESTRICTIONS")

print("Fixture state-transition checking: VERIFIED")
print("Fixture observation-action correspondence: VERIFIED")
print("Fixture hash-chain continuity: VERIFIED")
print("Fixture anchor matching: VERIFIED")
print("Cross-interpreter history validation: VERIFIED")

print("Historical event authenticity: UNVERIFIED")
print("Independent trusted history anchor: UNVERIFIED")
print("Rollback-resistant history persistence: UNVERIFIED")
print("Concurrent history writers: UNVERIFIED")
print("Real camera identity: UNVERIFIED")
print("Live causal reasoning-action faithfulness: UNVERIFIED")
print("Actual SmolVLA-LIBERO integration: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 3E EVIDENCE")

record = {
    "research_day": 39,
    "block": 3,
    "substep": "synthetic_state_transition_history_integrity",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_TRANSITION_HISTORY_DIAGNOSTICS_COMPLETED",
    "prior_block3d_verified": True,
    "synthetic_fixture_only": True,
    "source_environment": "causal_vla",
    "validator_environment": "smolvla_local",
    "session_count": 2,
    "steps_per_session": 2,
    "transition_count": 8,
    "fixture_genesis_sha256": GENESIS,
    "original_history_head_sha256": anchor["head_sha256"],
    "positive_history_accepted": True,
    "sessions_closed": 2,
    "fixture_transition_continuity_verified": True,
    "fixture_observation_action_binding_verified": True,
    "fixture_hash_chain_verified": True,
    "fixture_reference_matching_verified": True,
    "negative_results": negative_results,
    "negative_tests_passed": len(negative_results),
    "rewritten_history_rejected_under_original_anchor": True,
    "rewritten_history_accepted_with_rewritten_anchor": True,
    "real_event_chronology_authenticated": False,
    "independently_trusted_history_anchor_verified": False,
    "rollback_resistant_history_persistence_verified": False,
    "concurrent_history_writer_safety_verified": False,
    "real_camera_identity_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
    "integrated_runtime_compatibility_verified": False,
    "original_bddl_equivalence_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "target_libraries_imported": False,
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

expected = {"?? " + SCRIPT, "?? " + OUTPUT}

actual = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    actual == expected,
    "Unexpected research artifact scope: "
    + repr(sorted(actual)),
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

print("PASS: Block 3E structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: prior committed research unchanged")
print("PASS: no real model, dataset or simulator interaction")
print("PASS: no robot actions, optimizer or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning remains DENIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 3E TRANSITION AUDIT COMPLETE")
