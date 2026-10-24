"""Day 39 Block 3C — synthetic restart and replay integrity.

Tests in-memory state serialization across separate Python
processes and deliberately demonstrates snapshot rollback risk.

This is not durable storage, production authentication,
a policy-input gate, an action adapter, or simulator integration.

No pretrained weights, LIBERO, MuJoCo, original observations,
expert actions, robot execution, optimizer, or training.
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
BASELINE = "ea0d724"

SCRIPT = (
    "experiments/day39/"
    "03c_restart_replay_integrity.py"
)

OUTPUT = (
    "outputs/day39/"
    "03c_restart_replay_integrity.json"
)

PRIOR = (
    "outputs/day39/"
    "03b_multisession_sequence_integrity.json"
)

PROTOCOL = "synthetic-restart-fixture-v1"
SESSIONS = ("fixture-A", "fixture-B")
STEPS = 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def observation(session, sequence):
    require(session in SESSIONS, "Unknown fixture session")
    require(
        type(sequence) is int and 0 <= sequence < STEPS,
        "Invalid fixture sequence",
    )

    return {
        "protocol": PROTOCOL,
        "session": session,
        "sequence": sequence,
        "nonce": f"fixture-nonce::{session}::{sequence}",
        "camera_a": digest(
            ["synthetic-camera-A", session, sequence]
        ),
        "camera_b": digest(
            ["synthetic-camera-B", session, sequence]
        ),
        "state": digest(
            ["synthetic-8D-state", session, sequence]
        ),
        "synthetic": True,
    }


def action(session, sequence):
    obs = observation(session, sequence)

    row = [
        0.125, -0.25, 0.375,
        0.0, 0.1, -0.1, -0.75,
    ]

    values = row * 50
    raw = struct.pack("<350f", *values)

    return {
        "protocol": PROTOCOL,
        "session": session,
        "sequence": sequence,
        "nonce": obs["nonce"],
        "observation_sha256": digest(obs),
        "action_shape": [1, 50, 7],
        "action_sha256": sha256(raw).hexdigest(),
        "synthetic": True,
        "dispatch_authorized": False,
    }


def initial_sessions():
    return {
        name: {
            "sequence": 0,
            "phase": "WAIT_OBSERVATION",
            "pending_hash": None,
        }
        for name in SESSIONS
    }


class Validator:
    def __init__(self):
        self.sessions = initial_sessions()

    def accept_observation(self, packet):
        require(
            isinstance(packet, dict),
            "Observation must be an object",
        )

        session = packet.get("session")
        require(session in SESSIONS, "Unknown session")

        slot = self.sessions[session]
        sequence = slot["sequence"]

        require(
            slot["phase"] == "WAIT_OBSERVATION",
            "Observation replay or wrong phase",
        )
        require(
            packet == observation(session, sequence),
            "Observation identity or sequence mismatch",
        )

        slot["pending_hash"] = digest(packet)
        slot["phase"] = "WAIT_ACTION"

    def accept_action(self, packet):
        require(
            isinstance(packet, dict),
            "Action must be an object",
        )

        session = packet.get("session")
        require(session in SESSIONS, "Unknown session")

        slot = self.sessions[session]
        sequence = slot["sequence"]

        require(
            slot["phase"] == "WAIT_ACTION",
            "Action replay or missing observation",
        )
        require(
            packet == action(session, sequence),
            "Action identity or sequence mismatch",
        )
        require(
            packet["observation_sha256"]
            == slot["pending_hash"],
            "Observation-action binding mismatch",
        )
        require(
            packet["dispatch_authorized"] is False,
            "Action dispatch prohibited",
        )

        slot["sequence"] += 1
        slot["pending_hash"] = None

        slot["phase"] = (
            "CLOSED"
            if slot["sequence"] == STEPS
            else "WAIT_OBSERVATION"
        )

    def snapshot(self):
        core = {
            "protocol": PROTOCOL,
            "version": 1,
            "sessions": copy.deepcopy(self.sessions),
        }

        return {
            **core,
            "sha256": digest(core),
        }

    @classmethod
    def restore(cls, snapshot):
        require(
            isinstance(snapshot, dict),
            "Snapshot must be an object",
        )
        require(
            set(snapshot)
            == {"protocol", "version", "sessions", "sha256"},
            "Unexpected snapshot fields",
        )
        require(
            snapshot["protocol"] == PROTOCOL,
            "Snapshot protocol mismatch",
        )
        require(
            type(snapshot["version"]) is int
            and snapshot["version"] == 1,
            "Snapshot version mismatch",
        )

        core = {
            key: snapshot[key]
            for key in ("protocol", "version", "sessions")
        }

        require(
            snapshot["sha256"] == digest(core),
            "Snapshot checksum mismatch",
        )

        sessions = snapshot["sessions"]

        require(
            isinstance(sessions, dict)
            and set(sessions) == set(SESSIONS),
            "Snapshot session inventory mismatch",
        )

        for name in SESSIONS:
            slot = sessions[name]

            require(
                isinstance(slot, dict)
                and set(slot)
                == {"sequence", "phase", "pending_hash"},
                "Snapshot session structure mismatch",
            )

            seq = slot["sequence"]
            phase = slot["phase"]
            pending = slot["pending_hash"]

            require(
                type(seq) is int and 0 <= seq <= STEPS,
                "Invalid snapshot sequence",
            )

            if phase == "CLOSED":
                require(
                    seq == STEPS and pending is None,
                    "Inconsistent closed session",
                )

            elif phase == "WAIT_OBSERVATION":
                require(
                    seq < STEPS and pending is None,
                    "Inconsistent observation phase",
                )

            elif phase == "WAIT_ACTION":
                require(
                    seq < STEPS
                    and pending == digest(observation(name, seq)),
                    "Inconsistent pending observation",
                )

            else:
                raise ValueError("Unknown session phase")

        instance = cls()
        instance.sessions = copy.deepcopy(sessions)
        return instance


def check_rejected(label, operation, results):
    try:
        operation()
    except (ValueError, TypeError, KeyError) as exc:
        results[label] = {
            "rejected": True,
            "error_type": type(exc).__name__,
        }
    else:
        raise RuntimeError("Invalid case accepted: " + label)


def worker_produce():
    validator = Validator()

    validator.accept_observation(
        observation("fixture-A", 0)
    )

    # Valid but earlier state: A0 is still pending.
    before_action = validator.snapshot()

    validator.accept_action(action("fixture-A", 0))
    validator.accept_observation(observation("fixture-B", 0))
    validator.accept_action(action("fixture-B", 0))
    validator.accept_observation(observation("fixture-A", 1))

    return {
        "snapshot_before_action": before_action,
        "snapshot_after_progress": validator.snapshot(),
        "state_produced_without_simulator": True,
    }


def worker_resume(data):
    validator = Validator.restore(
        data["snapshot_after_progress"]
    )

    negative = {}

    check_rejected(
        "replay_consumed_A0_action",
        lambda: validator.accept_action(action("fixture-A", 0)),
        negative,
    )

    check_rejected(
        "replay_consumed_B0_observation",
        lambda: validator.accept_observation(
            observation("fixture-B", 0)
        ),
        negative,
    )

    check_rejected(
        "future_A_observation_while_action_pending",
        lambda: validator.accept_observation(
            observation("fixture-A", 1)
        ),
        negative,
    )

    wrong_binding = action("fixture-A", 1)
    wrong_binding["observation_sha256"] = "0" * 64

    check_rejected(
        "wrong_observation_binding",
        lambda: validator.accept_action(wrong_binding),
        negative,
    )

    validator.accept_action(action("fixture-A", 1))
    validator.accept_observation(observation("fixture-B", 1))
    validator.accept_action(action("fixture-B", 1))

    require(
        all(
            slot["phase"] == "CLOSED"
            and slot["sequence"] == 2
            for slot in validator.sessions.values()
        ),
        "Restored sessions failed to complete",
    )

    return {
        "restored_progress": True,
        "both_sessions_closed": True,
        "negative_results": negative,
        "final_snapshot": validator.snapshot(),
        "actions_dispatched": 0,
    }


def worker_verify_final(data):
    validator = Validator.restore(data["final_snapshot"])
    negative = {}

    for name in SESSIONS:
        for sequence in range(STEPS):
            check_rejected(
                f"replay_{name}_{sequence}",
                lambda n=name, s=sequence:
                    validator.accept_action(action(n, s)),
                negative,
            )

    return {
        "final_state_restored": True,
        "negative_results": negative,
        "actions_dispatched": 0,
    }


def worker_diagnose(data):
    before = data["snapshot_before_action"]
    after = data["snapshot_after_progress"]

    negative = {}

    corrupted = copy.deepcopy(after)
    corrupted["sessions"]["fixture-A"]["sequence"] = 99

    check_rejected(
        "corrupted_snapshot_checksum",
        lambda: Validator.restore(corrupted),
        negative,
    )

    wrong_version = copy.deepcopy(after)
    wrong_version["version"] = 2
    check_rejected(
        "wrong_snapshot_version",
        lambda: Validator.restore(wrong_version),
        negative,
    )

    wrong_sessions = copy.deepcopy(after)
    del wrong_sessions["sessions"]["fixture-B"]
    wrong_sessions["sha256"] = digest({
        key: wrong_sessions[key]
        for key in ("protocol", "version", "sessions")
    })

    check_rejected(
        "missing_session_with_recomputed_checksum",
        lambda: Validator.restore(wrong_sessions),
        negative,
    )

    invalid_sequence = copy.deepcopy(after)
    invalid_sequence["sessions"]["fixture-A"]["sequence"] = 99
    invalid_sequence["sha256"] = digest({
        key: invalid_sequence[key]
        for key in ("protocol", "version", "sessions")
    })

    check_rejected(
        "invalid_sequence_with_recomputed_checksum",
        lambda: Validator.restore(invalid_sequence),
        negative,
    )

    wrong_pending = copy.deepcopy(after)
    wrong_pending["sessions"]["fixture-A"]["pending_hash"] = "0" * 64
    wrong_pending["sha256"] = digest({
        key: wrong_pending[key]
        for key in ("protocol", "version", "sessions")
    })

    check_rejected(
        "wrong_pending_hash_with_recomputed_checksum",
        lambda: Validator.restore(wrong_pending),
        negative,
    )

    # Deliberately restore an authentic but older snapshot.
    # It precedes consumption of fixture-A sequence 0.
    rolled_back = Validator.restore(before)

    rolled_back.accept_action(action("fixture-A", 0))

    return {
        "malformed_snapshots_rejected": negative,
        "older_valid_snapshot_restored": True,
        "previously_consumed_action_reaccepted_after_rollback": True,
        "rollback_resistance_verified": False,
        "actions_dispatched": 0,
    }


WORKERS = {
    "produce": worker_produce,
    "resume": worker_resume,
    "verify_final": worker_verify_final,
    "diagnose": worker_diagnose,
}


if len(sys.argv) == 3 and sys.argv[1] == "--worker":
    role = sys.argv[2]
    require(role in WORKERS, "Unknown synthetic worker")

    if role == "produce":
        result = WORKERS[role]()
    else:
        result = WORKERS[role](json.loads(sys.stdin.read()))

    print(json.dumps(result, separators=(",", ":")))
    sys.exit(0)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


section("DAY 39 BLOCK 3C — RESTART INTEGRITY PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3B closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)
require(
    git(
        "status", "--porcelain", "--untracked-files=all"
    ) == "?? " + SCRIPT,
    "Unexpected working-tree scope",
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

prior = json.loads(
    (ROOT / PRIOR).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "SYNTHETIC_MULTISESSION_SEQUENCE_FIXTURE_TESTS_PASSED",
    "Block 3B evidence incomplete",
)
require(
    prior["baseline_commit"] == "61b74d0",
    "Unexpected Block 3B research baseline",
)
require(
    prior["negative_tests_passed"] == 20,
    "Prior negative tests incomplete",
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

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run from the smolvla_local environment",
)

env_parent = Path(sys.prefix).parent

interpreters = {
    "smolvla_local": Path(sys.executable),
    "causal_vla": env_parent / "causal_vla/bin/python",
}

require(
    all(path.is_file() for path in interpreters.values()),
    "Required Python interpreters missing",
)

print("PASS: Block 3B commit and evidence verified")
print("PASS: both Python environments located")
print("PASS: exact new artifact scope")
print("PASS: scientific restrictions preserved")


def call_worker(environment, role, payload=None):
    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["OMP_NUM_THREADS"] = "1"

    process = subprocess.run(
        [
            str(interpreters[environment]),
            "-I", "-B",
            str(ROOT / SCRIPT),
            "--worker", role,
        ],
        input=(
            None if payload is None
            else json.dumps(
                payload,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
        cwd=ROOT,
        env=child_env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    require(
        process.returncode == 0,
        f"{role} worker failed: {process.stderr[-800:]}",
    )

    require(
        len(process.stdout) < 100000,
        "Unexpected worker output size",
    )

    return json.loads(process.stdout)


section("1. CREATE SYNTHETIC STATE IN PYTHON 3.10")

produced = call_worker("causal_vla", "produce")

require(
    produced["state_produced_without_simulator"] is True,
    "Synthetic state creation failed",
)

print("PASS: state snapshot produced in Python 3.10")
print("PASS: earlier and later snapshots captured")
print("PASS: no simulator or real action execution")


section("2. RESTORE IN A NEW PYTHON 3.12 PROCESS")

resumed = call_worker("smolvla_local", "resume", produced)

require(
    resumed["restored_progress"] is True
    and resumed["both_sessions_closed"] is True,
    "Cross-process restoration failed",
)

require(
    len(resumed["negative_results"]) == 4
    and all(
        item["rejected"] is True
        for item in resumed["negative_results"].values()
    ),
    "Restart replay tests incomplete",
)

require(
    resumed["actions_dispatched"] == 0,
    "Unexpected action dispatch",
)

print("PASS: state restored in new Python 3.12 process")
print("PASS: both sessions completed after restoration")
print("PASS: four stale or incorrectly bound packets rejected")


section("3. RESTORE FINAL STATE IN A NEW PYTHON 3.10 PROCESS")

verified = call_worker(
    "causal_vla",
    "verify_final",
    {"final_snapshot": resumed["final_snapshot"]},
)

require(
    verified["final_state_restored"] is True,
    "Final snapshot restoration failed",
)

require(
    len(verified["negative_results"]) == 4,
    "Final replay test count mismatch",
)

require(
    all(
        item["rejected"] is True
        for item in verified["negative_results"].values()
    ),
    "Previously consumed action was reaccepted",
)

print("PASS: final state restored in another process")
print("PASS: all four previously consumed actions rejected")
print("PASS: no actions dispatched")


section("4. TEST CORRUPTION AND ROLLBACK DIAGNOSTICS")

diagnostics = call_worker(
    "smolvla_local",
    "diagnose",
    produced,
)

require(
    len(diagnostics["malformed_snapshots_rejected"]) == 5,
    "Snapshot negative-test count mismatch",
)

require(
    all(
        item["rejected"] is True
        for item in diagnostics[
            "malformed_snapshots_rejected"
        ].values()
    ),
    "Malformed snapshot accepted",
)

require(
    diagnostics["older_valid_snapshot_restored"] is True
    and diagnostics[
        "previously_consumed_action_reaccepted_after_rollback"
    ] is True,
    "Expected rollback vulnerability not observed",
)

require(
    diagnostics["rollback_resistance_verified"] is False,
    "Rollback resistance incorrectly promoted",
)

print("PASS: five invalid snapshots rejected")
print("FINDING: earlier valid snapshot can be restored")
print("FINDING: previously consumed action accepted after rollback")
print("LIMITATION: snapshot checksum is not an authenticity proof")
print("LIMITATION: rollback-resistant persistence is unverified")


section("5. RECORD SCIENTIFIC RESTRICTIONS")

print("Synthetic cross-process snapshot transfer: VERIFIED")
print("Fixture snapshot restoration: VERIFIED")
print("Replay rejection after latest-state restore: VERIFIED")
print("Malformed snapshot rejection: VERIFIED")
print("Rollback-resistant persistence: NOT VERIFIED")
print("Durable snapshot storage: NOT TESTED")
print("Cryptographic snapshot authentication: NOT IMPLEMENTED")
print("Concurrent writer synchronization: UNVERIFIED")
print("Real camera-source authentication: UNVERIFIED")
print("Live observation-action causality: UNVERIFIED")
print("Real SmolVLA/LIBERO integration: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 3C EVIDENCE")

record = {
    "research_day": 39,
    "block": 3,
    "substep": "synthetic_cross_process_restart_replay_integrity",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_RESTART_AND_ROLLBACK_DIAGNOSTICS_COMPLETED",
    "prior_block3b_verified": True,
    "synthetic_fixture_only": True,
    "cross_process_snapshot_transfer_verified": True,
    "latest_snapshot_restoration_verified_in_fixture": True,
    "both_fixture_sessions_completed": True,
    "replay_tests_after_initial_restore":
        resumed["negative_results"],
    "replay_tests_after_final_restore":
        verified["negative_results"],
    "malformed_snapshot_negative_tests":
        diagnostics["malformed_snapshots_rejected"],
    "total_rejections_verified": 13,
    "earlier_valid_snapshot_restorable": True,
    "previously_consumed_action_reaccepted_after_rollback": True,
    "rollback_resistant_persistence_verified": False,
    "durable_snapshot_storage_verified": False,
    "cryptographic_snapshot_authentication_verified": False,
    "concurrent_writer_safety_verified": False,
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
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()
)

require(
    actual == expected,
    "Unexpected research artifact scope: "
    + repr(sorted(actual)),
)

print("PASS: Block 3C evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no simulator, model inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 3C RESTART AUDIT COMPLETE")
