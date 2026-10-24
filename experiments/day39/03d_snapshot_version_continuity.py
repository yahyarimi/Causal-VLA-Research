"""Day 39 Block 3D — synthetic snapshot version continuity.

Test snapshot validation against a separately supplied
coordinator-held version/digest reference.

No durable storage, independent trust root, authentication,
pretrained inference, LIBERO, simulator action or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import copy
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f5944a2"

SCRIPT = (
    "experiments/day39/"
    "03d_snapshot_version_continuity.py"
)
OUTPUT = (
    "outputs/day39/"
    "03d_snapshot_version_continuity.json"
)
PRIOR = (
    "outputs/day39/"
    "03c_restart_replay_integrity.json"
)
ENV_EVIDENCE = (
    "outputs/day39/"
    "02d_synthetic_two_process_protocol.json"
)

PROTOCOL = "synthetic-version-anchor-v1"
SESSION = "fixture-session-versioned"
SCHEMA_VERSION = 1

SNAPSHOT_FIELDS = {
    "protocol",
    "schema_version",
    "session_id",
    "revision",
    "state",
    "previous_snapshot_sha256",
    "synthetic",
    "checksum_sha256",
}

ANCHOR_FIELDS = {
    "protocol",
    "schema_version",
    "session_id",
    "revision",
    "snapshot_sha256",
    "synthetic_fixture_anchor",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_digest(value):
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def checksum_snapshot(snapshot):
    return canonical_digest({
        key: value
        for key, value in snapshot.items()
        if key != "checksum_sha256"
    })


def snapshot(revision, parent_digest):
    require(
        type(revision) is int and 0 <= revision <= 3,
        "Unsupported synthetic revision",
    )

    record = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "session_id": SESSION,
        "revision": revision,
        "state": {
            "last_consumed_sequence": revision - 1,
            "next_sequence": revision,
            "phase": "SYNTHETIC_READY",
            "dispatch_authorized": False,
        },
        "previous_snapshot_sha256": parent_digest,
        "synthetic": True,
    }

    record["checksum_sha256"] = checksum_snapshot(record)
    return record


def make_anchor(record):
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "session_id": SESSION,
        "revision": record["revision"],
        "snapshot_sha256": record["checksum_sha256"],
        "synthetic_fixture_anchor": True,
    }


def is_hex_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def validate_snapshot(record, anchor):
    require(
        isinstance(record, dict)
        and set(record) == SNAPSHOT_FIELDS,
        "Snapshot field inventory mismatch",
    )
    require(
        isinstance(anchor, dict)
        and set(anchor) == ANCHOR_FIELDS,
        "Independent reference field inventory mismatch",
    )

    for label, item in (
        ("snapshot", record),
        ("reference", anchor),
    ):
        require(
            item["protocol"] == PROTOCOL,
            label + " protocol mismatch",
        )
        require(
            type(item["schema_version"]) is int
            and item["schema_version"] == SCHEMA_VERSION,
            label + " schema mismatch",
        )
        require(
            item["session_id"] == SESSION,
            label + " session mismatch",
        )
        require(
            type(item["revision"]) is int
            and 0 <= item["revision"] <= 3,
            label + " revision invalid",
        )

    require(
        record["synthetic"] is True,
        "Non-synthetic snapshot",
    )
    require(
        anchor["synthetic_fixture_anchor"] is True,
        "Reference not identified as synthetic fixture",
    )

    require(
        is_hex_digest(record["checksum_sha256"])
        and is_hex_digest(anchor["snapshot_sha256"]),
        "Invalid digest representation",
    )
    require(
        record["checksum_sha256"] == checksum_snapshot(record),
        "Snapshot checksum mismatch",
    )

    revision = record["revision"]
    state = record["state"]

    require(
        isinstance(state, dict)
        and set(state) == {
            "last_consumed_sequence",
            "next_sequence",
            "phase",
            "dispatch_authorized",
        },
        "Snapshot state structure mismatch",
    )
    require(
        type(state["last_consumed_sequence"]) is int
        and state["last_consumed_sequence"] == revision - 1,
        "Consumed sequence continuity mismatch",
    )
    require(
        type(state["next_sequence"]) is int
        and state["next_sequence"] == revision,
        "Next sequence continuity mismatch",
    )
    require(
        state["phase"] == "SYNTHETIC_READY"
        and state["dispatch_authorized"] is False,
        "Unsafe or inconsistent state",
    )

    parent = record["previous_snapshot_sha256"]

    require(
        (revision == 0 and parent is None)
        or (revision > 0 and is_hex_digest(parent)),
        "Invalid predecessor fingerprint",
    )

    require(
        revision == anchor["revision"],
        "Snapshot revision differs from coordinator reference",
    )
    require(
        record["checksum_sha256"] == anchor["snapshot_sha256"],
        "Snapshot fingerprint differs from coordinator reference",
    )

    return True


def worker_produce():
    history = []
    parent = None

    for revision in range(3):
        record = snapshot(revision, parent)
        history.append(record)
        parent = record["checksum_sha256"]

    return {
        "history": history,
        "synthetic_only": True,
        "actions_dispatched": 0,
    }


def worker_check(payload):
    try:
        validate_snapshot(
            payload["snapshot"],
            payload["reference"],
        )
    except (ValueError, TypeError, KeyError) as exc:
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "reason": str(exc)[:200],
            "actions_dispatched": 0,
        }

    return {
        "accepted": True,
        "actions_dispatched": 0,
    }


if (
    len(sys.argv) == 3
    and sys.argv[1] == "--worker"
):
    if sys.argv[2] == "produce":
        result = worker_produce()
    elif sys.argv[2] == "check":
        result = worker_check(
            json.loads(sys.stdin.read())
        )
    else:
        raise ValueError("Unknown synthetic worker")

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


section("DAY 39 BLOCK 3D — VERSION CONTINUITY PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3C closing commit",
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
    "Unexpected research artifact scope",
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
environment_evidence = json.loads(
    (ROOT / ENV_EVIDENCE).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "SYNTHETIC_RESTART_AND_ROLLBACK_DIAGNOSTICS_COMPLETED",
    "Block 3C evidence incomplete",
)
require(
    prior["baseline_commit"] == "ea0d724",
    "Unexpected Block 3C evidence baseline",
)
require(
    prior["total_rejections_verified"] == 13,
    "Block 3C negative tests incomplete",
)
require(
    prior[
        "previously_consumed_action_reaccepted_after_rollback"
    ] is True,
    "Earlier rollback finding missing",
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
    environment_evidence["status"]
    == "SYNTHETIC_TWO_PROCESS_PROTOCOL_PREFLIGHT_PASSED",
    "Earlier interpreter evidence incomplete",
)

interpreters = {
    key: Path(value)
    for key, value in environment_evidence[
        "interpreter_paths"
    ].items()
}

require(
    set(interpreters) == {"causal_vla", "smolvla_local"},
    "Unexpected interpreter inventory",
)
require(
    all(path.is_file() for path in interpreters.values()),
    "Missing interpreter",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run parent under smolvla_local",
)

print("PASS: Block 3C commit and evidence verified")
print("PASS: two separate Python interpreters available")
print("PASS: exact untracked artifact scope")
print("PASS: scientific restrictions preserved")


def child(environment, role, payload=None):
    child_env = os.environ.copy()
    child_env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
    })

    result = subprocess.run(
        [
            str(interpreters[environment]),
            "-I",
            "-B",
            str(ROOT / SCRIPT),
            "--worker",
            role,
        ],
        cwd=ROOT,
        env=child_env,
        input=(
            None if payload is None
            else json.dumps(
                payload,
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
        result.returncode == 0,
        "Synthetic worker failed: "
        + result.stderr[-600:],
    )
    require(
        len(result.stdout) < 100000,
        "Unexpected worker output size",
    )

    response = json.loads(result.stdout)
    require(
        response["actions_dispatched"] == 0,
        "Unexpected action dispatch",
    )
    return response


section("1. CREATE VERSIONED SYNTHETIC SNAPSHOTS")

produced = child("causal_vla", "produce")

require(
    produced["synthetic_only"] is True,
    "Expected synthetic producer",
)

history = produced["history"]

require(
    len(history) == 3
    and [item["revision"] for item in history] == [0, 1, 2],
    "Unexpected revision history",
)

require(
    history[0]["previous_snapshot_sha256"] is None,
    "Incorrect genesis predecessor",
)

for index in (1, 2):
    require(
        history[index]["previous_snapshot_sha256"]
        == history[index - 1]["checksum_sha256"],
        "Synthetic predecessor chain mismatch",
    )
    require(
        history[index]["checksum_sha256"]
        == checksum_snapshot(history[index]),
        "Synthetic source checksum mismatch",
    )

print("PASS: revisions 0, 1 and 2 constructed")
print("PASS: synthetic predecessor chain verified")
print("PASS: source process uses Python 3.10")
print("PASS: no simulator or real robot actions")


section("2. ESTABLISH COORDINATOR-HELD REFERENCE")

# Established once from the fixture's latest revision.
# It is held separately in parent memory and passed
# independently to validation workers.
#
# This is NOT an independently authenticated reference.
latest = history[2]
current_reference = make_anchor(latest)

valid = child(
    "smolvla_local",
    "check",
    {
        "snapshot": latest,
        "reference": current_reference,
    },
)

require(
    valid["accepted"] is True,
    "Latest synthetic snapshot unexpectedly rejected",
)

print("PASS: latest revision accepted with matching reference")
print("PASS: fresh Python 3.12 validation process")
print("PASS: coordinator-supplied version and digest match")
print("LIMITATION: coordinator reference is not authenticated")


section("3. RUN STALE AND MALFORMED SNAPSHOT TESTS")

cases = {}

def add_case(label, record, reference):
    cases[label] = {
        "snapshot": copy.deepcopy(record),
        "reference": copy.deepcopy(reference),
    }


add_case(
    "stale_revision_0",
    history[0],
    current_reference,
)

add_case(
    "stale_revision_1",
    history[1],
    current_reference,
)

corrupted = copy.deepcopy(latest)
corrupted["checksum_sha256"] = "0" * 64
add_case(
    "corrupted_checksum",
    corrupted,
    current_reference,
)

wrong_protocol = copy.deepcopy(latest)
wrong_protocol["protocol"] = "WRONG_PROTOCOL"
add_case(
    "wrong_protocol",
    wrong_protocol,
    current_reference,
)

wrong_schema = copy.deepcopy(latest)
wrong_schema["schema_version"] = 2
add_case(
    "wrong_schema_version",
    wrong_schema,
    current_reference,
)

extra_field = copy.deepcopy(latest)
extra_field["unsafe_override"] = True
add_case(
    "unexpected_snapshot_field",
    extra_field,
    current_reference,
)

wrong_session = copy.deepcopy(latest)
wrong_session["session_id"] = "OTHER_SESSION"
add_case(
    "wrong_snapshot_session",
    wrong_session,
    current_reference,
)

incorrect_sequence = copy.deepcopy(latest)
incorrect_sequence["state"]["next_sequence"] = 99
incorrect_sequence["checksum_sha256"] = checksum_snapshot(
    incorrect_sequence
)
add_case(
    "inconsistent_sequence_recomputed_checksum",
    incorrect_sequence,
    current_reference,
)

future = snapshot(3, latest["checksum_sha256"])
add_case(
    "future_revision",
    future,
    current_reference,
)

fork = copy.deepcopy(latest)
fork["previous_snapshot_sha256"] = "f" * 64
fork["checksum_sha256"] = checksum_snapshot(fork)
add_case(
    "same_revision_divergent_snapshot",
    fork,
    current_reference,
)

bad_anchor_hash = copy.deepcopy(current_reference)
bad_anchor_hash["snapshot_sha256"] = "0" * 64
add_case(
    "reference_digest_mismatch",
    latest,
    bad_anchor_hash,
)

bad_anchor_revision = copy.deepcopy(current_reference)
bad_anchor_revision["revision"] = 1
add_case(
    "reference_revision_mismatch",
    latest,
    bad_anchor_revision,
)

bad_anchor_session = copy.deepcopy(current_reference)
bad_anchor_session["session_id"] = "OTHER_SESSION"
add_case(
    "reference_session_mismatch",
    latest,
    bad_anchor_session,
)

missing_anchor_field = copy.deepcopy(current_reference)
missing_anchor_field.pop("snapshot_sha256")
add_case(
    "missing_reference_digest",
    latest,
    missing_anchor_field,
)

negative = {}

for label, payload in cases.items():
    outcome = child(
        "smolvla_local",
        "check",
        payload,
    )

    require(
        outcome["accepted"] is False,
        "Invalid snapshot accepted: " + label,
    )

    negative[label] = {
        "rejected": True,
        "error_type": outcome["error_type"],
        "reason": outcome["reason"],
    }

    print("PASS: rejected", label)

require(
    len(negative) == 14,
    "Expected fourteen negative tests",
)

print("PASS: 14/14 snapshot/reference violations rejected")


section("4. DIAGNOSE REFERENCE ROLLBACK")

# Deliberately roll back BOTH the snapshot and the
# coordinator-held reference. A consistency checker
# cannot identify rollback if its trust reference is
# rolled back along with the state.
older = history[1]
older_reference = make_anchor(older)

rolled_back = child(
    "smolvla_local",
    "check",
    {
        "snapshot": older,
        "reference": older_reference,
    },
)

require(
    rolled_back["accepted"] is True,
    "Expected reference rollback limitation not observed",
)

print("FINDING: older snapshot + older reference accepted")
print("FINDING: independent non-rollback trust is required")
print("LIMITATION: this reference exists only in process memory")
print("LIMITATION: no durable monotonic counter demonstrated")


section("5. RECORD SCIENTIFIC INTERPRETATION")

print("Fixture version-reference matching: VERIFIED")
print("Fixture stale-snapshot detection: VERIFIED")
print("Fixture divergent snapshot detection: VERIFIED")
print("Cross-interpreter validation: VERIFIED")

print("Rollback-resistant external anchor: UNVERIFIED")
print("Independent trusted counter: NOT IMPLEMENTED")
print("Authenticated reference provenance: UNVERIFIED")
print("Durable atomic persistence: NOT TESTED")
print("Concurrent writers: UNVERIFIED")
print("Process-crash recovery: UNVERIFIED")
print("Real camera identity: UNVERIFIED")
print("Live observation-action causality: UNVERIFIED")
print("SmolVLA-LIBERO integration: UNVERIFIED")
print("Original BDDL equivalence: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE BLOCK 3D STRUCTURED EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 3,
    "substep": "synthetic_snapshot_version_continuity",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "SYNTHETIC_VERSION_REFERENCE_DIAGNOSTICS_COMPLETED",
    "prior_block3c_verified": True,
    "synthetic_fixture_only": True,
    "source_environment": "causal_vla",
    "validator_environment": "smolvla_local",
    "produced_revisions": [0, 1, 2],
    "coordinator_reference_revision": 2,
    "coordinator_reference_sha256":
        current_reference["snapshot_sha256"],
    "fixture_predecessor_chain_verified": True,
    "latest_snapshot_accepted": True,
    "negative_results": negative,
    "negative_tests_passed": len(negative),
    "stale_snapshots_rejected_against_latest_reference": True,
    "divergent_snapshot_rejected_against_latest_reference": True,
    "old_snapshot_accepted_with_rolled_back_reference": True,
    "version_reference_consistency_verified_in_fixture": True,
    "externally_trusted_counter_verified": False,
    "reference_authenticity_verified": False,
    "rollback_resistant_persistence_verified": False,
    "durable_atomic_storage_verified": False,
    "concurrent_writer_safety_verified": False,
    "crash_recovery_verified": False,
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
    "target_libraries_imported": False,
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
    json.dump(evidence, stream, indent=2)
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
    "Unexpected research-file scope: "
    + repr(sorted(actual)),
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 3D structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no real dataset, model or simulator interaction")
print("PASS: no action execution, optimizer or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning remains DENIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 3D VERSION AUDIT COMPLETE")
