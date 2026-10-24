"""Day 39 Block 3F — scientific closure of synthetic protocol research.

Read-only audit of committed Blocks 3A–3E, followed by
creation of a scientific report and structured closure evidence.

No LIBERO, model loading, simulator execution, action
dispatch, adapter authorization, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3e68818"

SCRIPT = "experiments/day39/03f_close_protocol_integrity.py"
OUTPUT = "outputs/day39/03f_protocol_integrity_closure.json"
NOTE = "notes/day39_block3_protocol_integrity.md"

STEPS = {
    "3A": {
        "name": "03a_stateful_observation_action_binding",
        "commit": "61b74d0",
        "baseline": "bf76682",
        "status": "SYNTHETIC_STATEFUL_BINDING_FIXTURE_TESTS_PASSED",
        "negative": 15,
    },
    "3B": {
        "name": "03b_multisession_sequence_integrity",
        "commit": "ea0d724",
        "baseline": "61b74d0",
        "status": "SYNTHETIC_MULTISESSION_SEQUENCE_FIXTURE_TESTS_PASSED",
        "negative": 20,
    },
    "3C": {
        "name": "03c_restart_replay_integrity",
        "commit": "f5944a2",
        "baseline": "ea0d724",
        "status": "SYNTHETIC_RESTART_AND_ROLLBACK_DIAGNOSTICS_COMPLETED",
        "negative": 13,
    },
    "3D": {
        "name": "03d_snapshot_version_continuity",
        "commit": "7e53977",
        "baseline": "f5944a2",
        "status": "SYNTHETIC_VERSION_REFERENCE_DIAGNOSTICS_COMPLETED",
        "negative": 14,
    },
    "3E": {
        "name": "03e_state_transition_history_integrity",
        "commit": "3e68818",
        "baseline": "7e53977",
        "status": "SYNTHETIC_TRANSITION_HISTORY_DIAGNOSTICS_COMPLETED",
        "negative": 15,
    },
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


def git_bytes(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def create_file(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        "Refusing to overwrite " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


section("DAY 39 BLOCK 3F — SCIENTIFIC CLOSURE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3E closing commit",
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
    status() == {"?? " + SCRIPT},
    "Unexpected working tree: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists()
    and not (ROOT / NOTE).exists(),
    "Closure artifact already exists",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

commits = [
    value[:7]
    for value in git(
        "rev-list",
        "--first-parent",
        "-n",
        "5",
        "HEAD",
    ).splitlines()
]

expected_commits = [
    STEPS[label]["commit"]
    for label in reversed(list(STEPS))
]

require(
    commits == expected_commits,
    "Unexpected sequence of Block 3 commits",
)

print("PASS: Git baseline 3e68818")
print("PASS: five consecutive individual commits verified")
print("PASS: origin/main synchronized")
print("PASS: exact Block 3F working-tree scope")
print("PASS: scientific closure script parses")


section("1. VALIDATE ALL COMMITTED BLOCK 3 EVIDENCE")

records = {}
fingerprints = {}
total_negative = 0

for label, specification in STEPS.items():
    name = specification["name"]

    source_relative = f"experiments/day39/{name}.py"
    output_relative = f"outputs/day39/{name}.json"

    source = ROOT / source_relative
    output = ROOT / output_relative

    require(
        source.is_file() and output.is_file(),
        "Missing research artifacts for " + label,
    )

    for relative, path in (
        (source_relative, source),
        (output_relative, output),
    ):
        require(
            not path.is_symlink(),
            "Unexpected research artifact symlink",
        )

        committed_bytes = git_bytes(
            "show",
            f"HEAD:{relative}",
        )

        require(
            sha256(committed_bytes).hexdigest() == digest(path),
            "Working file differs from Git HEAD: " + relative,
        )

    ast.parse(
        source.read_text(encoding="utf-8"),
        filename=source_relative,
    )

    record = json.loads(
        output.read_text(encoding="utf-8")
    )

    require(
        record["status"] == specification["status"],
        "Unexpected research status: " + label,
    )

    require(
        record["research_day"] == 39
        and record["block"] == 3,
        "Unexpected research provenance: " + label,
    )

    require(
        record["baseline_commit"] == specification["baseline"],
        "Unexpected evidence baseline: " + label,
    )

    require(
        record["optimizer_steps"] == 0,
        "Optimizer activity detected: " + label,
    )

    for field in (
        "action_adapter_authorized",
        "live_rollout_authorized",
        "adapter_conditioning_authorized",
        "training_performed",
        "training_readiness",
        "policy_inference_executed",
        "model_weights_loaded",
        "simulator_environment_created",
        "simulator_actions_executed",
    ):
        require(
            record[field] is False,
            "Research restriction changed: "
            + label + "/" + field,
        )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate improperly promoted",
        )

    if label == "3C":
        require(
            record["total_rejections_verified"] == 13,
            "Block 3C negative-test count mismatch",
        )

        categories = (
            "replay_tests_after_initial_restore",
            "replay_tests_after_final_restore",
            "malformed_snapshot_negative_tests",
        )

        checks = [
            result
            for category in categories
            for result in record[category].values()
        ]

    else:
        require(
            record["negative_tests_passed"]
            == specification["negative"],
            "Negative-test count mismatch: " + label,
        )

        checks = list(record["negative_results"].values())

    require(
        len(checks) == specification["negative"],
        "Negative-test inventory mismatch: " + label,
    )

    require(
        all(item["rejected"] is True for item in checks),
        "Failed negative test in " + label,
    )

    total_negative += len(checks)

    records[label] = record
    fingerprints[label] = {
        "commit": specification["commit"],
        "script": source_relative,
        "script_sha256": digest(source),
        "evidence": output_relative,
        "evidence_sha256": digest(output),
    }

    print(
        f"PASS: {label} — "
        f"{specification['commit']} — "
        f"{len(checks)} negative tests"
    )

require(
    total_negative == 77,
    "Expected 77 negative tests across Blocks 3A–3E",
)

print("PASS: all committed source/evidence fingerprints match")
print("PASS: 77/77 recorded negative tests passed")
print("PASS: no scientific gate promoted")


section("2. REVIEW POSITIVE FIXTURE RESULTS")

a = records["3A"]
b = records["3B"]
c = records["3C"]
d = records["3D"]
e = records["3E"]

require(
    a["replay_rejected_in_fixture"] is True
    and a["camera_swap_rejected_in_fixture"] is True
    and a["observation_action_hash_binding_verified_in_fixture"]
    is True,
    "Block 3A fixture controls incomplete",
)

require(
    b["session_count"] == 2
    and b["positive_action_acceptances"] == 4
    and b["fixture_multisession_sequence_verified"] is True
    and b["fixture_cross_session_binding_verified"] is True,
    "Block 3B multi-session verification incomplete",
)

require(
    c["cross_process_snapshot_transfer_verified"] is True
    and c["latest_snapshot_restoration_verified_in_fixture"]
    is True
    and c["both_fixture_sessions_completed"] is True,
    "Block 3C restoration verification incomplete",
)

require(
    d["produced_revisions"] == [0, 1, 2]
    and d["latest_snapshot_accepted"] is True
    and d["stale_snapshots_rejected_against_latest_reference"]
    is True
    and d["divergent_snapshot_rejected_against_latest_reference"]
    is True,
    "Block 3D snapshot-version verification incomplete",
)

require(
    e["transition_count"] == 8
    and e["sessions_closed"] == 2
    and e["fixture_transition_continuity_verified"] is True
    and e["fixture_observation_action_binding_verified"] is True
    and e["fixture_hash_chain_verified"] is True,
    "Block 3E transition-history verification incomplete",
)

print("PASS: stateful replay and camera-role fixture checks")
print("PASS: two interleaved synthetic sessions")
print("PASS: cross-process snapshot restoration")
print("PASS: synthetic version reference checking")
print("PASS: eight synthetic transition-history events")


section("3. VERIFY DEMONSTRATED LIMITATIONS")

require(
    c["previously_consumed_action_reaccepted_after_rollback"]
    is True,
    "Block 3C rollback vulnerability not documented",
)

require(
    d["old_snapshot_accepted_with_rolled_back_reference"]
    is True,
    "Block 3D reference rollback weakness missing",
)

require(
    e["rewritten_history_rejected_under_original_anchor"]
    is True,
    "Block 3E original reference rejection missing",
)

require(
    e["rewritten_history_accepted_with_rewritten_anchor"]
    is True,
    "Block 3E replacement reference limitation missing",
)

for label, field in (
    ("3A", "persistent_replay_protection_verified"),
    ("3B", "parallel_concurrency_safety_verified"),
    ("3C", "rollback_resistant_persistence_verified"),
    ("3D", "externally_trusted_counter_verified"),
    ("3E", "real_event_chronology_authenticated"),
    ("3E", "independently_trusted_history_anchor_verified"),
):
    require(
        records[label][field] is False,
        "Unverified claim incorrectly promoted: "
        + label + "/" + field,
    )

print("PASS: snapshot rollback vulnerability documented")
print("PASS: reference rollback weakness documented")
print("PASS: chronology replacement weakness documented")
print("PASS: authenticity and persistence remain UNVERIFIED")


section("4. GENERATE BLOCK 3 CLOSURE EVIDENCE")

outstanding = [
    "Independent authenticated history and state anchors",
    "Rollback-resistant durable state persistence",
    "Cross-process atomic state transitions",
    "Concurrent writer correctness",
    "Production nonce freshness",
    "Source-authenticated camera identity",
    "Authentic observation-to-action event provenance",
    "Real SmolVLA-to-LIBERO integration",
    "Original LIBERO BDDL task equivalence",
    "Original simulator reconstruction and state restoration",
    "Model-to-controller calibration",
    "Global policy-input enforcement",
    "Global adapter enforcement",
    "Canonical tokenizer identity",
    "Original training conventions",
    "Non-oracle reasoning generation",
    "G5/G6/G7 research gates",
    "Live causal reasoning-action faithfulness",
]

closure = {
    "research_day": 39,
    "block": 3,
    "status": "DAY39_BLOCK3_SYNTHETIC_PROTOCOL_REVIEW_CLOSED",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "reviewed_steps": list(STEPS),
    "committed_artifact_fingerprints": fingerprints,
    "negative_tests_total": total_negative,
    "scientific_findings": {
        "fixture_stateful_replay_rejection_verified": True,
        "fixture_camera_role_binding_verified": True,
        "fixture_observation_action_binding_verified": True,
        "fixture_multisession_sequence_verified": True,
        "fixture_cross_process_snapshot_restoration_verified": True,
        "fixture_version_reference_consistency_verified": True,
        "fixture_transition_history_consistency_verified": True,
        "fixture_transition_count": 8,
        "snapshot_rollback_vulnerability_demonstrated": True,
        "reference_rollback_vulnerability_demonstrated": True,
        "history_rewrite_with_replacement_anchor_accepted": True,
        "authentic_historical_event_provenance_verified": False,
        "independently_trusted_history_anchor_verified": False,
        "rollback_resistant_persistence_verified": False,
        "production_concurrency_safety_verified": False,
        "real_camera_identity_verified": False,
        "live_causal_reasoning_action_faithfulness_verified": False,
        "integrated_runtime_compatibility_verified": False,
    },
    "outstanding_research_questions": outstanding,
    "scientific_decision": (
        "Close Block 3 as a synthetic-only protocol integrity "
        "investigation. Internal consistency checks do not "
        "authenticate real events or establish rollback "
        "resistance. No runtime execution is authorized."
    ),
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "original_dataset_values_read_this_step": False,
    "expert_action_values_read_this_step": False,
    "original_bddl_equivalence_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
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

create_file(
    OUTPUT,
    json.dumps(closure, indent=2),
)

print("PASS: structured Block 3 closure evidence generated")


section("5. WRITE SCIENTIFIC REPORT")

report = """# Day 39 — Block 3: Synthetic Protocol Integrity

## Research objective

Investigate whether an offline, synthetic observation–action
protocol can enforce session continuity, reject certain replay
attempts and identify inconsistent state histories.

The work does not evaluate real robotic task performance or
SmolVLA causal reasoning–action faithfulness.

## Experimental results

| Step | Scope | Negative tests |
|---|---|---:|
| 3A | Single-session replay, nonce, camera-role and action binding | 15 |
| 3B | Interleaved multi-session sequencing and binding | 20 |
| 3C | Cross-process state restoration and rollback diagnostics | 13 |
| 3D | Snapshot version/reference continuity | 14 |
| 3E | Synthetic state-transition history integrity | 15 |
| **Total** | **Synthetic-only investigations** | **77** |

All 77 recorded negative tests rejected their specified invalid
conditions.

## Step 3A — Stateful fixture validation

One synthetic session rejected replayed observation and action
packets, mismatched identifiers, action-bound violations and
swapped camera roles against a trusted test fixture.

These tests do not authenticate physical cameras or actual
policy observations.

## Step 3B — Multi-session sequence integrity

Two synthetic sessions were interleaved. Four synthetic
actions were accepted once, while stale and cross-session
packet substitutions were rejected.

This establishes fixture behavior within one in-memory
validator, not correctness under concurrent production use.

## Step 3C — Cross-process restoration

Synthetic session snapshots were transferred between fresh
Python 3.10 and Python 3.12 processes. Restoration from the
latest state preserved tested replay rejections.

An older valid snapshot permitted acceptance of an action
already consumed in a later state.

Thus, correct restoration does not establish rollback
resistance or durable storage.

## Step 3D — Version-reference checking

A coordinator-supplied synthetic version and digest detected
stale or divergent snapshots while the reference remained
current.

When both snapshot and reference were rolled back, the older
pair was accepted.

No independently trusted monotonic counter or authenticated
reference was established.

## Step 3E — Transition-history integrity

Eight synthetic events across two sessions were checked for
legal transition ordering, predecessor fingerprints,
session state, and observation-action correspondence.

Fifteen malformed or inconsistent histories were rejected.

A fully rewritten but internally consistent event chronology
was rejected against the original head reference, but accepted
when a matching replacement reference was supplied.

Therefore, hash-chain consistency is not proof of authentic
historical events.

## Interpretation and limitations

Block 3 supports the feasibility of synthetic state-machine
validation and cross-interpreter serialization, but does not
establish production security or real robotic causality.

The protocol has not verified independent trusted anchors,
rollback-resistant persistence, concurrent writers, production
nonce freshness, source-authenticated camera identities, or
actual observation-to-action provenance.

Real LIBERO BDDL equivalence, simulator restoration,
camera/state continuity, model-controller calibration and
SmolVLA-LIBERO runtime integration remain unresolved.

## Research decision

Block 3 may be closed as an offline synthetic protocol
investigation. Further work should return to primary
robotics integration provenance and causal evaluation
requirements without authorizing live action dispatch.

- G5/G6/G7: UNVERIFIED.
- Global policy-input enforcement: UNVERIFIED.
- Global adapter enforcement: UNVERIFIED.
- Runtime action adapter: NOT AUTHORIZED.
- LIBERO rollout: NOT AUTHORIZED.
- Adapter conditioning: DENIED.
- Task success: NOT EVALUATED.
- Training readiness: FALSE.
- Optimizer steps: ZERO.
"""

create_file(NOTE, report)

print("PASS: scientific Block 3 report generated")


section("6. VERIFY FINAL FILE SCOPE AND SAFETY")

expected = {
    "?? " + SCRIPT,
    "?? " + OUTPUT,
    "?? " + NOTE,
}

require(
    status() == expected,
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

saved = json.loads(
    (ROOT / OUTPUT).read_text(encoding="utf-8")
)

require(
    saved["negative_tests_total"] == 77,
    "Saved closure total incorrect",
)

require(
    saved["status"]
    == "DAY39_BLOCK3_SYNTHETIC_PROTOCOL_REVIEW_CLOSED",
    "Saved closure status incorrect",
)

for path in (SCRIPT, OUTPUT, NOTE):
    require(
        (ROOT / path).is_file()
        and not (ROOT / path).is_symlink()
        and (ROOT / path).stat().st_size > 0,
        "Invalid closure artifact",
    )
    print("PASS:", path)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed unexpectedly",
)

print("PASS: exactly three untracked research artifacts")
print("PASS: previous committed artifacts unchanged")
print("PASS: no weights, inference or simulator execution")
print("PASS: no robot actions, optimizer or training")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred pending output review")


section("DAY 39 BLOCK 3F — SCIENTIFIC REVIEW COMPLETE")

print("Block 3A–3E: REVIEWED")
print("Recorded negative tests: 77/77 PASSED")
print("Block 3 closure artifacts: GENERATED")
print("Historical authenticity: UNVERIFIED")
print("Rollback-resistant persistence: UNVERIFIED")
print("Live causal faithfulness: UNVERIFIED")
print("SmolVLA-LIBERO runtime integration: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Commit and push: PENDING OUTPUT REVIEW")
