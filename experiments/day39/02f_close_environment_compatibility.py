"""Day 39 Block 2F — final environment compatibility review.

Integrate previously committed evidence from Steps 2A–2E.
Produce a reproducible scientific report and closure record.

No simulator, model import, dataset access, training,
adapter activation, inference or action execution.

Git commit and push are deliberately deferred until
the user reviews this experiment's terminal output.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "9a7dd6b"

SCRIPT = (
    "experiments/day39/"
    "02f_close_environment_compatibility.py"
)

OUTPUT = (
    "outputs/day39/"
    "02f_environment_compatibility_closure.json"
)

NOTE = (
    "notes/day39_block2_environment_compatibility.md"
)

STEPS = {
    "2A": (
        "02_audit_environment_compatibility",
        "02_environment_compatibility_audit",
        "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    ),
    "2B": (
        "02b_check_dependency_requirements",
        "02b_dependency_requirements",
        "DECLARED_DEPENDENCY_REQUIREMENTS_AUDITED",
    ),
    "2C": (
        "02c_verify_isolated_imports",
        "02c_isolated_import_results",
        "ISOLATED_RUNTIME_IMPORT_AUDIT_COMPLETED",
    ),
    "2D": (
        "02d_test_synthetic_two_process_protocol",
        "02d_synthetic_two_process_protocol",
        "SYNTHETIC_TWO_PROCESS_PROTOCOL_PREFLIGHT_PASSED",
    ),
    "2E": (
        "02e_audit_protocol_integrity",
        "02e_protocol_integrity_diagnostics",
        "SYNTHETIC_PROTOCOL_INTEGRITY_GAPS_DOCUMENTED",
    ),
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(path):
    require(
        path.is_file(),
        "Evidence file missing: " + str(path),
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def create_file(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        "Refusing to overwrite: " + relative,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


section("DAY 39 BLOCK 2F — FINAL SCIENTIFIC REVIEW")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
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
    "Unexpected research-file changes",
)

require(
    not (ROOT / OUTPUT).exists(),
    "Output evidence already exists",
)

require(
    not (ROOT / NOTE).exists(),
    "Scientific note already exists",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

print("PASS: Block 2E closing commit verified")
print("PASS: origin/main synchronized")
print("PASS: exact Block 2F artifact scope")
print("PASS: final review script parses")


section("1. VERIFY ALL FIVE COMMITTED RESEARCH STEPS")

records = {}
artifact_hashes = {}

for label, (script_name, output_name, expected_status) in (
    STEPS.items()
):
    script = ROOT / (
        "experiments/day39/" + script_name + ".py"
    )

    output = ROOT / (
        "outputs/day39/" + output_name + ".json"
    )

    require(
        script.is_file() and output.is_file(),
        "Missing source or evidence for " + label,
    )

    ast.parse(
        script.read_text(encoding="utf-8"),
        filename=str(script),
    )

    record = read_json(output)

    require(
        record["status"] == expected_status,
        "Unexpected experiment status: " + label,
    )

    # Each previously completed experiment was
    # originally run against the Block 1 commit.
    require(
        record["baseline_commit"] == "f8e800c",
        "Unexpected evidence baseline: " + label,
    )

    for field in (
        "training_performed",
        "training_readiness",
        "adapter_conditioning_authorized",
        "action_adapter_authorized",
        "live_rollout_authorized",
        "simulator_actions_executed",
    ):
        require(
            record[field] is False,
            label + ": restriction violated: " + field,
        )

    require(
        record["optimizer_steps"] == 0,
        label + ": optimizer steps not zero",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            label + ": scientific gate improperly promoted",
        )

    records[label] = record

    artifact_hashes[label] = {
        "script_sha256": fingerprint(script),
        "evidence_sha256": fingerprint(output),
    }

    print("PASS:", label, expected_status)


section("2. REVIEW DEPENDENCY AND IMPORT EVIDENCE")

a = records["2A"]
b = records["2B"]
c = records["2C"]
d = records["2D"]
e = records["2E"]

require(
    set(a["environments"])
    == {"smolvla_local", "causal_vla"},
    "Expected two Python environments",
)

require(
    a["environments"]["smolvla_local"]["python_version"]
    == "3.12.13",
    "Inference interpreter changed",
)

require(
    a["environments"]["causal_vla"]["python_version"]
    == "3.10.13",
    "Simulation interpreter changed",
)

require(
    c["successful_imports"] == 6,
    "Expected six successful imports",
)

require(
    c["failed_or_timed_out_imports"] == 0,
    "Core import failures recorded",
)

for env_name in ("smolvla_local", "causal_vla"):
    summary = b["requirement_summaries"][env_name]

    require(
        len(summary["unsatisfied_applicable_requirements"]) == 0,
        "Unsatisfied declared requirements: " + env_name,
    )

    require(
        len(summary["unparseable_requirements"]) == 0,
        "Unparseable requirements: " + env_name,
    )

print("PASS: inference Python 3.12.13 verified")
print("PASS: simulation Python 3.10.13 verified")
print("PASS: six isolated imports succeeded")
print("PASS: no detected unsatisfied applicable requirements")
print("LIMITATION: dependency audit covers selected distributions")
print("LIMITATION: integrated runtime remains unverified")


section("3. REVIEW SYNTHETIC COMMUNICATION EVIDENCE")

require(
    d["synthetic_bidirectional_exchange_verified"] is True,
    "Bidirectional synthetic exchange not verified",
)

require(
    d["synthetic_fingerprint_validation_verified"] is True,
    "Synthetic fingerprint verification missing",
)

require(
    d["synthetic_action_chunk_shape"] == [1, 50, 7],
    "Unexpected synthetic action shape",
)

require(
    d["synthetic_state_shape"] == [8],
    "Unexpected synthetic state shape",
)

require(
    d["negative_tests_passed"] == 9,
    "Block 2D negative tests incomplete",
)

require(
    d["synthetic_stub_only"] is True,
    "Previous experiment was not synthetic-only",
)

require(
    d["real_model_inference_verified_this_step"] is False,
    "Unexpected real-model verification",
)

print("PASS: Python 3.10 and Python 3.12 synthetic exchange")
print("PASS: two synthetic camera packets")
print("PASS: eight-dimensional synthetic state")
print("PASS: 50x7 synthetic action chunk")
print("PASS: nine malformed packets rejected in Block 2D")
print("PASS: no real model or simulator execution")


section("4. REVIEW PROTOCOL-INTEGRITY FINDINGS")

require(
    e["synthetic_positive_control_passed"] is True,
    "Block 2E positive control failed",
)

require(
    e["additional_negative_tests_passed"] == 9,
    "Additional negative tests incomplete",
)

require(
    e["repeated_action_packet_accepted"] is True,
    "Replay diagnostic result changed",
)

require(
    e["swapped_camera_payloads_accepted"] is True,
    "Camera-swap diagnostic result changed",
)

require(
    e["synthetic_stub_action_unchanged_after_camera_swap"]
    is True,
    "Synthetic stub result changed",
)

require(
    e["existing_worker_sha256"]
    == artifact_hashes["2D"]["script_sha256"],
    "Audited synthetic worker fingerprint mismatch",
)

print("PASS: nine additional malformed packets rejected")
print("FINDING: replayed action packet accepted")
print("FINDING: swapped cameras accepted")
print("FINDING: constant synthetic action unaffected by swap")

print("Replay prevention: NOT IMPLEMENTED OR VERIFIED")
print("Semantic camera identity: NOT IMPLEMENTED OR VERIFIED")
print("Observation-action binding: NOT IMPLEMENTED OR VERIFIED")
print("Protocol message authenticity: NOT IMPLEMENTED OR VERIFIED")


section("5. RECORD SCIENTIFIC RESTRICTIONS")

unverified = [
    "Cross-process real-time synchronization",
    "Full SmolVLA-to-LIBERO runtime integration",
    "Historical original asset identity",
    "Recorded XML runtime loadability",
    "Recorded 92D simulator-state restoration",
    "Original BDDL task equivalence",
    "Live camera and robot-state continuity",
    "Model-to-controller action calibration",
    "Stateful packet replay protection",
    "Semantic camera identity binding",
    "Observation-action causal binding",
    "Original training-data conventions",
    "Canonical tokenizer identity",
    "Non-oracle reasoning generation",
    "Global policy-input enforcement",
    "Global adapter enforcement",
    "G5/G6/G7 research gates",
]

for item in unverified:
    print("UNVERIFIED:", item)

print("Action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 2 CLOSURE EVIDENCE")

closure = {
    "research_day": 39,
    "block": 2,
    "status":
        "DAY39_BLOCK2_ENVIRONMENT_COMPATIBILITY_REVIEW_CLOSED",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "steps_reviewed": ["2A", "2B", "2C", "2D", "2E"],
    "committed_artifact_fingerprints": artifact_hashes,
    "scientific_findings": {
        "both_python_environments_present": True,
        "selected_dependency_metadata_audited": True,
        "successful_isolated_imports": 6,
        "isolated_import_failures": 0,
        "synthetic_bidirectional_exchange_verified": True,
        "first_negative_protocol_tests_passed": 9,
        "additional_negative_protocol_tests_passed": 9,
        "action_packet_replay_accepted": True,
        "camera_swap_accepted": True,
        "synthetic_stub_not_sensitive_to_camera_swap": True,
        "integrated_runtime_compatibility_verified": False,
        "stateful_replay_protection_verified": False,
        "semantic_camera_identity_verified": False,
        "observation_action_binding_verified": False,
    },
    "unverified_research_questions": unverified,
    "next_research_decision":
        "Continue non-executing protocol provenance "
        "and binding research before investigating "
        "any live evaluation integration.",
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "original_environment_reconstruction_verified": False,
    "controller_runtime_compatibility_verified": False,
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

print("PASS: structured Block 2 closure evidence saved")


section("7. WRITE SCIENTIFIC RESEARCH REPORT")

report = """# Day 39 — Block 2: Environment and Dependency Compatibility

## Research Objective

Assess whether the existing SmolVLA inference and LIBERO
simulation environments provide a feasible foundation for
future integration without altering their installed packages.

This block used dependency inspection, isolated import
tests, and synthetic-only communication experiments.

No real LIBERO rollout, trained action adapter, simulator
action execution, or model training was performed.

## Step 2A — Dependency Inventory

Two independent environments were confirmed:

- smolvla_local: Python 3.12.13
- causal_vla: Python 3.10.13

The environments have substantially different packages,
including versions of PyTorch, Transformers and NumPy.

This establishes differences, not incompatibility.

## Step 2B — Declared Dependency Requirements

The selected distributions were audited using installed
requirement metadata.

Both environments showed zero unsatisfied applicable
requirements under the performed checks.

This does not establish complete compatibility of every
installed package, optional extra or native library.

## Step 2C — Isolated Runtime Imports

Six isolated import probes succeeded:

- torch
- transformers
- lerobot
- numpy
- mujoco
- robosuite

The imports were tested in their respective environments.

Successful imports do not establish an integrated
SmolVLA-LIBERO runtime.

## Step 2D — Synthetic Two-Process Exchange

A deterministic stub demonstrated bidirectional exchange
between Python 3.10 and Python 3.12.

The synthetic protocol represented:

- Two camera tensors, each [3,256,256].
- One eight-dimensional robot state.
- One [1,50,7] synthetic action chunk.
- One selected action step.
- Fingerprints and strict packet structure.

Nine malformed packets were rejected.

The synthetic actions were never dispatched to a simulator.

## Step 2E — Protocol Integrity Diagnostics

Nine further malformed observation and action packets
were rejected.

However, the existing stateless prototype accepted:

1. A repeated previously accepted action packet.
2. An observation with swapped camera payloads.

The deterministic stub returned an unchanged action
fingerprint after camera swapping.

This establishes limits of the synthetic protocol and stub.
It does not prove the behavior of pretrained SmolVLA.

## Interpretation

The two-process architecture is technically plausible,
and selected dependency imports and synthetic serialization
have been verified.

However, shape checks, fingerprints and nominal controller
bounds are insufficient to establish semantic observation
identity, stateful replay prevention or causal
observation-action correspondence.

No deployment or runtime action adapter is authorized.

## Outstanding Work

- Stateful replay protection.
- Semantic camera identity binding.
- Observation-to-action provenance and sequence binding.
- Message authenticity and cross-process timing.
- LIBERO BDDL and initialization equivalence.
- MuJoCo environment reconstruction.
- Runtime controller calibration.
- Verified causal reasoning-action research gates.

## Scientific Decision

Block 2 is closed as an offline compatibility and
synthetic-protocol investigation.

Continue evidence gathering without executing a live
LIBERO rollout.

- G5/G6/G7: UNVERIFIED.
- Runtime action adapter: NOT AUTHORIZED.
- Adapter conditioning: DENIED.
- Live LIBERO rollout: NOT AUTHORIZED.
- Task success: NOT EVALUATED.
- Training readiness: FALSE.
- Optimizer steps: ZERO.
"""

create_file(NOTE, report)

print("PASS: Block 2 scientific research report saved")


section("8. VERIFY EXACT NEW ARTIFACT SCOPE")

expected = {
    "?? " + SCRIPT,
    "?? " + OUTPUT,
    "?? " + NOTE,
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
    "Unexpected repository changes: " + repr(sorted(actual)),
)

for relative in (SCRIPT, OUTPUT, NOTE):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid closure artifact: " + relative,
    )

    print("PASS:", relative)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Tracked Git baseline unexpectedly changed",
)

print("PASS: exactly three new research artifacts")
print("PASS: prior committed research preserved")
print("PASS: no files staged or committed")
print("PASS: no remote push attempted")


section("DAY 39 BLOCK 2 — SCIENTIFIC REVIEW STATUS")

print("Steps 2A–2E: REVIEWED")
print("Block 2 scientific report: GENERATED")
print("Closure evidence: GENERATED")
print("Commit and push: PENDING OUTPUT REVIEW")
print("Current HEAD:", BASELINE)
print("Integrated runtime compatibility: UNVERIFIED")
print("Replay protection: NOT VERIFIED")
print("Semantic camera identity: NOT VERIFIED")
print("Observation-action binding: NOT VERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 39 BLOCK 2F SCIENTIFIC REVIEW COMPLETE")
