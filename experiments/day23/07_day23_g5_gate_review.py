"""Day 23 Block 4: conservative G5 evidence review.

Read existing experiment evidence. Do not run model training.
"""

from pathlib import Path
import subprocess
import json
import hashlib
import math
import ast

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "0b61a98"

EVIDENCE = {
    "block1_inventory":
        "outputs/day23/01_block1_g5_parameter_inventory.json",
    "block2_preflight":
        "outputs/day23/02_g5_isolation_preflight.json",
    "block2_real_model":
        "outputs/day23/03_g5_real_parameter_ownership.json",
    "block3_projection":
        "outputs/day23/04_real_projection_gradient_diagnostic.json",
    "block3_native":
        "outputs/day23/05_native_loss_adapter_gradient.json",
    "block3_integrity":
        "outputs/day23/06_native_loss_full_weight_integrity.json",
}

REQUIRED_SCRIPTS = [
    "experiments/day23/01_close_block1_g5_audit.py",
    "experiments/day23/02_g5_isolation_preflight.py",
    "experiments/day23/03_g5_real_parameter_ownership.py",
    "experiments/day23/04_verify_real_projection_gradient.py",
    "experiments/day23/05_native_loss_adapter_gradient.py",
    "experiments/day23/06_native_loss_full_weight_integrity.py",
]

OUT = ROOT / "outputs/day23/07_g5_final_gate_review.json"
NOTE = ROOT / "notes/day23_block4_g5_gate_review.md"


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


section("DAY 23 BLOCK 4 — FINAL G5 EVIDENCE REVIEW")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 Git baseline"
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git HEAD and origin/main differ"
)
require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch"
)

expected_initial_changes = {
    "?? experiments/day23/07_day23_g5_gate_review.py"
}

actual_changes = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all"
    ).splitlines()
)

require(
    actual_changes == expected_initial_changes,
    "Unexpected working-tree changes: "
    + repr(sorted(actual_changes ^ expected_initial_changes))
)

require(not OUT.exists(), "Gate report already exists")
require(not NOTE.exists(), "Gate note already exists")

print("PASS: Block 3 commit", BASELINE)
print("PASS: private-repository working baseline verified")


section("1. VERIFY EXISTING RESEARCH ARTIFACTS")

hashes = {}
documents = {}

for name, relative in EVIDENCE.items():
    path = ROOT / relative

    require(path.is_file(), "Missing: " + relative)

    documents[name] = json.loads(path.read_text())
    hashes[relative] = sha256(path)

    print("PASS:", relative)

for relative in REQUIRED_SCRIPTS:
    path = ROOT / relative

    require(path.is_file(), "Missing: " + relative)
    ast.parse(path.read_text(encoding="utf-8"))

    hashes[relative] = sha256(path)

print("PASS: six experiment scripts parse correctly")


section("2. PARAMETER INVENTORY AND FREEZING")

b2 = documents["block2_preflight"]
real = documents["block2_real_model"]

require(real["backbone_total"] == 604934176,
        "Backbone parameter count mismatch")
require(
    real["backbone_frozen_after_configuration"] == 604934176,
    "Incomplete pretrained freezing"
)
require(
    real["backbone_trainable_after_configuration"] == 0,
    "Unexpected trainable pretrained parameters"
)
require(
    real["reasoning_head_total"] == 47089,
    "Reasoning head count mismatch"
)
require(
    real["reasoning_head_approved_trainable"] == 44206,
    "Approved auxiliary parameter count mismatch"
)
require(
    real["masked_gripper_subhead"] == 2883,
    "Masked gripper parameter count mismatch"
)
require(
    real["historical_adapter_total"] == 1000672,
    "Historical adapter parameter count mismatch"
)
require(
    real["historical_adapter_trainable"] == 0,
    "Historical adapter unexpectedly trainable in auxiliary mode"
)
require(
    real["optimizer_membership_verified"] is True,
    "Optimizer membership not verified"
)

print("PASS: pretrained model can be explicitly frozen")
print("PASS: auxiliary-only optimizer allowlist enforced")
print("PASS: uncertain gripper subhead excluded")
print("PASS: historical adapter frozen in auxiliary-only mode")


section("3. NEGATIVE ISOLATION TESTS")

require(
    b2["negative_tests_passed"] == 7,
    "Surrogate negative-test count mismatch"
)
require(
    real["real_checkpoint_negative_tests_passed"] == 3,
    "Real-checkpoint negative-test count mismatch"
)

print("PASS: seven surrogate negative tests")
print("PASS: three real-checkpoint negative tests")


section("4. PROJECTION-LEVEL GRADIENT EVIDENCE")

projection = documents["block3_projection"]

require(
    projection["native_action_loss_used"] is False,
    "Diagnostic incorrectly identified as native action loss"
)
require(
    projection["native_action_gradient_verified"] is False,
    "Diagnostic incorrectly claims native gradients"
)
require(
    projection["exact_baseline_preserved"] is True,
    "Zero-initialization identity missing"
)
require(
    projection["pretrained_projection_unchanged"] is True,
    "Pretrained projection integrity missing"
)
require(
    projection["temporary_hook_removed"] is True,
    "Temporary hook not removed"
)
require(
    projection["final_weight_gradient_norm"] > 0,
    "Diagnostic adapter gradient missing"
)

print("PASS: exact zero-adapter identity")
print("PASS: projection-level gradient diagnostic")
print("PASS: restored pretrained projection")
print("PASS: temporary hook cleanup")


section("5. GENUINE NATIVE FLOW-MATCHING GRADIENTS")

native = documents["block3_native"]
integrity = documents["block3_integrity"]

for name, record in [
    ("Native gradient", native),
    ("Full integrity", integrity),
]:
    require(record["status"] == "PASSED",
            name + " did not pass")
    require(record["selected_split"] == "train",
            name + " used non-training split")
    require(
        record["packet_id"] == "task00_demo_0_slot1_t0019",
        name + " selected wrong packet"
    )
    require(record["native_loss_used"] is True,
            name + " did not use native loss")
    require(
        record["native_loss_adapter_grad_verified"] is True,
        name + " did not verify adapter gradients"
    )
    require(record["backbone_gradients_absent"] is True,
            name + " found pretrained parameter gradients"
    )
    require(
        record["diagnostic_reasoning_ids_only"] is True,
        name + " misidentifies historical adapter IDs"
    )
    require(
        record["real_annotation_adapter_mapping_verified"] is False,
        name + " incorrectly promotes annotation mapping"
    )
    require(
        math.isfinite(record["native_loss"]),
        name + " native loss is nonfinite"
    )
    require(
        record["adapter_weight_gradient_norm"] > 0,
        name + " weight gradient missing"
    )
    require(
        record["adapter_bias_gradient_norm"] > 0,
        name + " bias gradient missing"
    )

require(
    abs(native["native_loss"] - integrity["native_loss"]) < 1e-8,
    "Native-loss verification runs disagree"
)

print("PASS: native flow-matching loss =", native["native_loss"])
print(
    "PASS: native adapter weight gradient norm =",
    native["adapter_weight_gradient_norm"]
)
print(
    "PASS: native adapter bias gradient norm =",
    native["adapter_bias_gradient_norm"]
)
print("PASS: historical diagnostic adapter gradient connectivity")


section("6. FULL BACKBONE PARAMETER INTEGRITY")

require(
    integrity["full_backbone_weight_integrity_verified"] is True,
    "Full backbone-integrity experiment not verified"
)
require(
    integrity["parameter_tensors_hashed"] == 788,
    "Incorrect parameter tensor count"
)
require(
    integrity["parameter_elements_hashed"] == 604934176,
    "Incorrect parameter element count"
)
require(
    integrity["fingerprint_before"] ==
    integrity["fingerprint_after"],
    "Pretrained parameter fingerprints differ"
)
require(
    integrity["fingerprints_identical"] is True,
    "Backbone fingerprint report inconsistent"
)

fingerprint = integrity["fingerprint_before"]

print("PASS: all 788 pretrained parameter tensors covered")
print("PASS: 604,934,176 parameter elements unchanged")
print("PASS: matching SHA-256 fingerprints")
print("Fingerprint:", fingerprint)


section("7. SCIENTIFIC READINESS LIMITATIONS")

# Archival Block 1 inventory may omit later safety-status
# metadata. Missing declarations are NOT verification evidence.
# All newer Block 2/3 evidence must declare these fields.
status_expectations = {
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
    "optimizer_step_executed": False,
}

for name, record in documents.items():
    for field, expected in status_expectations.items():

        if field not in record:
            require(
                name == "block1_inventory",
                f"Unexpected missing safety field {field} in {name}"
            )

            print(
                f"INFO: archival {name} does not declare {field}"
            )
            continue

        actual = record[field]

        require(
            type(actual) is type(expected)
            and actual == expected,
            f"Unsafe or inconsistent {field} in {name}: {actual!r}"
        )

print("PASS: all declared research safety statuses validated")
print("PASS: absent archival metadata not treated as verification")

require(
    native["training_executed"] is False,
    "Native gradient test incorrectly reports training"
)
require(
    integrity["training_executed"] is False,
    "Weight-integrity test incorrectly reports training"
)

print("PASS: no training or optimizer steps")
print("PASS: historical adapter inputs remain diagnostic only")
print("PASS: approved semantic-to-adapter encoding not demonstrated")
print("PASS: learned adapter checkpoint round-trip not demonstrated")
print("PASS: no model improvement or faithfulness claim")


section("8. FORMAL G5 GATE DECISION")

checks = {
    "pretrained_checkpoint_and_parameter_inventory": "VERIFIED",
    "pretrained_backbone_freezing": "VERIFIED",
    "auxiliary_optimizer_parameter_allowlist": "VERIFIED",
    "negative_parameter_isolation_tests": "VERIFIED",
    "zero_adapter_identity_at_initialization": "VERIFIED",
    "projection_level_adapter_gradient": "VERIFIED",
    "native_action_loss_to_diagnostic_adapter_gradient": "VERIFIED",
    "full_in_memory_pretrained_weight_integrity": "VERIFIED",
    "approved_day20_semantic_to_adapter_id_mapping": "UNVERIFIED",
    "learned_adapter_checkpoint_save_reload": "UNVERIFIED",
    "complete_training_pipeline_validation": "UNVERIFIED",
}

outstanding = [
    name for name, status in checks.items()
    if status != "VERIFIED"
]

require(len(outstanding) == 3, "Unexpected outstanding gate list")

decision = {
    "day": 23,
    "block": 4,
    "starting_commit": BASELINE,
    "review_type": "evidence_only_no_model_execution",
    "checks": checks,
    "outstanding_requirements": outstanding,
    "native_loss": native["native_loss"],
    "native_adapter_weight_grad_norm":
        native["adapter_weight_gradient_norm"],
    "native_adapter_bias_grad_norm":
        native["adapter_bias_gradient_norm"],
    "pretrained_parameter_count": 604934176,
    "pretrained_parameter_tensors": 788,
    "pretrained_parameter_fingerprint": fingerprint,
    "source_artifact_sha256": hashes,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

OUT.write_text(
    json.dumps(decision, indent=2) + "\n",
    encoding="utf-8"
)

for name, status in checks.items():
    print(f"{status}: {name}")

print()
print("G5 FINAL DECISION: UNVERIFIED")
print("TRAINING READINESS: FALSE")


section("9. CREATE FINAL BLOCK 4 RESEARCH NOTE")

lines = [
    "# Day 23 — Block 4: Final G5 Gate Review",
    "",
    f"Starting Git commit: `{BASELINE}`.",
    "",
    "## Decision",
    "",
    "**G5: UNVERIFIED. Training readiness: FALSE.**",
    "",
    "The completed tests establish parameter isolation and real",
    "native-action-loss gradient connectivity for a historical",
    "diagnostic adapter configuration. They do not establish",
    "complete readiness for semantic-conditioned training.",
    "",
    "## Verified checks",
    "",
]

for name, status in checks.items():
    if status == "VERIFIED":
        lines.append(f"- {name.replace('_', ' ')}")

lines.extend([
    "",
    "## Outstanding requirements",
    "",
])

for name in outstanding:
    lines.append(f"- {name.replace('_', ' ')}")

lines.extend([
    "",
    "## Evidence boundary",
    "",
    f"- Native flow-matching loss: {native['native_loss']:.12f}",
    "- Adapter weight gradient norm: "
    f"{native['adapter_weight_gradient_norm']:.12f}",
    "- Adapter bias gradient norm: "
    f"{native['adapter_bias_gradient_norm']:.12f}",
    "- Pretrained parameter count: 604,934,176",
    "- Pretrained parameter tensors: 788",
    f"- SHA-256 in-memory parameter fingerprint: `{fingerprint}`",
    "- Pretrained tensors were identical before/after backward.",
    "- No optimizer step was performed.",
    "- No training was performed.",
    "- No improvement in robot task success or causal faithfulness",
    "  was established by these mechanism tests.",
    "",
    "## Gate interpretation",
    "",
    "A source-code path and a diagnostic gradient probe alone",
    "would not establish native-loss connectivity. Day 23 Block 3",
    "separately verified nonzero gradients from the genuine",
    "SmolVLA flow-matching loss on an accepted TRAIN transition.",
    "",
    "The five-field categorical IDs supplied to the adapter",
    "remained historical diagnostic inputs, not a validated",
    "encoding of the approved Day 20 annotations.",
    "",
    "The checkpoint parameter fingerprint comparison covers",
    "the tested in-memory forward/backward computation; it",
    "does not establish learned checkpoint save/reload integrity.",
    "",
    "## Gate status",
    "",
    "- G1–G4: retain previously verified scope and restrictions",
    "- G5: **UNVERIFIED**",
    "- G6: **UNVERIFIED**",
    "- G7: **UNVERIFIED**",
    "- Training readiness: **FALSE**",
    "",
    "Full Day 23 closure is pending Git commit and push.",
    "",
])

NOTE.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

require(OUT.is_file() and NOTE.is_file(),
        "Missing final research outputs")

print("PASS: Block 4 JSON gate report saved")
print("PASS: Block 4 Markdown research note saved")
print("PASS: no previous evidence modified")


section("10. FINAL REPOSITORY STATUS")

print("Git HEAD:", git("rev-parse", "--short", "HEAD"))
print("Working-tree changes:")
print(git("status", "--short"))

print()
print("Native model loaded during this review: NO")
print("Forward/backward executed during this review: NO")
print("Optimizer created: NO")
print("Optimizer step: NO")
print("Training: NO")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")

section("DAY 23 BLOCK 4 GATE REVIEW COMPLETE")
