"""Day 38 Block 4A — integrated research evidence and readiness audit.

Consolidate the closed Block 1, 2 and 3 evidence.

No dataset access, checkpoint loading, policy inference,
simulator import, robot actions, adapter activation,
optimizer creation or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "14d57b7"

SCRIPT = "experiments/day38/04_integrate_research_evidence.py"
OUTPUT = "outputs/day38/04_integrated_research_evidence.json"

SOURCES = {
    "block1":
        "outputs/day38/01g_action_contract_closure.json",
    "block2":
        "outputs/day38/02f_controller_semantics_closure.json",
    "block3":
        "outputs/day38/03h_rollout_prerequisites_closure.json",
    "action_boundary":
        "outputs/day38/02d_action_boundary_diagnostic.json",
    "observation_parity":
        "outputs/day38/03e_observation_construction_verification.json",
    "bddl":
        "outputs/day38/03f_bddl_provenance_audit.json",
    "reconstruction":
        "outputs/day38/03g_reconstruction_assets_audit.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_evidence(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def fingerprint(relative):
    return sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


section("DAY 38 BLOCK 4A — INTEGRATED EVIDENCE AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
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
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite previous evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

evidence = {
    name: read_evidence(relative)
    for name, relative in SOURCES.items()
}

print("PASS: Block 3 closing commit verified")
print("PASS: GitHub synchronized")
print("PASS: exact untracked artifact scope")
print("PASS: seven existing evidence records loaded")


section("1. VERIFY ALL THREE CLOSED RESEARCH BLOCKS")

expected_statuses = {
    "block1":
        "DAY38_BLOCK1_SOURCE_METADATA_REVIEW_PASSED",
    "block2":
        "DAY38_BLOCK2_CONTROLLER_SEMANTICS_REVIEW_PASSED",
    "block3":
        "DAY38_BLOCK3_PREREQUISITES_REVIEW_PASSED",
    "action_boundary":
        "ACTION_BOUNDARY_DIAGNOSTIC_COMPLETED",
    "observation_parity":
        "LOCAL_OBSERVATION_CONSTRUCTION_PARITY_PASSED",
    "bddl":
        "BDDL_PROVENANCE_STATIC_AUDIT_COMPLETED",
    "reconstruction":
        "RECONSTRUCTION_ASSET_DESCRIPTORS_AUDITED",
}

for name, expected in expected_statuses.items():
    require(
        evidence[name]["status"] == expected,
        "Unexpected status for " + name,
    )
    print("PASS:", name)

block1 = evidence["block1"]
block2 = evidence["block2"]
block3 = evidence["block3"]

require(
    block2["baseline_commit"] == "e506194",
    "Unexpected Block 2 baseline",
)

require(
    block3["baseline_commit"] == "31f7b7d",
    "Unexpected Block 3 baseline",
)

print("PASS: Block 1 action contract closed")
print("PASS: Block 2 controller semantics closed")
print("PASS: Block 3 reproducibility audit closed")


section("2. VALIDATE ROBOT ACTION-COMPATIBILITY EVIDENCE")

action = block2["verified"]

require(
    action["recorded_robot"] == "Panda",
    "Robot metadata changed",
)

require(
    action["recorded_controller"] == "OSC_POSE",
    "Controller metadata changed",
)

require(
    action["recorded_control_delta"] is True,
    "Unexpected control mode",
)

require(
    action["recorded_input_limits"] == [-1, 1],
    "Unexpected control bounds",
)

require(
    action["action_limit_violations_by_dimension"]
    == [0, 0, 0, 0, 0, 0, 22],
    "Unexpected action-boundary results",
)

require(
    action["first_selected_gripper_command"] < -1,
    "First selected action boundary issue not confirmed",
)

require(
    action["hypothetical_gripper_signs_preserved"]
    is True,
    "Gripper clipping sign analysis changed",
)

require(
    action["nominal_internal_substeps"] == 25,
    "Unexpected nominal substep count",
)

require(
    block2["limitations"][
        "runtime_controller_compatibility_verified"
    ] is False,
    "Runtime compatibility improperly promoted",
)

require(
    block2["limitations"][
        "runtime_action_adapter_authorized"
    ] is False,
    "Runtime action adapter improperly authorized",
)

print("PASS: Panda OSC_POSE contract")
print("PASS: arm controller scaling verified offline")
print("PASS: Panda gripper sign semantics verified offline")
print("PASS: 22 gripper-channel boundary violations")
print(
    "First selected gripper prediction:",
    action["first_selected_gripper_command"],
)
print("PASS: nominal internal control ratio = 25")
print("LIMITATION: actual integrated controller unverified")


section("3. VALIDATE OBSERVATION AND BDDL EVIDENCE")

observation = block3["verified"]

require(
    observation["local_observation_construction"]
    is True,
    "Observation construction not verified",
)

require(
    observation["camera_mapping"] == {
        "observation.images.image": "agentview_rgb",
        "observation.images.image2": "eye_in_hand_rgb",
    },
    "Camera mappings changed",
)

require(
    observation["state_order"] == [
        "ee_states[0:6]",
        "gripper_states[0:2]",
    ],
    "State-order contract changed",
)

require(
    observation["source_bound_tensor_parity"]
    is True,
    "Source-bound tensor parity not verified",
)

require(
    observation["external_image_resize"] == [256, 256],
    "Unexpected external image shape",
)

require(
    observation["external_camera_flip_180_degrees"]
    is True,
    "Camera orientation contract changed",
)

require(
    observation["model_internal_resize_target"]
    == [512, 512],
    "Model image-resize target changed",
)

require(
    observation["recorded_initial_state_descriptor_shape"]
    == [92],
    "Recorded initial-state descriptor changed",
)

require(
    observation["bddl_reference_discrepancy"]
    is True,
    "BDDL discrepancy lost",
)

require(
    observation["exact_alternate_bddl_found"]
    is False,
    "Alternate BDDL availability changed",
)

for name in (
    "original_training_image_provenance",
    "canonical_tokenizer_identity",
    "exact_bddl_task_equivalence",
    "exact_environment_reconstruction",
    "live_initial_state_restoration",
    "live_controller_compatibility",
    "model_to_controller_calibration",
    "non_oracle_reasoning_generator",
    "global_policy_input_enforcement",
    "global_adapter_enforcement",
):
    require(
        block3["unverified"][name] is True,
        "Unverified prerequisite unexpectedly promoted: "
        + name,
    )

print("PASS: local camera mapping and tensor preparation")
print("PASS: eight-dimensional state ordering")
print("PASS: external 256x256 and internal 512x512 pathway")
print("PASS: recorded initialization attribute descriptor")
print("PASS: BDDL discrepancy preserved")
print("LIMITATION: exact environment reconstruction unverified")


section("4. EVALUATE SCIENTIFIC GATES")

for name in ("block2", "block3"):
    record = evidence[name]

    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name,
    )

    require(
        record["training_readiness"] is False,
        "Training prematurely authorized: " + name,
    )

    require(
        record["adapter_conditioning_authorized"]
        is False,
        "Adapter conditioning prematurely authorized: "
        + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate unexpectedly promoted",
        )

require(
    block3["rollout_authorized"] is False,
    "Rollout unexpectedly authorized",
)

require(
    block3["action_adapter_authorized"] is False,
    "Action adapter unexpectedly authorized",
)

require(
    block3["simulator_actions_executed"] is False,
    "Simulator action unexpectedly executed",
)

require(
    block3["libero_task_success_evaluated"] is False,
    "Task success incorrectly claimed",
)

print("G5: UNVERIFIED")
print("G6: UNVERIFIED")
print("G7: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("LIBERO rollout authorization: DENIED")
print("Runtime adapter authorization: DENIED")


section("5. CONSTRUCT EVIDENCE-BASED NEXT-STAGE REGISTER")

next_stage = [
    {
        "priority": 1,
        "topic": "BDDL and initialization provenance",
        "current_status": "UNVERIFIED",
        "required_evidence":
            "Establish the provenance and relationship of "
            "the recorded BDDL references; investigate "
            "recorded model_file and init_state without "
            "assuming equivalence.",
        "source": SOURCES["reconstruction"],
        "rollout_authorized": False,
    },
    {
        "priority": 2,
        "topic": "Environment dependency compatibility",
        "current_status": "UNVERIFIED",
        "required_evidence":
            "Determine a reproducible isolated environment "
            "configuration and its dependency constraints "
            "before any simulator execution.",
        "source": SOURCES["block3"],
        "rollout_authorized": False,
    },
    {
        "priority": 3,
        "topic": "Camera and state runtime continuity",
        "current_status": "LOCAL_FIXTURE_VERIFIED_ONLY",
        "required_evidence":
            "Verify that a future live environment exposes "
            "the same camera identities, orientation, "
            "state semantics and timing as the local "
            "recorded-observation bridge.",
        "source": SOURCES["observation_parity"],
        "rollout_authorized": False,
    },
    {
        "priority": 4,
        "topic": "Model-to-controller action calibration",
        "current_status": "UNVERIFIED",
        "required_evidence":
            "Define and validate controller-input handling "
            "for out-of-bounds gripper values and verify "
            "action semantics before runtime use.",
        "source": SOURCES["action_boundary"],
        "rollout_authorized": False,
    },
    {
        "priority": 5,
        "topic": "Checkpoint provenance and language inputs",
        "current_status": "UNVERIFIED",
        "required_evidence":
            "Investigate tokenizer identity, original "
            "training-data conventions and instruction "
            "authentication without introducing oracles.",
        "source": SOURCES["block3"],
        "rollout_authorized": False,
    },
    {
        "priority": 6,
        "topic": "Causal reasoning-action research gates",
        "current_status": "G5_G6_G7_UNVERIFIED",
        "required_evidence":
            "Establish non-oracle reasoning, enforcement "
            "and adapter evidence before any training "
            "readiness promotion.",
        "source": SOURCES["block3"],
        "rollout_authorized": False,
    },
]

for item in next_stage:
    print(
        f"P{item['priority']}: "
        f"{item['topic']} — {item['current_status']}"
    )

print(
    "\nDECISION: continue offline evidence gathering; "
    "do not authorize rollout or training."
)


section("6. SAVE INTEGRATED SCIENTIFIC EVIDENCE")

record = {
    "research_day": 38,
    "block": 4,
    "substep": "integrated_evidence_and_readiness_audit",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "INTEGRATED_EVIDENCE_AND_DECISION_AUDIT_COMPLETED",
    "blocks_closed": [1, 2, 3],
    "source_records": SOURCES,
    "source_evidence_sha256": {
        name: fingerprint(path)
        for name, path in SOURCES.items()
    },
    "verified": {
        "recorded_action_contract": True,
        "offline_controller_scaling": True,
        "offline_gripper_sign_semantics": True,
        "saved_action_boundary_violations": True,
        "local_camera_mapping": True,
        "local_state_composition": True,
        "synthetic_image_preprocessing_parity": True,
        "recorded_reconstruction_asset_descriptors": True,
        "bddl_reference_discrepancy_documented": True,
    },
    "first_selected_gripper_command":
        action["first_selected_gripper_command"],
    "action_boundary_violations":
        action["action_limit_violations_by_dimension"],
    "next_stage_prerequisites": next_stage,
    "decision": {
        "continue_offline_reproducibility_work": True,
        "integrated_runtime_compatibility_verified": False,
        "exact_environment_reconstruction_verified": False,
        "controller_calibration_verified": False,
        "runtime_action_adapter_authorized": False,
        "live_rollout_authorized": False,
        "libero_task_success_evaluated": False,
        "adapter_conditioning_authorized": False,
        "training_readiness": False,
    },
    "expert_action_values_read": False,
    "observation_values_read": False,
    "initial_state_values_read": False,
    "model_xml_content_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "adapter_conditioning_authorized": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected repository modifications after audit",
)

print("PASS: integrated evidence saved")
print("PASS: previous research artifacts unchanged")
print("PASS: no dataset values or expert actions read")
print("PASS: no model inference or simulator execution")
print("PASS: no optimizer or training")
print("PASS: runtime action adapter remains unauthorized")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 4A INTEGRATED AUDIT COMPLETE")
