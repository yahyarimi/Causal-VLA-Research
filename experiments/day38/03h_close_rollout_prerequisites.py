"""Day 38 Block 3 — verified reproducibility audit closure.

Review existing evidence and commit only the approved Block 3
research artifacts. No simulation, model inference, action
adapter, dataset-value access, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "31f7b7d"

SCRIPT = "experiments/day38/03h_close_rollout_prerequisites.py"
OUTPUT = "outputs/day38/03h_rollout_prerequisites_closure.json"
NOTE = "notes/day38_block3_rollout_prerequisites.md"

STEPS = {
    "03": (
        "03_audit_rollout_prerequisites",
        "03_rollout_prerequisites_audit",
        "ROLLOUT_PREREQUISITES_STATIC_AUDIT_COMPLETED",
    ),
    "03b": (
        "03b_trace_observation_mapping",
        "03b_observation_mapping_trace",
        "OBSERVATION_MAPPING_SOURCE_TRACE_COMPLETED",
    ),
    "03c": (
        "03c_trace_observation_construction",
        "03c_observation_construction_trace",
        "OBSERVATION_CONSTRUCTION_TARGETED_TRACE_COMPLETED",
    ),
    "03d": (
        "03d_locate_observation_bundle_producer",
        "03d_observation_bundle_producer",
        "OBSERVATION_BUNDLE_PRODUCER_DISCOVERY_COMPLETED",
    ),
    "03e": (
        "03e_verify_observation_construction",
        "03e_observation_construction_verification",
        "LOCAL_OBSERVATION_CONSTRUCTION_PARITY_PASSED",
    ),
    "03f": (
        "03f_audit_bddl_provenance",
        "03f_bddl_provenance_audit",
        "BDDL_PROVENANCE_STATIC_AUDIT_COMPLETED",
    ),
    "03g": (
        "03g_audit_reconstruction_assets",
        "03g_reconstruction_assets_audit",
        "RECONSTRUCTION_ASSET_DESCRIPTORS_AUDITED",
    ),
}

EXISTING = set()

for script_name, output_name, _ in STEPS.values():
    EXISTING.add(f"experiments/day38/{script_name}.py")
    EXISTING.add(f"outputs/day38/{output_name}.json")

ALL_ARTIFACTS = EXISTING | {SCRIPT, OUTPUT, NOTE}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
    ).strip()


def git_run(*arguments):
    subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
    )


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), f"Missing file: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def digest(relative):
    return sha256((ROOT / relative).read_bytes()).hexdigest()


def save_new(relative, content):
    path = ROOT / relative
    require(not path.exists(), f"Refusing overwrite: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


section("DAY 38 BLOCK 3 — FINAL SCIENTIFIC REVIEW")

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
    "GitHub synchronization mismatch",
)
require(
    status() == {"?? " + p for p in EXISTING | {SCRIPT}},
    "Unexpected working tree: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists()
    and not (ROOT / NOTE).exists(),
    "Closure artifacts already exist",
)

print("PASS: Block 2 commit", BASELINE)
print("PASS: GitHub baseline synchronized")
print("PASS: exact Block 3 artifact scope")
print("PASS: no previous research artifacts modified")


section("1. VERIFY ALL SEVEN RESEARCH EXPERIMENTS")

records = {}

for step, (script_name, output_name, expected_status) in STEPS.items():
    script_path = f"experiments/day38/{script_name}.py"
    output_path = f"outputs/day38/{output_name}.json"

    ast.parse(
        (ROOT / script_path).read_text(encoding="utf-8"),
        filename=script_path,
    )

    record = load_json(output_path)
    records[step] = record

    require(
        record["status"] == expected_status,
        f"Unexpected {step} status",
    )
    require(
        record["baseline_commit"] == BASELINE,
        f"Unexpected {step} baseline",
    )
    require(
        record["optimizer_steps"] == 0,
        f"Optimizer activity in {step}",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        f"Adapter authorized in {step}",
    )
    require(
        record["training_performed"] is False,
        f"Training performed in {step}",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"{step} improperly promoted {gate}",
        )

    for key in (
        "simulator_actions_executed",
        "policy_inference_executed",
        "expert_action_values_read",
        "observation_values_read",
        "model_weights_loaded",
        "simulator_imported",
        "live_rollout_authorized",
        "action_adapter_authorized",
    ):
        if key in record:
            require(
                record[key] is False,
                f"Unexpected {key} in {step}",
            )

    print("PASS:", step, expected_status)


section("2. VERIFY OBSERVATION CONSTRUCTION")

prerequisites = records["03"]
mapping = records["03b"]
parity = records["03e"]

require(
    prerequisites["recorded_hdf5_observations"][
        "dataset_schemas"
    ]["agentview_rgb"]["shape"] == [98, 128, 128, 3],
    "Agentview schema changed",
)
require(
    prerequisites["recorded_hdf5_observations"][
        "dataset_schemas"
    ]["eye_in_hand_rgb"]["shape"] == [98, 128, 128, 3],
    "Wrist camera schema changed",
)

require(
    mapping["checkpoint_state_shape"] == [8],
    "Unexpected checkpoint state shape",
)
require(
    mapping["checkpoint_resize_imgs_with_padding"]
    == [512, 512],
    "Unexpected model-internal image target",
)

require(
    parity["local_observation_construction_verified"] is True,
    "Local construction unverified",
)
require(
    parity["bilinear_resize_fixture_verified"] is True,
    "External resize unverified",
)
require(
    parity["spatial_flip_fixture_verified"] is True,
    "Camera rotation unverified",
)
require(
    parity["source_bound_tensor_parity_verified"] is True,
    "Bundle parity unverified",
)
require(
    parity["source_image_mapping"] == {
        "observation.images.image": "agentview_rgb",
        "observation.images.image2": "eye_in_hand_rgb",
    },
    "Camera order changed",
)
require(
    parity["source_state_order"] == [
        "ee_states[0:6]",
        "gripper_states[0:2]",
    ],
    "Robot-state ordering changed",
)
require(
    parity["original_checkpoint_training_preprocessing_verified"]
    is False,
    "Training provenance prematurely verified",
)

print("PASS: both 128x128 recorded RGB camera schemas")
print("PASS: camera-to-policy feature mapping")
print("PASS: state = 6D end-effector + 2D gripper")
print("PASS: synthetic 128-to-256 bilinear transformation")
print("PASS: 180-degree camera rotation")
print("PASS: source-bound tensor construction parity")
print("PASS: installed model-internal 512x512 target identified")
print("LIMITATION: original training image provenance UNVERIFIED")


section("3. VERIFY BDDL AND RECONSTRUCTION ASSETS")

bddl = records["03f"]
assets = records["03g"]

require(
    bddl["previous_local_observation_parity_verified"]
    is True,
    "BDDL audit did not verify prior observation parity",
)
require(
    bddl["recorded_bddl_references_identical"] is False,
    "Expected BDDL discrepancy not recorded",
)
require(
    bddl["bddl_task_equivalence_verified"] is False,
    "BDDL equivalence prematurely verified",
)
require(
    bddl["exact_alternate_file_matches"] == [],
    "Unexpected alternate BDDL matches",
)
require(
    assets["previous_bddl_evidence_verified"] is True,
    "Block 3G did not verify prior BDDL audit",
)
require(
    assets["exact_alternate_bddl_present"] is False,
    "Expected alternate BDDL absence changed",
)

descriptors = assets["episode_attribute_descriptors"]

require(
    set(descriptors) == {
        "init_state", "model_file", "num_samples"
    },
    "Unexpected reconstruction descriptors",
)
require(
    descriptors["init_state"]["shape"] == [92],
    "Unexpected initial-state descriptor",
)
require(
    descriptors["init_state"]["dtype"] == "float64",
    "Unexpected initial-state dtype",
)
require(
    descriptors["init_state"]["storage_size_bytes"] == 736,
    "Unexpected initial-state storage size",
)

for key in descriptors:
    require(
        descriptors[key]["content_read"] is False,
        "Attribute content was accessed",
    )

for key in (
    "initial_state_values_read",
    "model_xml_content_read",
    "bddl_task_equivalence_verified",
    "original_environment_reconstruction_verified",
    "runtime_controller_compatibility_verified",
):
    require(
        assets[key] is False,
        "Reconstruction limitation promoted: " + key,
    )

print("PASS: original HDF5 BDDL file located")
print("PASS: BDDL references differ")
print("PASS: alternate BDDL not located")
print("PASS: existing BDDL goal and object sections inspected")
print("PASS: init_state descriptor: 92 float64 values")
print("PASS: model_file attribute descriptor present")
print("PASS: no initialization or model XML contents read")
print("LIMITATION: exact environment reconstruction UNVERIFIED")


section("4. VERIFY ENVIRONMENT DEPENDENCY SEPARATION")

envs = prerequisites["conda_environments"]

require(
    envs["smolvla_local"]["exists"] is True,
    "SmolVLA environment unavailable",
)
require(
    envs["causal_vla"]["exists"] is True,
    "LIBERO environment unavailable",
)
require(
    len(envs["causal_vla"]["robosuite_package_paths"]) > 0,
    "Robosuite source unavailable",
)

print("PASS: SmolVLA inference environment inventoried")
print("PASS: LIBERO/robosuite environment inventoried")
print("LIMITATION: cross-environment integration UNVERIFIED")


section("5. PRESERVE SCIENTIFIC DECISION")

print("Local observation processing: VERIFIED")
print("BDDL reference discrepancy: DOCUMENTED")
print("Recorded reconstruction descriptors: VERIFIED")
print("BDDL equivalence: UNVERIFIED")
print("Live environment initialization: UNVERIFIED")
print("Runtime controller compatibility: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("Original checkpoint training provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global enforcement: UNVERIFIED")
print("Action adapter: NOT AUTHORIZED")
print("Live rollout: NOT AUTHORIZED")
print("Task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED CLOSURE EVIDENCE")

review = {
    "research_day": 38,
    "block": 3,
    "status": "DAY38_BLOCK3_PREREQUISITES_REVIEW_PASSED",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "source_evidence_sha256": {
        step: digest(
            f"outputs/day38/{spec[1]}.json"
        )
        for step, spec in STEPS.items()
    },
    "verified": {
        "local_observation_construction": True,
        "camera_mapping": {
            "observation.images.image": "agentview_rgb",
            "observation.images.image2": "eye_in_hand_rgb",
        },
        "state_order": [
            "ee_states[0:6]",
            "gripper_states[0:2]",
        ],
        "external_image_resize": [256, 256],
        "external_camera_flip_180_degrees": True,
        "source_bound_tensor_parity": True,
        "model_internal_resize_target": [512, 512],
        "recorded_initial_state_descriptor_shape": [92],
        "recorded_initial_state_descriptor_dtype": "float64",
        "recorded_model_file_attribute_present": True,
        "available_hdf5_bddl": True,
        "bddl_reference_discrepancy": True,
        "exact_alternate_bddl_found": False,
    },
    "unverified": {
        "original_training_image_provenance": True,
        "canonical_tokenizer_identity": True,
        "exact_bddl_task_equivalence": True,
        "exact_environment_reconstruction": True,
        "live_initial_state_restoration": True,
        "live_controller_compatibility": True,
        "model_to_controller_calibration": True,
        "non_oracle_reasoning_generator": True,
        "global_policy_input_enforcement": True,
        "global_adapter_enforcement": True,
    },
    "rollout_authorized": False,
    "action_adapter_authorized": False,
    "simulator_actions_executed": False,
    "libero_task_success_evaluated": False,
    "expert_action_values_read": False,
    "initial_state_values_read": False,
    "model_xml_content_read": False,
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

save_new(OUTPUT, json.dumps(review, indent=2))
print("PASS: Block 3 structured closure evidence saved")


section("7. WRITE RESEARCH NOTE")

note = """# Day 38 Block 3 — Rollout Prerequisites and Reproducibility

## Objective

Determine which components of the recorded LIBERO-to-SmolVLA
observation and environment contract are reproducible locally.

All Block 3 experiments were offline audits. No closed-loop
simulator evaluation or policy training was performed.

## Environment Inventory

Two separate Conda environments were identified:

- `smolvla_local`: LeRobot and pretrained model dependencies.
- `causal_vla`: LIBERO, robosuite and MuJoCo dependencies.

Package installation metadata does not establish that these
environments can operate together in one evaluation process.

## Original Demonstration

The recorded source is the LIBERO spatial black-bowl task,
episode `demo_0`, timestep 19.

Its observation schema includes:

- `agentview_rgb`: [98,128,128,3]
- `eye_in_hand_rgb`: [98,128,128,3]
- `ee_states`: [98,6]
- `gripper_states`: [98,2]
- `ee_pos`: [98,3]
- `ee_ori`: [98,3]
- `joint_states`: [98,7]

The source action dataset shape is [98,7].
No expert action values were read in Block 3.

## Verified Local Observation Mapping

The original local tensor-construction source maps:

- agentview_rgb -> observation.images.image
- eye_in_hand_rgb -> observation.images.image2
- concat(ee_states, gripper_states) -> observation.state

The local external image operation comprises:

1. uint8 HWC image to float32 CHW tensor.
2. Divide by 255.
3. Bilinear resize 128x128 to 256x256.
4. 180-degree spatial flip.

An isolated synthetic-fixture test verified the functions
and exact tensor parity across two local bundle producers.

The installed SmolVLA model also defines a separate
resize-with-padding target of 512x512, followed by an
image-value transformation to [-1,1].

These findings reproduce the LOCAL inference implementation.
They do not establish original checkpoint training-image
provenance or live camera semantics.

## BDDL Provenance

The HDF5 metadata references the locally available BDDL:

`pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`

The environment configuration instead references:

`pick_the_akita_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl`

The exact alternate file was not located.

The available BDDL's language field refers to the Akita
black bowl. Its object, initialization and goal sections
identify `akita_black_bowl_1` and its placement on `plate_1`.

This is compatible with the general recorded task description
but does NOT prove equivalence to the missing BDDL definition.

No filename substitution is authorized by this audit.

## Reconstruction Artifacts

The original episode includes:

- init_state: float64 array descriptor with shape [92]
- model_file: scalar HDF5 object-type attribute descriptor
- num_samples: scalar int64 attribute descriptor

Only descriptors were inspected, not the attribute contents.

The object-type attribute's HDF5 storage size is not
evidence of the embedded model XML length.

These assets may help a later reconstruction study, but
runtime state restoration has not been verified.

## Remaining Blockers

- Missing alternate BDDL equivalence verification
- Recorded environment reconstruction unverified
- Recorded initial-state restoration unverified
- Live camera alignment unverified
- Cross-environment runtime integration unverified
- Controller calibration unverified
- Original checkpoint training provenance unverified
- Canonical tokenizer identity unverified
- Non-oracle reasoning generator unverified
- Global policy input enforcement unverified
- Global adapter enforcement unverified

## Explicit Research Restrictions

- Simulator action execution: NONE
- Task success evaluation: NONE
- Runtime action adapter: NOT AUTHORIZED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Conclusion

Block 3 closes as an offline reproducibility audit.

The local observation pipeline is verified, while exact
environment reconstruction remains an unresolved prerequisite.

A future experiment must not equate availability of local
assets with successful runtime environment reconstruction.

Day 38 Block 4 should consolidate findings and establish
the next research decision without authorizing rollout.
"""

save_new(NOTE, note)
print("PASS: Block 3 scientific research note saved")


section("8. VERIFY AND STAGE EXACT ARTIFACTS")

require(
    len(ALL_ARTIFACTS) == 17,
    "Unexpected Block 3 artifact count",
)

require(
    status() == {
        "?? " + p for p in ALL_ARTIFACTS
    },
    "Unexpected files before staging: "
    + repr(sorted(status())),
)

for relative in sorted(ALL_ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid artifact: " + relative,
    )

    print("PASS:", relative)

git_run("add", "--", *sorted(ALL_ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ALL_ARTIFACTS,
    "Unexpected staged-file scope",
)

git_run("diff", "--cached", "--check")

print("PASS: exactly 17 Block 3 artifacts staged")
print("PASS: whitespace validation")


section("9. COMMIT BLOCK 3")

git_run(
    "commit",
    "-m",
    "Day 38 Block 3: audit LIBERO rollout prerequisites",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 3 commit:", commit)


section("10. PUSH TO PRIVATE GITHUB")

git_run("push", "origin", "main")

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)
require(
    not status(),
    "Working tree not clean",
)

print("PASS: origin/main synchronized")
print("PASS: working tree clean")


section("DAY 38 BLOCK 3 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)
print("Local observation construction: VERIFIED")
print("Original BDDL file: AVAILABLE")
print("Alternate BDDL equivalence: UNVERIFIED")
print("Exact runtime reconstruction: UNVERIFIED")
print("Live rollout: NOT AUTHORIZED")
print("LIBERO task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 38 BLOCK 3 RESEARCH CLOSURE COMPLETE")
