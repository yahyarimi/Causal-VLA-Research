"""Day 38 Block 3B — observation and image preprocessing trace.

Inspect existing code, checkpoint manifests, and HDF5 schemas.
No observation pixel values, expert actions, model weights,
simulator execution, adapter activation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
CHECKPOINT = THESIS / "checkpoints/smolvla_libero"
LEROBOT = (
    THESIS / "third_party/lerobot/src/lerobot"
)
LIBERO = THESIS / "third_party/LIBERO"

BASELINE = "31f7b7d"

SCRIPT = (
    "experiments/day38/"
    "03b_trace_observation_mapping.py"
)

OUTPUT = (
    "outputs/day38/"
    "03b_observation_mapping_trace.json"
)

PREVIOUS = {
    "experiments/day38/03_audit_rollout_prerequisites.py",
    "outputs/day38/03_rollout_prerequisites_audit.json",
}

SOURCE_FILES = {
    "day36_initial_real_observation":
        ROOT / "experiments/day36/"
        "03b_probe_unconditioned_inference.py",

    "day37_saved_processor_inference":
        ROOT / "experiments/day37/"
        "03b_run_normalized_inference.py",

    "day37_preprocessor_parity":
        ROOT / "experiments/day37/"
        "02f_verify_restored_processor_parity.py",

    "day37_inference_preflight":
        ROOT / "experiments/day37/"
        "03_preflight_normalized_inference.py",

    "smolvla_model":
        LEROBOT / "policies/smolvla/"
        "modeling_smolvla.py",

    "smolvla_configuration":
        LEROBOT / "policies/smolvla/"
        "configuration_smolvla.py",

    "libero_dataset_creation":
        LIBERO / "scripts/create_dataset.py",
}

MARKERS = (
    "agentview_rgb",
    "eye_in_hand_rgb",
    "agentview",
    "eye_in_hand",
    "observation.images.image",
    "observation.images.image2",
    "ee_states",
    "ee_pos",
    "ee_ori",
    "gripper_states",
    "observation.state",
    "resize",
    "interpolate",
    "pil.image",
    "fromarray",
    "permute",
    "transpose",
    "torch.cat",
    "np.concatenate",
    "normalize",
    "preprocessor(",
    "prepare_images",
    "prepare_state",
    "image_processor",
    "pixel_values",
)

TARGET_METHODS = {
    "prepare_images",
    "prepare_state",
    "preprocess",
    "forward",
    "resize_with_padding",
    "resize_image",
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


def tree_status():
    return set(
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def load_json(path):
    require(
        path.is_file(),
        "Missing evidence: " + str(path),
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def inspect_source(path):
    if not path.is_file():
        return {
            "available": False,
            "path": str(path),
        }

    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = content.splitlines()
    tree = ast.parse(content, filename=str(path))

    matches = []

    for index, line in enumerate(lines):
        if any(
            marker in line.lower()
            for marker in MARKERS
        ):
            start = max(0, index - 2)
            end = min(len(lines), index + 4)

            matches.append({
                "line": index + 1,
                "excerpt": "\n".join(
                    f"{i + 1}: {lines[i]}"
                    for i in range(start, end)
                ),
            })

    methods = []

    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue

        if node.name.lower() not in TARGET_METHODS:
            continue

        methods.append({
            "name": node.name,
            "start_line": node.lineno,
            "end_line": node.end_lineno,
            "excerpt": "\n".join(
                f"{i + 1}: {lines[i]}"
                for i in range(
                    node.lineno - 1,
                    min(node.end_lineno, node.lineno + 70),
                )
            ),
        })

    return {
        "available": True,
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "matching_line_count": len(matches),
        "matches": matches[:65],
        "target_methods": methods[:16],
    }


section("DAY 38 BLOCK 3B — OBSERVATION MAPPING TRACE")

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

expected_before = {
    "?? " + name
    for name in PREVIOUS | {SCRIPT}
}

require(
    tree_status() == expected_before,
    "Unexpected repository modifications: "
    + repr(sorted(tree_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite prior evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = load_json(
    ROOT /
    "outputs/day38/03_rollout_prerequisites_audit.json"
)

require(
    previous["status"]
    == "ROLLOUT_PREREQUISITES_STATIC_AUDIT_COMPLETED",
    "Block 3 Step 1 evidence incomplete",
)

require(
    previous["baseline_commit"] == BASELINE,
    "Unexpected research baseline",
)

require(
    previous["expert_action_values_read"] is False
    and previous["observation_values_read"] is False,
    "Previous audit unexpectedly accessed dataset values",
)

require(
    previous["optimizer_steps"] == 0
    and previous["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Block 2 Git baseline verified")
print("PASS: Block 3 Step 1 evidence verified")
print("PASS: exact untracked scope verified")
print("PASS: scientific restrictions maintained")


section("1. VERIFY RECORDED OBSERVATION SCHEMAS")

observation_record = previous[
    "recorded_hdf5_observations"
]

require(
    observation_record["episode"] == "demo_0",
    "Unexpected episode",
)

require(
    observation_record["timestep"] == 19,
    "Unexpected timestep",
)

schemas = observation_record["dataset_schemas"]

expected_schemas = {
    "agentview_rgb": [98, 128, 128, 3],
    "eye_in_hand_rgb": [98, 128, 128, 3],
    "ee_states": [98, 6],
    "gripper_states": [98, 2],
    "ee_pos": [98, 3],
    "ee_ori": [98, 3],
    "joint_states": [98, 7],
}

for name, shape in expected_schemas.items():
    require(
        name in schemas
        and schemas[name]["shape"] == shape,
        "Unexpected observation schema: " + name,
    )

hdf5_path = Path(
    observation_record["hdf5_path"]
)

require(
    hdf5_path.is_file(),
    "Original HDF5 file missing",
)

with h5py.File(hdf5_path, "r") as handle:
    group = handle["data/demo_0/obs"]

    for name, shape in expected_schemas.items():
        require(
            list(group[name].shape) == shape,
            "HDF5 schema changed: " + name,
        )

print("PASS: exact original demonstration verified")
print("PASS: seven recorded observation schemas")
print("PASS: both camera datasets are 128x128 RGB")
print("PASS: no image pixels or expert actions accessed")


section("2. INSPECT SAVED POLICY INPUT CONFIGURATION")

config = load_json(CHECKPOINT / "config.json")
pre = load_json(
    CHECKPOINT / "policy_preprocessor.json"
)

require(
    config["chunk_size"] == 50
    and config["n_action_steps"] == 1,
    "Unexpected checkpoint action configuration",
)

inputs = config["input_features"]

visual = {
    name: feature["shape"]
    for name, feature in inputs.items()
    if feature.get("type") == "VISUAL"
}

require(
    set(visual) == {
        "observation.images.image",
        "observation.images.image2",
    },
    "Unexpected camera feature names",
)

require(
    all(
        shape == [3, 256, 256]
        for shape in visual.values()
    ),
    "Unexpected model camera feature shapes",
)

require(
    inputs["observation.state"]["shape"] == [8],
    "Unexpected model state dimension",
)

print("Model visual inputs:", visual)
print("Model state shape:", [8])
print(
    "resize_imgs_with_padding:",
    config.get("resize_imgs_with_padding"),
)
print(
    "empty_cameras:",
    config.get("empty_cameras"),
)
print(
    "Checkpoint preprocessor step count:",
    len(pre.get("steps", [])),
)

for index, step in enumerate(pre.get("steps", [])):
    if isinstance(step, dict):
        print(
            "Step", index,
            "keys:", sorted(step.keys()),
            "type:",
            step.get("type", step.get("name")),
        )
    else:
        print(
            "Step", index,
            "structure:", type(step).__name__,
        )

print(
    "NOTE: policy feature names alone do not "
    "prove the camera-to-feature assignment."
)


section("3. TRACE EXISTING INFERENCE INPUT CONSTRUCTION")

source_evidence = {}

for label, path in SOURCE_FILES.items():
    result = inspect_source(path)
    source_evidence[label] = result

    print("\nSOURCE:", label)
    print("Available:", result["available"])
    print("Path:", path)

    if not result["available"]:
        continue

    print(
        "Relevant source references:",
        result["matching_line_count"],
    )

    for item in result["matches"][:14]:
        print("---")
        print(item["excerpt"][:650])

    if label == "smolvla_model":
        for method in result["target_methods"]:
            if method["name"] in {
                "prepare_images", "prepare_state"
            }:
                print(
                    "\nMODEL METHOD:",
                    method["name"],
                )
                print(method["excerpt"][:8000])

require(
    source_evidence[
        "day37_saved_processor_inference"
    ]["available"],
    "Day 37 genuine inference script unavailable",
)

require(
    source_evidence["smolvla_model"]["available"],
    "SmolVLA model source unavailable",
)

print("PASS: recorded-observation inference source inspected")
print("PASS: SmolVLA image preparation source inspected")


section("4. TRACE DATASET CAMERA AND STATE REFERENCES")

dataset = source_evidence[
    "libero_dataset_creation"
]

require(
    dataset["available"],
    "LIBERO dataset-generation source unavailable",
)

print(
    "Dataset creation source matches:",
    dataset["matching_line_count"],
)

for item in dataset["matches"][:24]:
    print("---")
    print(item["excerpt"][:700])

print(
    "NOTE: dataset-generation source describes recorded "
    "fields but does not independently prove model mapping."
)


section("5. IDENTIFY REMAINING VALIDATION QUESTIONS")

print("Recorded camera shapes: VERIFIED")
print("Checkpoint input feature shapes: VERIFIED")
print("Recorded state component shapes: VERIFIED")
print("Day 37 inference source: INSPECTED")
print("Camera-to-model feature ordering: UNDER REVIEW")
print("128-to-256 image transformation: UNDER REVIEW")
print("State composition and ordering: UNDER REVIEW")
print("Checkpoint preprocessing manifests: PRESENT")
print("Image transformation provenance: UNVERIFIED")
print("Original training data conventions: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("BDD L/runtime reconstruction: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("Simulator rollout: NOT PERFORMED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED TRACE EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "camera_mapping_resize_state_source_trace",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "OBSERVATION_MAPPING_SOURCE_TRACE_COMPLETED",
    "previous_prerequisites_verified": True,
    "recorded_dataset_schemas": expected_schemas,
    "checkpoint_visual_features": visual,
    "checkpoint_state_shape": [8],
    "checkpoint_resize_imgs_with_padding":
        config.get("resize_imgs_with_padding"),
    "checkpoint_empty_cameras":
        config.get("empty_cameras"),
    "checkpoint_preprocessor_steps":
        pre.get("steps", []),
    "source_inspections": source_evidence,
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": "demo_0",
    "recorded_timestep": 19,
    "camera_to_policy_mapping_verified": False,
    "image_resize_provenance_verified": False,
    "state_composition_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "live_rollout_authorized": False,
    "action_adapter_authorized": False,
    "observation_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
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
    "x", encoding="utf-8"
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    tree_status()
    == expected_before | {"?? " + OUTPUT},
    "Unexpected repository changes after trace",
)

print("PASS: Block 3B source evidence saved")
print("PASS: original HDF5 unchanged")
print("PASS: no observation pixels or expert actions read")
print("PASS: no package installations")
print("PASS: no model loading or inference")
print("PASS: no simulator imports or actions")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 3B OBSERVATION TRACE COMPLETE")
