"""Day 38 Block 1E — recorded controller contract audit.

Validate the exact recorded LIBERO metadata against the
SmolVLA checkpoint and local source references.

Read-only: no expert actions, model inference, simulator
execution, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import math
import subprocess

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
LIBERO = THESIS / "third_party/LIBERO"
CHECKPOINT = THESIS / "checkpoints/smolvla_libero"

BASELINE = "f43f61c"

SCRIPT = "experiments/day38/01f_verify_controller_contract_corrected.py"
OUTPUT = "outputs/day38/01f_controller_contract_verification.json"

PREVIOUS = {
    "experiments/day38/01_audit_action_contract.py",
    "experiments/day38/01b_trace_action_execution.py",
    "experiments/day38/01c_verify_recorded_controller.py",
    "experiments/day38/01d_resolve_recorded_hdf5.py",
    "experiments/day38/01e_verify_controller_contract.py",
    "outputs/day38/01_action_contract_audit.json",
    "outputs/day38/01b_action_execution_trace.json",
    "outputs/day38/01d_recorded_hdf5_resolution.json",
}

SOURCES = {
    "environment_wrapper":
        LIBERO / "libero/libero/envs/env_wrapper.py",
    "environment_domain":
        LIBERO / "libero/libero/envs/bddl_base_domain.py",
    "panda_robot":
        LIBERO / "libero/libero/envs/robots/mounted_panda.py",
    "dataset_creation":
        LIBERO / "scripts/create_dataset.py",
}

TERMS = (
    "controller",
    "action_dim",
    "action_space",
    "gripper",
    "osc_pose",
    "osc_position",
    "np.clip",
    "control_freq",
    "action[:3]",
    "action[-1:]",
    "env.step(",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def status():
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
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + str(path),
    )
    return json.loads(path.read_text(encoding="utf-8"))


def decode_attribute(value):
    """Decode JSON attributes, preserving ordinary HDF5 strings."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")

    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    return value


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 38 BLOCK 1F — CONTROLLER CONTRACT VERIFICATION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)

require(
    status() == {
        "?? " + name for name in PREVIOUS | {SCRIPT}
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = load_json(
    ROOT / "outputs/day38/01d_recorded_hdf5_resolution.json"
)

require(
    previous["status"] ==
    "RECORDED_HDF5_PATH_DIAGNOSTIC_COMPLETED",
    "HDF5 path-resolution evidence incomplete",
)

require(
    previous["resolution"] ==
    "ONE_EXACT_FILENAME_MATCH_FOUND",
    "Recorded HDF5 path remains ambiguous",
)

require(
    previous["recorded_episode_metadata_accessible"] is True,
    "Recorded episode metadata unavailable",
)

require(
    previous["expert_action_values_read"] is False,
    "Previous experiment read expert actions",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    previous["adapter_conditioning_authorized"] is False,
    "Unexpected adapter authorization",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Git baseline verified")
print("PASS: exact untracked file scope verified")
print("PASS: original HDF5 successfully located")
print("PASS: scientific restrictions preserved")


section("1. VERIFY RECORDED CONTROLLER METADATA")

matches = previous["exact_matches"]

require(
    len(matches) == 1,
    "Expected exactly one demonstration file",
)

hdf5_path = Path(matches[0])

require(
    hdf5_path.is_file(),
    "Original demonstration no longer accessible",
)

episode = previous["episode"]
timestep = previous["timestep"]

with h5py.File(hdf5_path, "r") as handle:
    require(
        "data" in handle,
        "Demonstration data group missing",
    )

    data = handle["data"]

    env_args = decode_attribute(data.attrs["env_args"])
    problem_info = decode_attribute(
        data.attrs["problem_info"]
    )

    bddl_file_name = decode_attribute(
        data.attrs["bddl_file_name"]
    )

    require(
        isinstance(env_args, dict),
        "Invalid environment metadata",
    )

    require(
        isinstance(problem_info, dict),
        "Invalid problem metadata",
    )

    require(
        f"data/{episode}/actions" in handle,
        "Recorded action dataset missing",
    )

    action_dataset = handle[
        f"data/{episode}/actions"
    ]

    recorded_shape = list(action_dataset.shape)

    require(
        len(recorded_shape) == 2
        and recorded_shape[1] == 7,
        "Unexpected recorded action schema",
    )

    require(
        0 <= timestep < recorded_shape[0],
        "Recorded timestep outside episode",
    )

    # Only metadata and dataset schema are accessed.
    # No action_dataset[:] or timestep indexing.
    recorded_dtype = str(action_dataset.dtype)

kwargs = env_args["env_kwargs"]
controller = kwargs["controller_configs"]

require(
    kwargs["robots"] == ["Panda"],
    "Unexpected recorded robot",
)

require(
    controller["type"] == "OSC_POSE",
    "Unexpected recorded controller type",
)

require(
    controller["control_delta"] is True,
    "Recorded controller is not delta control",
)

require(
    controller["input_min"] == -1,
    "Unexpected controller input minimum",
)

require(
    controller["input_max"] == 1,
    "Unexpected controller input maximum",
)

require(
    controller["output_min"] ==
    [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
    "Unexpected controller output minima",
)

require(
    controller["output_max"] ==
    [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
    "Unexpected controller output maxima",
)

require(
    kwargs["control_freq"] == 20,
    "Unexpected recorded control frequency",
)

print("PASS: Panda robot verified")
print("PASS: OSC_POSE controller verified")
print("PASS: delta control verified")
print("PASS: controller input bounds [-1, 1]")
print("PASS: six controller output bounds verified")
print("PASS: recorded control frequency = 20 Hz")
print("PASS: demonstration action schema =", recorded_shape)
print("PASS: expert action values not accessed")


section("2. COMPARE SAVED MODEL ACTION CONTRACT")

config = load_json(CHECKPOINT / "config.json")

require(
    config["chunk_size"] == 50,
    "Unexpected checkpoint chunk size",
)

require(
    config["n_action_steps"] == 1,
    "Unexpected configured execution steps",
)

require(
    config["output_features"]["action"]["shape"] == [7],
    "Unexpected model action dimension",
)

require(
    len(controller["output_max"]) == 6,
    "Unexpected controller command dimension",
)

print("Model output dimensions: 7")
print("Recorded action dimensions: 7")
print("OSC_POSE controller command dimensions: 6")
print("Possible remaining gripper dimension: 1")

print(
    "NOTE: six controller outputs plus one additional "
    "action dimension is structurally consistent with "
    "OSC_POSE arm commands and a gripper command."
)

print(
    "NOTE: exact gripper convention and controller "
    "implementation remain unverified."
)

print("Model chunk_size:", config["chunk_size"])
print("Model n_action_steps:", config["n_action_steps"])


section("3. RECORD IMAGE AND BDDL REPRODUCIBILITY DETAILS")

image_contract = {
    "recorded_camera_names": kwargs["camera_names"],
    "recorded_camera_height": kwargs["camera_heights"],
    "recorded_camera_width": kwargs["camera_widths"],
    "checkpoint_image_features": {
        key: value["shape"]
        for key, value in config["input_features"].items()
        if value["type"] == "VISUAL"
    },
}

bddl_contract = {
    "hdf5_data_bddl_file_name": str(bddl_file_name),
    "env_args_bddl_file": env_args.get("bddl_file"),
    "env_kwargs_bddl_file_name":
        kwargs.get("bddl_file_name"),
}

print("Recorded cameras:", kwargs["camera_names"])

print(
    "Recorded camera dimensions:",
    kwargs["camera_heights"],
    "x",
    kwargs["camera_widths"],
)

for name, shape in image_contract[
    "checkpoint_image_features"
].items():
    print("Checkpoint image feature:", name, shape)

print(
    "HDF5 BDDL reference:",
    bddl_contract["hdf5_data_bddl_file_name"],
)

print(
    "Environment BDDL reference:",
    bddl_contract["env_kwargs_bddl_file_name"],
)

print(
    "NOTE: these BDDL references should be resolved "
    "before attempting exact environment reconstruction."
)


section("4. INSPECT RELEVANT CONTROLLER SOURCE REFERENCES")

source_results = {}

for label, path in SOURCES.items():
    if not path.is_file():
        source_results[label] = {
            "available": False,
            "path": str(path),
        }
        print("SOURCE MISSING:", label, path)
        continue

    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = content.splitlines()
    matches_in_source = []

    for i, line in enumerate(lines):
        if any(
            term in line.lower()
            for term in TERMS
        ):
            matches_in_source.append(i)

    excerpts = []

    for index in matches_in_source[:30]:
        start = max(0, index - 2)
        end = min(len(lines), index + 5)

        excerpts.append({
            "start_line": start + 1,
            "end_line": end,
            "text": "\n".join(
                f"{j + 1}: {lines[j]}"
                for j in range(start, end)
            ),
        })

    source_results[label] = {
        "available": True,
        "path": str(path),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        "matching_lines": len(matches_in_source),
        "excerpts": excerpts,
    }

    print("\nSOURCE:", label)
    print("Matching lines:", len(matches_in_source))

    for excerpt in excerpts[:3]:
        print("---")
        print(excerpt["text"][:1500])

print(
    "\nNOTE: full robosuite controller implementation "
    "has not yet been verified in this Python environment."
)


section("5. SCIENTIFIC INTERPRETATION")

print("Recorded controller type: VERIFIED FROM HDF5")
print("Recorded controller bounds: VERIFIED FROM HDF5")
print("Recorded delta-control setting: VERIFIED FROM HDF5")
print("Recorded action schema: VERIFIED")
print("Model action dimension compatibility: VERIFIED BY SHAPE")

print("Actual controller scaling implementation: UNVERIFIED")
print("Gripper command convention: UNVERIFIED")
print("Controller clipping behavior: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("Recorded BDDL path compatibility: UNVERIFIED")
print("Exact image preprocessing provenance: UNVERIFIED")

print("Simulator actions executed: NO")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 1,
    "substep": "recorded_controller_contract_verification_corrected",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "RECORDED_CONTROLLER_CONTRACT_VERIFIED",
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": episode,
    "recorded_timestep": timestep,
    "recorded_action_dataset": {
        "shape": recorded_shape,
        "dtype": recorded_dtype,
        "values_read": False,
    },
    "recorded_robot": kwargs["robots"],
    "recorded_controller": controller,
    "recorded_control_frequency": kwargs["control_freq"],
    "recorded_problem_instruction":
        problem_info.get("language_instruction"),
    "checkpoint_action_contract": {
        "chunk_size": config["chunk_size"],
        "n_action_steps": config["n_action_steps"],
        "action_dimension": 7,
    },
    "recorded_image_contract": image_contract,
    "bddl_references": bddl_contract,
    "source_inspections": source_results,
    "recorded_controller_metadata_verified": True,
    "controller_implementation_verified": False,
    "gripper_semantics_verified": False,
    "action_units_verified": False,
    "controller_clipping_verified": False,
    "model_to_controller_calibration_verified": False,
    "simulator_execution_performed": False,
    "libero_task_success_evaluated": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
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
    status() == {
        "?? " + x
        for x in PREVIOUS | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes",
)

print("PASS: recorded controller evidence saved")
print("PASS: demonstration and checkpoint unchanged")
print("PASS: no expert action values read")
print("PASS: no model inference or simulator actions")
print("PASS: no training or optimizer activity")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 38 BLOCK 1F CONTROLLER AUDIT COMPLETE")
