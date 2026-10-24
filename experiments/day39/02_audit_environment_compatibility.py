"""Day 39 Block 2A — static dependency compatibility inventory.

Read Python interpreter and installed-distribution metadata
from the two existing environments. Inspect local source files.

No application-package imports, package installs, simulator
execution, checkpoint loading, model inference or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
BASELINE = "f8e800c"

SCRIPT = (
    "experiments/day39/"
    "02_audit_environment_compatibility.py"
)

OUTPUT = (
    "outputs/day39/"
    "02_environment_compatibility_audit.json"
)

CLOSURE = (
    "outputs/day39/"
    "01f_reconstruction_provenance_closure.json"
)

DISTRIBUTIONS = [
    "torch",
    "torchvision",
    "transformers",
    "lerobot",
    "numpy",
    "scipy",
    "h5py",
    "Pillow",
    "huggingface-hub",
    "accelerate",
    "safetensors",
    "robosuite",
    "mujoco",
    "mujoco-py",
    "gym",
    "gymnasium",
    "imageio",
    "opencv-python",
]

SOURCE_FILES = {
    "lerobot_smolvla":
        THESIS /
        "third_party/lerobot/src/lerobot/"
        "policies/smolvla/modeling_smolvla.py",

    "libero_environment_wrapper":
        THESIS /
        "third_party/LIBERO/libero/libero/"
        "envs/env_wrapper.py",

    "libero_dataset_reconstruction":
        THESIS /
        "third_party/LIBERO/scripts/create_dataset.py",

    "libero_environment_domain":
        THESIS /
        "third_party/LIBERO/libero/libero/"
        "envs/bddl_base_domain.py",
}

API_MARKERS = {
    "lerobot_smolvla": [
        "predict_action_chunk",
        "prepare_images",
        "prepare_state",
    ],
    "libero_environment_wrapper": [
        "reset_from_xml_string",
        "set_state_from_flattened",
        "set_init_state",
    ],
    "libero_dataset_reconstruction": [
        "reset_from_xml_string",
        "set_state_from_flattened",
        "model_file",
        "init_state",
    ],
    "libero_environment_domain": [
        "bddl_file_name",
        "controller_configs",
    ],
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


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


section("DAY 39 BLOCK 2A — DEPENDENCY COMPATIBILITY INVENTORY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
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
    "Unexpected working tree: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = read_json(CLOSURE)

require(
    previous["status"]
    == "DAY39_BLOCK1_RECONSTRUCTION_PROVENANCE_CLOSED",
    "Block 1 not closed",
)

require(
    previous["baseline_commit"] == "c7f4bae",
    "Unexpected prior baseline",
)

require(
    previous["verified"]["initial_state_equals_states_zero"]
    is True,
    "Initialization continuity not verified",
)

require(
    previous["optimizer_steps"] == 0
    and previous["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Day 39 Block 1 closing commit verified")
print("PASS: origin/main synchronized")
print("PASS: exact untracked research artifact scope")
print("PASS: scientific restrictions unchanged")


section("1. DISCOVER EXISTING PYTHON INTERPRETERS")

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run this experiment from the smolvla_local environment",
)

env_parent = Path(sys.prefix).parent

interpreters = {
    "smolvla_local": Path(sys.executable),
    "causal_vla": env_parent / "causal_vla/bin/python",
}

for name, interpreter in interpreters.items():
    require(
        interpreter.is_file(),
        "Missing interpreter: " + str(interpreter),
    )
    print(name + ":", interpreter)

print("PASS: both existing interpreters located")


section("2. QUERY PACKAGE METADATA WITHOUT IMPORTING PACKAGES")

# This child script imports only Python standard-library
# modules. It never imports any target distribution.
probe = r'''
import importlib.metadata as metadata
import json
import platform
import sys

names = json.loads(sys.argv[1])
packages = {}

for name in names:
    try:
        packages[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        packages[name] = None

print(json.dumps({
    "interpreter": sys.executable,
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "python_prefix": sys.prefix,
    "distribution_versions": packages,
    "target_packages_imported": False,
}))
'''

environment_records = {}

for name, interpreter in interpreters.items():

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    completed = subprocess.run(
        [
            str(interpreter),
            "-B",
            "-c",
            probe,
            json.dumps(DISTRIBUTIONS),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    require(
        completed.returncode == 0,
        "Metadata probe failed for "
        + name
        + ": "
        + completed.stderr[:1000],
    )

    record = json.loads(completed.stdout)

    require(
        record["target_packages_imported"] is False,
        "Unexpected target-package import",
    )

    require(
        Path(record["python_prefix"]).name == name,
        "Interpreter executed from unexpected environment",
    )

    environment_records[name] = record

    print("\nENVIRONMENT:", name)
    print("Python:", record["python_version"])
    print("Interpreter:", record["interpreter"])

    for distribution in DISTRIBUTIONS:
        version = record["distribution_versions"][distribution]

        print(
            "  {:18s} {}".format(
                distribution,
                version if version is not None else "NOT INSTALLED",
            )
        )

print("\nPASS: both metadata-only probes completed")
print("PASS: no target packages imported")


section("3. COMPARE CROSS-ENVIRONMENT DEPENDENCIES")

versions_a = environment_records[
    "smolvla_local"
]["distribution_versions"]

versions_b = environment_records[
    "causal_vla"
]["distribution_versions"]

differences = {}
shared = {}
exclusive = {}

for distribution in DISTRIBUTIONS:
    a_version = versions_a[distribution]
    b_version = versions_b[distribution]

    if a_version is not None and b_version is not None:
        if a_version == b_version:
            shared[distribution] = a_version
        else:
            differences[distribution] = {
                "smolvla_local": a_version,
                "causal_vla": b_version,
            }
    elif a_version is not None or b_version is not None:
        exclusive[distribution] = {
            "smolvla_local": a_version,
            "causal_vla": b_version,
        }

print("Matching installed versions:", len(shared))
print("Differing installed versions:", len(differences))
print("Present in only one environment:", len(exclusive))

for distribution, pair in differences.items():
    print(
        f"DIFFERENCE {distribution}: "
        f"{pair['smolvla_local']} versus "
        f"{pair['causal_vla']}"
    )

for distribution, pair in exclusive.items():
    print(
        f"ENVIRONMENT-SPECIFIC {distribution}: "
        f"{pair['smolvla_local']} versus "
        f"{pair['causal_vla']}"
    )

print(
    "\nNOTE: version differences indicate integration "
    "questions, not proven package incompatibility."
)


section("4. VERIFY RELEVANT SOURCE INTERFACES")

source_records = {}

for name, path in SOURCE_FILES.items():

    require(
        path.is_file(),
        "Required source missing: " + str(path),
    )

    raw = path.read_bytes()
    content = raw.decode("utf-8", errors="replace")

    ast.parse(content, filename=str(path))

    lines = content.splitlines()
    markers = {}

    for marker in API_MARKERS[name]:
        markers[marker] = [
            index + 1
            for index, line in enumerate(lines)
            if marker in line
        ]

    source_records[name] = {
        "path": str(path),
        "sha256": sha256(raw).hexdigest(),
        "source_parses": True,
        "marker_lines": markers,
    }

    print("\nSOURCE:", name)
    print("SHA256:", source_records[name]["sha256"])

    for marker, line_numbers in markers.items():
        print(" ", marker, "at lines:", line_numbers[:12])

print("\nPASS: local source files parsed")
print("PASS: relevant interface names inventoried")
print("NOTE: static marker matches do not prove runtime behavior")


section("5. CLASSIFY INTEGRATION READINESS")

print("SmolVLA Python environment: PRESENT")
print("LIBERO Python environment: PRESENT")
print("Distribution version inventory: VERIFIED")
print("Cross-environment version differences: DOCUMENTED")
print("Installed source interfaces: INSPECTED")

print("Runtime imports of target packages: NOT TESTED")
print("Full MuJoCo model loading: NOT TESTED")
print("Original BDDL equivalence: UNVERIFIED")
print("92D state-restoration compatibility: UNVERIFIED")
print("Cross-environment integration: UNVERIFIED")
print("Camera/controller runtime continuity: UNVERIFIED")
print("Action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE BLOCK 2A EVIDENCE")

record = {
    "research_day": 39,
    "block": 2,
    "substep": "static_environment_dependency_inventory",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    "block1_closure_verified": True,
    "environments": environment_records,
    "matching_distribution_versions": shared,
    "differing_distribution_versions": differences,
    "environment_specific_distributions": exclusive,
    "source_interface_records": source_records,
    "readiness": {
        "both_python_interpreters_found": True,
        "package_metadata_inspected": True,
        "source_interfaces_inspected_statically": True,
        "cross_environment_compatibility_verified": False,
        "mujoco_runtime_model_load_verified": False,
        "recorded_state_restoration_verified": False,
        "original_bddl_equivalence_verified": False,
        "runtime_action_adapter_authorized": False,
        "libero_rollout_authorized": False,
        "training_readiness": False,
    },
    "target_packages_imported": False,
    "environment_packages_installed_or_modified": False,
    "dataset_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected repository modifications after audit",
)

print("PASS: Block 2A structured evidence saved")
print("PASS: neither Conda environment modified")
print("PASS: no simulator or pretrained-model imports")
print("PASS: no original dataset values read")
print("PASS: no model inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 2A ENVIRONMENT AUDIT COMPLETE")
