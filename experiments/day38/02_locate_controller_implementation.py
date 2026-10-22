"""Day 38 Block 2 — find robosuite controller implementation.

Read-only discovery of local controller and gripper source,
dependency information, and recorded BDDL references.

Does not import robosuite, load model weights, access expert
actions, run inference, execute simulation, or train.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import importlib.util
import json
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()
LIBERO = THESIS / "third_party/LIBERO"

BASELINE = "e506194"

SCRIPT = "experiments/day38/02_locate_controller_implementation.py"
OUTPUT = "outputs/day38/02_controller_implementation_discovery.json"

MARKERS = (
    "class operationalspacecontroller",
    "class operationalspace",
    "class osc_pose",
    "class pandagripper",
    "def format_action",
    "def scale_action",
    "def control_limits",
    "input_min",
    "input_max",
    "output_min",
    "output_max",
    "control_delta",
    "np.clip",
    "torch.clamp",
    "gripper_action",
    "action_limits",
)

LOCAL_REFERENCES = {
    "libero_wrapper":
        LIBERO / "libero/libero/envs/env_wrapper.py",
    "libero_domain":
        LIBERO / "libero/libero/envs/bddl_base_domain.py",
    "panda_definition":
        LIBERO / "libero/libero/envs/robots/mounted_panda.py",
    "dataset_creation":
        LIBERO / "scripts/create_dataset.py",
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


def git_status():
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def inspect_source(path, limit=22):
    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = content.splitlines()

    found = [
        index
        for index, line in enumerate(lines)
        if any(
            marker in line.lower()
            for marker in MARKERS
        )
    ]

    excerpts = []

    for index in found[:limit]:
        start = max(0, index - 3)
        end = min(len(lines), index + 8)

        excerpts.append({
            "line": index + 1,
            "text": "\n".join(
                f"{i + 1}: {lines[i]}"
                for i in range(start, end)
            ),
        })

    return {
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "matching_line_count": len(found),
        "matching_line_numbers": [
            i + 1 for i in found[:100]
        ],
        "excerpts": excerpts,
    }


section("DAY 38 BLOCK 2 — CONTROLLER IMPLEMENTATION DISCOVERY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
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
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(git_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 2 evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = json.loads(
    (
        ROOT /
        "outputs/day38/01g_action_contract_closure.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "DAY38_BLOCK1_SOURCE_METADATA_REVIEW_PASSED",
    "Block 1 closure not verified",
)

require(
    previous["verified"]["smolvla_chunk_size"] == 50,
    "Unexpected action chunk size",
)

require(
    previous["verified"]["smolvla_n_action_steps"] == 1,
    "Unexpected policy execution configuration",
)

require(
    previous["verified"]["recorded_controller"] == "OSC_POSE",
    "Unexpected recorded controller",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    previous["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Block 1 commit verified")
print("PASS: GitHub synchronized")
print("PASS: clean research baseline")
print("PASS: recorded OSC_POSE configuration verified")
print("PASS: scientific restrictions preserved")


section("1. CHECK ACTIVE PYTHON ENVIRONMENT")

environment = {
    "python_executable": sys.executable,
    "python_version": sys.version.split()[0],
    "conda_prefix": None,
    "module_spec": None,
}

import os

environment["conda_prefix"] = os.environ.get("CONDA_PREFIX")

try:
    spec = importlib.util.find_spec("robosuite")
except Exception as exc:
    spec = None
    environment["module_spec_error"] = str(exc)[:500]

if spec is None:
    print("robosuite importable: NO")
else:
    environment["module_spec"] = {
        "origin": str(spec.origin),
        "locations": [
            str(item)
            for item in (spec.submodule_search_locations or [])
        ],
    }
    print("robosuite importable: YES")
    print("Module location:", environment["module_spec"])

print("Python executable:", sys.executable)
print("Conda prefix:", environment["conda_prefix"])

print(
    "NOTE: module discovery does not import or "
    "initialize robosuite."
)


section("2. DISCOVER LOCAL ROBOSUITE SOURCE DIRECTORIES")

candidate_paths = [
    THESIS / "third_party/robosuite",
    THESIS / "third_party/robosuite/robosuite",
    THESIS / "robosuite",
    HOME / "robosuite",
    HOME / "projects/robosuite",
    HOME / "workspace/robosuite",
    HOME / "src/robosuite",
    ROOT / "third_party/robosuite",
]

conda_roots = [
    HOME / "miniconda3",
    HOME / "anaconda3",
    HOME / "miniforge3",
    Path("/opt/conda"),
]

for base in conda_roots:
    if not base.is_dir():
        continue

    candidate_paths.extend(
        base.glob("lib/python*/site-packages/robosuite")
    )

    candidate_paths.extend(
        base.glob(
            "envs/*/lib/python*/site-packages/robosuite"
        )
    )

if spec is not None:
    candidate_paths.extend(
        Path(item)
        for item in (spec.submodule_search_locations or [])
    )

candidates = sorted({
    path.resolve()
    for path in candidate_paths
    if path.is_dir()
}, key=str)

print("Robosuite directory candidates:", len(candidates))

for path in candidates:
    print("FOUND:", path)

if not candidates:
    print(
        "LIMITATION: robosuite source not found "
        "in the inspected local installations."
    )


section("3. INSPECT CONTROLLER AND GRIPPER SOURCE")

inspections = []

relative_targets = (
    "controllers/osc.py",
    "controllers/base_controller.py",
    "controllers/parts/arm/osc.py",
    "controllers/parts/controller.py",
    "controllers/parts/gripper/gripper.py",
    "models/grippers/panda_gripper.py",
    "models/grippers/gripper_model.py",
    "utils/input_utils.py",
)

for base in candidates:
    # Accommodate either a package directory or a repository
    # whose inner package is named "robosuite".
    packages = [base]

    if (base / "robosuite").is_dir():
        packages.append(base / "robosuite")

    for package in packages:
        targets = [
            package / relative
            for relative in relative_targets
            if (package / relative).is_file()
        ]

        # Handle version-specific gripper/controller file names
        # without traversing unrelated dataset directories.
        for subtree in (
            package / "controllers",
            package / "models/grippers",
        ):
            if subtree.is_dir():
                targets.extend(
                    path
                    for path in subtree.rglob("*.py")
                    if path.is_file()
                    and path.stat().st_size < 250000
                    and any(
                        name in path.name.lower()
                        for name in (
                            "osc", "controller",
                            "panda", "gripper",
                        )
                    )
                )

        for path in sorted(set(targets), key=str)[:30]:
            info = inspect_source(path)

            inspections.append(info)

            print("\nSOURCE:", path)
            print(
                "Matching lines:",
                info["matching_line_count"],
            )

            for excerpt in info["excerpts"][:3]:
                print("---")
                print(excerpt["text"][:1200])

print(
    "\nController/gripper source files inspected:",
    len(inspections),
)


section("4. INSPECT LIBERO CONTROLLER REFERENCES")

libero_inspections = {}

for label, path in LOCAL_REFERENCES.items():
    if not path.is_file():
        print("SOURCE MISSING:", label, path)
        continue

    info = inspect_source(path)
    libero_inspections[label] = info

    print("\nSOURCE:", label)
    print("Path:", path)
    print("Matching lines:", info["matching_line_count"])

    for excerpt in info["excerpts"][:3]:
        print("---")
        print(excerpt["text"][:1000])

require(
    "libero_wrapper" in libero_inspections,
    "LIBERO environment wrapper missing",
)

print("PASS: local LIBERO controller references inspected")


section("5. CHECK RECORDED BDDL PATH CANDIDATES")

controller_evidence = json.loads(
    (
        ROOT /
        "outputs/day38/01f_controller_contract_verification.json"
    ).read_text(encoding="utf-8")
)

references = controller_evidence["bddl_references"]

bddl_root = (
    LIBERO / "libero/libero/bddl_files/libero_spatial"
)

bddl_checks = {}

for name, value in references.items():
    if not isinstance(value, str) or not value.endswith(".bddl"):
        continue

    target = Path(value).name

    paths = [
        LIBERO / value,
        LIBERO / "libero" / value,
        bddl_root / target,
    ]

    found = sorted({
        str(path.resolve())
        for path in paths
        if path.is_file()
    })

    bddl_checks[name] = {
        "recorded_reference": value,
        "basename": target,
        "candidate_matches": found,
        "path_resolved": bool(found),
    }

    print("\nReference:", name)
    print("Recorded:", value)
    print("Matching local paths:", found)

print(
    "\nNOTE: matching a BDDL filename does not "
    "establish identical environment initialization."
)


section("6. RECORD SCIENTIFIC LIMITATIONS")

controller_source_found = any(
    "/controllers/" in item["path"]
    and item["matching_line_count"] > 0
    for item in inspections
)

gripper_source_found = any(
    "gripper" in item["path"].lower()
    and item["matching_line_count"] > 0
    for item in inspections
)

print(
    "Local controller implementation candidate:",
    "FOUND" if controller_source_found else "NOT FOUND",
)

print(
    "Local gripper implementation candidate:",
    "FOUND" if gripper_source_found else "NOT FOUND",
)

print("Recorded controller metadata: VERIFIED")
print("Actual OSC_POSE scaling formula: NOT YET VERIFIED")
print("Actual clipping implementation: NOT YET VERIFIED")
print("Panda gripper polarity: NOT YET VERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("Action execution: NOT PERFORMED")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE BLOCK 2 SOURCE-DISCOVERY EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 2,
    "substep": "controller_and_gripper_source_discovery",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "CONTROLLER_SOURCE_DISCOVERY_COMPLETED",
    "block1_closure_verified": True,
    "active_python_environment": environment,
    "candidate_robosuite_paths": [
        str(path) for path in candidates
    ],
    "controller_source_inspections": inspections,
    "libero_source_inspections": libero_inspections,
    "bddl_path_checks": bddl_checks,
    "controller_source_candidate_found": controller_source_found,
    "gripper_source_candidate_found": gripper_source_found,
    "osc_pose_scaling_formula_verified": False,
    "controller_clipping_verified": False,
    "gripper_polarity_verified": False,
    "model_to_controller_calibration_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "simulator_actions_executed": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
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
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected research repository changes",
)

print("PASS: Block 2 discovery evidence saved")
print("PASS: no package installations")
print("PASS: no checkpoint weights loaded")
print("PASS: no expert action values read")
print("PASS: no simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 2 — SOURCE DISCOVERY COMPLETE")
