"""Day 39 Block 2B — installed dependency requirement audit.

Inspect installed distribution requirements independently in
smolvla_local and causal_vla.

No target-library imports, installs, environment mutations,
simulator execution, model inference, adapters or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f8e800c"

SCRIPT = "experiments/day39/02b_check_dependency_requirements.py"
OUTPUT = "outputs/day39/02b_dependency_requirements.json"

PREVIOUS_SCRIPT = (
    "experiments/day39/02_audit_environment_compatibility.py"
)
PREVIOUS_OUTPUT = (
    "outputs/day39/02_environment_compatibility_audit.json"
)

TARGETS = [
    "lerobot",
    "robosuite",
    "mujoco",
    "torch",
    "torchvision",
    "transformers",
    "numpy",
    "huggingface-hub",
    "h5py",
    "gym",
    "gymnasium",
]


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


section("DAY 39 BLOCK 2B — DEPENDENCY REQUIREMENT AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Unexpected branch",
)
require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)
require(
    status() == {
        "?? " + PREVIOUS_SCRIPT,
        "?? " + PREVIOUS_OUTPUT,
        "?? " + SCRIPT,
    },
    "Unexpected working tree: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = json.loads(
    (ROOT / PREVIOUS_OUTPUT).read_text(encoding="utf-8")
)

require(
    previous["status"]
    == "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    "Block 2A incomplete",
)
require(
    previous["baseline_commit"] == BASELINE,
    "Previous evidence baseline mismatch",
)
require(
    previous["target_packages_imported"] is False,
    "Prior audit unexpectedly imported target packages",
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

print("PASS: baseline and GitHub synchronization")
print("PASS: Block 2A evidence verified")
print("PASS: exact untracked scope")
print("PASS: scientific restrictions preserved")


section("1. PREPARE ISOLATED METADATA PROBES")

# Executes in each environment's own interpreter.
# Only imports stdlib and packaging requirement parser.
probe = r'''
import importlib.metadata as md
import json
import platform
import sys

from packaging.requirements import Requirement
from packaging.markers import default_environment

targets = json.loads(sys.argv[1])
environment = default_environment()
environment["extra"] = ""

results = {}

for package in targets:
    try:
        distribution = md.distribution(package)
    except md.PackageNotFoundError:
        results[package] = {
            "installed": False,
            "version": None,
            "requirements": [],
        }
        continue

    checks = []

    for line in distribution.requires or []:
        item = {
            "declaration": line,
            "applicable": None,
            "dependency": None,
            "installed_version": None,
            "satisfied": None,
            "error": None,
        }

        try:
            requirement = Requirement(line)
            item["dependency"] = requirement.name

            applicable = (
                requirement.marker is None
                or requirement.marker.evaluate(environment)
            )

            item["applicable"] = bool(applicable)

            if applicable:
                try:
                    installed = md.version(requirement.name)
                except md.PackageNotFoundError:
                    installed = None

                item["installed_version"] = installed

                item["satisfied"] = (
                    installed is not None
                    and (
                        not requirement.specifier
                        or requirement.specifier.contains(
                            installed, prereleases=True
                        )
                    )
                )

        except Exception as exc:
            item["error"] = type(exc).__name__ + ": " + str(exc)

        checks.append(item)

    results[package] = {
        "installed": True,
        "version": distribution.version,
        "requires_python": distribution.metadata.get(
            "Requires-Python"
        ),
        "requirements": checks,
    }

forbidden = (
    "torch", "torchvision", "transformers",
    "numpy", "mujoco", "robosuite", "lerobot",
)

target_imported = any(
    name in sys.modules for name in forbidden
)

print(json.dumps({
    "interpreter": sys.executable,
    "python_version": platform.python_version(),
    "packages": results,
    "target_packages_imported": target_imported,
}))
'''

environments = previous["environments"]
records = {}

for env_name in ("smolvla_local", "causal_vla"):
    interpreter = Path(
        environments[env_name]["interpreter"]
    )

    require(
        interpreter.is_file(),
        "Missing existing interpreter: " + env_name,
    )

    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"

    completed = subprocess.run(
        [
            str(interpreter),
            "-I",
            "-B",
            "-c",
            probe,
            json.dumps(TARGETS),
        ],
        cwd=ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )

    require(
        completed.returncode == 0,
        "Dependency probe failed for "
        + env_name
        + ": "
        + completed.stderr[-1500:],
    )

    result = json.loads(completed.stdout)

    require(
        result["target_packages_imported"] is False,
        "Target packages imported in " + env_name,
    )

    require(
        result["python_version"]
        == environments[env_name]["python_version"],
        "Python version changed in " + env_name,
    )

    for package, details in result["packages"].items():
        previous_version = environments[
            env_name
        ]["distribution_versions"].get(package)

        require(
            details["version"] == previous_version,
            "Installed version changed: "
            + env_name + "/" + package,
        )

    records[env_name] = result
    print(
        "PASS:",
        env_name,
        "metadata-only requirement probe",
    )


section("2. CLASSIFY DECLARED CORE REQUIREMENTS")

summaries = {}

for env_name, result in records.items():
    checked = 0
    satisfied = []
    unsatisfied = []
    parse_errors = []
    inactive = 0

    for package, details in result["packages"].items():
        if not details["installed"]:
            continue

        for requirement in details["requirements"]:
            checked += 1

            if requirement["error"] is not None:
                parse_errors.append({
                    "owner": package,
                    **requirement,
                })
            elif requirement["applicable"] is False:
                inactive += 1
            elif requirement["satisfied"] is True:
                satisfied.append({
                    "owner": package,
                    **requirement,
                })
            elif requirement["satisfied"] is False:
                unsatisfied.append({
                    "owner": package,
                    **requirement,
                })

    summaries[env_name] = {
        "declared_requirements_inspected": checked,
        "satisfied_applicable_requirements": len(satisfied),
        "unsatisfied_applicable_requirements": unsatisfied,
        "inactive_marked_requirements": inactive,
        "unparseable_requirements": parse_errors,
    }

    print("\nENVIRONMENT:", env_name)
    print("Declared requirements inspected:", checked)
    print("Satisfied applicable requirements:", len(satisfied))
    print("Inactive marker requirements:", inactive)
    print("Unsatisfied applicable requirements:",
          len(unsatisfied))
    print("Unparseable declarations:", len(parse_errors))

    for item in unsatisfied[:25]:
        print(
            "  UNSATISFIED:",
            item["owner"],
            "requires",
            item["declaration"],
            "| installed:",
            item["installed_version"],
        )

    for item in parse_errors[:5]:
        print(
            "  UNPARSEABLE:",
            item["owner"],
            item["error"],
        )

print(
    "\nNOTE: requirement checks are metadata-level "
    "diagnostics, not proof of successful imports."
)


section("3. CLASSIFY MODEL/SIMULATOR INTEGRATION OPTIONS")

model = records["smolvla_local"]["packages"]
sim = records["causal_vla"]["packages"]

require(
    model["lerobot"]["installed"] is True,
    "LeRobot missing from inference environment",
)
require(
    sim["robosuite"]["installed"] is True
    and sim["mujoco"]["installed"] is True,
    "Simulation dependencies missing",
)

same_process = (
    "NOT_VERIFIED"
)

separate_process = (
    "PROPOSED_NOT_TESTED"
)

print("Current inference interpreter:",
      records["smolvla_local"]["interpreter"])
print("Current simulator interpreter:",
      records["causal_vla"]["interpreter"])
print("Single-interpreter integration:", same_process)
print("Two-process communication:", separate_process)
print("Serialized observation/action protocol: UNDEFINED")
print("Runtime latency and synchronization: UNVERIFIED")
print("Installed environment mutation: NONE")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 2,
    "substep": "declared_dependency_requirement_audit",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "DECLARED_DEPENDENCY_REQUIREMENTS_AUDITED",
    "previous_inventory_verified": True,
    "environments": records,
    "requirement_summaries": summaries,
    "compatibility_assessment": {
        "single_process": same_process,
        "two_process": separate_process,
        "runtime_imports_verified": False,
        "serialized_exchange_verified": False,
        "dependency_metadata_conflicts_resolved": False,
        "integrated_runtime_verified": False,
        "mujoco_model_loading_verified": False,
        "state_restoration_verified": False,
    },
    "target_packages_imported": False,
    "environments_modified": False,
    "original_dataset_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "bddl_task_equivalence_verified": False,
    "original_environment_reconstruction_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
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

output_path = ROOT / OUTPUT

with output_path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + PREVIOUS_SCRIPT,
        "?? " + PREVIOUS_OUTPUT,
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected repository changes after audit",
)

print("PASS: dependency requirement evidence saved")
print("PASS: both environments remain unchanged")
print("PASS: no target libraries imported")
print("PASS: no simulator or model inference executed")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 2B REQUIREMENT AUDIT COMPLETE")
