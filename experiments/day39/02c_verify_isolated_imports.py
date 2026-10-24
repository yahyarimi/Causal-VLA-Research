"""Day 39 Block 2C — isolated runtime import verification.

Test selected installed libraries in their own interpreters.
No checkpoint loading, MuJoCo model creation, environment
reset, simulation steps, actions, adapters or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f8e800c"

SCRIPT = "experiments/day39/02c_verify_isolated_imports.py"
OUTPUT = "outputs/day39/02c_isolated_import_results.json"

EXISTING = {
    "experiments/day39/02_audit_environment_compatibility.py",
    "outputs/day39/02_environment_compatibility_audit.json",
    "experiments/day39/02b_check_dependency_requirements.py",
    "outputs/day39/02b_dependency_requirements.json",
}

PROBES = {
    "smolvla_local": [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("lerobot", "lerobot"),
    ],
    "causal_vla": [
        ("numpy", "numpy"),
        ("mujoco", "mujoco"),
        ("robosuite", "robosuite"),
    ],
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        git(
            "status", "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


section("DAY 39 BLOCK 2C — ISOLATED IMPORT AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected research baseline",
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
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

inventory = load(
    "outputs/day39/02_environment_compatibility_audit.json"
)
requirements = load(
    "outputs/day39/02b_dependency_requirements.json"
)

require(
    inventory["status"]
    == "ENVIRONMENT_DEPENDENCY_METADATA_AUDIT_COMPLETED",
    "Block 2A incomplete",
)
require(
    requirements["status"]
    == "DECLARED_DEPENDENCY_REQUIREMENTS_AUDITED",
    "Block 2B incomplete",
)

for record in (inventory, requirements):
    require(
        record["baseline_commit"] == BASELINE,
        "Prior evidence baseline mismatch",
    )
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer activity",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Unexpected adapter authorization",
    )
    require(
        all(
            record["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Day 39 Block 1 commit verified")
print("PASS: Blocks 2A and 2B evidence verified")
print("PASS: exact artifact scope verified")
print("PASS: scientific restrictions preserved")


section("1. PREPARE IMPORT-ONLY CHILD PROCESS")

# Every check runs in a NEW isolated Python process.
# No simulator construction, checkpoint loading, or CUDA calls.
PROBE_CODE = r'''
import contextlib
import importlib
import importlib.metadata
import io
import json
import sys
import traceback

module_name = sys.argv[1]
distribution_name = sys.argv[2]

captured_stdout = io.StringIO()
captured_stderr = io.StringIO()

result = {
    "module": module_name,
    "distribution": distribution_name,
    "status": "NOT_ATTEMPTED",
    "import_succeeded": False,
    "module_version": None,
    "distribution_version": None,
    "module_file": None,
    "exception_type": None,
    "exception_message": None,
    "traceback_tail": None,
    "captured_stdout_tail": None,
    "captured_stderr_tail": None,
    "checkpoint_loaded": False,
    "simulator_environment_created": False,
    "simulator_steps_executed": 0,
}

try:
    result["distribution_version"] = (
        importlib.metadata.version(distribution_name)
    )

    with contextlib.redirect_stdout(captured_stdout):
        with contextlib.redirect_stderr(captured_stderr):
            module = importlib.import_module(module_name)

    result["status"] = "IMPORT_SUCCESS"
    result["import_succeeded"] = True
    result["module_version"] = str(
        getattr(module, "__version__", "")
    ) or None
    result["module_file"] = str(
        getattr(module, "__file__", "")
    ) or None

except BaseException as exc:
    result["status"] = "IMPORT_FAILURE"
    result["exception_type"] = type(exc).__name__
    result["exception_message"] = str(exc)[:1000]
    result["traceback_tail"] = traceback.format_exc()[-1500:]

result["captured_stdout_tail"] = (
    captured_stdout.getvalue()[-1000:]
)
result["captured_stderr_tail"] = (
    captured_stderr.getvalue()[-1000:]
)

print("__PROBE_RESULT__=" + json.dumps(result))
'''

print("PASS: per-package subprocess isolation configured")
print("PASS: subprocesses will not load checkpoints")
print("PASS: no simulator creation or stepping requested")


section("2. TEST ACTUAL IMPORTABILITY")

results = {}
total_success = 0
total_failure = 0

for env_name, modules in PROBES.items():
    interpreter = Path(
        inventory["environments"][env_name]["interpreter"]
    )

    require(
        interpreter.is_file(),
        "Missing interpreter: " + str(interpreter),
    )

    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["HF_HUB_OFFLINE"] = "1"
    child_env["TRANSFORMERS_OFFLINE"] = "1"
    child_env["TOKENIZERS_PARALLELISM"] = "false"

    results[env_name] = {}

    print("\nENVIRONMENT:", env_name, flush=True)

    for module_name, distribution_name in modules:
        print(
            "Checking:", module_name,
            flush=True,
        )

        try:
            process = subprocess.run(
                [
                    str(interpreter),
                    "-I",
                    "-B",
                    "-c",
                    PROBE_CODE,
                    module_name,
                    distribution_name,
                ],
                cwd=ROOT,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=70,
                check=False,
            )

        except subprocess.TimeoutExpired:
            result = {
                "status": "TIMEOUT",
                "import_succeeded": False,
                "exception_type": "TimeoutExpired",
                "exception_message":
                    "Import exceeded 70 seconds",
            }

        else:
            marked_lines = [
                line.split(
                    "__PROBE_RESULT__=", 1
                )[1]
                for line in process.stdout.splitlines()
                if line.startswith("__PROBE_RESULT__=")
            ]

            if process.returncode == 0 and len(marked_lines) == 1:
                result = json.loads(marked_lines[0])

                if result["import_succeeded"]:
                    expected_version = inventory[
                        "environments"
                    ][env_name]["distribution_versions"][
                        distribution_name
                    ]

                    require(
                        result["distribution_version"]
                        == expected_version,
                        "Distribution version changed: "
                        + module_name,
                    )

            else:
                result = {
                    "status": "PROCESS_FAILURE",
                    "import_succeeded": False,
                    "return_code": process.returncode,
                    "stdout_tail": process.stdout[-1000:],
                    "stderr_tail": process.stderr[-1500:],
                }

        results[env_name][module_name] = result

        print(" ", result["status"])

        if result["import_succeeded"]:
            total_success += 1

            print(
                "  Distribution:",
                result.get("distribution_version"),
            )
            print(
                "  Module:",
                result.get("module_version"),
            )

        else:
            total_failure += 1
            print(
                "  Diagnostic:",
                result.get("exception_type")
                or result.get("return_code"),
            )
            print(
                " ",
                result.get("exception_message")
                or result.get("stderr_tail", "")[-400:],
            )

print("\nImports successful:", total_success)
print("Imports failed or timed out:", total_failure)


section("3. ASSESS LIMITED IMPORT COMPATIBILITY")

model_imports_passed = all(
    results["smolvla_local"][name]["import_succeeded"]
    for name in ("torch", "transformers", "lerobot")
)

sim_imports_passed = all(
    results["causal_vla"][name]["import_succeeded"]
    for name in ("numpy", "mujoco", "robosuite")
)

print("SmolVLA core imports passed:", model_imports_passed)
print("Simulation core imports passed:", sim_imports_passed)

print("Pretrained SmolVLA checkpoint loaded: NO")
print("Original MuJoCo model loaded: NO")
print("LIBERO environment constructed: NO")
print("Cross-process communication tested: NO")
print("Runtime camera/controller integration: UNVERIFIED")
print("Recorded state restoration: UNVERIFIED")
print("BDDL equivalence: UNVERIFIED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

if total_failure:
    decision = "INVESTIGATE_ISOLATED_IMPORT_FAILURES"
else:
    decision = "PROCEED_TO_OFFLINE_TWO_PROCESS_PROTOCOL_PREFLIGHT"

print("Next-stage decision:", decision)


section("4. SAVE STRUCTURED EVIDENCE")

record = {
    "research_day": 39,
    "block": 2,
    "substep": "isolated_import_smoke_tests",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "ISOLATED_RUNTIME_IMPORT_AUDIT_COMPLETED",
    "previous_metadata_audits_verified": True,
    "import_results": results,
    "successful_imports": total_success,
    "failed_or_timed_out_imports": total_failure,
    "model_core_imports_passed": model_imports_passed,
    "simulation_core_imports_passed": sim_imports_passed,
    "next_stage_decision": decision,
    "import_probes_used_separate_processes": True,
    "cuda_devices_hidden_from_probes": True,
    "package_installs_performed": False,
    "original_dataset_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_model_loaded": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "cross_environment_integration_verified": False,
    "serialized_exchange_verified": False,
    "original_environment_reconstruction_verified": False,
    "bddl_task_equivalence_verified": False,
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

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + p
        for p in EXISTING | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after audit",
)

print("PASS: isolated import evidence saved")
print("PASS: no package installations performed")
print("PASS: no checkpoint or simulator model loaded")
print("PASS: no simulator steps or robot actions")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 2C IMPORT AUDIT COMPLETE")
