"""Day 38 Block 1 — inspect action-space and execution contracts.

Inspect checkpoint configuration, local SmolVLA source,
saved processors, and available LIBERO/robosuite modules.

This is a read-only source audit. It does not import the
policy, load model weights, run inference, invoke a simulator,
execute actions, create an optimizer or perform training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import importlib.util
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()

CHECKPOINT = THESIS / "checkpoints/smolvla_libero"
LEROBOT = THESIS / "third_party/lerobot/src/lerobot"

BASELINE = "f43f61c"

SCRIPT = "experiments/day38/01_audit_action_contract.py"
OUTPUT = "outputs/day38/01_action_contract_audit.json"

POLICY_FILES = {
    "smolvla_configuration":
        LEROBOT / "policies/smolvla/configuration_smolvla.py",
    "smolvla_model":
        LEROBOT / "policies/smolvla/modeling_smolvla.py",
    "smolvla_processor":
        LEROBOT / "policies/smolvla/processor_smolvla.py",
    "pipeline_converter":
        LEROBOT / "processor/converters.py",
}

SEARCH_TERMS = (
    "def select_action",
    "def predict_action_chunk",
    "def _get_action_chunk",
    "n_action_steps",
    "chunk_size",
    "action_queue",
    "action_dim",
    "action.shape",
    "action_chunk",
    "output_features",
    "unnormaliz",
    "action_scale",
    "action_space",
    "gripper",
    "controller",
    "clip(",
    "np.clip",
    "torch.clamp",
)

CONTROLLER_TERMS = (
    "action_space",
    "action_dim",
    "action_scale",
    "gripper",
    "controller",
    "control_freq",
    "rotation",
    "axis_angle",
    "delta_pos",
    "clip(",
    "np.clip",
    "step(",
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


def git_status():
    return set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def read_json(path):
    require(
        path.is_file() and not path.is_symlink(),
        "Required file missing: " + str(path),
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def source_inspection(path, terms, max_matches=35):
    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    found = [
        i for i, line in enumerate(lines)
        if any(term.lower() in line.lower() for term in terms)
    ]

    windows = []

    for index in found[:max_matches]:
        start = max(0, index - 3)
        end = min(len(lines), index + 7)

        if windows and start <= windows[-1][1]:
            windows[-1][1] = max(
                windows[-1][1], end
            )
        else:
            windows.append([start, end])

    excerpts = []

    for start, end in windows:
        excerpts.append({
            "start_line": start + 1,
            "end_line": end,
            "text": "\n".join(
                f"{i + 1:4d}: {lines[i]}"
                for i in range(start, end)
            )[:3500],
        })

    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "total_lines": len(lines),
        "matching_line_count": len(found),
        "matching_line_numbers": [
            i + 1 for i in found[:80]
        ],
        "excerpts": excerpts,
    }


section("DAY 38 BLOCK 1 — ACTION CONTRACT SOURCE AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 37 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 37 final commit f43f61c verified")
print("PASS: GitHub synchronization verified")
print("PASS: exact experiment-file scope verified")


section("1. VERIFY DAY 37 SCIENTIFIC BASELINE")

previous = read_json(
    ROOT / "outputs/day37/04_final_gate_review.json"
)

require(
    previous["status"]
    == "DAY37_EVIDENCE_REVIEW_PASSED",
    "Day 37 final gate review not passed",
)

require(
    previous["completed_blocks"] == [1, 2, 3, 4],
    "Day 37 blocks not fully closed",
)

require(
    previous["real_checkpoint_normalized_inference_verified"]
    is True,
    "Previous real normalized inference not verified",
)

require(
    previous["raw_action_shape"] == [1, 50, 7],
    "Unexpected previous raw action shape",
)

require(
    previous["postprocessed_action_shape"]
    == [1, 50, 7],
    "Unexpected previous final action shape",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected prior optimizer activity",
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

print("PASS: Day 37 research review verified")
print("PASS: real normalized inference previously completed")
print("PASS: action predictions have shape [1,50,7]")
print("PASS: no training authorization")


section("2. EXTRACT SAVED POLICY ACTION CONFIGURATION")

config_path = CHECKPOINT / "config.json"
config = read_json(config_path)

require(
    isinstance(config, dict),
    "Unexpected checkpoint configuration format",
)

interesting_keys = (
    "type",
    "chunk_size",
    "n_action_steps",
    "max_action_dim",
    "max_state_dim",
    "input_features",
    "output_features",
    "normalization_mapping",
    "action_expert_variant",
    "use_delta_joint_actions",
    "vlm_model_name",
)

selected_config = {
    name: config.get(name)
    for name in interesting_keys
    if name in config
}

print("Checkpoint configuration SHA-256:",
      file_sha256(config_path))

for name, value in selected_config.items():
    print(
        name + ":",
        json.dumps(value, default=str)[:1200],
    )

reported_chunk_size = config.get("chunk_size")
reported_action_steps = config.get("n_action_steps")

if (
    isinstance(reported_chunk_size, int)
    and isinstance(reported_action_steps, int)
):
    print(
        "NOTE: configured chunk size:",
        reported_chunk_size,
    )
    print(
        "NOTE: configured n_action_steps:",
        reported_action_steps,
    )
    print(
        "NOTE: how these are used must be established "
        "from policy execution code."
    )
else:
    print(
        "NOTE: action temporal parameters are not "
        "both direct integer fields in config.json."
    )


section("3. INSPECT SAVED ACTION PROCESSOR MANIFESTS")

processor_configs = {}

for label, filename in (
    ("preprocessor", "policy_preprocessor.json"),
    ("postprocessor", "policy_postprocessor.json"),
):
    path = CHECKPOINT / filename
    manifest = read_json(path)

    processor_configs[label] = {
        "sha256": file_sha256(path),
        "name": manifest.get("name"),
        "steps": [
            {
                "registry_name": step.get("registry_name"),
                "config": step.get("config"),
                "state_file": step.get("state_file"),
            }
            for step in manifest.get("steps", [])
        ],
    }

    print(label.upper())

    for index, step in enumerate(
        processor_configs[label]["steps"]
    ):
        print(
            " ", index,
            step["registry_name"],
            "| state file:",
            step["state_file"],
        )

print(
    "NOTE: statistical unnormalization is distinct "
    "from verified LIBERO controller calibration."
)


section("4. INSPECT INSTALLED SMOLVLA SOURCE")

policy_sources = {}

for label, path in POLICY_FILES.items():
    if not path.is_file():
        print("SOURCE MISSING:", label, path)
        policy_sources[label] = {
            "available": False,
            "path": str(path),
        }
        continue

    info = source_inspection(
        path, SEARCH_TERMS, max_matches=45
    )

    policy_sources[label] = {
        "available": True,
        **info,
    }

    print("\nSOURCE:", label)
    print("Path:", path)
    print(
        "Matching lines:",
        info["matching_line_count"],
    )

    for excerpt in info["excerpts"][:4]:
        print("---")
        print(excerpt["text"][:1500])

require(
    policy_sources["smolvla_model"]["available"],
    "Local SmolVLA implementation unavailable",
)

require(
    policy_sources["smolvla_configuration"]["available"],
    "Local SmolVLA configuration source unavailable",
)

print("PASS: local policy execution source inspected")
print("PASS: local policy configuration source inspected")


section("5. LOCATE LIBERO AND ROBOSUITE SOURCE")

module_locations = {}

for name in ("libero", "robosuite"):
    try:
        spec = importlib.util.find_spec(name)

        if spec is None:
            module_locations[name] = {
                "installed_module_found": False,
                "origin": None,
                "search_locations": [],
            }
        else:
            module_locations[name] = {
                "installed_module_found": True,
                "origin": str(spec.origin),
                "search_locations": [
                    str(x)
                    for x in (
                        spec.submodule_search_locations or []
                    )
                ],
            }
    except Exception as exc:
        module_locations[name] = {
            "installed_module_found": False,
            "inspection_error": str(exc)[:300],
            "search_locations": [],
        }

    print(
        name + ":",
        json.dumps(module_locations[name])[:1000],
    )

candidate_roots = [
    THESIS / "third_party/libero",
    THESIS / "third_party/LIBERO",
    THESIS / "third_party/robosuite",
    THESIS / "LIBERO",
    THESIS / "libero",
    ROOT / "third_party/libero",
    HOME / "LIBERO",
    HOME / "libero",
]

for module in module_locations.values():
    for location in module.get(
        "search_locations", []
    ):
        candidate_roots.append(Path(location))

candidate_roots = list(
    dict.fromkeys(
        path.resolve()
        for path in candidate_roots
        if path.is_dir()
    )
)

print(
    "Local LIBERO/robosuite candidate roots:",
    len(candidate_roots),
)

for path in candidate_roots:
    print("  ", path)


section("6. INSPECT AVAILABLE CONTROLLER SOURCE")

controller_files = []
visited_files = 0

skip_dirs = {
    ".git",
    "__pycache__",
    "data",
    "datasets",
    "checkpoints",
    "assets",
    "videos",
    "images",
    "logs",
    "outputs",
    "site-packages-cache",
}

filename_markers = (
    "controller",
    "control",
    "robot",
    "gripper",
    "environment",
    "bddl_base_domain",
    "libero_env",
)

for base in candidate_roots:
    for current, dirs, files in os.walk(base):
        relative = Path(current).relative_to(base)

        if len(relative.parts) >= 7:
            dirs[:] = []
            continue

        dirs[:] = [
            name for name in dirs
            if name not in skip_dirs
            and not name.startswith(".")
        ]

        for name in files:
            if not name.endswith(".py"):
                continue

            visited_files += 1

            if not any(
                term in name.lower()
                for term in filename_markers
            ):
                continue

            path = Path(current) / name

            try:
                if path.stat().st_size > 500000:
                    continue

                text = path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).lower()

                score = sum(
                    term in text
                    for term in CONTROLLER_TERMS
                )

                if score >= 3:
                    controller_files.append(
                        (score, str(path), path)
                    )

            except (OSError, UnicodeError):
                continue

controller_files.sort(
    key=lambda x: (-x[0], x[1])
)

controller_sources = []

for score, _, path in controller_files[:12]:
    info = source_inspection(
        path,
        CONTROLLER_TERMS,
        max_matches=30,
    )

    controller_sources.append({
        "relevance_marker_count": score,
        **info,
    })

    print("\nCONTROLLER CANDIDATE:", path)
    print("Relevant markers:", score)

    for excerpt in info["excerpts"][:2]:
        print("---")
        print(excerpt["text"][:1200])

print(
    "Python files visited within candidate roots:",
    visited_files,
)
print(
    "Potential controller files found:",
    len(controller_files),
)
print(
    "Potential controller sources inspected:",
    len(controller_sources),
)

if not controller_sources:
    print(
        "LIMITATION: no suitable local controller source "
        "was found in the inspected paths."
    )

print(
    "NOTE: source discovery does not itself establish "
    "which controller handled the recorded LIBERO episode."
)


section("7. RECORD SCIENTIFIC INTERPRETATION")

print("Saved SmolVLA policy config: INSPECTED")
print("Local policy action generation source: INSPECTED")
print("Checkpoint action postprocessor: INSPECTED")
print(
    "LIBERO/robosuite local source:",
    "CANDIDATES FOUND"
    if controller_sources
    else "NOT ESTABLISHED",
)

print("Seven action dimensions: OBSERVED")
print("Seven physical/control meanings: UNVERIFIED")
print("Action units: UNVERIFIED")
print("Controller scaling/clipping: UNVERIFIED")
print("Action chunk execution: UNDER INVESTIGATION")
print("Robot actions executed today: NO")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("8. SAVE STRUCTURED RESEARCH EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 1,
    "substep": "local_action_contract_source_audit",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "ACTION_CONTRACT_SOURCE_AUDIT_COMPLETED",
    "day37_normalized_inference_verified": True,
    "checkpoint_config": {
        "path": str(config_path),
        "sha256": file_sha256(config_path),
        "selected_fields": selected_config,
    },
    "checkpoint_processor_manifests": processor_configs,
    "policy_source_inspections": policy_sources,
    "available_simulator_modules": module_locations,
    "candidate_simulator_roots": [
        str(path) for path in candidate_roots
    ],
    "candidate_controller_files_found":
        len(controller_files),
    "controller_source_inspections":
        controller_sources,
    "policy_prediction_shape": [1, 50, 7],
    "verified_action_control_semantics": False,
    "verified_action_units": False,
    "verified_controller_calibration": False,
    "verified_action_chunk_execution": False,
    "simulator_execution_performed": False,
    "libero_task_success_evaluated": False,
    "action_correctness_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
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

path = ROOT / OUTPUT

with path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected repository modifications after audit",
)

print("PASS: Day 38 Block 1 source evidence saved")
print("PASS: no checkpoint model weights loaded")
print("PASS: no policy inference or simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 1 — INITIAL SOURCE AUDIT COMPLETE")
