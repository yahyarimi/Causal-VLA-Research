"""Day 38 Block 1B — trace SmolVLA action selection and LIBERO interfaces.

Read-only inspection of local Python source and prior evidence.
No package installation, simulation, model inference, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
LEROBOT = THESIS / "third_party/lerobot/src/lerobot"
LIBERO = THESIS / "third_party/LIBERO"

SCRIPT = "experiments/day38/01b_trace_action_execution.py"
OUTPUT = "outputs/day38/01b_action_execution_trace.json"

EXPECTED_BEFORE = {
    SCRIPT,
    "experiments/day38/01_audit_action_contract.py",
    "outputs/day38/01_action_contract_audit.json",
}

TARGETS = {
    "policy": (
        LEROBOT / "policies/smolvla/modeling_smolvla.py"
    ),
    "configuration": (
        LEROBOT / "policies/smolvla/configuration_smolvla.py"
    ),
    "libero_domain": (
        LIBERO / "libero/libero/envs/bddl_base_domain.py"
    ),
}

FUNCTION_NAMES = {
    "select_action",
    "predict_action_chunk",
    "_get_action_chunk",
    "reset",
    "__init__",
    "step",
    "_load_controller",
}

SEARCH_MARKERS = (
    "env.step(",
    ".step(action",
    "action_space",
    "action_spec",
    "action_dim",
    "controller_configs",
    "controller_config",
    "control_freq",
    "osc_pose",
    "osc_position",
    "gripper",
    "rotation",
    "axis_angle",
    "np.clip",
    "torch.clamp",
    "action_queue",
    "select_action(",
    "predict_action_chunk(",
    "robosuite",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return {
        line[3:]
        for line in subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        if line.startswith("?? ")
    }


def full_status():
    return subprocess.check_output(
        [
            "git", "status", "--porcelain",
            "--untracked-files=all",
        ],
        cwd=ROOT,
        text=True,
    ).splitlines()


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def code_excerpt(lines, start, end, limit=120):
    start = max(1, start)
    end = min(len(lines), end)
    shown_end = min(end, start + limit - 1)

    result = "\n".join(
        f"{i:4d}: {lines[i - 1]}"
        for i in range(start, shown_end + 1)
    )

    if shown_end < end:
        result += (
            f"\n... omitted {end - shown_end} "
            "additional lines"
        )

    return result


section("DAY 38 BLOCK 1B — ACTION EXECUTION SOURCE TRACE")

require(
    git("rev-parse", "--short", "HEAD") == "f43f61c",
    "Unexpected Day 37 closing commit",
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
    full_status()
    == ["?? " + name for name in sorted(EXPECTED_BEFORE)],
    "Unexpected repository modifications: "
    + repr(full_status()),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite previous evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = json.loads(
    (
        ROOT / "outputs/day38/01_action_contract_audit.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"]
    == "ACTION_CONTRACT_SOURCE_AUDIT_COMPLETED",
    "Initial source audit not completed",
)
require(
    previous["baseline_commit"] == "f43f61c",
    "Unexpected initial audit baseline",
)
require(
    previous["policy_prediction_shape"] == [1, 50, 7],
    "Unexpected saved action prediction shape",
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

print("PASS: Git baseline and repository scope verified")
print("PASS: initial Block 1 source audit verified")
print("PASS: all scientific restrictions preserved")


section("1. TRACE ACTUAL SMOLVLA ACTION METHODS")

method_evidence = {}

for label, path in TARGETS.items():
    if not path.is_file():
        method_evidence[label] = {
            "available": False,
            "path": str(path),
        }
        print("SOURCE MISSING:", label, path)
        continue

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    tree = ast.parse("\n".join(lines), filename=str(path))

    methods = []

    for item in ast.walk(tree):
        if (
            isinstance(
                item, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and item.name in FUNCTION_NAMES
        ):
            # Excerpt is recorded, not executed.
            methods.append({
                "name": item.name,
                "start_line": item.lineno,
                "end_line": item.end_lineno,
                "source": code_excerpt(
                    lines,
                    item.lineno,
                    item.end_lineno,
                    limit=140,
                ),
            })

    methods.sort(
        key=lambda item: (
            item["start_line"],
            item["name"],
        )
    )

    method_evidence[label] = {
        "available": True,
        "path": str(path),
        "sha256": fingerprint(path),
        "methods": methods,
    }

    print("\nSOURCE:", label)
    print("Path:", path)
    print("Relevant functions:", len(methods))

    for item in methods:
        if label == "policy" and item["name"] not in {
            "reset",
            "_get_action_chunk",
            "predict_action_chunk",
            "select_action",
        }:
            continue

        if label == "configuration" and item["name"] not in {
            "__init__",
        }:
            continue

        print("\nMETHOD:", item["name"])
        print(
            "Lines:",
            item["start_line"], "-", item["end_line"],
        )
        print(item["source"])

require(
    method_evidence["policy"]["available"],
    "SmolVLA policy source missing",
)

policy_names = {
    item["name"]
    for item in method_evidence["policy"]["methods"]
}

require(
    "predict_action_chunk" in policy_names,
    "Could not locate model chunk inference",
)

print("\nPASS: policy action-generation method located")

if "select_action" in policy_names:
    print("PASS: select_action implementation located")
else:
    print(
        "NOTE: select_action may be inherited from "
        "the LeRobot base policy"
    )


section("2. TRACE INHERITED POLICY ACTION HANDLING")

base_policy = (
    LEROBOT / "policies/pretrained.py"
)

base_info = {
    "path": str(base_policy),
    "available": base_policy.is_file(),
    "relevant_methods": [],
}

if base_policy.is_file():
    lines = base_policy.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    tree = ast.parse(
        "\n".join(lines),
        filename=str(base_policy),
    )

    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name in {
            "select_action",
            "predict_action_chunk",
            "reset",
        }:
            entry = {
                "name": node.name,
                "start_line": node.lineno,
                "end_line": node.end_lineno,
                "source": code_excerpt(
                    lines,
                    node.lineno,
                    node.end_lineno,
                    limit=120,
                ),
            }
            base_info["relevant_methods"].append(entry)

            print("\nBASE POLICY METHOD:", node.name)
            print(entry["source"])

    base_info["sha256"] = fingerprint(base_policy)
else:
    print("Base policy source not present at expected path")


section("3. SEARCH ALL LOCAL LIBERO PYTHON SOURCE")

require(
    LIBERO.is_dir(),
    "Expected local LIBERO source directory missing",
)

all_python = sorted(
    p for p in LIBERO.rglob("*.py")
    if p.is_file()
    and not any(
        component in {
            ".git",
            "__pycache__",
            "build",
            "dist",
        }
        for component in p.parts
    )
)

matches = []

for path in all_python:
    if path.stat().st_size > 400000:
        continue

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    hits = []

    for index, line in enumerate(lines):
        terms = [
            term
            for term in SEARCH_MARKERS
            if term in line.lower()
        ]

        if terms:
            hits.append({
                "line": index + 1,
                "markers": terms,
                "text": line.strip()[:260],
            })

    if hits:
        matches.append({
            "path": str(path),
            "relative_path": str(
                path.relative_to(LIBERO)
            ),
            "sha256": fingerprint(path),
            "matching_lines": len(hits),
            "distinct_markers": sorted({
                term
                for hit in hits
                for term in hit["markers"]
            }),
            "hits": hits[:80],
        })

matches.sort(
    key=lambda item: (
        -len(item["distinct_markers"]),
        -item["matching_lines"],
        item["relative_path"],
    )
)

print("Total LIBERO Python files:", len(all_python))
print("Files with relevant references:", len(matches))

for entry in matches[:12]:
    print("\nLIBERO SOURCE:", entry["relative_path"])
    print(
        "Distinct markers:",
        entry["distinct_markers"],
    )
    print("Matching lines:", entry["matching_lines"])

    for hit in entry["hits"][:12]:
        print(
            f"  L{hit['line']}: {hit['text']}"
        )

print(
    "\nNOTE: matching source text establishes candidate "
    "interfaces, not the exact runtime controller configuration."
)


section("4. RECHECK ACTION TEMPORAL PARAMETERS")

config = json.loads(
    (
        THESIS / "checkpoints/smolvla_libero/config.json"
    ).read_text(encoding="utf-8")
)

require(
    config["chunk_size"] == 50,
    "Unexpected checkpoint chunk size",
)
require(
    config["n_action_steps"] == 1,
    "Unexpected checkpoint action-step count",
)
require(
    config["output_features"]["action"]["shape"] == [7],
    "Unexpected action feature dimension",
)

print("Checkpoint chunk_size:", config["chunk_size"])
print("Checkpoint n_action_steps:", config["n_action_steps"])
print(
    "Checkpoint action dimension:",
    config["output_features"]["action"]["shape"][0],
)

print(
    "IMPORTANT: predict_action_chunk returns a chunk; "
    "the online selection/queue behavior needs independent "
    "source verification."
)

print(
    "IMPORTANT: statistical postprocessing alone does not "
    "establish LIBERO controller compatibility."
)


section("5. SAVE STRUCTURED TRACE EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 1,
    "substep": "action_method_and_simulator_source_trace",
    "baseline_commit": "f43f61c",
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "ACTION_EXECUTION_SOURCE_TRACE_COMPLETED",
    "previous_audit_verified": True,
    "checkpoint_action_contract": {
        "chunk_size": 50,
        "n_action_steps": 1,
        "action_dimension": 7,
    },
    "policy_method_inspections": method_evidence,
    "base_policy_method_inspection": base_info,
    "libero_python_files_scanned": len(all_python),
    "libero_files_with_matching_references":
        len(matches),
    "libero_source_matches": matches,
    "action_temporal_execution_verified": False,
    "physical_action_dimensions_verified": False,
    "action_units_verified": False,
    "controller_scaling_verified": False,
    "runtime_controller_configuration_verified": False,
    "simulator_or_robot_actions_executed": False,
    "libero_task_success_evaluated": False,
    "model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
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

path = ROOT / OUTPUT

with path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == EXPECTED_BEFORE | {OUTPUT},
    "Unexpected untracked files after source trace",
)

require(
    len(full_status()) == len(EXPECTED_BEFORE) + 1,
    "Unexpected tracked changes detected",
)

print("PASS: Block 1B action source trace saved")
print("PASS: no model weights loaded")
print("PASS: no policy inference or robot execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: repository baseline unchanged")

section("DAY 38 BLOCK 1B SOURCE TRACE COMPLETE")
