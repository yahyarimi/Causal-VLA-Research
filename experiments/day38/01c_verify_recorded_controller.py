"""Day 38 Block 1C — recorded LIBERO controller contract.

Read stored demonstration metadata and targeted local source.
Do not read expert action values, load policy weights, invoke
simulators, generate predictions, or perform training.
"""

from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
LIBERO = THESIS / "third_party/LIBERO"
LEROBOT = THESIS / "third_party/lerobot/src/lerobot"

SCRIPT = "experiments/day38/01c_verify_recorded_controller.py"
OUTPUT = "outputs/day38/01c_recorded_controller_contract.json"

EXISTING = {
    "experiments/day38/01_audit_action_contract.py",
    "experiments/day38/01b_trace_action_execution.py",
    "outputs/day38/01_action_contract_audit.json",
    "outputs/day38/01b_action_execution_trace.json",
}

FILES = {
    "smolvla_model":
        LEROBOT / "policies/smolvla/modeling_smolvla.py",
    "libero_wrapper":
        LIBERO / "libero/libero/envs/env_wrapper.py",
    "libero_domain":
        LIBERO / "libero/libero/envs/bddl_base_domain.py",
    "libero_dataset_creation":
        LIBERO / "scripts/create_dataset.py",
    "libero_demonstration_collection":
        LIBERO / "scripts/collect_demonstration.py",
    "libero_robot_definition":
        LIBERO / "libero/libero/envs/robots/mounted_panda.py",
}

METHODS = {
    "smolvla_model": {
        "reset", "_check_get_actions_condition",
        "select_action", "predict_action_chunk",
    },
    "libero_wrapper": {"__init__", "step"},
    "libero_domain": {"step"},
    "libero_robot_definition": {"default_controller_config"},
}

TERMS = (
    "action_dim",
    "action_space",
    "controller",
    "osc_pose",
    "osc_position",
    "env.step(",
    "action[:3]",
    "action[-1:]",
    "n_action_steps",
    "actions.transpose",
    "gripper",
    "env_args",
    "control_freq",
)


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain",
             "--untracked-files=all"],
            cwd=ROOT, text=True
        ).splitlines()
    )


def load(path):
    require(path.is_file(), f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def small_value(value):
    """Decode metadata without reading any demonstration arrays."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    if isinstance(value, (int, float, bool)) or value is None:
        return value

    if isinstance(value, str):
        if len(value) > 12000:
            return {"length": len(value), "preview": value[:600]}
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value

    if hasattr(value, "tolist"):
        value = value.tolist()

    if isinstance(value, (list, tuple)):
        return [
            small_value(item) for item in value[:30]
        ]

    return str(value)[:500]


def inspect_source(path, names):
    if not path.is_file():
        return {"available": False, "path": str(path)}

    content = path.read_text(
        encoding="utf-8", errors="replace"
    )
    lines = content.splitlines()
    tree = ast.parse(content, filename=str(path))

    methods = []

    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in names
        ):
            end = node.end_lineno
            start = node.lineno
            methods.append({
                "name": node.name,
                "start_line": start,
                "end_line": end,
                "excerpt": "\n".join(
                    f"{i + 1}: {lines[i]}"
                    for i in range(start - 1, min(end, start + 85))
                ),
            })

    hits = []

    for index, line in enumerate(lines):
        if any(term in line.lower() for term in TERMS):
            hits.append({
                "line": index + 1,
                "text": line.strip()[:250],
            })

    methods.sort(key=lambda x: x["start_line"])

    return {
        "available": True,
        "path": str(path),
        "sha256": hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest(),
        "methods": methods,
        "source_hits": hits[:55],
        "total_matching_lines": len(hits),
    }


section("DAY 38 BLOCK 1C — RECORDED CONTROLLER CONTRACT")

require(
    git("rev-parse", "--short", "HEAD") == "f43f61c",
    "Unexpected closing commit",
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
    status() == {"?? " + x for x in EXISTING | {SCRIPT}},
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

prior = load(
    ROOT / "outputs/day38/01b_action_execution_trace.json"
)

require(
    prior["status"] == "ACTION_EXECUTION_SOURCE_TRACE_COMPLETED",
    "Previous source trace not completed",
)
require(
    prior["checkpoint_action_contract"] == {
        "chunk_size": 50,
        "n_action_steps": 1,
        "action_dimension": 7,
    },
    "Unexpected checkpoint action configuration",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Day 37 Git baseline and exact scope verified")
print("PASS: Day 38 action-selection source trace verified")
print("PASS: scientific restrictions maintained")


section("1. LOCATE EXACT RECORDED DEMONSTRATION")

source = load(
    ROOT / "outputs/day31/01_instruction_acquisition_audit.json"
)

task_file = Path(source["source_task_file"]).expanduser()
episode = str(source["source_episode"])
timestep = int(source["source_timestep"])

require(
    task_file.is_file(),
    "Recorded demonstration HDF5 unavailable: "
    + str(task_file),
)
require(
    task_file.suffix.lower() in (".hdf5", ".h5"),
    "Unexpected recorded file extension",
)
require(
    timestep >= 0,
    "Invalid recorded timestep",
)

print("Demonstration:", task_file.name)
print("Episode:", episode)
print("Recorded timestep:", timestep)


section("2. INSPECT HDF5 METADATA ONLY")

import h5py

hdf5_info = {
    "file": str(task_file),
    "episode": episode,
    "timestep": timestep,
    "attribute_groups": {},
    "dataset_schemas": {},
    "expert_action_values_read": False,
}

with h5py.File(task_file, "r") as handle:
    for label, group in (
        ("root", handle),
        ("data", handle.get("data")),
        ("recorded_episode", handle.get(f"data/{episode}")),
        ("alternate_episode", handle.get(episode)),
    ):
        if group is None:
            continue

        metadata = {
            str(key): small_value(value)
            for key, value in group.attrs.items()
        }

        hdf5_info["attribute_groups"][label] = metadata

        print("\nATTRIBUTES:", label)
        print(
            json.dumps(metadata, default=str, indent=2)[:4500]
        )

    for candidate in (
        f"data/{episode}/actions",
        f"{episode}/actions",
        f"data/{episode}/action",
        f"{episode}/action",
    ):
        if candidate in handle:
            obj = handle[candidate]
            if isinstance(obj, h5py.Dataset):
                info = {
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                    "values_read": False,
                }
                hdf5_info["dataset_schemas"][candidate] = info
                print("\nACTION DATASET SCHEMA:", candidate, info)

    for candidate in (
        f"data/{episode}",
        episode,
    ):
        if candidate in handle:
            group = handle[candidate]
            if isinstance(group, h5py.Group):
                print(
                    "\nRECORDED EPISODE KEYS:",
                    sorted(group.keys())[:45]
                )

print(
    "\nPASS: metadata and dataset schemas inspected "
    "without reading expert action values"
)


section("3. TRACE POLICY QUEUE AND ENVIRONMENT SOURCE")

source_results = {}

for label, path in FILES.items():
    result = inspect_source(
        path, METHODS.get(label, set())
    )
    source_results[label] = result

    print("\nSOURCE:", label)
    print("Path:", path)
    print("Available:", result["available"])

    if not result["available"]:
        continue

    for item in result["methods"][:6]:
        print(
            "\nMETHOD:",
            item["name"],
            f"lines {item['start_line']}-{item['end_line']}"
        )
        print(item["excerpt"][:4200])

    if label in (
        "libero_dataset_creation",
        "libero_demonstration_collection",
        "libero_robot_definition",
    ):
        print("\nRELEVANT SOURCE REFERENCES:")
        for hit in result["source_hits"][:18]:
            print(
                f"L{hit['line']}: {hit['text']}"
            )

require(
    source_results["smolvla_model"]["available"],
    "SmolVLA source unavailable",
)
require(
    source_results["libero_wrapper"]["available"],
    "Local LIBERO wrapper unavailable",
)

print("PASS: local action-selection implementation inspected")
print("PASS: local environment wrapper inspected")


section("4. RECORD CONTRACT STATUS")

print("Checkpoint chunk_size: 50")
print("Checkpoint n_action_steps: 1")
print("Policy queued-action selection: SOURCE TRACED")
print("LIBERO source wrapper: SOURCE TRACED")
print("Recorded demonstration attributes: INSPECTED")
print("Recorded controller identity: REQUIRES METADATA REVIEW")
print("Seven action-control meanings: NOT YET VERIFIED")
print("Action units and calibration: UNVERIFIED")
print("Live environment controller: NOT EXECUTED")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 1,
    "substep": "recorded_controller_metadata_and_source",
    "baseline_commit": "f43f61c",
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "RECORDED_CONTROLLER_METADATA_AUDIT_COMPLETED",
    "previous_source_trace_verified": True,
    "checkpoint_action_contract": {
        "chunk_size": 50,
        "n_action_steps": 1,
        "action_dimension": 7,
    },
    "recorded_demonstration_metadata": hdf5_info,
    "source_inspections": source_results,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_actions_executed": False,
    "controller_configuration_fully_verified": False,
    "physical_action_semantics_verified": False,
    "action_units_verified": False,
    "libero_action_calibration_verified": False,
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
    status() == {
        "?? " + x for x in EXISTING | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after audit",
)

print("PASS: Day 38 Block 1C evidence saved")
print("PASS: original demonstration unchanged")
print("PASS: expert action values not read")
print("PASS: no model loading or inference")
print("PASS: no simulator actions or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 1C METADATA AUDIT COMPLETE")
