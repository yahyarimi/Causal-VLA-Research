"""Day 37 Block 2 — normalization contract and statistics provenance.

Inspect the installed LeRobot processor implementation, enumerate
candidate local normalization-statistics files, and assess their
shape compatibility with the recorded SmolVLA checkpoint.

No statistics are accepted as authentic solely from filename,
dimension agreement, or numerical plausibility.

No model weights, policy inference, robot execution, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import inspect
import json
import math
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
THESIS = ROOT.parent
BASELINE = "a869145"

SCRIPT = "experiments/day37/02_trace_normalization_statistics.py"
EVIDENCE = "outputs/day37/02_normalization_statistics_trace.json"

CHECKPOINT = THESIS / "checkpoints/smolvla_libero"
BACKBONE = THESIS / "checkpoints/smolvlm_backbone_assets"

REQUIRED_DIMENSIONS = {
    "observation.state": 8,
    "action": 7,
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
    require(path.is_file(), "Missing JSON: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2 — NORMALIZATION STATISTICS TRACE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 37 Block 1 commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)
require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite Block 2 evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

previous = load_json(
    ROOT / "outputs/day37/01b_typed_postprocessor.json"
)
day36 = load_json(
    ROOT / "outputs/day36/04_final_gate_review.json"
)

require(
    previous["status"] == "TYPED_POSTPROCESSOR_PROBE_RECORDED",
    "Block 1 typed probe incomplete",
)
require(
    previous["runtime_result"]["status"] ==
    "TYPED_POSTPROCESSOR_DIAGNOSTIC_COMPLETED",
    "Block 1 dynamic test incomplete",
)
require(
    day36["actual_unconditioned_cpu_inference_verified"] is True,
    "Day 36 inference baseline incomplete",
)

for record in (previous, day36):
    require(record["optimizer_steps"] == 0, "Unexpected optimizer steps")
    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate unexpectedly promoted",
        )

print("PASS: Block 1 closing commit verified")
print("PASS: previous normalization experiments verified")
print("PASS: Day 36 genuine inference baseline retained")
print("PASS: no unrelated repository changes")


section("1. VERIFY THE CHECKPOINT'S NORMALIZATION CONTRACT")

config = load_json(CHECKPOINT / "config.json")

require(config["type"] == "smolvla", "Unexpected policy type")
require(
    config["input_features"]["observation.state"]["shape"] == [8],
    "Unexpected state feature shape",
)
require(
    config["output_features"]["action"]["shape"] == [7],
    "Unexpected action feature shape",
)

mapping = config["normalization_mapping"]

require(
    mapping["VISUAL"] == "IDENTITY",
    "Unexpected image normalization",
)
require(
    mapping["STATE"] == "MEAN_STD",
    "Unexpected robot-state normalization",
)
require(
    mapping["ACTION"] == "MEAN_STD",
    "Unexpected action normalization",
)

print("PASS: VISUAL normalization = IDENTITY")
print("PASS: STATE normalization = MEAN_STD")
print("PASS: ACTION normalization = MEAN_STD")
print("PASS: state dimensions = 8")
print("PASS: action dimensions = 7")


section("2. INSPECT LOCAL CHECKPOINT AND DATASET METADATA")

# List filenames only. Do not deserialize checkpoint tensors.
asset_inventories = {}

for name, directory in (
    ("checkpoint", CHECKPOINT),
    ("backbone", BACKBONE),
):
    entries = []

    for path in sorted(directory.iterdir()):
        if path.is_file():
            entries.append({
                "name": path.name,
                "bytes": path.stat().st_size,
            })
        elif path.is_dir():
            entries.append({
                "name": path.name + "/",
                "directory": True,
            })

    asset_inventories[name] = entries

    print(name.upper() + " ASSET DIRECTORY:")

    for entry in entries[:35]:
        print(" ", entry["name"])

# Determine which recorded LIBERO source the experiments used.
source = load_json(
    ROOT / "outputs/day31/01_instruction_acquisition_audit.json"
)

source_task_file = str(source.get("source_task_file", ""))

require(
    source_task_file,
    "Recorded LIBERO source path missing",
)

print("Recorded LIBERO source:", source_task_file)
print("Recorded episode:", source.get("source_episode"))
print("Recorded timestep:", source.get("source_timestep"))

print(
    "NOTE: LIBERO observation provenance does not itself "
    "authenticate checkpoint training statistics."
)


section("3. SEARCH TARGETED STATISTICS LOCATIONS")

roots = [
    CHECKPOINT,
    BACKBONE,
    THESIS / "datasets",
    THESIS / "data",
    THESIS / "checkpoints",
    THESIS / "outputs",
    HOME / ".cache/huggingface/lerobot",
    HOME / ".cache/huggingface/hub",
]

recorded_path = Path(source_task_file).expanduser()

if recorded_path.is_file():
    roots.append(recorded_path.parent)
    roots.append(recorded_path.parent.parent)

# Search only existing directories, with bounded recursion.
pruned_names = {
    ".git",
    "__pycache__",
    "node_modules",
    "site-packages",
    "third_party",
    "images",
    "frames",
    "videos",
    "wandb",
    "runs",
    "checkpoints-old",
}

MAX_DIRECTORIES = 5000
MAX_FILES = 25000
MAX_CANDIDATES = 120

directories_visited = 0
files_seen = 0
candidates = []
seen_paths = set()
scan_truncated = False

for root in roots:
    if not root.is_dir():
        continue

    root = root.resolve()
    base_depth = len(root.parts)

    for current, subdirs, filenames in os.walk(
        root,
        followlinks=False,
    ):
        directories_visited += 1
        depth = len(Path(current).parts) - base_depth

        subdirs[:] = [
            d for d in sorted(subdirs)
            if d not in pruned_names
            and not d.startswith(".")
        ]

        if depth >= 7:
            subdirs[:] = []

        if directories_visited > MAX_DIRECTORIES:
            scan_truncated = True
            break

        for filename in sorted(filenames):
            files_seen += 1

            if files_seen > MAX_FILES:
                scan_truncated = True
                break

            lower = filename.lower()

            candidate_name = (
                ("stat" in lower or "normaliz" in lower)
                and lower.endswith((".json", ".npz", ".yaml", ".yml"))
            )

            if not candidate_name:
                continue

            path = Path(current) / filename

            if path.is_symlink() or not path.is_file():
                continue

            resolved = str(path.resolve())

            if resolved in seen_paths:
                continue

            seen_paths.add(resolved)

            candidates.append({
                "path": resolved,
                "filename": filename,
                "bytes": path.stat().st_size,
                "within_checkpoint_directory": (
                    path.parent.resolve() == CHECKPOINT.resolve()
                ),
                "training_provenance_authenticated": False,
            })

            if len(candidates) >= MAX_CANDIDATES:
                scan_truncated = True
                break

        if scan_truncated:
            break

    if scan_truncated:
        break

print("Directories examined:", directories_visited)
print("Files examined:", files_seen)
print("Candidate statistics files:", len(candidates))
print("Search truncated:", scan_truncated)

for entry in candidates[:30]:
    print("CANDIDATE:", entry["path"])

print(
    "NOTE: a candidate path, even inside a checkpoint "
    "directory, is not sufficient provenance evidence."
)


section("4. INSPECT CANDIDATE JSON STATISTICS SHAPES")

def extract_dimensions(value):
    """Return safe statistics descriptors without copying raw arrays."""

    findings = []

    def walk(obj, prefix="", depth=0):
        if depth > 6 or len(findings) >= 60:
            return

        if isinstance(obj, dict):
            for key, child in obj.items():
                path = f"{prefix}.{key}" if prefix else str(key)

                if key in ("mean", "std", "min", "max"):
                    if isinstance(child, list):
                        is_numeric = all(
                            isinstance(item, (int, float))
                            and not isinstance(item, bool)
                            and math.isfinite(float(item))
                            for item in child
                        )

                        findings.append({
                            "field": path,
                            "length": len(child),
                            "finite_numeric_vector": is_numeric,
                        })

                if isinstance(child, dict):
                    walk(child, path, depth + 1)

    walk(value)
    return findings


for entry in candidates:
    path = Path(entry["path"])

    if path.suffix.lower() != ".json":
        entry["format_examined"] = False
        continue

    if entry["bytes"] > 4 * 1024 * 1024:
        entry["format_examined"] = False
        entry["reason"] = "JSON larger than 4 MiB"
        continue

    try:
        data = load_json(path)
        entry["format_examined"] = True
        entry["sha256"] = file_hash(path)
        entry["top_level_keys"] = (
            sorted(str(k) for k in data)[:35]
            if isinstance(data, dict)
            else []
        )
        entry["statistics_descriptors"] = extract_dimensions(data)

        if isinstance(data, dict):
            feature_summary = {}

            for feature, dimension in REQUIRED_DIMENSIONS.items():
                if feature not in data:
                    feature_summary[feature] = {
                        "present": False,
                    }
                    continue

                value = data[feature]

                if not isinstance(value, dict):
                    feature_summary[feature] = {
                        "present": True,
                        "format": "not_a_dictionary",
                        "dimension_match_verified": False,
                    }
                    continue

                means = value.get("mean")
                stds = value.get("std")

                correct_shapes = (
                    isinstance(means, list)
                    and isinstance(stds, list)
                    and len(means) == dimension
                    and len(stds) == dimension
                )

                finite = (
                    correct_shapes
                    and all(
                        isinstance(x, (int, float))
                        and not isinstance(x, bool)
                        and math.isfinite(float(x))
                        for x in means + stds
                    )
                )

                positive_std = (
                    finite and all(float(x) > 0 for x in stds)
                )

                feature_summary[feature] = {
                    "present": True,
                    "mean_length": (
                        len(means) if isinstance(means, list) else None
                    ),
                    "std_length": (
                        len(stds) if isinstance(stds, list) else None
                    ),
                    "dimension_match_verified": correct_shapes,
                    "finite_values": bool(finite),
                    "strictly_positive_std": bool(positive_std),
                }

            entry["feature_summary"] = feature_summary

    except Exception as error:
        entry["format_examined"] = False
        entry["error_type"] = type(error).__name__

for entry in candidates:
    if "feature_summary" not in entry:
        continue

    print("\nSTATISTICS FILE:", entry["path"])

    for feature, info in entry["feature_summary"].items():
        print(
            feature,
            "| present:", info["present"],
            "| shape match:",
            info.get("dimension_match_verified"),
            "| finite:", info.get("finite_values"),
        )

print(
    "NOTE: matching shapes and finite values establish "
    "plausibility, not authentic training provenance."
)


section("5. INSPECT INSTALLED NORMALIZER IMPLEMENTATION")

child_code = r'''
import inspect
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
backbone = Path(sys.argv[2])

result = {
    "status": "NOT_STARTED",
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_actions_executed": False,
    "optimizer_steps": 0,
}

try:
    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.processor_smolvla import (
        make_smolvla_pre_post_processors,
    )

    config = SmolVLAConfig.from_pretrained(str(checkpoint))
    config.device = "cpu"
    config.vlm_model_name = str(backbone)

    pre, post = make_smolvla_pre_post_processors(
        config,
        dataset_stats=None,
    )

    def inspect_steps(pipeline):
        entries = []

        for step in pipeline.steps:
            cls = type(step)

            source_file = inspect.getsourcefile(cls)

            methods = {}

            for method_name in (
                "__call__",
                "transform",
                "forward",
                "process",
            ):
                method = getattr(cls, method_name, None)

                if method is None:
                    continue

                try:
                    source = inspect.getsource(method)

                    matches = []

                    for index, line in enumerate(
                        source.splitlines(),
                        start=1,
                    ):
                        lower = line.lower()

                        if any(
                            marker in lower
                            for marker in (
                                "stat",
                                "mean",
                                "std",
                                "normaliz",
                                "action",
                            )
                        ):
                            matches.append({
                                "source_relative_line": index,
                                "text": line.strip()[:180],
                            })

                    methods[method_name] = {
                        "signature": str(inspect.signature(method)),
                        "relevant_source_lines": matches[:35],
                    }

                except Exception as error:
                    methods[method_name] = {
                        "inspection_error": type(error).__name__,
                    }

            stats = getattr(step, "stats", None)

            entries.append({
                "class": cls.__name__,
                "source_file": source_file,
                "stats_type": type(stats).__name__,
                "stats_keys": (
                    sorted(str(k) for k in stats)
                    if isinstance(stats, dict)
                    else []
                ),
                "methods": methods,
            })

        return entries

    result["preprocessor"] = inspect_steps(pre)
    result["postprocessor"] = inspect_steps(post)

    result["status"] = "NORMALIZATION_IMPLEMENTATION_INSPECTED"

except Exception as error:
    result["status"] = "NORMALIZATION_IMPLEMENTATION_INSPECTION_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:900]

print("DAY37_CONTRACT_RESULT=" + json.dumps(result), flush=True)
'''

env = os.environ.copy()

env.update({
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "4",
    "WANDB_MODE": "disabled",
})

completed = subprocess.run(
    [
        sys.executable,
        "-B",
        "-c",
        child_code,
        str(CHECKPOINT),
        str(BACKBONE),
    ],
    cwd=ROOT,
    env=env,
    text=True,
    capture_output=True,
    timeout=120,
    check=False,
)

marker = "DAY37_CONTRACT_RESULT="

lines = [
    line[len(marker):]
    for line in completed.stdout.splitlines()
    if line.startswith(marker)
]

if completed.returncode == 0 and len(lines) == 1:
    implementation = json.loads(lines[0])
else:
    implementation = {
        "status": "IMPLEMENTATION_DIAGNOSTIC_PROCESS_FAILED",
        "returncode": completed.returncode,
        "stderr_tail": completed.stderr[-1200:],
        "stdout_tail": completed.stdout[-500:],
    }

print("Implementation inspection:", implementation["status"])

for pipeline_name in ("preprocessor", "postprocessor"):
    for step in implementation.get(pipeline_name, []):
        print(
            pipeline_name.upper(),
            "|", step["class"],
            "| stats keys:", step["stats_keys"],
        )
        print("  Source:", step["source_file"])

        for method_name, info in step["methods"].items():
            lines = info.get("relevant_source_lines", [])

            if not lines:
                continue

            print("  Method:", method_name)

            for line in lines[:8]:
                print("   ", line["text"])

if implementation.get("error_message"):
    print("Inspection error:", implementation["error_message"])

print(
    "NOTE: source inspection alone does not verify "
    "the original training data transformations."
)


section("6. RECORD PROVENANCE DECISION")

authenticated_candidates = []

# No candidate is promoted without externally grounded
# checkpoint/dataset identity and training-run evidence.

print("Candidate files located:", len(candidates))
print("Authenticated training-statistics files:", 0)
print("Checkpoint training-statistics provenance: UNVERIFIED")
print("Actual state normalization: UNVERIFIED")
print("Actual action unnormalization: UNVERIFIED")
print("Previous unconditioned policy inference: VERIFIED")
print("LIBERO rollout readiness: NOT ESTABLISHED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE BLOCK 2 EXPERIMENTAL EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "normalization_statistics_provenance",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "NORMALIZATION_STATISTICS_TRACE_COMPLETED",
    "normalization_mapping": mapping,
    "required_feature_dimensions": REQUIRED_DIMENSIONS,
    "recorded_libero_source": {
        "task_file": source_task_file,
        "episode": str(source.get("source_episode")),
        "timestep": source.get("source_timestep"),
    },
    "local_asset_inventories": asset_inventories,
    "search_roots": [str(x) for x in roots],
    "directories_visited": directories_visited,
    "files_seen": files_seen,
    "search_truncated": scan_truncated,
    "candidate_files": candidates,
    "normalization_implementation": implementation,
    "authenticated_statistics_candidates": authenticated_candidates,
    "checkpoint_training_statistics_provenance_verified": False,
    "actual_state_normalization_verified": False,
    "actual_action_unnormalization_verified": False,
    "previous_unconditioned_inference_verified": True,
    "model_weights_loaded_this_block": False,
    "policy_inference_executed_this_block": False,
    "robot_actions_executed": False,
    "non_oracle_reasoning_generator_verified": False,
    "runtime_instruction_authenticated": False,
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

with (ROOT / EVIDENCE).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {"?? " + SCRIPT, "?? " + EVIDENCE},
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

print("PASS: Block 2 experimental evidence saved")
print("PASS: checkpoint and source files unchanged")
print("PASS: no policy inference or simulator execution")
print("PASS: no training or optimizer activity")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2 STATISTICS TRACE COMPLETE")
