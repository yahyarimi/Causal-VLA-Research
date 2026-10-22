"""Day 38 Block 3D — locate original observation bundle producer.

Static Python-source inspection only.
No HDF5 values, checkpoint loading, inference, simulator,
adapter execution, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "31f7b7d"

SCRIPT = "experiments/day38/03d_locate_observation_bundle_producer.py"
OUTPUT = "outputs/day38/03d_observation_bundle_producer.json"

EXISTING = {
    "experiments/day38/03_audit_rollout_prerequisites.py",
    "experiments/day38/03b_trace_observation_mapping.py",
    "experiments/day38/03c_trace_observation_construction.py",
    "outputs/day38/03_rollout_prerequisites_audit.json",
    "outputs/day38/03b_observation_mapping_trace.json",
    "outputs/day38/03c_observation_construction_trace.json",
}

ENTRYPOINTS = [
    ROOT / "experiments/day36/03b_probe_unconditioned_inference.py",
    ROOT / "experiments/day37/03b_run_normalized_inference.py",
]

RAW_MARKERS = [
    "agentview_rgb",
    "eye_in_hand_rgb",
    "ee_states",
    "gripper_states",
    "eye_in_hand_image",
    "agentview_image",
]

BUNDLE_MARKERS = [
    "bundle.observations",
    "bundle =",
    "bundle=",
    "observation_bundle",
    "load_observation",
    "build_observation",
    "prepare_observation",
    "source_task_file",
    "source_episode",
    "source_timestep",
]

TRANSFORM_MARKERS = [
    "interpolate(",
    ".resize(",
    "resize_with_pad",
    "image.resampling",
    "image.bilinear",
    ".permute(",
    ".transpose(",
    "torch.cat(",
    "np.concatenate(",
    "np.hstack(",
    "torch.from_numpy(",
    "torch.as_tensor(",
    "torch.tensor(",
]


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
            ["git", "status", "--porcelain",
             "--untracked-files=all"],
            cwd=ROOT, text=True
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def source_windows(path, markers, context=7, max_windows=18):
    lines = path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()

    hits = [
        index for index, line in enumerate(lines)
        if any(marker in line.lower() for marker in markers)
    ]

    windows = []
    for index in hits[:max_windows]:
        lo = max(0, index - context)
        hi = min(len(lines), index + context + 1)

        if windows and lo <= windows[-1][1]:
            windows[-1] = (
                windows[-1][0],
                max(windows[-1][1], hi),
            )
        else:
            windows.append((lo, hi))

    return {
        "hit_lines": [i + 1 for i in hits],
        "excerpts": [
            "\n".join(
                f"{i + 1:4d}: {lines[i]}"
                for i in range(lo, hi)
            )
            for lo, hi in windows
        ],
    }


section("DAY 38 BLOCK 3D — OBSERVATION BUNDLE PRODUCER")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 baseline",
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
    status() == {
        "?? " + item for item in EXISTING | {SCRIPT}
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

prior = json.loads(
    (
        ROOT /
        "outputs/day38/03c_observation_construction_trace.json"
    ).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "OBSERVATION_CONSTRUCTION_TARGETED_TRACE_COMPLETED",
    "Block 3C trace incomplete",
)
require(
    prior["baseline_commit"] == BASELINE,
    "Unexpected prior baseline",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)
require(
    prior["observation_values_read"] is False
    and prior["expert_action_values_read"] is False,
    "Previous experiment accessed dataset values",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Git baseline and exact scope verified")
print("PASS: Block 3C source evidence verified")
print("PASS: scientific restrictions unchanged")


section("1. TRACE ORIGINAL INFERENCE BUNDLE ASSIGNMENTS")

entrypoint_results = {}

for path in ENTRYPOINTS:
    require(
        path.is_file(),
        "Original inference entrypoint missing: " + str(path),
    )

    content = path.read_text(
        encoding="utf-8", errors="replace"
    )
    tree = ast.parse(content, filename=str(path))

    imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(
                alias.name for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            imports.append(
                "from " + str(node.module) + " import "
                + ", ".join(alias.name for alias in node.names)
            )

    evidence = source_windows(
        path,
        BUNDLE_MARKERS + RAW_MARKERS,
        context=12,
        max_windows=30,
    )

    record = {
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "imports": imports,
        **evidence,
    }

    entrypoint_results[str(path)] = record

    print("\nENTRYPOINT:", path.relative_to(ROOT))
    print("Imports:")
    for item in imports[:45]:
        print(" ", item)

    print("Bundle/source references:")
    for excerpt in evidence["excerpts"][:14]:
        print("---")
        print(excerpt[:6500])

print("PASS: inference entrypoints inspected")


section("2. SEARCH PROJECT SOURCE FOR BUNDLE PRODUCER")

skip_dirs = {
    ".git", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".venv",
    "venv", "node_modules", "outputs",
    "reports", "notes", "data", "datasets",
    "checkpoints", "build", "dist",
}

files_scanned = 0
candidates = []

for current, dirs, names in os.walk(
    ROOT, followlinks=False
):
    dirs[:] = [
        name for name in dirs
        if name not in skip_dirs
        and not name.startswith(".")
    ]

    for name in names:
        if not name.endswith(".py"):
            continue

        path = Path(current) / name

        if path.stat().st_size > 500000:
            continue

        files_scanned += 1

        content = path.read_text(
            encoding="utf-8", errors="replace"
        ).lower()

        matched_raw = [
            marker for marker in RAW_MARKERS
            if marker in content
        ]
        matched_bundle = [
            marker for marker in BUNDLE_MARKERS
            if marker in content
        ]
        matched_transform = [
            marker for marker in TRANSFORM_MARKERS
            if marker in content
        ]

        if not matched_raw and not matched_bundle:
            continue

        score = (
            len(matched_raw) * 10
            + len(matched_bundle) * 4
            + len(matched_transform)
        )

        candidates.append({
            "path": str(path),
            "score": score,
            "raw_markers": matched_raw,
            "bundle_markers": matched_bundle,
            "transform_markers": matched_transform,
        })

candidates.sort(
    key=lambda record: (
        -record["score"], record["path"]
    )
)

print("Python files scanned:", files_scanned)
print("Candidate source files:", len(candidates))

for candidate in candidates[:20]:
    path = Path(candidate["path"])
    print(
        f"\n{path.relative_to(ROOT)} "
        f"score={candidate['score']}"
    )
    print(" Raw fields:", candidate["raw_markers"])
    print(" Bundle references:", candidate["bundle_markers"])
    print(" Transform references:", candidate["transform_markers"])


section("3. INSPECT HIGHEST-RANKED SOURCE CANDIDATES")

detailed = []

for candidate in candidates[:8]:
    path = Path(candidate["path"])

    windows = source_windows(
        path,
        RAW_MARKERS + BUNDLE_MARKERS + TRANSFORM_MARKERS,
        context=10,
        max_windows=15,
    )

    record = {
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        **windows,
    }

    detailed.append(record)

    print("\nSOURCE:", path.relative_to(ROOT))
    for excerpt in windows["excerpts"][:7]:
        print("---")
        print(excerpt[:8500])

print(
    "\nNOTE: source discovery does not prove original "
    "training-time camera semantics or preprocessing."
)


section("4. PRESERVE REPRODUCIBILITY LIMITATIONS")

print("Existing observation bundle: VERIFIED IN PRIOR INFERENCE")
print("Original bundle producer: SOURCE CANDIDATES INSPECTED")
print("Camera mapping: NOT YET PROMOTED")
print("Eight-dimensional state ordering: NOT YET PROMOTED")
print("External 128-to-256 resize: NOT YET PROMOTED")
print("SmolVLA internal resize source: PREVIOUSLY TRACED")
print("Canonical training conventions: UNVERIFIED")
print("BDDL environment equivalence: UNVERIFIED")
print("Action adapter: NOT AUTHORIZED")
print("Rollout: NOT PERFORMED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED SOURCE EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "original_observation_bundle_producer_discovery",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "OBSERVATION_BUNDLE_PRODUCER_DISCOVERY_COMPLETED",
    "previous_source_trace_verified": True,
    "entrypoint_inspections": entrypoint_results,
    "project_python_files_scanned": files_scanned,
    "source_candidates": candidates,
    "detailed_source_inspections": detailed,
    "camera_mapping_verified": False,
    "state_order_verified": False,
    "external_image_resize_verified": False,
    "canonical_training_preprocessing_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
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
    status() == {
        "?? " + item
        for item in EXISTING | {SCRIPT, OUTPUT}
    },
    "Unexpected changes after source discovery",
)

print("PASS: bundle-producer discovery evidence saved")
print("PASS: original research scripts unchanged")
print("PASS: no HDF5 observation or action values read")
print("PASS: no weights loaded or inference executed")
print("PASS: no simulator, optimizer, or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 3D SOURCE DISCOVERY COMPLETE")
