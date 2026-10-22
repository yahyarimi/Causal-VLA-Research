"""Day 38 Block 3C: targeted observation-construction trace.

Find exact source references for recorded camera mapping,
eight-dimensional state assembly, external image resizing,
and model-internal resize_with_pad.

Static inspection only. No HDF5 values, model loading,
simulator imports, adapter activation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
LEROBOT = THESIS / "third_party/lerobot/src/lerobot"

BASELINE = "31f7b7d"
SCRIPT = "experiments/day38/03c_trace_observation_construction.py"
OUTPUT = "outputs/day38/03c_observation_construction_trace.json"

EXISTING = {
    "experiments/day38/03_audit_rollout_prerequisites.py",
    "experiments/day38/03b_trace_observation_mapping.py",
    "outputs/day38/03_rollout_prerequisites_audit.json",
    "outputs/day38/03b_observation_mapping_trace.json",
}

PRIMARY = {
    "day36_observation_inference":
        ROOT / "experiments/day36/03b_probe_unconditioned_inference.py",
    "day37_normalized_inference":
        ROOT / "experiments/day37/03b_run_normalized_inference.py",
    "day37_preflight":
        ROOT / "experiments/day37/03_preflight_normalized_inference.py",
    "smolvla_model":
        LEROBOT / "policies/smolvla/modeling_smolvla.py",
}

RAW_MARKERS = (
    "agentview_rgb",
    "eye_in_hand_rgb",
    "ee_states",
    "gripper_states",
    "robot0_eye_in_hand",
    "agentview_image",
)

PIPELINE_MARKERS = (
    "observation.images.image",
    "observation.state",
    "resize_with_pad",
    "interpolate(",
    "resize(",
    "fromarray(",
    "torch.cat(",
    "np.concatenate(",
    "np.hstack(",
    "runpy.",
    "importlib.",
    "load_observation",
    "build_observation",
    "make_observation",
    "prepared_batch",
    "preprocessor(",
    "predict_action_chunk(",
)

MARKERS = RAW_MARKERS + PIPELINE_MARKERS


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def git_status():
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


def inspect(path, markers, context=8, limit=12):
    content = path.read_text(
        encoding="utf-8", errors="replace"
    )
    lines = content.splitlines()
    tree = ast.parse(content, filename=str(path))

    hit_indices = [
        i for i, line in enumerate(lines)
        if any(m in line.lower() for m in markers)
    ]

    functions = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            relevant_hits = [
                index + 1
                for index in hit_indices
                if node.lineno <= index + 1 <= node.end_lineno
            ]
            if relevant_hits:
                functions.append({
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "matching_lines": relevant_hits[:30],
                })

    imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(
                alias.name for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            imports.append({
                "module": node.module,
                "names": [a.name for a in node.names],
            })

    windows = []
    for index in hit_indices:
        if len(windows) >= limit:
            break
        lo = max(0, index - context)
        hi = min(len(lines), index + context + 1)
        if windows and lo <= windows[-1][1]:
            old_lo, old_hi = windows[-1]
            windows[-1] = (old_lo, max(old_hi, hi))
        else:
            windows.append((lo, hi))

    excerpts = [
        {
            "start_line": lo + 1,
            "end_line": hi,
            "source": "\n".join(
                f"{i + 1:4d}: {lines[i]}"
                for i in range(lo, hi)
            ),
        }
        for lo, hi in windows
    ]

    return {
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "total_lines": len(lines),
        "hit_count": len(hit_indices),
        "hit_lines": [i + 1 for i in hit_indices],
        "matching_functions": functions,
        "imports": imports,
        "excerpts": excerpts,
    }


section("DAY 38 BLOCK 3C — TARGETED OBSERVATION CONSTRUCTION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 commit",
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
    git_status() == {
        "?? " + p for p in EXISTING | {SCRIPT}
    },
    "Unexpected repository state: "
    + repr(sorted(git_status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)
ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = json.loads(
    (
        ROOT / "outputs/day38/03b_observation_mapping_trace.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "OBSERVATION_MAPPING_SOURCE_TRACE_COMPLETED",
    "Block 3B evidence incomplete",
)
require(
    previous["baseline_commit"] == BASELINE,
    "Unexpected evidence baseline",
)
require(
    previous["observation_values_read"] is False
    and previous["expert_action_values_read"] is False,
    "Previous source audit accessed dataset values",
)
require(
    previous["optimizer_steps"] == 0
    and previous["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)
for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        f"Scientific gate {gate} unexpectedly changed",
    )

print("PASS: Block 2 Git baseline and source scope")
print("PASS: Block 3B evidence")
print("PASS: scientific restrictions unchanged")


section("1. TRACE DAY 36–37 INFERENCE ENTRYPOINTS")

primary_results = {}

for label, path in PRIMARY.items():
    require(
        path.is_file(),
        "Missing original source: " + str(path),
    )

    result = inspect(
        path, MARKERS,
        context=10 if label != "smolvla_model" else 5,
        limit=12,
    )
    primary_results[label] = result

    print("\nSOURCE:", label)
    print("Path:", path)
    print("Source matches:", result["hit_count"])

    print("Functions containing references:")
    for func in result["matching_functions"][:20]:
        print(
            f"  {func['name']} "
            f"lines {func['start_line']}-{func['end_line']}"
        )

    print("Imports:")
    for item in result["imports"][:22]:
        print(" ", item)

    print("Targeted source excerpts:")
    for excerpt in result["excerpts"][:8]:
        print("---")
        print(excerpt["source"][:5500])


section("2. LOCATE RAW LIBERO OBSERVATION ASSEMBLY")

# Search research Python files only. No dataset values are opened.
research_roots = [
    ROOT / f"experiments/day{day}"
    for day in range(30, 38)
]

raw_source_matches = []
files_inspected = 0

for folder in research_roots:
    if not folder.is_dir():
        continue

    for path in sorted(folder.glob("*.py")):
        files_inspected += 1
        content = path.read_text(
            encoding="utf-8", errors="replace"
        )
        matched = [
            marker for marker in RAW_MARKERS
            if marker in content.lower()
        ]

        if matched:
            raw_source_matches.append({
                "path": str(path),
                "markers": matched,
                "match_count": sum(
                    content.lower().count(marker)
                    for marker in RAW_MARKERS
                ),
            })

raw_source_matches.sort(
    key=lambda item: (
        -len(item["markers"]),
        -item["match_count"],
        item["path"],
    )
)

print("Research Python files inspected:", files_inspected)
print(
    "Files referencing raw LIBERO fields:",
    len(raw_source_matches),
)

raw_detailed = []

for item in raw_source_matches[:5]:
    path = Path(item["path"])
    result = inspect(
        path, RAW_MARKERS + (
            "observation.images.image",
            "observation.state",
            "resize(",
            "interpolate(",
        ),
        context=12,
        limit=14,
    )
    raw_detailed.append(result)

    print("\nRAW OBSERVATION SOURCE:", path.relative_to(ROOT))
    print("Markers:", item["markers"])
    print("Matching functions:")
    for fn in result["matching_functions"][:12]:
        print(
            f"  {fn['name']}: "
            f"{fn['start_line']}-{fn['end_line']}"
        )

    for excerpt in result["excerpts"][:10]:
        print("---")
        print(excerpt["source"][:7000])

if not raw_source_matches:
    print(
        "LIMITATION: no direct raw HDF5 field references "
        "found in the inspected research scripts."
    )


section("3. LOCATE LE ROBOT RESIZE IMPLEMENTATION")

policies = LEROBOT / "policies"
resize_candidates = []

if policies.is_dir():
    for path in policies.rglob("*.py"):
        if not path.is_file():
            continue
        if path.stat().st_size > 300000:
            continue

        content = path.read_text(
            encoding="utf-8", errors="replace"
        )

        if re.search(
            r"^\s*def\s+resize_with_pad\s*\(",
            content,
            flags=re.MULTILINE,
        ):
            resize_candidates.append(path)

resize_inspections = []

for path in resize_candidates[:5]:
    content = path.read_text(
        encoding="utf-8", errors="replace"
    )
    lines = content.splitlines()
    tree = ast.parse(content, filename=str(path))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "resize_with_pad"
        ):
            item = {
                "path": str(path),
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "start_line": node.lineno,
                "end_line": node.end_lineno,
                "source": "\n".join(
                    f"{i + 1}: {lines[i]}"
                    for i in range(
                        node.lineno - 1,
                        node.end_lineno,
                    )
                ),
            }
            resize_inspections.append(item)
            print("\nRESIZE FUNCTION:", path)
            print(item["source"][:14000])

print(
    "resize_with_pad implementations located:",
    len(resize_inspections),
)


section("4. SAVE EVIDENCE WITHOUT PROMOTING RESEARCH GATES")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "targeted_observation_construction_source_trace",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "OBSERVATION_CONSTRUCTION_TARGETED_TRACE_COMPLETED",
    "previous_source_trace_verified": True,
    "primary_source_inspections": primary_results,
    "research_python_files_inspected": files_inspected,
    "raw_observation_source_candidates": raw_source_matches,
    "raw_observation_detailed_sources": raw_detailed,
    "resize_with_pad_sources": resize_inspections,
    "camera_mapping_verified": False,
    "state_order_verified": False,
    "exact_image_transform_provenance_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "original_training_provenance_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "live_rollout_authorized": False,
    "action_adapter_authorized": False,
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
    git_status() == {
        "?? " + p for p in EXISTING | {SCRIPT, OUTPUT}
    },
    "Unexpected repository modifications",
)

print("PASS: targeted source evidence saved")
print("PASS: original recorded demonstration unchanged")
print("PASS: no dataset values or expert actions read")
print("PASS: no model inference or simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 3C SOURCE TRACE COMPLETE")
