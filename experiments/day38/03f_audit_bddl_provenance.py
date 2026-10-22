"""Day 38 Block 3F: recorded BDDL provenance and reconstruction audit.

Read original HDF5 metadata and local BDDL/source files only.
Never read observation values or expert actions, import the
simulator, load model weights, activate an adapter, or train.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import re
import subprocess

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
LIBERO = THESIS / "third_party/LIBERO"

BASELINE = "31f7b7d"

SCRIPT = "experiments/day38/03f_audit_bddl_provenance.py"
OUTPUT = "outputs/day38/03f_bddl_provenance_audit.json"

PREVIOUS = {
    f"experiments/day38/{name}.py"
    for name in (
        "03_audit_rollout_prerequisites",
        "03b_trace_observation_mapping",
        "03c_trace_observation_construction",
        "03d_locate_observation_bundle_producer",
        "03e_verify_observation_construction",
    )
} | {
    f"outputs/day38/{name}.json"
    for name in (
        "03_rollout_prerequisites_audit",
        "03b_observation_mapping_trace",
        "03c_observation_construction_trace",
        "03d_observation_bundle_producer",
        "03e_observation_construction_verification",
    )
}

SOURCE_PATHS = {
    "environment_wrapper":
        LIBERO / "libero/libero/envs/env_wrapper.py",
    "environment_domain":
        LIBERO / "libero/libero/envs/bddl_base_domain.py",
    "dataset_creation":
        LIBERO / "scripts/create_dataset.py",
}

SOURCE_MARKERS = (
    "bddl_file_name",
    "bddl_file",
    "problem_name",
    "parse_problem",
    "bddl_utils",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def current_status():
    return set(
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT, text=True
        ).splitlines()
    )


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def decode_metadata(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")

    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    if hasattr(value, "item"):
        return decode_metadata(value.item())

    return str(type(value).__name__)


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 38 BLOCK 3F — BDDL PROVENANCE AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected closing commit",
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

expected = {
    "?? " + name for name in PREVIOUS | {SCRIPT}
}

require(
    current_status() == expected,
    "Unexpected research files: "
    + repr(sorted(current_status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)
ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

prior = load_json(
    "outputs/day38/03e_observation_construction_verification.json"
)

require(
    prior["status"]
    == "LOCAL_OBSERVATION_CONSTRUCTION_PARITY_PASSED",
    "Block 3E did not pass",
)
require(
    prior["baseline_commit"] == BASELINE,
    "Unexpected prior evidence baseline",
)
require(
    prior["source_bound_tensor_parity_verified"] is True,
    "Observation tensor parity unverified",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Git baseline 31f7b7d")
print("PASS: Block 3E synthetic parity verified")
print("PASS: exact untracked file scope")
print("PASS: scientific restrictions preserved")


section("1. RE-READ ORIGINAL HDF5 METADATA ONLY")

controller = load_json(
    "outputs/day38/01f_controller_contract_verification.json"
)

hdf5_path = Path(controller["original_hdf5_path"])
require(hdf5_path.is_file(), "Original demonstration missing")

metadata = {}

with h5py.File(hdf5_path, "r") as f:
    require("data" in f, "Missing demonstration group")

    data_group = f["data"]

    for key in (
        "env_args",
        "bddl_file_name",
        "problem_info",
    ):
        if key in data_group.attrs:
            metadata[key] = decode_metadata(
                data_group.attrs[key]
            )

    episode_path = "data/demo_0"
    require(
        episode_path in f,
        "Recorded episode missing",
    )

    episode = f[episode_path]

    require(
        "actions" in episode
        and list(episode["actions"].shape) == [98, 7],
        "Recorded action schema changed",
    )

    require(
        "obs" in episode,
        "Recorded observation group missing",
    )

    episode_attribute_names = sorted(
        str(name) for name in episode.attrs.keys()
    )

require(
    isinstance(metadata.get("env_args"), dict),
    "Recorded environment configuration not parseable",
)

env_args = metadata["env_args"]
env_kwargs = env_args.get("env_kwargs", {})

require(
    isinstance(env_kwargs, dict),
    "Recorded environment kwargs missing",
)

print("Original demonstration:", hdf5_path.name)
print("Episode:", "demo_0")
print("Recorded action schema:", [98, 7])

print("HDF5 BDDL reference:")
print(" ", metadata.get("bddl_file_name"))

print("env_args BDDL reference:")
print(" ", env_args.get("bddl_file"))

print("env_kwargs BDDL reference:")
print(" ", env_kwargs.get("bddl_file_name"))

print("Environment name:")
print(" ", env_args.get("env_name"))

print("Recorded problem name:")
print(" ", env_args.get("problem_name"))

problem_info = metadata.get("problem_info")

if isinstance(problem_info, dict):
    print(
        "Recorded language instruction:",
        problem_info.get("language_instruction"),
    )

print("Episode attribute names:", episode_attribute_names)

print("PASS: original HDF5 metadata read")
print("PASS: no observation or expert action values accessed")


section("2. INSPECT RECORDED BDDL REFERENCES")

reference_fields = {
    "hdf5_data_bddl_file_name":
        metadata.get("bddl_file_name"),
    "env_args_bddl_file":
        env_args.get("bddl_file"),
    "env_kwargs_bddl_file_name":
        env_kwargs.get("bddl_file_name"),
}

reference_records = {}

bddl_root = (
    LIBERO / "libero/libero/bddl_files/libero_spatial"
)

require(
    bddl_root.is_dir(),
    "LIBERO spatial BDDL directory missing",
)

available_bddl = sorted(bddl_root.glob("*.bddl"))

for label, value in reference_fields.items():
    if not isinstance(value, str) or not value.endswith(".bddl"):
        reference_records[label] = {
            "reference": value,
            "resolved": False,
            "reason": "Missing or invalid filename",
        }
        continue

    basename = Path(value).name

    candidate_paths = [
        LIBERO / value,
        LIBERO / "libero" / value,
        bddl_root / basename,
    ]

    matches = sorted({
        p.resolve()
        for p in candidate_paths
        if p.is_file()
    }, key=str)

    reference_records[label] = {
        "reference": value,
        "basename": basename,
        "resolved": bool(matches),
        "matches": [
            {
                "path": str(p),
                "sha256": checksum(p),
                "bytes": p.stat().st_size,
            }
            for p in matches
        ],
    }

    print("\nREFERENCE:", label)
    print("Recorded:", value)

    if matches:
        for p in matches:
            print("FOUND:", p)
            print("SHA256:", checksum(p))
    else:
        print("NOT FOUND at candidate paths")

require(
    reference_records[
        "hdf5_data_bddl_file_name"
    ]["resolved"],
    "Original HDF5 BDDL reference unavailable",
)

print(
    "\nDifferent metadata BDDL references:",
    len({
        value for value in reference_fields.values()
        if isinstance(value, str)
    }) > 1,
)


section("3. INSPECT AVAILABLE TASK DEFINITION")

main_path = Path(
    reference_records["hdf5_data_bddl_file_name"]
    ["matches"][0]["path"]
)

text = main_path.read_text(
    encoding="utf-8",
    errors="replace",
)

lines = text.splitlines()

headers = [
    {
        "line": index + 1,
        "text": line.strip(),
    }
    for index, line in enumerate(lines)
    if re.search(
        r"\(\s*(?:define|problem|:domain|:objects|:init|:goal)\b",
        line,
        flags=re.IGNORECASE,
    )
]

print("Available BDDL:", main_path.name)
print("Line count:", len(lines))
print("Section/header matches:")

for item in headers[:25]:
    print(
        f"  L{item['line']}: {item['text'][:180]}"
    )

print("\nBeginning of BDDL definition:")

for index, line in enumerate(lines[:45]):
    print(f"{index + 1:3d}: {line[:180]}")

print(
    "\nNOTE: available task definition is not proof "
    "of equivalence to the missing reference."
)


section("4. SEARCH LOCAL TASK FILENAMES FOR ALTERNATIVES")

alternate_name = Path(
    reference_fields["env_kwargs_bddl_file_name"]
).name

exact_alternates = [
    p for p in LIBERO.rglob("*.bddl")
    if p.name == alternate_name
]

related = [
    p for p in available_bddl
    if "black_bowl" in p.name.lower()
    and ("plate" in p.name.lower()
         or "ramekin" in p.name.lower())
]

print("Recorded alternate basename:", alternate_name)

print("Exact alternate files in local LIBERO tree:")
for path in exact_alternates:
    print(" ", path)

if not exact_alternates:
    print("  NONE FOUND")

print("Related task filename candidates:")

for path in related[:30]:
    print(" ", path.name)

print(
    "NOTE: related filenames are not automatically "
    "equivalent task definitions."
)


section("5. TRACE BDDL PATH HANDLING IN LIBERO SOURCE")

source_records = {}

for label, path in SOURCE_PATHS.items():
    if not path.is_file():
        print("SOURCE MISSING:", label, path)
        continue

    contents = path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    source_lines = contents.splitlines()

    matching = [
        index
        for index, line in enumerate(source_lines)
        if any(
            marker in line.lower()
            for marker in SOURCE_MARKERS
        )
    ]

    excerpts = []

    for index in matching[:10]:
        lo = max(0, index - 3)
        hi = min(len(source_lines), index + 5)

        excerpts.append(
            "\n".join(
                f"{i + 1}: {source_lines[i]}"
                for i in range(lo, hi)
            )
        )

    source_records[label] = {
        "path": str(path),
        "sha256": checksum(path),
        "matching_lines": [i + 1 for i in matching],
        "excerpts": excerpts,
    }

    print("\nSOURCE:", label)
    print("Matching lines:", len(matching))

    for excerpt in excerpts[:5]:
        print("---")
        print(excerpt[:1400])


section("6. ASSESS RECONSTRUCTION READINESS")

same_reference = (
    reference_fields["hdf5_data_bddl_file_name"]
    == reference_fields["env_kwargs_bddl_file_name"]
)

alternate_resolved = bool(exact_alternates)

print("Recorded BDDL references identical:", same_reference)
print("Original HDF5 BDDL file available: YES")
print("Exact alternate BDDL file available:",
      "YES" if alternate_resolved else "NO")

print("Task-definition equivalence: UNVERIFIED")
print("Recorded initialization reconstruction: UNVERIFIED")
print("Controller runtime compatibility: UNVERIFIED")
print("Camera pipeline local parity: VERIFIED IN BLOCK 3E")
print("Training-time preprocessing provenance: UNVERIFIED")
print("Simulator rollout: NOT PERFORMED")
print("Action adapter: NOT AUTHORIZED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED SCIENTIFIC EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "bddl_provenance_and_reconstruction",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "BDDL_PROVENANCE_STATIC_AUDIT_COMPLETED",
    "previous_local_observation_parity_verified": True,
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": "demo_0",
    "recorded_action_shape": [98, 7],
    "recorded_environment": {
        "env_name": env_args.get("env_name"),
        "problem_name": env_args.get("problem_name"),
        "controller_type":
            env_kwargs.get(
                "controller_configs", {}
            ).get("type"),
        "control_frequency":
            env_kwargs.get("control_freq"),
        "camera_names":
            env_kwargs.get("camera_names"),
    },
    "metadata_references": reference_records,
    "recorded_bddl_references_identical": same_reference,
    "available_bddl_definition": {
        "path": str(main_path),
        "sha256": checksum(main_path),
        "line_count": len(lines),
        "headers": headers,
    },
    "alternate_bddl_basename": alternate_name,
    "exact_alternate_file_matches": [
        str(p) for p in exact_alternates
    ],
    "related_filename_candidates": [
        str(p) for p in related[:30]
    ],
    "environment_source_inspections": source_records,
    "episode_attribute_names": episode_attribute_names,
    "bddl_task_equivalence_verified": False,
    "original_environment_initialization_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "controller_runtime_compatibility_verified": False,
    "original_training_preprocessing_verified": False,
    "model_to_controller_calibration_verified": False,
    "live_rollout_authorized": False,
    "action_adapter_authorized": False,
    "observation_values_read": False,
    "expert_action_values_read": False,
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
) as f:
    json.dump(evidence, f, indent=2)
    f.write("\n")

require(
    current_status()
    == expected | {"?? " + OUTPUT},
    "Unexpected repository changes after audit",
)

print("PASS: BDDL provenance evidence saved")
print("PASS: original demonstration unchanged")
print("PASS: no observation or expert action values read")
print("PASS: no simulator import or robot actions")
print("PASS: no model inference or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 3F BDDL AUDIT COMPLETE")
