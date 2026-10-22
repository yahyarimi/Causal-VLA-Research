"""Day 38 Block 3 — static rollout prerequisite audit.

Read-only review of:
- Conda dependency separation
- Original LIBERO HDF5 observation schemas
- BDDL file provenance and availability
- Saved SmolVLA preprocessing manifests
- Local image-preparation source candidates

No package installation, model loading, simulator import,
expert action values, rollout, adapter activation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from importlib import metadata
import ast
import json
import subprocess
import sys

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()

BASELINE = "31f7b7d"

SCRIPT = "experiments/day38/03_audit_rollout_prerequisites.py"
OUTPUT = "outputs/day38/03_rollout_prerequisites_audit.json"

LIBERO = THESIS / "third_party/LIBERO"
CHECKPOINT = THESIS / "checkpoints/smolvla_libero"

ENVS = {
    "smolvla_local": HOME / "miniconda3/envs/smolvla_local",
    "causal_vla": HOME / "miniconda3/envs/causal_vla",
}

DEPENDENCIES = {
    "robosuite",
    "mujoco",
    "mujoco-py",
    "lerobot",
    "libero",
    "bddl",
    "torch",
    "transformers",
    "h5py",
    "numpy",
    "safetensors",
    "pillow",
    "opencv-python",
    "accelerate",
    "gym",
}

POLICY_FILES = {
    "config": CHECKPOINT / "config.json",
    "preprocessor": CHECKPOINT / "policy_preprocessor.json",
    "postprocessor": CHECKPOINT / "policy_postprocessor.json",
}

SEARCH_MARKERS = (
    "resize(",
    "interpolate(",
    "image.resize",
    "image2",
    "observation.images",
    "camera",
    "preprocess",
    "data_processor_pipeline",
    "tokenizer",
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


def tree_status():
    output = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        cwd=ROOT,
        text=True,
    )
    return set(output.splitlines())


def read_json(path):
    require(
        path.is_file(),
        "Missing required evidence: " + str(path),
    )
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)
    return digest.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def site_packages(prefix):
    return sorted(
        (prefix / "lib").glob(
            "python*/site-packages"
        )
    )


def inventory_env(name, prefix):
    result = {
        "environment": name,
        "prefix": str(prefix),
        "exists": prefix.is_dir(),
        "python_executable_exists":
            (prefix / "bin/python").exists(),
        "site_packages": [],
        "dependencies": {},
        "robosuite_package_paths": [],
    }

    if not prefix.is_dir():
        return result

    for site in site_packages(prefix):
        result["site_packages"].append(str(site))

        package_dir = site / "robosuite"
        if package_dir.is_dir():
            result["robosuite_package_paths"].append(
                str(package_dir)
            )

        # Inspect distribution metadata only.
        # This does not import any listed dependency.
        for dist in metadata.distributions(
            path=[str(site)]
        ):
            name_field = dist.metadata.get("Name", "")
            normalized = name_field.lower().replace(
                "_", "-"
            )

            if normalized not in DEPENDENCIES:
                continue

            result["dependencies"][normalized] = {
                "distribution": name_field,
                "version": dist.version,
            }

    return result


section("DAY 38 BLOCK 3 — ROLLOUT PREREQUISITES AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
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
    tree_status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: "
    + repr(sorted(tree_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

block1 = read_json(
    ROOT / "outputs/day38/01g_action_contract_closure.json"
)

block2 = read_json(
    ROOT / "outputs/day38/02f_controller_semantics_closure.json"
)

require(
    block1["status"]
    == "DAY38_BLOCK1_SOURCE_METADATA_REVIEW_PASSED",
    "Block 1 not closed",
)

require(
    block2["status"]
    == "DAY38_BLOCK2_CONTROLLER_SEMANTICS_REVIEW_PASSED",
    "Block 2 not closed",
)

require(
    block2["verified"]["checkpoint_n_action_steps"] == 1,
    "Unexpected online action-selection configuration",
)

require(
    block2["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    block2["adapter_conditioning_authorized"] is False,
    "Unexpected adapter authorization",
)

for gate in ("G5", "G6", "G7"):
    require(
        block2["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Block 2 closing commit verified")
print("PASS: GitHub synchronized")
print("PASS: Block 1 and Block 2 closure evidence verified")
print("PASS: scientific restrictions preserved")


section("1. INSPECT CONDA ENVIRONMENT SEPARATION")

env_inventory = {}

for name, prefix in ENVS.items():
    result = inventory_env(name, prefix)
    env_inventory[name] = result

    print("\nENVIRONMENT:", name)
    print("Path:", prefix)
    print("Exists:", result["exists"])
    print(
        "Python executable present:",
        result["python_executable_exists"],
    )

    print("Relevant installed distributions:")

    for package, details in sorted(
        result["dependencies"].items()
    ):
        print(
            f"  {package}: {details['version']}"
        )

    print(
        "Robosuite package paths:",
        result["robosuite_package_paths"],
    )

require(
    env_inventory["smolvla_local"]["exists"],
    "Active SmolVLA environment not found",
)

require(
    env_inventory["causal_vla"]["exists"],
    "Controller environment not found",
)

print("\nActive Python:", sys.executable)
print("Python version:", sys.version.split()[0])

print(
    "NOTE: package metadata establishes presence, "
    "not successful imports or runtime compatibility."
)


section("2. INSPECT ORIGINAL DEMONSTRATION SCHEMAS")

controller_evidence = read_json(
    ROOT /
    "outputs/day38/01f_controller_contract_verification.json"
)

hdf5_path = Path(
    controller_evidence["original_hdf5_path"]
)

episode = controller_evidence["recorded_episode"]
timestep = controller_evidence["recorded_timestep"]

require(
    hdf5_path.is_file(),
    "Original demonstration unavailable",
)

require(
    episode == "demo_0" and timestep == 19,
    "Unexpected recorded observation reference",
)

observations = {
    "hdf5_path": str(hdf5_path),
    "episode": episode,
    "timestep": timestep,
    "dataset_schemas": {},
    "observations_group_found": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
}

with h5py.File(hdf5_path, "r") as handle:
    group_name = f"data/{episode}/obs"

    if group_name in handle:
        obs_group = handle[group_name]

        require(
            isinstance(obs_group, h5py.Group),
            "Unexpected observations structure",
        )

        observations["observations_group_found"] = True

        def inspect_group(group, prefix="", depth=0):
            if depth > 4:
                return

            for key in sorted(group.keys()):
                item = group[key]
                label = prefix + key

                if isinstance(item, h5py.Dataset):
                    observations[
                        "dataset_schemas"
                    ][label] = {
                        "shape": list(item.shape),
                        "dtype": str(item.dtype),
                        "compression": item.compression,
                        "values_read": False,
                    }

                elif isinstance(item, h5py.Group):
                    inspect_group(
                        item,
                        label + "/",
                        depth + 1,
                    )

        inspect_group(obs_group)

print(
    "Observation group found:",
    observations["observations_group_found"],
)

print(
    "Recorded observation datasets:",
    len(observations["dataset_schemas"]),
)

for name, schema in observations[
    "dataset_schemas"
].items():
    print(
        f"  {name}: {schema['shape']} "
        f"({schema['dtype']})"
    )

print("PASS: demonstration opened read-only")
print("PASS: observation schemas inspected")
print("PASS: no expert actions or observation values read")


section("3. CHECK BDDL FILE PROVENANCE")

bddl = controller_evidence["bddl_references"]

bddl_checks = {}

for label, reference in bddl.items():
    if not (
        isinstance(reference, str)
        and reference.endswith(".bddl")
    ):
        continue

    basename = Path(reference).name

    candidate_paths = [
        LIBERO / reference,
        LIBERO / "libero" / reference,
        LIBERO / "libero/libero/bddl_files/libero_spatial"
        / basename,
    ]

    matches = sorted({
        path.resolve()
        for path in candidate_paths
        if path.is_file()
    }, key=str)

    bddl_checks[label] = {
        "original_reference": reference,
        "matches": [
            {
                "path": str(path),
                "sha256": file_sha(path),
                "size_bytes": path.stat().st_size,
            }
            for path in matches
        ],
        "resolved": bool(matches),
    }

    print("\nReference:", label)
    print("Original:", reference)

    if matches:
        for path in matches:
            print("Resolved:", path)
            print("SHA256:", file_sha(path))
    else:
        print("NOT FOUND at recorded path candidates")

print(
    "\nIMPORTANT: matching a task filename does "
    "not prove equivalence to a missing BDDL file."
)


section("4. CHECK POLICY CONFIGURATION AND PROCESSORS")

policy_files = {}

for label, path in POLICY_FILES.items():
    require(
        path.is_file(),
        "Missing checkpoint metadata: " + str(path),
    )

    data = read_json(path)

    policy_files[label] = {
        "path": str(path),
        "sha256": file_sha(path),
        "top_level_keys": sorted(data.keys()),
    }

    print("\nMANIFEST:", label)
    print("Path:", path)
    print("Top-level keys:", sorted(data.keys()))
    print("SHA256:", policy_files[label]["sha256"])

config = read_json(POLICY_FILES["config"])

require(
    config["chunk_size"] == 50,
    "Unexpected checkpoint chunk size",
)

require(
    config["n_action_steps"] == 1,
    "Unexpected checkpoint execution steps",
)

visual_features = {}

for key, value in config[
    "input_features"
].items():
    if value.get("type") == "VISUAL":
        visual_features[key] = value["shape"]

require(
    len(visual_features) == 2,
    "Unexpected number of visual model inputs",
)

require(
    all(
        shape == [3, 256, 256]
        for shape in visual_features.values()
    ),
    "Unexpected model image dimensions",
)

print("\nModel visual features:")

for name, shape in visual_features.items():
    print(" ", name, shape)

print("Checkpoint chunk_size:", config["chunk_size"])
print("Checkpoint n_action_steps:", config["n_action_steps"])

print(
    "NOTE: manifest existence does not establish "
    "the provenance of every image transformation."
)


section("5. LOCATE IMAGE-PREPROCESSING SOURCE CANDIDATES")

candidate_sources = []

for folder in (
    ROOT / "experiments/day31",
    ROOT / "experiments/day36",
    ROOT / "experiments/day37",
):
    if folder.is_dir():
        candidate_sources.extend(
            folder.glob("*.py")
        )

source_matches = []

for path in sorted(set(candidate_sources)):
    if not path.is_file():
        continue

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()

    matches = [
        {
            "line": i + 1,
            "text": line.strip()[:210],
        }
        for i, line in enumerate(lines)
        if any(
            marker in line.lower()
            for marker in SEARCH_MARKERS
        )
    ]

    if not matches:
        continue

    info = {
        "path": str(path),
        "sha256": file_sha(path),
        "matching_lines": matches[:35],
        "match_count": len(matches),
    }

    source_matches.append(info)

    print("\nSOURCE:", path.relative_to(ROOT))
    print("Matching lines:", len(matches))

    for item in matches[:8]:
        print(
            f"  L{item['line']}: {item['text']}"
        )

print(
    "\nCandidate preprocessing sources:",
    len(source_matches),
)

print(
    "NOTE: these are candidate implementation references; "
    "the exact recorded-image-to-checkpoint transformation "
    "remains subject to verification."
)


section("6. CHECK LOCAL TOKENIZER ASSET PRESENCE")

tokenizer_root = (
    THESIS /
    "checkpoints/smolvlm_backbone_assets"
)

tokenizer_names = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
    "preprocessor_config.json",
)

tokenizer_assets = {}

for name in tokenizer_names:
    path = tokenizer_root / name

    tokenizer_assets[name] = {
        "exists": path.is_file(),
        "sha256": file_sha(path)
        if path.is_file()
        else None,
    }

    print(
        name,
        "PRESENT" if path.is_file() else "ABSENT",
    )

print(
    "NOTE: asset presence does not verify canonical "
    "tokenizer identity or original training provenance."
)


section("7. REPRODUCIBILITY STATUS")

print("Recorded controller metadata: VERIFIED")
print("Saved policy action contract: VERIFIED")
print("Conda dependency inventory: INSPECTED")
print("HDF5 observation schemas: INSPECTED")
print("BDDL file candidates: INSPECTED")
print("Checkpoint processing manifests: INSPECTED")
print("Camera-to-policy mapping: REQUIRES REVIEW")
print("Exact image transform provenance: UNVERIFIED")
print("Runtime environment reconstruction: UNVERIFIED")
print("Original training provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Controller calibration: UNVERIFIED")
print("Closed-loop rollout: NOT PERFORMED")
print("LIBERO task success: NOT EVALUATED")
print("Action adapter activation: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("8. SAVE STRUCTURED BLOCK 3 EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "environment_dataset_preprocessing_prerequisites",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "ROLLOUT_PREREQUISITES_STATIC_AUDIT_COMPLETED",
    "block1_closed": True,
    "block2_closed": True,
    "conda_environments": env_inventory,
    "recorded_hdf5_observations": observations,
    "bddl_checks": bddl_checks,
    "checkpoint_manifests": policy_files,
    "model_visual_features": visual_features,
    "preprocessing_source_candidates": source_matches,
    "tokenizer_asset_presence": tokenizer_assets,
    "controller_runtime_compatibility_verified": False,
    "exact_image_transform_provenance_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "original_training_provenance_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "camera_mapping_verified": False,
    "live_rollout_authorized": False,
    "action_adapter_authorized": False,
    "model_to_controller_calibration_verified": False,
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
    "x",
    encoding="utf-8",
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    tree_status()
    == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository changes after audit",
)

print("PASS: structured Block 3 evidence saved")
print("PASS: prior research commits unchanged")
print("PASS: no package installations")
print("PASS: no model loading or inference")
print("PASS: no expert action or observation values read")
print("PASS: no simulator import or execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: repository baseline unchanged")

section("DAY 38 BLOCK 3 — STEP 1 COMPLETE")
