"""Day 39 Block 1A — recorded reconstruction payload audit.

Inspect original episode initialization and embedded model
description without launching LIBERO or executing robot actions.

No expert-action values, observation images, model weights,
inference, adapter activation, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess
import xml.etree.ElementTree as ET

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

BASELINE = "c7f4bae"

SCRIPT = (
    "experiments/day39/"
    "01_audit_recorded_reconstruction_payload.py"
)

OUTPUT = (
    "outputs/day39/"
    "01_recorded_reconstruction_payload_audit.json"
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
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 39 BLOCK 1A — RECONSTRUCTION PAYLOAD AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 38 closing commit",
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
    git_status() == {"?? " + SCRIPT},
    "Unexpected repository changes: "
    + repr(sorted(git_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

day38 = load_json(
    "outputs/day38/04b_day38_closure.json"
)

block3 = load_json(
    "outputs/day38/03g_reconstruction_assets_audit.json"
)

require(
    day38["status"] == "DAY38_ALL_FOUR_BLOCKS_CLOSED",
    "Day 38 not closed",
)

require(
    day38["blocks_closed"] == [1, 2, 3, 4],
    "Day 38 block record incomplete",
)

require(
    block3["status"]
    == "RECONSTRUCTION_ASSET_DESCRIPTORS_AUDITED",
    "Prior reconstruction audit incomplete",
)

require(
    block3["episode"] == "demo_0",
    "Unexpected recorded episode",
)

require(
    day38["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    day38["rollout_authorized"] is False,
    "Rollout unexpectedly authorized",
)

require(
    day38["adapter_conditioning_authorized"] is False,
    "Adapter unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        day38["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Day 38 commit verified")
print("PASS: main synchronized with origin/main")
print("PASS: previous research closure verified")
print("PASS: exact new artifact scope verified")
print("PASS: scientific restrictions preserved")


section("1. VERIFY SOURCE HDF5 AND BDDL PROVENANCE")

hdf5_path = Path(block3["original_hdf5_path"])

bddl_path = Path(block3["available_bddl_file"])

require(
    hdf5_path.is_file(),
    "Original demonstration missing",
)

require(
    bddl_path.is_file(),
    "Previously inspected BDDL file missing",
)

current_bddl_sha256 = checksum(bddl_path)

require(
    current_bddl_sha256
    == block3["available_bddl_sha256"],
    "Original BDDL fingerprint changed",
)

print("Original demonstration:", hdf5_path.name)
print("Recorded episode: demo_0")
print("Available BDDL:", bddl_path.name)
print("BDDL SHA256:", current_bddl_sha256)
print("PASS: original BDDL integrity verified")


section("2. INSPECT RECORDED INITIALIZATION PAYLOAD")

with h5py.File(hdf5_path, "r") as handle:

    require(
        "data/demo_0" in handle,
        "Original episode missing",
    )

    episode = handle["data/demo_0"]

    require(
        all(
            name in episode.attrs
            for name in (
                "init_state",
                "model_file",
                "num_samples",
            )
        ),
        "Required reconstruction attributes missing",
    )

    # Day 39 explicitly examines initialization contents.
    # This array is NOT passed to an environment.
    initial_state = np.asarray(
        episode.attrs["init_state"]
    )

    require(
        initial_state.shape == (92,),
        "Unexpected initial-state shape",
    )

    require(
        initial_state.dtype == np.dtype("float64"),
        "Unexpected initial-state dtype",
    )

    require(
        bool(np.isfinite(initial_state).all()),
        "Initial-state array contains nonfinite values",
    )

    initial_bytes = np.ascontiguousarray(
        initial_state
    ).tobytes()

    initial_sha256 = sha256(
        initial_bytes
    ).hexdigest()

    initial_state_record = {
        "shape": list(initial_state.shape),
        "dtype": str(initial_state.dtype),
        "all_values_finite": True,
        "sha256_of_array_bytes": initial_sha256,
        "executed_in_simulator": False,
        "runtime_state_semantics_verified": False,
    }

    sample_count = int(
        episode.attrs["num_samples"]
    )

    require(
        sample_count == 98,
        "Unexpected recorded sample count",
    )

    # Read the embedded model description for static
    # XML inspection only. Never write raw XML to Git.
    model_value = episode.attrs["model_file"]

    if isinstance(model_value, np.ndarray):
        require(
            model_value.shape == (),
            "Unexpected model_file attribute shape",
        )
        model_value = model_value.item()

    require(
        isinstance(model_value, (str, bytes)),
        "Unexpected model_file content type",
    )

    if isinstance(model_value, bytes):
        model_bytes = model_value
    else:
        model_bytes = model_value.encode("utf-8")

    model_sha256 = sha256(
        model_bytes
    ).hexdigest()

    model_record = {
        "python_type": type(model_value).__name__,
        "size_bytes": len(model_bytes),
        "sha256": model_sha256,
        "xml_parse_attempted": True,
        "xml_parse_successful": False,
        "xml_root_tag": None,
        "xml_model_name": None,
        "element_counts": {},
        "contains_akita_black_bowl_token": False,
        "parse_error_type": None,
        "xml_content_saved_to_repo": False,
        "model_loaded_in_simulator": False,
    }

    try:
        xml_root = ET.fromstring(model_bytes)
    except ET.ParseError as exc:
        model_record["parse_error_type"] = (
            type(exc).__name__
        )
    else:
        model_record["xml_parse_successful"] = True
        model_record["xml_root_tag"] = xml_root.tag
        model_record["xml_model_name"] = (
            xml_root.attrib.get("model")
        )

        for tag in (
            "body",
            "joint",
            "freejoint",
            "geom",
            "site",
            "camera",
            "light",
            "actuator",
            "motor",
            "position",
            "velocity",
            "mesh",
            "texture",
            "material",
        ):
            model_record["element_counts"][tag] = len(
                xml_root.findall(".//" + tag)
            )

        model_record[
            "contains_akita_black_bowl_token"
        ] = (
            b"akita_black_bowl" in model_bytes.lower()
        )

print("Initial-state shape:", initial_state_record["shape"])
print("Initial-state dtype:", initial_state_record["dtype"])
print("All initial-state values finite: YES")
print("Initial-state SHA256:", initial_sha256)
print("Recorded sample count:", sample_count)

print("Embedded model size (bytes):",
      model_record["size_bytes"])

print("Embedded model SHA256:", model_sha256)

print(
    "XML parsed successfully:",
    model_record["xml_parse_successful"],
)

if model_record["xml_parse_successful"]:
    print("XML root:", model_record["xml_root_tag"])
    print("XML model:", model_record["xml_model_name"])
    print("XML element counts:")

    for name, count in model_record[
        "element_counts"
    ].items():
        print(f"  {name}: {count}")

    print(
        "Contains Akita black-bowl token:",
        model_record["contains_akita_black_bowl_token"],
    )
else:
    print(
        "XML parse error type:",
        model_record["parse_error_type"],
    )

print("PASS: original payload inspected offline")
print("PASS: no robot initialization performed")
print("PASS: no raw initial values or XML contents printed")


section("3. ASSESS RECONSTRUCTION EVIDENCE")

print("Original HDF5 initialization data: AVAILABLE")
print("Initial-state dimensionality: VERIFIED")
print("Initial-state values finite: VERIFIED")
print("Embedded model content fingerprint: RECORDED")

if model_record["xml_parse_successful"]:
    print("Embedded XML syntax: PARSEABLE")
else:
    print("Embedded XML syntax: NOT VERIFIED")

print("Initial-state variable interpretation: UNVERIFIED")
print("Model XML asset resolution: UNVERIFIED")
print("BDDL task equivalence: UNVERIFIED")
print("Model-to-BDDL scene equivalence: UNVERIFIED")
print("Runtime initial-state restoration: UNVERIFIED")
print("Controller runtime compatibility: UNVERIFIED")
print("Exact environment reconstruction: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE STRUCTURED DAY 39 EVIDENCE")

record = {
    "research_day": 39,
    "block": 1,
    "substep": "original_reconstruction_payload_inspection",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    "prior_day_closed": True,
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": "demo_0",
    "recorded_num_samples": sample_count,
    "available_bddl_path": str(bddl_path),
    "available_bddl_sha256": current_bddl_sha256,
    "initial_state": initial_state_record,
    "embedded_model": model_record,
    "initial_state_values_inspected_offline": True,
    "embedded_model_xml_inspected_offline": True,
    "original_hdf5_modified": False,
    "raw_model_xml_saved": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "bddl_task_equivalence_verified": False,
    "original_environment_reconstruction_verified": False,
    "initial_state_restoration_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
    "canonical_tokenizer_identity_verified": False,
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
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected research files after audit",
)

print("PASS: Day 39 reconstruction evidence saved")
print("PASS: original HDF5 and BDDL unchanged")
print("PASS: no expert actions or observation values read")
print("PASS: no pretrained model weights loaded")
print("PASS: no policy inference")
print("PASS: no simulator import or execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 1A RECONSTRUCTION AUDIT COMPLETE")
