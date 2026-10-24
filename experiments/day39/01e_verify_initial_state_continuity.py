"""Day 39 Block 1E: verify recorded initial-state continuity.

Read only:
- demo_0.attrs["init_state"]
- demo_0["states"][0]

No expert actions, camera observations, robot actions,
simulator imports, inference, adapters, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import re
import subprocess

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
BASELINE = "c7f4bae"

SCRIPT = (
    "experiments/day39/"
    "01e_verify_initial_state_continuity.py"
)

OUTPUT = (
    "outputs/day39/"
    "01e_initial_state_continuity.json"
)

PREVIOUS_STEPS = {
    "01_audit_recorded_reconstruction_payload":
        "01_recorded_reconstruction_payload_audit",
    "01b_trace_xml_assets_and_restoration":
        "01b_xml_assets_and_restoration",
    "01c_verify_asset_relative_paths":
        "01c_asset_relative_path_audit",
    "01d_audit_state_dataset_provenance":
        "01d_state_dataset_provenance",
}

SOURCE = (
    THESIS /
    "third_party/LIBERO/scripts/create_dataset.py"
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


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def load(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def tensor_hash(array):
    return sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 39 BLOCK 1E — INITIAL-STATE CONTINUITY")

existing = set()

for script_name, output_name in PREVIOUS_STEPS.items():
    existing.add(
        f"experiments/day39/{script_name}.py"
    )
    existing.add(
        f"outputs/day39/{output_name}.json"
    )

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
    status() == {
        "?? " + name
        for name in existing | {SCRIPT}
    },
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

a = load(
    "outputs/day39/"
    "01_recorded_reconstruction_payload_audit.json"
)

d = load(
    "outputs/day39/"
    "01d_state_dataset_provenance.json"
)

require(
    a["status"]
    == "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    "Block 1A evidence incomplete",
)

require(
    d["status"]
    == "STATE_DATASET_AND_ASSET_INTEGRITY_AUDIT_COMPLETED",
    "Block 1D evidence incomplete",
)

require(
    a["baseline_commit"] == BASELINE
    and d["baseline_commit"] == BASELINE,
    "Evidence baseline mismatch",
)

require(
    d["episode_dataset_schemas"]["states"]["shape"]
    == [98, 92],
    "Recorded state schema changed",
)

require(
    d["recorded_initial_state_shape"] == [92],
    "Recorded initial-state shape changed",
)

for record in (a, d):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer activity",
    )
    require(
        record["adapter_conditioning_authorized"]
        is False,
        "Adapter authorization changed",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate unexpectedly promoted",
        )

print("PASS: Git baseline verified")
print("PASS: Day 39 evidence chain verified")
print("PASS: exact untracked artifact scope")
print("PASS: scientific restrictions unchanged")


section("1. VERIFY ORIGINAL DATASET-CREATION SOURCE")

require(
    SOURCE.is_file(),
    "LIBERO dataset-creation source missing",
)

source_bytes = SOURCE.read_bytes()
source_text = source_bytes.decode("utf-8")

ast.parse(
    source_text,
    filename=str(SOURCE),
)

require(
    re.search(
        r"\binit_idx\s*=\s*0\b",
        source_text,
    ) is not None,
    "Original initial-state index assignment missing",
)

require(
    re.search(
        r"""ep_data_grp\.attrs\[\s*['"]init_state['"]\s*\]"""
        r"\s*=\s*states\[\s*init_idx\s*\]",
        source_text,
    ) is not None,
    "Original init_state assignment missing",
)

require(
    re.search(
        r"""ep_data_grp\.create_dataset\(\s*['"]states['"]"""
        r"\s*,\s*data\s*=\s*states\s*\)",
        source_text,
    ) is not None,
    "Original state dataset assignment missing",
)

source_sha256 = sha256(source_bytes).hexdigest()

print("PASS: LIBERO source parses")
print("PASS: source sets init_idx = 0")
print("PASS: source saves init_state = states[init_idx]")
print("PASS: source saves the states dataset")
print("Source SHA256:", source_sha256)


section("2. READ ONLY THE TWO ALLOWED STATE ARRAYS")

hdf5_path = Path(a["original_hdf5_path"])

require(
    hdf5_path.is_file(),
    "Original demonstration missing",
)

with h5py.File(hdf5_path, "r") as handle:
    episode = handle["data/demo_0"]

    states_dataset = episode["states"]

    require(
        states_dataset.shape == (98, 92),
        "Recorded state dataset shape mismatch",
    )

    require(
        states_dataset.dtype == np.dtype("float64"),
        "Unexpected state dataset dtype",
    )

    # Explicitly restricted to the first state only.
    first_state = np.asarray(
        states_dataset[0],
        dtype=np.float64,
    )

    initial_state = np.asarray(
        episode.attrs["init_state"],
        dtype=np.float64,
    )

require(
    first_state.shape == (92,)
    and initial_state.shape == (92,),
    "State-vector dimensionality mismatch",
)

require(
    bool(np.isfinite(first_state).all())
    and bool(np.isfinite(initial_state).all()),
    "Nonfinite values in recorded states",
)

initial_hash = tensor_hash(initial_state)
first_hash = tensor_hash(first_state)

require(
    initial_hash
    == a["initial_state"]["sha256_of_array_bytes"],
    "Original initial-state fingerprint changed",
)

equal_exactly = bool(
    np.array_equal(initial_state, first_state)
)

equal_bytes = bool(
    np.ascontiguousarray(initial_state).tobytes()
    == np.ascontiguousarray(first_state).tobytes()
)

difference = np.abs(initial_state - first_state)

max_absolute_difference = float(
    difference.max()
)

different_elements = int(
    np.count_nonzero(
        initial_state != first_state
    )
)

print("Initial-state shape:", list(initial_state.shape))
print("First recorded state shape:", list(first_state.shape))

print("Initial-state SHA256:", initial_hash)
print("First-state SHA256:", first_hash)

print("Exact numerical equality:", equal_exactly)
print("Byte-for-byte equality:", equal_bytes)

print(
    "Different numerical elements:",
    different_elements,
)

print(
    "Maximum absolute difference:",
    max_absolute_difference,
)

if equal_exactly and equal_bytes:
    print(
        "PASS: recorded init_state and states[0] "
        "are exactly identical"
    )
else:
    print(
        "FINDING: recorded init_state differs from "
        "states[0]; provenance requires investigation"
    )

print("PASS: only two 92-element state arrays accessed")
print("PASS: no other time steps or dataset values read")


section("3. INTERPRET SCIENTIFIC EVIDENCE")

print(
    "Dataset-creation source mapping: VERIFIED STATICALLY"
)

if equal_exactly and equal_bytes:
    continuity = "EXACT_BYTE_AND_NUMERICAL_MATCH"
else:
    continuity = "MISMATCH_REQUIRES_INVESTIGATION"

print("Recorded initial-state continuity:", continuity)

print("Simulator state layout: UNVERIFIED")
print("92D variable interpretation: UNVERIFIED")
print("Actual state restoration: NOT PERFORMED")
print("Recorded XML runtime loading: UNVERIFIED")
print("Historical asset identity: UNVERIFIED")
print("Alternate BDDL equivalence: UNVERIFIED")
print("Environment reconstruction: UNVERIFIED")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE STRUCTURED CONTINUITY EVIDENCE")

record = {
    "research_day": 39,
    "block": 1,
    "substep":
        "recorded_initial_state_to_first_state_continuity",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "RECORDED_INITIAL_STATE_CONTINUITY_AUDITED",
    "source_script": str(SOURCE),
    "source_script_sha256": source_sha256,
    "source_initial_index_is_zero": True,
    "source_init_state_assignment_verified": True,
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": "demo_0",
    "recorded_state_dataset_shape": [98, 92],
    "initial_state_shape": [92],
    "first_state_shape": [92],
    "initial_state_sha256": initial_hash,
    "first_state_sha256": first_hash,
    "numerically_equal": equal_exactly,
    "byte_identical": equal_bytes,
    "different_numerical_elements": different_elements,
    "maximum_absolute_difference":
        max_absolute_difference,
    "continuity_classification": continuity,
    "initial_state_values_read_offline": True,
    "first_recorded_simulator_state_read_offline": True,
    "other_simulator_time_steps_read": False,
    "raw_state_values_printed": False,
    "raw_state_values_saved_to_repo": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "simulator_state_layout_verified": False,
    "initial_state_restoration_verified": False,
    "original_environment_reconstruction_verified": False,
    "bddl_task_equivalence_verified": False,
    "runtime_asset_resolution_verified": False,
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
        "?? " + name
        for name in existing | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after audit",
)

print("PASS: Block 1E evidence saved")
print("PASS: original demonstration unchanged")
print("PASS: prior research artifacts unchanged")
print("PASS: no expert actions or observation values read")
print("PASS: no model or simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 1E CONTINUITY AUDIT COMPLETE")
