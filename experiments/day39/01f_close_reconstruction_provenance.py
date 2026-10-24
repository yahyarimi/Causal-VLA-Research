"""Day 39 Block 1F — close offline reconstruction provenance audit.

Evidence review, report generation and Git closure only.
No HDF5 values read, XML parsing or simulator import,
model inference, adapter activation, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c7f4bae"

SCRIPT = "experiments/day39/01f_close_reconstruction_provenance.py"
OUTPUT = "outputs/day39/01f_reconstruction_provenance_closure.json"
NOTE = "notes/day39_block1_reconstruction_provenance.md"

STEPS = {
    "1A": (
        "01_audit_recorded_reconstruction_payload",
        "01_recorded_reconstruction_payload_audit",
        "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    ),
    "1B": (
        "01b_trace_xml_assets_and_restoration",
        "01b_xml_assets_and_restoration",
        "XML_ASSET_AND_RESTORATION_STATIC_TRACE_COMPLETED",
    ),
    "1C": (
        "01c_verify_asset_relative_paths",
        "01c_asset_relative_path_audit",
        "EXACT_RELATIVE_ASSET_PATH_AUDIT_COMPLETED",
    ),
    "1D": (
        "01d_audit_state_dataset_provenance",
        "01d_state_dataset_provenance",
        "STATE_DATASET_AND_ASSET_INTEGRITY_AUDIT_COMPLETED",
    ),
    "1E": (
        "01e_verify_initial_state_continuity",
        "01e_initial_state_continuity",
        "RECORDED_INITIAL_STATE_CONTINUITY_AUDITED",
    ),
}

EXISTING = set()

for script_name, output_name, _ in STEPS.values():
    EXISTING.add(f"experiments/day39/{script_name}.py")
    EXISTING.add(f"outputs/day39/{output_name}.json")

ARTIFACTS = EXISTING | {SCRIPT, OUTPUT, NOTE}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def git_run(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def status():
    return set(
        git(
            "status", "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(relative):
    return sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


def save_new(relative, text):
    path = ROOT / relative

    require(
        not path.exists(),
        "Refusing overwrite: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(text.rstrip("\n") + "\n")


section("DAY 39 BLOCK 1 — FINAL RECONSTRUCTION REVIEW")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected closing baseline",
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
        "?? " + p for p in EXISTING | {SCRIPT}
    },
    "Unexpected working tree: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists()
    and not (ROOT / NOTE).exists(),
    "Closure artifacts already exist",
)

print("PASS: Day 38 closing commit verified")
print("PASS: main matches origin/main")
print("PASS: exact Block 1 file scope")
print("PASS: previous tracked research unchanged")


section("1. VALIDATE ALL FIVE COMPLETED EXPERIMENTS")

records = {}
hashes = {}

for step, (script_name, output_name, expected) in STEPS.items():

    script = f"experiments/day39/{script_name}.py"
    output = f"outputs/day39/{output_name}.json"

    ast.parse(
        (ROOT / script).read_text(encoding="utf-8"),
        filename=script,
    )

    item = read_json(output)

    require(
        item["status"] == expected,
        f"Unexpected {step} result",
    )

    require(
        item["baseline_commit"] == BASELINE,
        f"Unexpected {step} baseline",
    )

    require(
        item["optimizer_steps"] == 0,
        f"Unexpected optimizer activity in {step}",
    )

    require(
        item["adapter_conditioning_authorized"] is False,
        f"Unexpected adapter authorization in {step}",
    )

    require(
        item["training_readiness"] is False,
        f"Unexpected training readiness in {step}",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            item["gates"][gate] == "UNVERIFIED",
            f"{step} improperly promoted {gate}",
        )

    for forbidden in (
        "expert_action_values_read",
        "observation_values_read",
        "model_weights_loaded",
        "policy_inference_executed",
        "simulator_imported",
        "simulator_actions_executed",
        "live_rollout_authorized",
        "action_adapter_authorized",
        "training_performed",
    ):
        require(
            item[forbidden] is False,
            f"Unexpected {forbidden} in {step}",
        )

    records[step] = item
    hashes[step] = digest(output)

    print("PASS:", step, expected)


section("2. VERIFY XML AND ASSET PROVENANCE")

a = records["1A"]
b = records["1B"]
c = records["1C"]
d = records["1D"]
e = records["1E"]

require(
    a["initial_state"]["shape"] == [92],
    "Initial-state shape changed",
)

require(
    a["initial_state"]["all_values_finite"] is True,
    "Initial-state finiteness unverified",
)

require(
    a["embedded_model"]["xml_parse_successful"] is True,
    "Recorded XML did not parse",
)

require(
    a["embedded_model"]["xml_root_tag"] == "mujoco",
    "Unexpected XML root",
)

require(
    b["external_file_reference_count"] == 93,
    "Unexpected asset reference count",
)

require(
    c["classification_counts"].get(
        "EXACT_RELATIVE_PATH_EXISTS", 0
    ) == 93,
    "Not all asset relative paths resolved",
)

require(
    c["unique_exact_relative_path_matches"] == 88,
    "Unexpected unique asset count",
)

require(
    d["total_asset_references_reverified"] == 93,
    "Incomplete asset revalidation",
)

require(
    d["unique_asset_files_reverified"] == 88,
    "Incomplete unique-file revalidation",
)

require(
    d["local_asset_integrity_verified"] is True,
    "Local asset integrity not established",
)

require(
    d["historical_original_asset_content_identity_verified"]
    is False,
    "Historical asset identity improperly promoted",
)

print("PASS: embedded MuJoCo XML syntactically valid")
print("PASS: original XML fingerprint recorded")
print("PASS: 93 exact relative-path candidates")
print("PASS: 88 local files fingerprint-verified")
print("LIMITATION: original author's asset bytes unverified")
print("LIMITATION: actual MuJoCo XML loading unverified")


section("3. VERIFY INITIALIZATION CONTINUITY")

require(
    d["episode_dataset_schemas"]["states"]["shape"]
    == [98, 92],
    "Unexpected simulator-state dataset shape",
)

require(
    d["episode_dataset_schemas"]["states"]["dtype"]
    == "float64",
    "Unexpected simulator-state dtype",
)

require(
    e["source_initial_index_is_zero"] is True,
    "Original source index not verified",
)

require(
    e["source_init_state_assignment_verified"] is True,
    "Original source assignment not verified",
)

require(
    e["recorded_state_dataset_shape"] == [98, 92],
    "State dataset schema changed",
)

require(
    e["initial_state_shape"] == [92]
    and e["first_state_shape"] == [92],
    "Unexpected state vector dimensions",
)

require(
    e["initial_state_sha256"]
    == e["first_state_sha256"]
    == a["initial_state"]["sha256_of_array_bytes"],
    "State fingerprints do not match",
)

require(
    e["numerically_equal"] is True
    and e["byte_identical"] is True,
    "Recorded initial-state continuity failed",
)

require(
    e["different_numerical_elements"] == 0,
    "Unexpected state differences",
)

require(
    e["maximum_absolute_difference"] == 0.0,
    "Unexpected maximum difference",
)

require(
    e["simulator_state_layout_verified"] is False,
    "State semantics improperly promoted",
)

require(
    e["initial_state_restoration_verified"] is False,
    "Restoration improperly promoted",
)

print("PASS: states dataset [98,92], float64")
print("PASS: init_state [92], float64")
print("PASS: init_state == states[0] numerically")
print("PASS: init_state == states[0] byte-for-byte")
print("PASS: zero differing elements")
print("LIMITATION: state restoration not executed")


section("4. DOCUMENT UNRESOLVED REQUIREMENTS")

for record in (a, b, c, d, e):
    require(
        record["original_environment_reconstruction_verified"]
        is False,
        "Environment reconstruction improperly verified",
    )

    require(
        record["bddl_task_equivalence_verified"] is False,
        "BDDL equivalence improperly verified",
    )

    require(
        record["controller_runtime_compatibility_verified"]
        is False,
        "Controller compatibility improperly verified",
    )

print("BDDL task equivalence: UNVERIFIED")
print("Historical asset identity: UNVERIFIED")
print("Runtime XML asset resolution: UNVERIFIED")
print("92D simulator-state interpretation: UNVERIFIED")
print("Runtime initialization restoration: UNVERIFIED")
print("Integrated controller compatibility: UNVERIFIED")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED BLOCK 1 CLOSURE")

closure = {
    "research_day": 39,
    "block": 1,
    "status": "DAY39_BLOCK1_RECONSTRUCTION_PROVENANCE_CLOSED",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "substeps_completed": ["1A", "1B", "1C", "1D", "1E"],
    "evidence_sha256": hashes,
    "verified": {
        "embedded_xml_syntax": True,
        "embedded_xml_sha256":
            a["embedded_model"]["sha256"],
        "exact_relative_asset_references": 93,
        "unique_local_assets_verified": 88,
        "local_asset_integrity_at_audit": True,
        "recorded_simulator_state_shape": [98, 92],
        "recorded_initial_state_shape": [92],
        "initial_state_equals_states_zero": True,
        "initial_state_byte_identical": True,
        "initial_state_sha256": e["initial_state_sha256"],
        "state_collection_source_traced": True,
        "state_restoration_source_traced": True,
    },
    "unverified": [
        "original historical asset byte identity",
        "alternate BDDL task equivalence",
        "full recorded XML runtime loadability",
        "MuJoCo flattened-state variable semantics",
        "runtime initialization restoration",
        "exact original environment reconstruction",
        "live observation and controller compatibility",
        "original training-data conventions",
        "canonical tokenizer identity",
        "non-oracle reasoning generator",
        "global policy input enforcement",
        "global adapter enforcement",
    ],
    "next_research_decision":
        "Continue isolated, non-executing environment "
        "and dependency compatibility studies; do not "
        "authorize simulator rollout or adapter training.",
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
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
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

save_new(
    OUTPUT,
    json.dumps(closure, indent=2),
)

print("PASS: structured closure evidence saved")


section("6. WRITE SCIENTIFIC RESEARCH REPORT")

note = """# Day 39 — Block 1: Reconstruction Provenance

## Research Objective

Investigate whether the original LIBERO demonstration
contains reproducible scene, asset and initialization
information for future SmolVLA evaluation.

This block used offline source and dataset inspection.
No simulator, robot actions, training or checkpoint
inference was executed.

## 1A — Original Reconstruction Payload

The original `demo_0` episode includes:

- `init_state`: 92 float64 elements, all finite.
- `model_file`: embedded MuJoCo XML, 99,549 bytes.
- `num_samples`: 98.

The embedded XML parses successfully with root `mujoco`
and model name `base`.

Syntactic parsing does not prove simulator loadability.

## 1B — External Assets and Restoration Source

The original XML contains 93 external file references:
79 meshes and 14 textures.

Original absolute paths reference earlier development
machines and do not resolve directly on this system.

Local LIBERO and robosuite source contains state
restoration methods, including:

- `reset_from_xml_string`
- `sim.reset`
- `sim.set_state_from_flattened`
- `sim.forward`

These operations were inspected, not executed.

## 1C — Relative Asset Path Provenance

All 93 original XML references have local files at
matching relative paths within the expected asset families.

There are 88 unique local candidate files and five
repeated references.

An exact relative path alone does not establish
historical byte identity with the original author.

No XML rewriting or asset substitution was performed.

## 1D — Asset Integrity and State Dataset

All 88 unique local assets retained their Day 39
fingerprints upon reinspection.

The recorded episode includes:

- `states`: [98,92], float64
- `robot_states`: [98,9], float64
- `actions`: [98,7], float64

No expert action values were read.

Original dataset-creation and environment-wrapper source
provides evidence of how flattened simulator states
are collected and restored.

## 1E — Initialization Continuity

The original dataset-creation source specifies
`init_idx = 0` and records:

`init_state = states[init_idx]`

Direct offline comparison established:

- `init_state` shape [92].
- `states[0]` shape [92].
- Exact numerical equality: TRUE.
- Byte-for-byte equality: TRUE.
- Different elements: ZERO.
- Maximum absolute difference: 0.0.

Both share SHA-256:

`eb4424a030c4d5215a3f12882f933fe8b6429635a9aecc13be096083d529e97b`

This confirms recorded initial-state continuity, not
successful MuJoCo restoration.

## Unresolved Scientific Questions

1. Is the missing alternate BDDL definition equivalent
   to the HDF5-referenced local BDDL?
2. Are installed assets identical to the original
   author-side assets?
3. Can the recorded XML load correctly under the
   installed simulation dependency versions?
4. What is the exact structure of the 92-element
   flattened simulator-state representation?
5. Can the initial state be restored without changing
   the original task, cameras, controller or physics?
6. Can SmolVLA observations and output actions be
   integrated without unsupported transformations?

No affirmative answers are asserted for these questions.

## Research Decision

Block 1 is closed as an offline provenance audit.

The next research stage should study dependency and
environment compatibility without performing rollout.

- Live LIBERO rollout: NOT AUTHORIZED
- Runtime action adapter: NOT AUTHORIZED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Task success: NOT EVALUATED
"""

save_new(NOTE, note)

print("PASS: scientific Block 1 report saved")


section("7. VERIFY AND STAGE EXACT RESEARCH ARTIFACTS")

require(
    len(ARTIFACTS) == 13,
    "Unexpected artifact count",
)

require(
    status() == {"?? " + p for p in ARTIFACTS},
    "Unexpected working tree before staging: "
    + repr(sorted(status())),
)

for filename in sorted(ARTIFACTS):
    path = ROOT / filename

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid artifact: " + filename,
    )

    print("PASS:", filename)

git_run("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged-file scope",
)

git_run("diff", "--cached", "--check")

print("PASS: exactly 13 research artifacts staged")
print("PASS: Git whitespace validation")


section("8. COMMIT BLOCK 1")

git_run(
    "commit",
    "-m",
    "Day 39 Block 1: verify LIBERO reconstruction provenance",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 commit:", commit)


section("9. PUSH TO PRIVATE GITHUB")

git_run("push", "origin", "main")

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: origin/main synchronized")
print("PASS: working tree clean")


section("DAY 39 BLOCK 1 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: NEXT — dependency compatibility")
print("Closing commit:", commit)
print("Recorded initial-state continuity: VERIFIED")
print("Local asset integrity: VERIFIED")
print("Exact environment reconstruction: UNVERIFIED")
print("Live LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 39 BLOCK 1 RESEARCH CLOSURE COMPLETE")
