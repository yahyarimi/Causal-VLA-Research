"""Day 27 Block 1: observation-source inventory and trust-boundary audit.

Static source verification only.
No HDF5 payload loading, model loading, optimization, or training.
"""

from pathlib import Path
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "83c74ea"

SCRIPT = "experiments/day27/01_close_observation_source_audit.py"
EVIDENCE = "outputs/day27/01_observation_source_audit.json"
NOTE = "notes/day27_block1_observation_source_audit.md"

NATIVE = "experiments/day23/05_native_loss_adapter_gradient.py"
TEMPORAL = "src/reasoning/temporal_provenance.py"
INFERENCE = "src/reasoning/inference_source_boundary.py"
PREVIOUS = "outputs/day26/04_final_gate_review.json"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args], cwd=ROOT, check=True
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 27 BLOCK 1 — SOURCE AUDIT AND GIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 26 closing commit"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected working-tree changes"
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes"
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Day 26 closing commit verified")
print("PASS: existing research unchanged")


section("1. VERIFY DIRECT LIBERO READER")

native_path = ROOT / NATIVE

require(native_path.is_file(), "Native LIBERO source missing")

source = native_path.read_text(encoding="utf-8")
tree = ast.parse(source)

require(
    any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "h5py.File"
        for node in ast.walk(tree)
    ),
    "Direct HDF5 reader not found"
)

accesses = {
    ast.unparse(node)
    for node in ast.walk(tree)
    if isinstance(node, ast.Subscript)
}

expected = {
    "episode['obs/agentview_rgb'][t]",
    "episode['obs/eye_in_hand_rgb'][t]",
    "episode['obs/ee_states'][t]",
    "episode['obs/gripper_states'][t]",
}

require(
    expected <= accesses,
    "Current-timestep data accesses incomplete"
)

require(
    "episode['actions'][t:t + 50]" in accesses,
    "Training action-target extraction missing"
)

require(
    "ann['task_file']" in accesses,
    "Annotation-derived task file missing"
)

require(
    "ann['episode_id']" in accesses,
    "Annotation-derived episode identity missing"
)

require(
    "ann['language_instruction']" in accesses,
    "Offline instruction reference missing"
)

print("PASS: direct LIBERO HDF5 reader identified")
print("PASS: both cameras accessed at timestep t")
print("PASS: end-effector and gripper accessed at t")
print("PASS: expert action target separately identified")
print("PASS: offline annotation controls dataset selection")


section("2. VERIFY SELF-ATTESTED INPUT PROTOCOL")

temporal_path = ROOT / TEMPORAL

require(
    temporal_path.is_file(),
    "Temporal provenance implementation missing"
)

temporal_source = temporal_path.read_text(encoding="utf-8")

temporal_tree = ast.parse(temporal_source)

classes = {
    node.name: node
    for node in temporal_tree.body
    if isinstance(node, ast.ClassDef)
}

require(
    "TemporalProvenanceBoundary" in classes,
    "Temporal boundary class missing"
)

methods = {
    node.name
    for node in classes[
        "TemporalProvenanceBoundary"
    ].body
    if isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef)
    )
}

require(
    {
        "make_untrusted_claims",
        "audit_declared_alignment",
        "payload_digest",
        "require_authorized_reasoning",
    } <= methods,
    "Temporal protocol interface incomplete"
)

require(
    "sensor_origin_authenticated=False" in temporal_source,
    "Sensor provenance limitation missing"
)

require(
    "actual_timestep_verified=False" in temporal_source,
    "Actual timestep limitation missing"
)

print("PASS: self-attested metadata pathway identified")
print("PASS: no false sensor-authentication claim")


section("3. VERIFY INFERENCE BOUNDARY")

inference_path = ROOT / INFERENCE

require(
    inference_path.is_file(),
    "Inference-source boundary missing"
)

inference_source = inference_path.read_text(encoding="utf-8")

for token in (
    "EXPECTED_KEYS",
    "audit_current_input_schema",
    "temporal_provenance_verified=False",
    "reasoning_source_verified=False",
    "adapter_conditioning_authorized=False",
):
    require(
        token in inference_source,
        "Missing inference restriction: " + token
    )

print("PASS: policy input-schema boundary identified")
print("PASS: reasoning-source verification remains false")
print("PASS: adapter conditioning remains denied")


section("4. VERIFY PREVIOUS RESEARCH GATES")

previous = json.loads(
    (ROOT / PREVIOUS).read_text(encoding="utf-8")
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        f"{gate} unexpectedly promoted"
    )

require(
    previous["training_readiness"] is False,
    "Training readiness unexpectedly enabled"
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected previous optimizer steps"
)

print("PASS: G5, G6, G7 remain UNVERIFIED")
print("PASS: no training authorization")


section("5. RECORD OBSERVATION-SOURCE INVENTORY")

inventory = [
    {
        "category": "direct_libero_hdf5",
        "source_verified": "source_code_reader_identified",
        "trusted_origin_verified": False,
        "current_t_index_in_source_verified": True,
        "actual_capture_time_verified": False,
        "reasoning_conditioning_authorized": False,
    },
    {
        "category": "caller_supplied_policy_tensors",
        "source_verified": "schema_and_claim_consistency_only",
        "trusted_origin_verified": False,
        "current_t_index_in_source_verified": False,
        "actual_capture_time_verified": False,
        "reasoning_conditioning_authorized": False,
    },
    {
        "category": "live_robot_sensor",
        "source_verified": "not_established",
        "trusted_origin_verified": False,
        "current_t_index_in_source_verified": False,
        "actual_capture_time_verified": False,
        "reasoning_conditioning_authorized": False,
    },
    {
        "category": "gold_reasoning_and_expert_actions",
        "source_verified": "offline_reference_or_training_target",
        "trusted_origin_verified": False,
        "current_t_index_in_source_verified": False,
        "actual_capture_time_verified": False,
        "reasoning_conditioning_authorized": False,
    },
]

for entry in inventory:
    print(
        "SOURCE:",
        entry["category"],
        "| TRUST:",
        entry["trusted_origin_verified"],
    )

print("PASS: four source categories documented")


section("6. SAVE REPRODUCIBLE AUDIT EVIDENCE")

require(
    not (ROOT / EVIDENCE).exists(),
    "Block 1 evidence already exists"
)

require(
    not (ROOT / NOTE).exists(),
    "Block 1 research note already exists"
)

report = {
    "research_day": 27,
    "block": 1,
    "baseline_commit": BASELINE,
    "status": "OBSERVATION_SOURCE_INVENTORY_PASSED",
    "source_categories": inventory,
    "direct_libero_reader_identified": True,
    "current_timestep_source_indexing_verified": True,
    "expert_actions_separate_target_identified": True,
    "offline_instruction_source_identified": True,
    "dataset_bytes_authenticated": False,
    "dataset_source_ownership_authenticated": False,
    "live_sensor_capture_verified": False,
    "actual_timestep_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "full_model_loaded": False,
    "gpu_execution_required": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
    "source_sha256": {
        relative: sha256(ROOT / relative)
        for relative in (
            NATIVE,
            TEMPORAL,
            INFERENCE,
            PREVIOUS,
        )
    },
}

(ROOT / EVIDENCE).write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: observation-source inventory evidence saved")


section("7. WRITE RESEARCH NOTE")

note = """# Day 27 Block 1 — Observation-Source Ownership Audit

Starting commit: `83c74ea`.

## Objective

Identify real data-reading code and distinguish it from
caller-supplied metadata and tensors.

## Verified Source-Level Findings

- An existing experiment directly opens LIBERO HDF5 files.
- Camera observations and robot states are indexed at `t`.
- Expert action chunks are separate supervised targets.
- Dataset selection uses annotation-derived task-file and
  episode identifiers.
- Task instructions originate from offline annotation records.
- Existing inference inputs are checked against a known schema.
- Existing temporal claims and payload hashes are self-attested.

## Trust Boundaries

### Direct LIBERO reader

The source code demonstrates a direct HDF5-reading pathway.

It does not establish independent ownership of the underlying
dataset bytes or their original acquisition provenance.

A future reader can bind returned tensors to a specific open
HDF5 file and read operation, but this must be implemented
and tested rather than assumed.

### Caller-supplied tensors

Passing schema checks does not authenticate input origin.

Self-attested episode IDs, timestamps and hashes can all
be reproduced by a caller who controls the payload.

### Runtime robot sensors

An authenticated live capture pathway was not identified.

### Gold annotations and expert actions

Gold reasoning is restricted to offline reference use.
Expert action chunks are supervised training targets,
not permissible inference-time reasoning inputs.

## Day 27 Block 2 Requirements

- Implement a controlled, read-only LIBERO observation reader.
- Verify requested task file, episode and timestep.
- Bind diagnostics to the actual HDF5 read operation.
- Keep caller-supplied metadata distinct from reader-produced
  observation evidence.
- Reject unapproved dataset paths and input fields.
- Avoid accessing future observations, expert actions and gold
  reasoning labels in the inference-input reader.
- Do not claim original dataset authenticity merely because
  an HDF5 read and local fingerprint match.
- Keep adapter conditioning denied.

## Gate Status

- Dataset-origin authentication: **UNVERIFIED**.
- Live sensor authentication: **UNVERIFIED**.
- Physical capture timestep: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.
"""

(ROOT / NOTE).write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: Block 1 research note created")


section("8. STAGE AND VALIDATE")

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == {
        "?? " + relative
        for relative in ARTIFACTS
    },
    "Unexpected files before staging"
)

run_git("add", "--", *sorted(ARTIFACTS))

require(
    set(
        git(
            "diff",
            "--cached",
            "--name-only"
        ).splitlines()
    ) == ARTIFACTS,
    "Staged file allowlist mismatch"
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly three artifacts staged")
print("PASS: Git whitespace checks passed")


section("9. COMMIT AND PUSH BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 27 Block 1: audit observation-source trust boundaries",
)

commit = git("rev-parse", "--short", "HEAD")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Push synchronization failed"
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: Block 1 committed and pushed")
print("Commit:", commit)
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 27 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Dataset authenticity: UNVERIFIED")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 27 BLOCK 1 CLOSURE COMPLETE")
