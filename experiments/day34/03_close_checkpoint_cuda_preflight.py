"""Day 34 Block 3 — checkpoint/CUDA preflight evidence closure.

Verify previously recorded preflight results, prepare a
research note, and commit exactly four approved artifacts.

No checkpoint loading, model inference, reasoning injection,
optimizer creation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "968dc1a"

EXPERIMENT = (
    "experiments/day34/"
    "03_audit_checkpoint_cuda_preflight.py"
)
CLOSURE = (
    "experiments/day34/"
    "03_close_checkpoint_cuda_preflight.py"
)
EVIDENCE = (
    "outputs/day34/"
    "03_checkpoint_cuda_preflight.json"
)
NOTE = (
    "notes/day34_block3_checkpoint_cuda_preflight.md"
)

ARTIFACTS = {
    EXPERIMENT,
    CLOSURE,
    EVIDENCE,
    NOTE,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def status():
    return set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing research evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(relative):
    h = sha256()

    with (ROOT / relative).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 34 BLOCK 3 — RESEARCH EVIDENCE CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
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
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged modifications",
)

expected_initial = {
    "?? " + EXPERIMENT,
    "?? " + CLOSURE,
    "?? " + EVIDENCE,
}

require(
    status() == expected_initial,
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing research note",
)

for relative in (EXPERIMENT, CLOSURE):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing experiment source: " + relative,
    )

    ast.parse(path.read_text(encoding="utf-8"))

print("PASS: Block 2 closing commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: both Block 3 scripts parse")
print("PASS: no unrelated working-tree modifications")


section("1. VERIFY PRIOR BLOCK EVIDENCE")

b1 = load_json(
    "outputs/day34/01_smolvla_installation_audit.json"
)

b2 = load_json(
    "outputs/day34/02_smolvla_inference_requirements.json"
)

day33 = load_json(
    "outputs/day33/04_final_gate_review.json"
)

require(
    b1["status"] ==
    "LOCAL_SMOLVLA_SOURCE_AUDIT_PASSED",
    "Block 1 evidence incomplete",
)

require(
    b2["status"] ==
    "SMOLVLA_INFERENCE_REQUIREMENTS_AUDIT_PASSED",
    "Block 2 evidence incomplete",
)

require(
    day33["status"] ==
    "DAY33_EVIDENCE_REVIEW_PASSED",
    "Day 33 evidence incomplete",
)

require(
    b1["smolvla_source_available"] is True,
    "SmolVLA source not verified",
)

require(
    b2["offline_imports_successful"] == 4,
    "SmolVLA imports not verified",
)

require(
    b2["candidate_weight_file_count"] == 5,
    "Checkpoint inventory incomplete",
)

require(
    day33["total_negative_tests_passed"] == 181,
    "Day 33 recorded test total mismatch",
)

for name, previous in (
    ("Day 34 Block 1", b1),
    ("Day 34 Block 2", b2),
    ("Day 33", day33),
):
    require(
        previous["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            previous["gates"][gate] == "UNVERIFIED",
            "Unexpected gate promotion: " + name,
        )

print("PASS: Block 1 installation evidence")
print("PASS: Block 2 import and checkpoint inventory")
print("PASS: Day 33 final research baseline")
print("PASS: prior scientific restrictions preserved")


section("2. VERIFY ORIGINAL BLOCK 3 EXPERIMENT")

report = load_json(EVIDENCE)

require(
    report["research_day"] == 34
    and report["block"] == 3,
    "Incorrect research block identity",
)

require(
    report["baseline_commit"] == BASELINE,
    "Unexpected experiment baseline",
)

require(
    report["status"] ==
    "CHECKPOINT_CUDA_PREFLIGHT_AUDIT_COMPLETED",
    "Block 3 preflight incomplete",
)

execution_time = datetime.fromisoformat(
    report["execution_recorded_at"]
)

require(
    execution_time.tzinfo is not None,
    "Experiment timestamp has no timezone",
)

print("PASS: original experiment timestamp verified")
print("PASS: original Block 3 evidence preserved")


section("3. VERIFY SAFETENSORS HEADER RESULTS")

headers = report["checkpoint_header_reports"]

expected_names = {
    "smolvla_model",
    "smolvla_normalizer",
    "smolvla_unnormalizer",
    "cpu_normalizer",
    "cpu_unnormalizer",
}

require(
    set(headers) == expected_names,
    "Safetensors candidate inventory mismatch",
)

for name, result in headers.items():
    require(
        result["header_valid_in_tested_scope"] is True,
        "Header validation failed: " + name,
    )

    require(
        result["all_offsets_within_file"] is True,
        "Invalid tensor offsets: " + name,
    )

    require(
        result["overlapping_byte_ranges"] == 0,
        "Overlapping tensor ranges: " + name,
    )

    require(
        result["shape_byte_mismatches"] == 0,
        "Tensor shape/byte mismatch: " + name,
    )

    require(
        result["tensor_payload_loaded"] is False,
        "Unexpected tensor payload loading",
    )

    require(
        result["checkpoint_model_compatibility_verified"]
        is False,
        "Unsupported compatibility claim",
    )

    require(
        isinstance(result["header_sha256"], str)
        and len(result["header_sha256"]) == 64,
        "Invalid header fingerprint: " + name,
    )

    require(
        result["file_size_bytes"] ==
        b2["candidate_weight_files"][name]["size_bytes"],
        "Candidate file size mismatch: " + name,
    )

    print(
        "PASS:",
        name,
        "|",
        result["tensor_count"],
        "tensor entries",
    )

model_header = headers["smolvla_model"]

require(
    model_header["file_size_bytes"] == 1218047032,
    "Unexpected model checkpoint size",
)

require(
    model_header["tensor_count"] == 788,
    "Unexpected model tensor count",
)

require(
    model_header["dtype_counts"] ==
    {"F32": 42, "BF16": 746},
    "Unexpected model tensor dtype inventory",
)

require(
    model_header["top_level_prefix_counts"] ==
    {"model": 788},
    "Unexpected model tensor prefix inventory",
)

for name in expected_names - {"smolvla_model"}:
    result = headers[name]

    require(
        result["tensor_count"] == 4,
        "Unexpected processor tensor count: " + name,
    )

    require(
        result["dtype_counts"] == {"F32": 4},
        "Unexpected processor tensor dtype: " + name,
    )

print("PASS: all five Safetensors headers parsed")
print("PASS: main checkpoint has 788 tensor entries")
print("PASS: 746 BF16 and 42 F32 tensor entries")
print("PASS: tensor offsets and byte lengths checked")
print("NOTE: no tensor payloads were loaded or validated")


section("4. VERIFY CONFIGURATION MANIFESTS")

configs = report["checkpoint_configuration_reports"]

require(
    set(configs) == {
        "smolvla_checkpoint",
        "cpu_processor",
    },
    "Unexpected configuration directory inventory",
)

checkpoint_files = set(
    configs["smolvla_checkpoint"]["immediate_file_names"]
)

require(
    {
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    }.issubset(checkpoint_files),
    "Checkpoint configuration files missing",
)

for label, expected_json in (
    (
        "smolvla_checkpoint",
        {
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        },
    ),
    (
        "cpu_processor",
        {
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        },
    ),
):
    entries = configs[label]["json_configurations"]

    parsed = {
        entry["filename"]
        for entry in entries
        if entry.get("parsed") is True
    }

    require(
        expected_json.issubset(parsed),
        "Configuration parsing incomplete: " + label,
    )

    print("PASS: configuration manifests:", label)

print("NOTE: processor execution remains unverified")


section("5. VERIFY STATIC POLICY SOURCE EVIDENCE")

source_root = Path(b1["lerobot_source_root"])

policy_detail = b2["source_module_details"]["policy"]

policy_path = (
    source_root /
    policy_detail["relative_path"]
)

require(
    policy_path.is_file()
    and not policy_path.is_symlink(),
    "Policy source missing",
)

require(
    digest(str(policy_path)) ==
    policy_detail["sha256"],
    "Policy source fingerprint changed",
)

batch_access = report["policy_static_batch_access"]

expected_methods = {
    "prepare_images",
    "prepare_state",
    "predict_action_chunk",
    "select_action",
    "forward",
}

require(
    set(batch_access) == expected_methods,
    "Static policy method inventory incomplete",
)

for name, item in batch_access.items():
    require(
        isinstance(item["direct_literal_batch_keys"], list),
        "Invalid batch-key inventory: " + name,
    )

    require(
        isinstance(item["method_calls"], list),
        "Invalid method-call inventory: " + name,
    )

print("PASS: installed SmolVLA policy fingerprint preserved")
print("PASS: five policy method interfaces inspected")
print("PASS: static batch-access evidence preserved")
print("NOTE: complete runtime input schema remains unverified")


section("6. VERIFY REAL LIBERO CUDA OBSERVATIONS")

require(
    "RTX 3050" in report["cuda_gpu_name"],
    "Unexpected GPU",
)

total = report["cuda_total_memory_bytes"]
free_before = report["cuda_free_memory_before_probe_bytes"]
free_after = report["cuda_free_memory_after_probe_bytes"]

require(
    type(total) is int and total > 0,
    "Invalid CUDA total memory measurement",
)

require(
    type(free_before) is int
    and 0 < free_before <= total,
    "Invalid CUDA free memory before probe",
)

require(
    type(free_after) is int
    and 0 < free_after <= total,
    "Invalid CUDA free memory after probe",
)

expected_shapes = {
    "observation.images.image": [1, 3, 256, 256],
    "observation.images.image2": [1, 3, 256, 256],
    "observation.state": [1, 8],
}

require(
    report["real_libero_observation_shapes"] ==
    expected_shapes,
    "Unexpected LIBERO observation tensor shapes",
)

require(
    report["real_libero_tensor_continuity_verified"]
    is True,
    "Real LIBERO tensor continuity not verified",
)

for key, shape in expected_shapes.items():
    print("PASS:", key, shape)

print("PASS: real observation CPU-to-CUDA values preserved")
print("GPU:", report["cuda_gpu_name"])
print(
    "Free MiB before probe:",
    round(free_before / 1048576),
)
print(
    "Free MiB after probe:",
    round(free_after / 1048576),
)

print(
    "NOTE: these memory measurements do not establish "
    "full model inference feasibility"
)


section("7. VERIFY SCIENTIFIC RESTRICTIONS")

require(
    report["no_checkpoint_tensor_payloads_loaded"] is True,
    "Unexpected checkpoint payload loading",
)

for field in (
    "checkpoint_load_compatibility_verified",
    "checkpoint_architecture_compatibility_verified",
    "processor_execution_verified",
    "full_policy_input_schema_verified",
    "full_smolvla_forward_executed",
    "policy_actions_generated",
    "non_oracle_reasoning_generator_verified",
    "live_causal_availability_verified",
    "oracle_free_runtime_dataflow_verified",
    "runtime_instruction_authenticated",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "optimizer_created",
    "training_performed",
    "training_readiness",
):
    require(
        report[field] is False,
        "Unsupported research claim: " + field,
    )

require(
    report["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        report["gates"][gate] == "UNVERIFIED",
        "Scientific gate promoted unexpectedly: " + gate,
    )

print("PASS: checkpoint compatibility UNVERIFIED")
print("PASS: complete policy input schema UNVERIFIED")
print("PASS: processor execution UNVERIFIED")
print("PASS: full SmolVLA forward NOT EXECUTED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: live causal availability UNVERIFIED")
print("PASS: oracle-free inference UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("8. CREATE BLOCK 3 RESEARCH NOTE")

note = f"""# Day 34 Block 3 — Checkpoint and CUDA Preflight

**Experiment recorded:** {report['execution_recorded_at']}

**Starting Git commit:** `{BASELINE}`

## Research Objective

Evaluate the structural plausibility of the local
SmolVLA checkpoint and CUDA compatibility of the
recorded LIBERO observation tensors.

The experiment was restricted to Safetensors
header inspection, static policy-source review,
configuration inspection, and a small CUDA probe.

## Local Checkpoint Inspection

Main checkpoint: `smolvla_libero/model.safetensors`

- File size: **{model_header['file_size_bytes']:,} bytes**
- Tensor entries: **{model_header['tensor_count']}**
- BF16 tensors: **746**
- F32 tensors: **42**
- Header length: **{model_header['header_size_bytes']} bytes**

All tensor offsets were within the file payload.
No overlapping byte ranges or recognized
shape/byte-size inconsistencies were detected.

The remaining four candidate Safetensors files
each contained four F32 tensor entries.

**No tensor payload was loaded or validated.**

These findings support metadata structural
consistency within the tested scope. They do
not establish model architecture compatibility
or checkpoint completeness.

## Local Configuration Inspection

The checkpoint directory contains:

- `config.json`
- `model.safetensors`
- `policy_preprocessor.json`
- `policy_postprocessor.json`
- Processor normalization weight files

Configuration JSON files parsed successfully.

However, neither the model configuration nor
the processor pipelines were executed.

## Policy Interface Inspection

Reviewed the installed `SmolVLAPolicy` source
and inspected batch-access patterns for:

- `prepare_images`
- `prepare_state`
- `predict_action_chunk`
- `select_action`
- `forward`

This static examination does not establish
the complete runtime policy input schema.

## Real LIBERO Observation and CUDA Results

The experiment reused a real recorded
LIBERO-Spatial TRAIN observation.

Verified CUDA tensor shapes:

- `observation.images.image`: `[1, 3, 256, 256]`
- `observation.images.image2`: `[1, 3, 256, 256]`
- `observation.state`: `[1, 8]`

CPU and CUDA observation values agreed in
the tested scope.

GPU: **{report['cuda_gpu_name']}**

- Free memory before probe:
  **{round(free_before / 1048576)} MiB**
- Free memory after probe:
  **{round(free_after / 1048576)} MiB**

Available memory and checkpoint size alone
cannot predict whether full SmolVLA inference
will fit on this GPU.

## Scientific Interpretation

Day 34 has now established:

1. SmolVLA source availability.
2. Successful isolated Python imports.
3. Presence of local candidate checkpoint files.
4. Structural consistency of inspected Safetensors headers.
5. Real observation tensor continuity on CUDA.

It has not established successful model
construction, checkpoint loading, processor
execution, or policy action generation.

No improved robotic task performance or
causal reasoning–action faithfulness was measured.

## Research Gates

- SmolVLA source availability: **VERIFIED**
- Offline policy imports: **VERIFIED**
- Local checkpoint file presence: **VERIFIED**
- Safetensors header structure: **TESTED**
- Real LIBERO CUDA observation continuity: **VERIFIED**
- Checkpoint architecture compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Complete policy input schema: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Preflight experiment SHA-256:
  `{digest(EXPERIMENT)}`
- Original structured evidence SHA-256:
  `{digest(EVIDENCE)}`

## Next Research Activity

Day 34 Block 4 will consolidate the completed
research evidence, assess remaining checkpoint
and inference requirements, prepare the daily
research report and advisor progress summary,
and close the Git repository.

Future controlled inference feasibility experiments
must separately establish checkpoint compatibility,
valid preprocessing, and model execution before
making claims about generated robot actions.

Reasoning-adapter conditioning remains denied.
"""

note_path = ROOT / NOTE

require(
    not note_path.exists() and not note_path.is_symlink(),
    "Refusing to overwrite research note",
)

note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 3 research note saved")


section("9. VERIFY EXACTLY FOUR ARTIFACTS")

expected_status = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    status() == expected_status,
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid research artifact: " + relative,
    )

    print("PASS:", relative)

print("PASS: exactly four research artifacts")
print("PASS: no unrelated repository modifications")


section("10. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged file inventory",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly four artifacts staged")
print("PASS: Git whitespace validation")


section("11. COMMIT BLOCK 3")

run_git(
    "commit",
    "-m",
    "Day 34 Block 3: verify checkpoint and CUDA preflight",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 3 committed")
print("Commit:", commit)


section("12. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 34 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)

print("SmolVLA offline imports: 4/4 VERIFIED")
print("Candidate weight files: 5 PRESENT")
print("Safetensors headers: 5/5 PARSED")
print("Main checkpoint tensor entries: 788")
print("Real LIBERO CUDA tensor continuity: PASSED")
print("Checkpoint load compatibility: UNVERIFIED")
print("Processor execution: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 34 BLOCK 3 RESEARCH CLOSURE COMPLETE")
