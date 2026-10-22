"""Day 34 Block 4 — final SmolVLA feasibility research closure.

Consolidates:
 Block 1: Editable installation and source availability.
 Block 2: Offline imports and local checkpoint candidates.
 Block 3: Safetensors headers, configs and CUDA tensor continuity.

Creates a final gate review, daily report, advisor progress
summary and research closure note.

Does not load model weights, construct SmolVLA, perform inference,
authorize adapter conditioning, create an optimizer or train.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "336f3c9"

SCRIPT = "experiments/day34/04_close_day34.py"
EVIDENCE = "outputs/day34/04_final_gate_review.json"
NOTE = "notes/day34_block4_final_research_closure.md"

SOURCES = {
    "day33_final":
        "outputs/day33/04_final_gate_review.json",
    "block1":
        "outputs/day34/01_smolvla_installation_audit.json",
    "block2":
        "outputs/day34/02_smolvla_inference_requirements.json",
    "block3":
        "outputs/day34/03_checkpoint_cuda_preflight.json",
}

EXPECTED_WEIGHTS = {
    "smolvla_model",
    "smolvla_normalizer",
    "smolvla_unnormalizer",
    "cpu_normalizer",
    "cpu_unnormalizer",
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
        for block in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def save_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists() and not path.is_symlink(),
        "Refusing to overwrite: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 34 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 34 Block 3 closing commit",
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
    "Unexpected Git author",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 34 Block 3 closing commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: only Block 4 script is untracked")


section("1. LOAD AND VERIFY PREVIOUS EVIDENCE")

data = {
    name: load_json(relative)
    for name, relative in SOURCES.items()
}

day33 = data["day33_final"]
b1 = data["block1"]
b2 = data["block2"]
b3 = data["block3"]

require(
    day33["status"] == "DAY33_EVIDENCE_REVIEW_PASSED",
    "Day 33 final research incomplete",
)

require(
    day33["completed_blocks"] == [1, 2, 3, 4],
    "Day 33 block closure incomplete",
)

require(
    day33["total_negative_tests_passed"] == 181,
    "Day 33 test evidence mismatch",
)

expected_blocks = (
    (
        1, b1, "c0ecde9",
        "LOCAL_SMOLVLA_SOURCE_AUDIT_PASSED",
    ),
    (
        2, b2, "4e36552",
        "SMOLVLA_INFERENCE_REQUIREMENTS_AUDIT_PASSED",
    ),
    (
        3, b3, "968dc1a",
        "CHECKPOINT_CUDA_PREFLIGHT_AUDIT_COMPLETED",
    ),
)

for number, record, baseline, expected_status in expected_blocks:
    require(
        record["research_day"] == 34
        and record["block"] == number,
        f"Block {number} identity mismatch",
    )

    require(
        record["baseline_commit"] == baseline,
        f"Block {number} baseline mismatch",
    )

    require(
        record["status"] == expected_status,
        f"Block {number} status mismatch",
    )

    execution_time = datetime.fromisoformat(
        record["execution_recorded_at"]
    )

    require(
        execution_time.tzinfo is not None,
        f"Block {number} timestamp lacks timezone",
    )

    print(f"PASS: Day 34 Block {number} evidence verified")

print("PASS: Day 33 research baseline verified")


section("2. VERIFY SMOLVLA INSTALLATION FINDINGS")

require(
    b1["lerobot_editable_installation"] is True,
    "Editable installation not verified",
)

require(
    b1["smolvla_source_available"] is True,
    "SmolVLA source availability incomplete",
)

require(
    b1["installed_python_files_inspected"] == 490,
    "Installed source inventory mismatch",
)

require(
    b1["smolvla_related_python_files"] == 14,
    "SmolVLA-related source inventory mismatch",
)

require(
    b1["smolvla_named_class_count"] == 3,
    "SmolVLA class inventory mismatch",
)

require(
    b1["distribution_metadata_file_count"] == 28,
    "Distribution metadata inventory mismatch",
)

require(
    b1["smolvla_metadata_path_matches"] == 0,
    "Distribution metadata results changed",
)

require(
    b1["source_definitions_prove_importability"] is False,
    "Incorrect source-to-import inference",
)

require(
    b1["smolvla_source_available"] is True,
    "Source availability flag missing",
)

print("PASS: editable LeRobot source confirmed")
print("PASS: 490 installed Python files previously inspected")
print("PASS: 14 SmolVLA-related source candidates")
print("PASS: three SmolVLA-named classes")
print("PASS: editable metadata limitation documented")


section("3. VERIFY OFFLINE IMPORT EVIDENCE")

require(
    b2["offline_import_probe_count"] == 4,
    "Import probe count mismatch",
)

require(
    b2["offline_imports_successful"] == 4,
    "Offline imports incomplete",
)

imports = b2["offline_import_results"]

expected_imports = {
    "SmolVLAConfig",
    "SmolVLAPolicy",
    "SmolVLMWithExpertModel",
    "SmolVLA processor factory",
}

require(
    set(imports) == expected_imports,
    "Offline import inventory mismatch",
)

for name, result in imports.items():
    require(
        result["success"] is True,
        "Import failed: " + name,
    )

    print("PASS: offline import:", name)

require(
    b2["smolvla_offline_imports_verified"] is True,
    "Successful imports not recorded",
)

print("PASS: four offline symbol imports verified")
print("NOTE: imports do not establish full policy execution")


section("4. VERIFY CHECKPOINT CANDIDATE INVENTORY")

weights = b2["candidate_weight_files"]

require(
    b2["candidate_weight_file_count"] == 5,
    "Candidate weight inventory mismatch",
)

require(
    set(weights) == EXPECTED_WEIGHTS,
    "Unexpected checkpoint candidate list",
)

for name, metadata in weights.items():
    require(
        metadata["exists"] is True
        and metadata["symlink"] is False,
        "Candidate file inventory invalid: " + name,
    )

    require(
        metadata["contents_validated"] is False,
        "Unsupported payload validation claim",
    )

    require(
        metadata["load_compatibility_verified"] is False,
        "Unsupported load compatibility claim",
    )

    require(
        metadata["size_bytes"] > 0,
        "Invalid file size: " + name,
    )

print("PASS: five candidate weight files inventoried")
print("PASS: file presence distinguished from compatibility")


section("5. VERIFY SAFETENSORS HEADER INSPECTION")

headers = b3["checkpoint_header_reports"]

require(
    set(headers) == EXPECTED_WEIGHTS,
    "Safetensors header inventory mismatch",
)

for name, entry in headers.items():
    require(
        entry["header_valid_in_tested_scope"] is True,
        "Header validation incomplete: " + name,
    )

    require(
        entry["all_offsets_within_file"] is True,
        "Out-of-range tensor offsets: " + name,
    )

    require(
        entry["overlapping_byte_ranges"] == 0,
        "Overlapping tensor ranges: " + name,
    )

    require(
        entry["shape_byte_mismatches"] == 0,
        "Tensor shape/size mismatch: " + name,
    )

    require(
        entry["tensor_payload_loaded"] is False,
        "Unexpected model tensor payload loading",
    )

    require(
        entry["checkpoint_model_compatibility_verified"]
        is False,
        "Unsupported model compatibility claim",
    )

    require(
        entry["file_size_bytes"] ==
        weights[name]["size_bytes"],
        "Weight-file size inconsistency: " + name,
    )

    require(
        len(entry["header_sha256"]) == 64,
        "Header fingerprint missing: " + name,
    )

    print(
        "PASS:", name,
        "| tensors:", entry["tensor_count"],
    )

main = headers["smolvla_model"]

require(
    main["file_size_bytes"] == 1218047032,
    "Main checkpoint size mismatch",
)

require(
    main["tensor_count"] == 788,
    "Main checkpoint tensor count mismatch",
)

require(
    main["dtype_counts"] ==
    {"F32": 42, "BF16": 746},
    "Main checkpoint dtype inventory mismatch",
)

require(
    main["top_level_prefix_counts"] == {"model": 788},
    "Unexpected model tensor prefixes",
)

for name in EXPECTED_WEIGHTS - {"smolvla_model"}:
    entry = headers[name]

    require(
        entry["tensor_count"] == 4
        and entry["dtype_counts"] == {"F32": 4},
        "Processor tensor inventory mismatch: " + name,
    )

print("PASS: all five Safetensors headers parsed")
print("PASS: main checkpoint contains 788 tensor entries")
print("PASS: 746 BF16 and 42 F32 entries")
print("PASS: no recorded tensor-offset or size inconsistencies")
print("PASS: no checkpoint tensor payload loading claimed")


section("6. VERIFY CONFIGURATION AND PROCESSOR EVIDENCE")

require(
    b2["smolvla_configuration_field_count"] == 39,
    "SmolVLA configuration inventory mismatch",
)

require(
    len(b2["smolvla_configuration_fields"]) == 39,
    "Configuration field list incomplete",
)

require(
    set(b3["checkpoint_configuration_reports"]) ==
    {"smolvla_checkpoint", "cpu_processor"},
    "Unexpected configuration directory inventory",
)

for label in ("smolvla_checkpoint", "cpu_processor"):
    results = b3["checkpoint_configuration_reports"][label]

    require(
        isinstance(results["json_configurations"], list),
        "Invalid configuration report",
    )

    require(
        all(
            item.get("parsed") is True
            for item in results["json_configurations"]
        ),
        "A configuration parse failed: " + label,
    )

    print("PASS: configuration manifests:", label)

require(
    b2["real_policy_input_schema_verified"] is False,
    "Unsupported policy schema claim",
)

require(
    b3["full_policy_input_schema_verified"] is False,
    "Unsupported policy schema claim",
)

require(
    b3["processor_execution_verified"] is False,
    "Unsupported processor execution claim",
)

print("PASS: processor steps identified statically")
print("PASS: processor execution remains UNVERIFIED")
print("PASS: full runtime input schema remains UNVERIFIED")


section("7. VERIFY CUDA OBSERVATION EVIDENCE")

require(
    "RTX 3050" in b3["cuda_gpu_name"],
    "Unexpected CUDA device",
)

expected_shapes = {
    "observation.images.image": [1, 3, 256, 256],
    "observation.images.image2": [1, 3, 256, 256],
    "observation.state": [1, 8],
}

require(
    b3["real_libero_observation_shapes"] ==
    expected_shapes,
    "Unexpected observation tensor shapes",
)

require(
    b3["real_libero_tensor_continuity_verified"]
    is True,
    "CUDA tensor continuity not verified",
)

total_memory = b3["cuda_total_memory_bytes"]
free_before = b3["cuda_free_memory_before_probe_bytes"]
free_after = b3["cuda_free_memory_after_probe_bytes"]

require(
    0 < free_before <= total_memory
    and 0 < free_after <= total_memory,
    "CUDA memory measurements invalid",
)

for name, shape in expected_shapes.items():
    print("PASS:", name, shape)

print("PASS: real LIBERO observation tensor continuity")
print("GPU:", b3["cuda_gpu_name"])
print(
    "Free GPU MiB before probe:",
    round(free_before / 1048576),
)

print(
    "NOTE: CUDA tensor transfer does not demonstrate "
    "full SmolVLA inference feasibility"
)


section("8. VERIFY SCIENTIFIC GATE RESTRICTIONS")

for number, record in (
    (1, b1),
    (2, b2),
    (3, b3),
):
    require(
        record["optimizer_steps"] == 0,
        f"Block {number}: unexpected optimizer steps",
    )

    require(
        record["training_readiness"] is False,
        f"Block {number}: training prematurely authorized",
    )

    require(
        record["training_performed"] is False,
        f"Block {number}: training incorrectly reported",
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        f"Block {number}: adapter prematurely authorized",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"Block {number}: {gate} promoted unexpectedly",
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
        b3[field] is False,
        "Unsupported scientific claim: " + field,
    )

require(
    b3["no_checkpoint_tensor_payloads_loaded"] is True,
    "Unexpected checkpoint payload loading",
)

print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: live causal availability UNVERIFIED")
print("PASS: runtime instruction authenticity UNVERIFIED")
print("PASS: oracle-free inference UNVERIFIED")
print("PASS: full SmolVLA inference UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("9. VERIFY EXPERIMENT AND SOURCE INTEGRITY")

source_root = Path(b1["lerobot_source_root"])

for label, detail in b2["source_module_details"].items():
    relative = detail["relative_path"]
    source_path = source_root / relative

    require(
        source_path.is_file()
        and not source_path.is_symlink(),
        "Missing installed source: " + relative,
    )

    actual = sha256()

    with source_path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            actual.update(chunk)

    require(
        actual.hexdigest() == detail["sha256"],
        "Installed source fingerprint changed: " + relative,
    )

print("PASS: five key installed source fingerprints preserved")

for relative in (
    "experiments/day34/01_inspect_local_smolvla.py",
    "experiments/day34/02_audit_smolvla_inference_requirements.py",
    "experiments/day34/03_audit_checkpoint_cuda_preflight.py",
):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing prior experiment: " + relative,
    )

    ast.parse(path.read_text(encoding="utf-8"))

    print("PASS: prior experiment parses:", relative)

print("PASS: no existing experiment source modified")


section("10. DETERMINE REPORT DATE AND ARTIFACT PATHS")

experiment_time = datetime.fromisoformat(
    b3["execution_recorded_at"]
)

report_date = experiment_time.date().isoformat()
closure_time = datetime.now().astimezone().isoformat()

DAILY = f"reports/daily/{report_date}_day34.md"
PROGRESS = f"reports/daily/{report_date}_day34_progress.md"

ARTIFACTS = {
    SCRIPT,
    EVIDENCE,
    NOTE,
    DAILY,
    PROGRESS,
}

for relative in ARTIFACTS - {SCRIPT}:
    require(
        not (ROOT / relative).exists(),
        "Refusing to overwrite: " + relative,
    )

print("Research date:", report_date)
print("Final review:", closure_time)
print("Daily report:", DAILY)
print("Advisor progress summary:", PROGRESS)
print("PASS: research report filenames available")


section("11. SAVE STRUCTURED FINAL GATE REVIEW")

next_steps = [
    "Read local config and processor manifests without running policy inference",
    "Verify loaded model architecture against local checkpoint tensor names and shapes",
    "Assess host RAM, CUDA VRAM and dtype requirements before model construction",
    "Verify processor tokenization with locally cached tokenizer assets",
    "Establish complete image, state, task and action schemas",
    "Distinguish recorded LIBERO instructions from authenticated live task input",
    "Attempt controlled unconditioned policy inference only after compatibility checks",
    "Prevent offline gold reasoning and expert future actions from entering inference",
    "Implement and independently validate a non-oracle reasoning generator",
    "Define task-success and reasoning-action faithfulness evaluations",
    "Resolve G5, G6 and G7 before learned training authorization",
]

final_evidence = {
    "research_day": 34,
    "reporting_date": report_date,
    "closure_execution_recorded_at": closure_time,
    "baseline_commit": BASELINE,
    "status": "DAY34_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "4e36552",
        "block2": "968dc1a",
        "block3": "336f3c9",
    },

    "research_focus":
        "local_smolvla_inference_prerequisite_feasibility",

    "lerobot_version": b2["lerobot_version"],
    "lerobot_editable_installation": True,
    "lerobot_source_root": str(source_root),
    "installed_python_files_inspected": 490,
    "smolvla_related_python_files": 14,
    "smolvla_named_classes": 3,

    "offline_import_probes": 4,
    "offline_imports_successful": 4,
    "candidate_weight_files_present": 5,
    "safetensors_headers_parsed": 5,
    "main_model_file_size_bytes":
        main["file_size_bytes"],
    "main_model_tensor_entries": 788,
    "main_model_dtype_counts":
        main["dtype_counts"],
    "main_model_header_sha256":
        main["header_sha256"],

    "source_availability_verified": True,
    "offline_import_compatibility_verified": True,
    "candidate_checkpoint_file_presence_verified": True,
    "safetensors_header_structure_tested": True,

    "cuda_gpu": b3["cuda_gpu_name"],
    "cuda_total_memory_bytes": total_memory,
    "cuda_free_memory_before_probe_bytes": free_before,
    "real_libero_observation_shapes": expected_shapes,
    "real_libero_tensor_continuity_verified": True,

    "checkpoint_tensor_payloads_loaded": False,
    "checkpoint_architecture_compatibility_verified": False,
    "checkpoint_load_compatibility_verified": False,
    "processor_execution_verified": False,
    "full_policy_input_schema_verified": False,
    "full_smolvla_forward_executed": False,
    "policy_actions_generated": False,

    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "oracle_free_runtime_dataflow_verified": False,
    "runtime_instruction_authenticated": False,
    "full_smolvla_integration_verified": False,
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

    "prior_day33_negative_test_executions": 181,
    "day34_new_negative_test_total_claimed": 0,
    "day34_work_type":
        "installation_import_header_and_cuda_preflight",

    "next_research_requirements": next_steps,

    "source_evidence_sha256": {
        name: digest(relative)
        for name, relative in SOURCES.items()
    },
}

save_new(
    EVIDENCE,
    json.dumps(final_evidence, indent=2),
)

print("PASS: final Day 34 gate evidence saved")


section("12. CREATE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 34 — MSc Thesis Daily Research Report

**Reporting date:** {report_date}

**Closure executed:** {closure_time}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## 1. Research Objective

Investigate the feasibility of executing a genuine
SmolVLA policy using the existing local environment,
checkpoint assets and real LIBERO observations.

The focus was on installation verification,
offline import compatibility, checkpoint metadata,
static policy interfaces and CUDA input continuity.

The work did not authorize reasoning-adapter
conditioning, learned training or model inference.

## 2. Day 33 Starting Baseline

Day 33 completed four research blocks and recorded
181 passing negative-test executions.

Its CUDA experiments established isolated adapter
tensor compatibility, but no real SmolVLA checkpoint
or full policy forward pass had been verified.

Day 34 began from Git commit `c0ecde9`.

## 3. Block 1 — Editable Installation Investigation

**Git commit:** `4e36552`

Examined LeRobot package metadata and actual
installed source directories.

Findings:

- LeRobot version: **{b2['lerobot_version']}**
- Installation mode: **editable**
- Actual source root: `{source_root}`
- Python source files inventoried: **490**
- SmolVLA-related source files: **14**
- SmolVLA-named classes: **3**

Identified:

- `SmolVLAConfig`
- `SmolVLAPolicy`
- `SmolVLMWithExpertModel`

Identified the static policy interfaces
`forward`, `select_action`,
`predict_action_chunk`, `prepare_images`
and `prepare_state`.

The original zero-match metadata result was
explained by the editable installation.

Source availability alone did not establish
successful imports or inference.

## 4. Block 2 — Import and Checkpoint Audit

**Git commit:** `968dc1a`

Verified four isolated offline symbol imports:

1. `SmolVLAConfig`
2. `SmolVLAPolicy`
3. `SmolVLMWithExpertModel`
4. `make_smolvla_pre_post_processors`

**Result: 4/4 imports successful.**

Identified five candidate local Safetensors files,
including:

`~/msc_thesis/checkpoints/smolvla_libero/model.safetensors`

Reviewed 39 annotated SmolVLA configuration fields
and identified static processor steps:

- Observation renaming.
- Batch dimension insertion.
- Task-text newline preparation.
- Language tokenization.
- Device transfer.
- Input normalization.
- Output action unnormalization.
- CPU transfer.

No actual processor pipeline was constructed
or executed.

## 5. Block 3 — Checkpoint and CUDA Preflight

**Git commit:** `336f3c9`

Inspected the headers of five Safetensors files.

### Main Model Checkpoint

- Size: **{main['file_size_bytes']:,} bytes**
- Header tensor entries: **788**
- BF16 entries: **746**
- F32 entries: **42**
- Header size: **{main['header_size_bytes']:,} bytes**

The inspection found no recorded overlapping
tensor offsets or shape/byte-length mismatches.

The four processor weight files each contained
four F32 tensor entries.

No tensor payloads were loaded.

Successful header parsing is not a guarantee
of checkpoint content integrity, completeness
or model architecture compatibility.

### Configuration Manifests

The main checkpoint directory contained
model configuration and processor manifest files.

Relevant JSON manifests parsed successfully.

Processor execution and full input-schema
compatibility remain unverified.

### Real LIBERO CUDA Observation

The experiment reopened a previously verified
LIBERO-Spatial TRAIN observation.

- Episode: `demo_0`
- Timestep: `19`

Verified tensor shapes:

- `observation.images.image`: `[1, 3, 256, 256]`
- `observation.images.image2`: `[1, 3, 256, 256]`
- `observation.state`: `[1, 8]`

The tested CPU-to-CUDA transfers preserved
observation tensor values.

GPU: **{b3['cuda_gpu_name']}**

Free GPU memory before the probe:
**{round(free_before / 1048576)} MiB**

These results do not establish that a full
SmolVLA policy forward pass will fit in VRAM.

## 6. Block 4 — Final Evidence Consolidation

Reviewed all three Day 34 experimental records.

Confirmed continuity with the Day 33 baseline.

Verified the recorded package, import, checkpoint,
configuration, Safetensors and CUDA results.

Preserved scientific restrictions, including
deny-by-default reasoning conditioning
and unverified research gates.

## 7. Day 34 Results Summary

| Measurement | Result |
|---|---|
| Installed Python files inspected | 490 |
| SmolVLA-related files | 14 |
| Offline symbol imports | 4/4 passed |
| Candidate checkpoint files | 5 |
| Parsed Safetensors headers | 5/5 |
| Main model tensor entries | 788 |
| Main model BF16 entries | 746 |
| Main model F32 entries | 42 |
| Real LIBERO CUDA tensor continuity | Passed |
| Complete model checkpoint compatibility | UNVERIFIED |
| Processor execution | UNVERIFIED |
| Full SmolVLA inference | UNVERIFIED |
| Robot action generation | NOT PERFORMED |
| Non-oracle reasoning generator | UNVERIFIED |
| G5/G6/G7 | UNVERIFIED |
| Adapter conditioning | DENIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |

Day 34 was a feasibility and evidence-audit day,
not a full model-evaluation or negative-test campaign.

The 181 negative-test executions reported
previously belong to Day 33; they are not
new Day 34 test results.

## 8. Main Scientific Interpretation

The project now has local evidence of a
SmolVLA codebase, importable policy components,
candidate model assets and structurally
plausible checkpoint headers.

This removes uncertainty about whether the
relevant source files and local checkpoint
candidates are present.

However, a functioning policy-inference
pathway has not yet been demonstrated.

This work supports environment readiness
investigation, not a claim of improved
causal reasoning–action faithfulness.

## 9. Outstanding Scientific Limitations

The checkpoint tensor payload has not been loaded.

The main model's tensor keys and shapes have
not been matched against an instantiated
SmolVLA policy architecture.

Processor pipelines have not been executed.

The complete model input schema has not
been validated against the recorded LIBERO
observation and task fields.

A full SmolVLA policy forward pass has not
been executed.

No robot action was generated.

No non-oracle reasoning generator has been verified.

The recorded LIBERO instruction remains
locally consistent but lacks independently
verified runtime authenticity.

The tested adapter-denial boundaries must
not be interpreted as globally enforced
across arbitrary runtime code.

No task-success, causal intervention or
reasoning–action faithfulness improvement
was measured during Day 34.

## 10. Recommended Day 35 Research

Prioritize checkpoint and processor
compatibility before attempting full inference.

Proposed progression:

1. Inspect local checkpoint configuration values
   and tensor-shape requirements.
2. Compare checkpoint tensor keys and shapes
   against model architecture expectations.
3. Evaluate memory feasibility for model loading.
4. Verify locally available tokenizer and processor
   dependencies.
5. Determine the exact image/state/task input schema.
6. Attempt controlled unconditioned inference
   only when the preceding checks support it.
7. Preserve reasoning-source restrictions and
   fail-closed adapter authorization.

## 11. Final Gate Decision

- SmolVLA source availability: **VERIFIED**
- Offline imports: **VERIFIED**
- Local checkpoint file presence: **VERIFIED**
- Safetensors header structure: **TESTED**
- Real LIBERO CUDA tensor continuity: **VERIFIED**
- Checkpoint load compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Full policy input schema: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## 12. Git Research History

- Block 1: `4e36552`
- Block 2: `968dc1a`
- Block 3: `336f3c9`
- Block 4: Final closing commit containing this report.
"""

save_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("13. CREATE ADVISOR PROGRESS SUMMARY")

progress = f"""# MSc Thesis Advisor Progress Summary — Day 34

**Date:** {report_date}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Focus

Investigated whether the local computational
environment contains the software, checkpoints
and input interfaces required for SmolVLA inference.

## Work Completed

Located the editable LeRobot installation
and identified 14 SmolVLA-related Python source files.

Confirmed successful isolated offline imports
of the model configuration, policy,
vision-language expert and processor factory.

Identified five candidate local checkpoint
and processor Safetensors files.

Inspected checkpoint headers and configuration
manifests without loading model weights.

Verified CPU-to-CUDA value preservation for
a real LIBERO-Spatial observation.

## Main Results

- **4/4 offline SmolVLA imports succeeded.**
- **5/5 Safetensors headers parsed successfully.**
- Main model header: **788 tensor entries**.
- Model dtype inventory:
  **746 BF16 and 42 F32 tensor entries**.
- Real LIBERO image/state tensors transferred
  to CUDA without changing tested values.

GPU: **{b3['cuda_gpu_name']}**

## Scientific Interpretation

The experiments establish local source
availability, offline import compatibility,
candidate checkpoint presence and
limited Safetensors structural consistency.

They do not yet establish that the local
checkpoint loads successfully into this
SmolVLA implementation.

No policy inference or robot action
generation was performed.

No causal reasoning–action faithfulness
improvement was measured.

## Remaining Work

The next priority is to verify model
configuration compatibility, checkpoint
tensor mappings, processor dependencies
and the complete policy input schema.

GPU memory feasibility must be established
before attempting full model execution.

A non-oracle reasoning generator and
inference-time causal provenance remain
separate unresolved research requirements.

## Research Gate Status

- Checkpoint load compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal input availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
"""

save_new(PROGRESS, progress)

print("PASS: advisor progress summary saved")


section("14. CREATE BLOCK 4 RESEARCH NOTE")

note = f"""# Day 34 Block 4 — Final Research Closure

**Research date:** {report_date}

**Closure executed:** {closure_time}

**Starting commit:** `{BASELINE}`

## Evidence Reviewed

- Day 34 Block 1: editable installation inspection.
- Day 34 Block 2: offline imports and checkpoint inventory.
- Day 34 Block 3: Safetensors and CUDA preflight.
- Day 33 final research evidence.

## Verified Results

- LeRobot editable source available.
- 490 installed Python files previously inventoried.
- 14 SmolVLA-related source files identified.
- 4 isolated offline imports succeeded.
- 5 candidate checkpoint/processor files present.
- 5 Safetensors headers parsed successfully.
- Main checkpoint header contains 788 tensor entries.
- Real LIBERO observation tensors preserved on CUDA.

## Scientific Boundaries

Checkpoint tensor payloads were not loaded.

Policy checkpoint compatibility and processor
execution remain unverified.

No complete SmolVLA forward pass was executed.

No policy actions were generated.

No non-oracle reasoning generator was verified.

No robotic task-success or reasoning–action
faithfulness evaluation was performed.

## Final Gate Decision

- SmolVLA source availability: **VERIFIED**
- Offline imports: **VERIFIED**
- Safetensors metadata consistency: **TESTED**
- Real LIBERO CUDA tensor continuity: **VERIFIED**
- Checkpoint compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle generator: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Research Artifacts

- `{EVIDENCE}`
- `{DAILY}`
- `{PROGRESS}`

## Day 35 Direction

Investigate actual checkpoint-to-architecture
tensor compatibility, processor construction,
tokenizer availability and memory feasibility.

Only then assess whether controlled
unconditioned inference is appropriate.

Do not authorize reasoning-adapter conditioning
based solely on successful checkpoint loading.
"""

save_new(NOTE, note)

print("PASS: Block 4 research closure note saved")


section("15. VERIFY EXACT ARTIFACT SCOPE")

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
        "Missing or invalid artifact: " + relative,
    )

    if path.suffix == ".md":
        content = path.read_text(encoding="utf-8")

        require(
            "UNVERIFIED" in content
            and "ZERO" in content
            and "DENIED" in content,
            "Scientific restrictions missing: " + relative,
        )

    print("PASS:", relative)

print("PASS: exactly five Block 4 artifacts")
print("PASS: previous research files preserved")
print("PASS: no unrelated repository modifications")


section("16. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five research artifacts staged")
print("PASS: Git whitespace validation")


section("17. COMMIT DAY 34 FINAL RESEARCH")

run_git(
    "commit",
    "-m",
    "Day 34 Block 4: finalize SmolVLA feasibility research",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: final Day 34 research committed")
print("Commit:", commit)


section("18. PUSH TO PRIVATE GITHUB")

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


section("DAY 34 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")

print("Final commit:", commit)
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final gate review: SAVED")
print("Final research note: SAVED")

print("Offline SmolVLA imports: 4/4 VERIFIED")
print("Candidate weight files: 5 PRESENT")
print("Safetensors headers: 5/5 PARSED")
print("Main model tensor entries: 788")
print("Real LIBERO CUDA observation continuity: PASSED")

print("Checkpoint load compatibility: UNVERIFIED")
print("Processor execution: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Live causal availability: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")

section("DAY 34 RESEARCH CLOSURE COMPLETE")
