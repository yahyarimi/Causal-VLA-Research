"""Day 37 Block 2 — close checkpoint normalization research.

Review seven diagnostic experiments (02 through 02g).
Preserve the two failed interface tests and their corrections.
Create a research note and commit only the designated artifacts.

No model loading, inference, robot execution or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "a869145"

NAMES = ["02", "02b", "02c", "02d", "02e", "02f", "02g"]

SCRIPTS = {
    "02": "experiments/day37/02_trace_normalization_statistics.py",
    "02b": "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "02c": "experiments/day37/02c_test_checkpoint_statistics.py",
    "02d": "experiments/day37/02d_restore_saved_processors.py",
    "02e": "experiments/day37/02e_diagnose_restored_stats.py",
    "02f": "experiments/day37/02f_verify_restored_processor_parity.py",
    "02g": "experiments/day37/02g_verify_postprocessor_contract.py",
}

OUTPUTS = {
    "02": "outputs/day37/02_normalization_statistics_trace.json",
    "02b": "outputs/day37/02b_checkpoint_processor_assets.json",
    "02c": "outputs/day37/02c_checkpoint_statistics_execution.json",
    "02d": "outputs/day37/02d_saved_processor_restoration.json",
    "02e": "outputs/day37/02e_restored_stats_diagnostic.json",
    "02f": "outputs/day37/02f_restored_processor_parity.json",
    "02g": "outputs/day37/02g_postprocessor_contract.json",
}

CLOSE_SCRIPT = "experiments/day37/02_close_normalization_research.py"
NOTE = "notes/day37_block2_checkpoint_normalization.md"

ORIGINAL_ARTIFACTS = set(SCRIPTS.values()) | set(OUTPUTS.values())
ALL_ARTIFACTS = ORIGINAL_ARTIFACTS | {CLOSE_SCRIPT, NOTE}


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


def status():
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT, text=True
        ).splitlines()
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2 — FINAL NORMALIZATION RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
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
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged modifications",
)
require(
    status() == {
        "?? " + x for x in ORIGINAL_ARTIFACTS | {CLOSE_SCRIPT}
    },
    "Unexpected repository changes: " + repr(sorted(status())),
)
require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing research note",
)

for relative in SCRIPTS.values():
    ast.parse((ROOT / relative).read_text(encoding="utf-8"))

ast.parse(
    (ROOT / CLOSE_SCRIPT).read_text(encoding="utf-8")
)

records = {
    name: load_json(OUTPUTS[name])
    for name in NAMES
}

print("PASS: Block 1 closing commit verified")
print("PASS: GitHub synchronization and author verified")
print("PASS: all eight Python scripts parse")
print("PASS: exactly 15 initial untracked artifacts")


section("1. VERIFY EXPERIMENT IDENTITIES AND RESTRICTIONS")

for name, record in records.items():
    require(
        record["research_day"] == 37
        and record["block"] == 2,
        "Incorrect experiment identity: " + name,
    )

    require(
        record["baseline_commit"] == BASELINE,
        "Incorrect experiment baseline: " + name,
    )

    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name,
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized: " + name,
    )

    require(
        record["training_readiness"] is False,
        "Training readiness unexpectedly promoted: " + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted: " + name,
        )

    print("PASS: Block 2" + name[2:] + " evidence and restrictions")

print("PASS: zero optimizer steps across all seven experiments")


section("2. VERIFY CHECKPOINT-PACKAGED STATISTICS")

trace = records["02"]
assets = records["02b"]

require(
    trace["status"] == "NORMALIZATION_STATISTICS_TRACE_COMPLETED",
    "Initial statistics search incomplete",
)

require(
    trace["normalization_mapping"] == {
        "VISUAL": "IDENTITY",
        "STATE": "MEAN_STD",
        "ACTION": "MEAN_STD",
    },
    "Unexpected normalization mapping",
)

require(
    trace["required_feature_dimensions"] == {
        "observation.state": 8,
        "action": 7,
    },
    "Unexpected feature dimensions",
)

require(
    assets["status"] ==
    "CHECKPOINT_PROCESSOR_ASSET_INSPECTION_COMPLETED",
    "Saved processor asset inspection incomplete",
)

require(
    assets["saved_processor_files_present"] is True,
    "Checkpoint processor artifacts not verified",
)

expected_stats = {
    "observation.state.mean": [8],
    "observation.state.std": [8],
    "action.mean": [7],
    "action.std": [7],
}

pre_tensors = assets["processor_safetensors"][
    "preprocessor_tensors"
]["tensors"]

post_tensors = assets["processor_safetensors"][
    "postprocessor_tensors"
]["tensors"]

require(
    set(pre_tensors) == set(expected_stats)
    and set(post_tensors) == set(expected_stats),
    "Unexpected saved statistics inventory",
)

for name, shape in expected_stats.items():
    for collection in (pre_tensors, post_tensors):
        require(
            collection[name]["shape"] == shape,
            "Saved statistic dimension mismatch: " + name,
        )
        require(
            collection[name]["all_finite"] is True,
            "Nonfinite saved statistic: " + name,
        )

    require(
        pre_tensors[name]["values"] ==
        post_tensors[name]["values"],
        "Saved pre/post statistics differ: " + name,
    )

    if name.endswith(".std"):
        require(
            all(v > 0 for v in pre_tensors[name]["values"]),
            "Nonpositive saved standard deviation: " + name,
        )

print("PASS: saved processor configurations present")
print("PASS: state statistics have eight dimensions")
print("PASS: action statistics have seven dimensions")
print("PASS: all four pre/post statistics match exactly")
print("PASS: all saved statistics finite; standard deviations positive")


section("3. VERIFY FACTORY-RECONSTRUCTED TRANSFORMATIONS")

factory = records["02c"]

require(
    factory["status"] ==
    "CHECKPOINT_STATISTICS_EXECUTION_RECORDED",
    "Factory processor diagnostic not recorded",
)

require(
    factory["saved_statistics_factory_execution_verified"] is True,
    "Factory normalization test failed",
)

factory_result = factory["runtime_result"]

require(
    factory_result["status"] ==
    "CHECKPOINT_STATISTICS_PROCESSOR_EXECUTION_PASSED",
    "Factory pipeline test incomplete",
)

require(
    factory_result["saved_statistics_identical_pre_post"] is True,
    "Saved statistics disagree",
)

require(
    factory_result["normalization_formula_verified"] is True
    and factory_result["unnormalization_formula_verified"] is True,
    "Checkpoint normalization formulas not verified",
)

for name in ("state_normalization", "action_unnormalization"):
    require(
        factory_result[name]["formula_matches_pipeline"] is True,
        "Pipeline formula mismatch: " + name,
    )
    require(
        factory_result[name]["max_abs_formula_difference"] == 0.0,
        "Nonzero observed formula difference: " + name,
    )

print("PASS: real recorded-state normalization formula")
print("PASS: synthetic-action unnormalization formula")
print("PASS: exact numerical agreement in factory tests")


section("4. PRESERVE FAILED RESTORATION DIAGNOSTICS")

failed_type = records["02d"]["runtime_result"]

require(
    failed_type["status"] ==
    "SERIALIZED_PROCESSOR_RESTORATION_FAILED",
    "Expected failed type diagnostic absent",
)
require(
    failed_type["preprocessor_restored"] is True
    and failed_type["postprocessor_restored"] is True,
    "Processor loading was not completed in type diagnostic",
)
require(
    "Restored statistic is not a tensor" in
    failed_type["error_message"],
    "Original type error differs",
)

type_fix = records["02e"]["runtime_result"]

require(
    type_fix["status"] ==
    "RESTORED_STATISTICS_TYPE_DIAGNOSTIC_COMPLETED",
    "Type diagnosis incomplete",
)

require(
    type_fix["all_restored_statistics_match_saved_values"] is True,
    "Restored statistics not verified against original values",
)

for part in ("preprocessor", "postprocessor"):
    for name in expected_stats:
        entry = type_fix["statistics"][part][name]

        require(
            entry["type"] == "ndarray",
            "Unexpected restored statistic representation",
        )

        require(
            entry["exactly_matches_saved"] is True,
            "Restored statistic differs from saved value",
        )

failed_action = records["02f"]["runtime_result"]

require(
    failed_action["status"] ==
    "RESTORED_PROCESSOR_NUMERICAL_PARITY_FAILED",
    "Expected failed action-contract diagnostic absent",
)

require(
    failed_action["input_tensor_parity_verified"] is True,
    "Restored preprocessing parity not established",
)

require(
    failed_action["restored_statistics_exactly_match_checkpoint"]
    is True,
    "Restored checkpoint statistics not established",
)

require(
    "EnvTransition must be a dictionary" in
    failed_action["error_message"],
    "Original restored-postprocessor error differs",
)

print("PASS: original NumPy/tensor-type diagnostic preserved")
print("PASS: NumPy restored statistics match checkpoint exactly")
print("PASS: original dictionary-input diagnostic preserved")
print("PASS: five-tensor preprocessor parity preserved")


section("5. VERIFY SUCCESSFUL ACTION POSTPROCESSOR CORRECTION")

post = records["02g"]

require(
    post["status"] ==
    "SAVED_POSTPROCESSOR_CONTRACT_DIAGNOSTIC_RECORDED",
    "Corrected postprocessor evidence missing",
)

require(
    post["previous_five_input_tensor_parity_verified"] is True,
    "Earlier preprocessing parity lost",
)

require(
    post["restored_action_postprocessing_parity_verified"] is True,
    "Saved postprocessor parity not verified",
)

r = post["runtime_result"]

require(
    r["status"] ==
    "SAVED_ACTION_POSTPROCESSOR_PARITY_PASSED",
    "Saved action postprocessor did not pass",
)

for field in (
    "serialized_postprocessor_restored",
    "saved_action_statistics_verified",
    "dictionary_action_input_accepted",
    "restored_postprocessing_executed",
    "factory_postprocessing_executed",
    "action_parity_verified",
    "formula_verified",
):
    require(
        r[field] is True,
        "Incomplete corrected action test: " + field,
    )

comparison = r["action_comparison"]

require(
    comparison["input_shape"] == [1, 50, 7]
    and comparison["output_shape"] == [1, 50, 7],
    "Unexpected action tensor shape",
)

require(
    comparison["output_dtype"] == "torch.float32",
    "Unexpected action output dtype",
)

require(
    comparison["restored_factory_exact"] is True,
    "Restored/factory action mismatch",
)

require(
    comparison["max_abs_parity_difference"] == 0.0,
    "Nonzero restored/factory action difference",
)

require(
    comparison["checkpoint_formula_matches"] is True,
    "Saved action-statistics formula mismatch",
)

require(
    comparison["max_abs_formula_difference"] == 0.0,
    "Nonzero saved-formula difference",
)

require(
    comparison["synthetic_action_input"] is True,
    "Action input was not identified as synthetic",
)

print("PASS: saved postprocessor accepts action dictionary")
print("PASS: restored and factory postprocessors agree exactly")
print("PASS: mean/std action formula verified")
print("PASS: synthetic input correctly distinguished from policy output")


section("6. VERIFY OUTSTANDING RESEARCH GATES")

require(
    post["actual_libero_action_calibration_verified"] is False,
    "LIBERO action calibration prematurely promoted",
)

require(
    post["checkpoint_training_dataset_provenance_verified"] is False,
    "Training-dataset provenance prematurely promoted",
)

require(
    post["canonical_tokenizer_identity_verified"] is False,
    "Canonical tokenizer identity prematurely promoted",
)

require(
    post["policy_inference_executed_this_step"] is False,
    "Unexpected inference in action parity experiment",
)

require(
    post["robot_actions_executed"] is False,
    "Unexpected simulator action",
)

print("Checkpoint processor association: VERIFIED")
print("Serialized processor restoration: VERIFIED IN TEST")
print("Preprocessor numerical parity: VERIFIED IN TEST")
print("Postprocessor numerical parity: VERIFIED IN TEST")

print("Original training-dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Action units and LIBERO calibration: UNVERIFIED")
print("Checkpoint-normalized full-model inference: NOT YET TESTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. CREATE BLOCK 2 RESEARCH NOTE")

when = datetime.fromisoformat(
    post["execution_recorded_at"]
)

require(
    when.tzinfo is not None,
    "Experiment timestamp lacks timezone",
)

note = f"""# Day 37 Block 2 — Checkpoint Normalization and Processor Restoration

**Research date:** {when.date().isoformat()}

**Starting commit:** `{BASELINE}`

## Objective

Identify the SmolVLA checkpoint's saved state/action
normalization statistics, execute the relevant transformations,
and verify that directly restored processor pipelines agree
with factory-reconstructed CPU processors.

No policy model inference, LIBERO rollout, reasoning adapter,
optimizer, or training was executed during this block.

## 1. Initial Statistics Search

The initial search located no filename-matching statistics JSON,
YAML, or NPZ files.

However, direct inspection of the checkpoint directory
revealed processor-specific Safetensors files.

This corrected the earlier incomplete asset search.

## 2. Saved Processor Artifacts

- `policy_preprocessor.json`
- `policy_postprocessor.json`
- `policy_preprocessor_step_5_normalizer_processor.safetensors`
- `policy_postprocessor_step_1_unnormalizer_processor.safetensors`

The manifests reference the corresponding serialized
normalization state files.

The original preprocessor manifest targets CUDA and the
original Hugging Face backbone identifier.

Offline CPU restoration used only the necessary device
and local-tokenizer-path overrides.

## 3. Saved Normalization Statistics

| Statistic | Shape |
|---|---|
| observation.state.mean | [8] |
| observation.state.std | [8] |
| action.mean | [7] |
| action.std | [7] |

All values were finite, and standard deviations were positive.

All four saved statistics matched exactly between
the preprocessor and postprocessor Safetensors files.

The configured normalization contract is:

- VISUAL: IDENTITY
- STATE: MEAN_STD
- ACTION: MEAN_STD

The statistics are checkpoint-packaged and referenced by
saved processor manifests.

The original training-dataset statistics-generation
provenance remains independently unverified.

## 4. Factory Pipeline Execution

A CPU-reconstructed preprocessor using the saved statistics
normalized the real recorded LIBERO state.

The measured output matched:

`(state - saved_mean) / (saved_std + eps)`

The synthetic-action postprocessor output matched:

`action * saved_std + saved_mean`

Maximum observed formula difference: 0.0 in both tests.

## 5. First Restoration Diagnostic and Correction

The serialized preprocessor and postprocessor both loaded.

However, the first verification expected each restored statistic
to be a torch.Tensor and stopped when it encountered
a NumPy ndarray.

A separate diagnostic confirmed that all eight restored
statistic occurrences (four in each pipeline) were NumPy
arrays that converted to tensors without changing their
numerical values.

Every converted value matched its saved checkpoint tensor
exactly.

The original failure has been preserved in evidence.

## 6. Restored Preprocessor Numerical Parity

The serialized preprocessor was executed on the recorded
LIBERO observation and task instruction.

It produced outputs exactly equal to the factory pipeline
for these five tensors:

- observation.images.image: [1,3,256,256]
- observation.images.image2: [1,3,256,256]
- observation.state: [1,8]
- observation.language.tokens: [1,20]
- observation.language.attention_mask: [1,20]

All comparisons passed with exact tensor equality.

## 7. Second Diagnostic and Corrected Postprocessor Contract

The first postprocessor parity attempt passed a raw action tensor
to the saved pipeline and failed because the serialized pipeline
expected an environment-transition dictionary.

That failed diagnostic was preserved.

The corrected test supplied:

`{{"action": synthetic_action}}`

The restored pipeline returned a dictionary containing an
unnormalized `action` tensor.

The restored and factory postprocessors then produced exactly
identical float32 action tensors of shape [1,50,7].

- Restored/factory maximum absolute difference: 0.0
- Saved mean/std formula maximum difference: 0.0
- Synthetic input correctly identified: TRUE

## 8. Research Interpretation

Block 2 establishes numerical restoration and parity of
the checkpoint-associated preprocessing and action
postprocessing pipelines under the tested offline CPU conditions.

This is an essential correction to the Day 36 baseline,
which generated finite actions without supplying checkpoint
normalization statistics.

It does not establish that the original training dataset
can be reconstructed, that the canonical tokenizer has been
independently authenticated, or that generated actions
have correct LIBERO physical/control semantics.

A genuine full-model inference experiment using the
checkpoint's saved preprocessing and postprocessing
remains the next necessary step.

## 9. Scientific Gates

| Requirement | Status |
|---|---|
| Saved processor artifact association | VERIFIED |
| Saved normalization tensor dimensions | VERIFIED |
| Pre/post saved statistics equality | VERIFIED |
| Restored NumPy statistics equality | VERIFIED |
| Real-observation preprocessing parity | VERIFIED IN TEST |
| Synthetic action-postprocessing parity | VERIFIED IN TEST |
| Original training-dataset provenance | UNVERIFIED |
| Canonical tokenizer identity | UNVERIFIED |
| Correct LIBERO action calibration | UNVERIFIED |
| Normalized pretrained-model inference | NOT YET TESTED |
| LIBERO task success | NOT EVALUATED |
| Non-oracle reasoning generator | UNVERIFIED |
| Global input enforcement | UNVERIFIED |
| Adapter conditioning | DENIED |
| G5/G6/G7 | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |

## 10. Block 3 Priorities

1. Load the genuine pretrained SmolVLA checkpoint.
2. Restore the saved CPU-compatible input processor.
3. Use only the five previously allowlisted tensors.
4. Generate a genuine action chunk without oracle inputs.
5. Restore and apply saved action postprocessing.
6. Compare raw and unnormalized predictions numerically.
7. Do not execute actions or infer task success from their values.
8. Preserve G5/G6/G7 and adapter-conditioning restrictions.

## Evidence SHA-256

""" + "\n".join(
    f"- `{name}`: `{file_hash(ROOT / OUTPUTS[name])}`"
    for name in NAMES
)

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 2 scientific research note saved")


section("8. VALIDATE EXACT ARTIFACT SCOPE")

require(
    status() == {"?? " + name for name in ALL_ARTIFACTS},
    "Unexpected working-tree changes: " + repr(sorted(status())),
)

for relative in sorted(ALL_ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid research artifact: " + relative,
    )

    print("PASS:", relative)

require(
    len(ALL_ARTIFACTS) == 16,
    "Unexpected artifact count",
)

print("PASS: exactly 16 intended Block 2 artifacts")
print("PASS: original checkpoint and source files unchanged")


section("9. STAGE AND COMMIT")

run_git("add", "--", *sorted(ALL_ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ALL_ARTIFACTS,
    "Unexpected staged files",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exact staging allowlist verified")
print("PASS: Git whitespace validation")

run_git(
    "commit",
    "-m",
    "Day 37 Block 2: verify checkpoint normalization processor parity",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 2 committed")
print("Commit:", commit)


section("10. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 37 BLOCK 2 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Checkpoint-packaged statistics: VERIFIED")
print("Serialized processor restoration: VERIFIED IN TEST")
print("Restored/factory preprocessing parity: VERIFIED")
print("Restored/factory action-postprocessing parity: VERIFIED")
print("Saved normalization formulas: VERIFIED IN TEST")

print("Normalized real SmolVLA inference: NOT YET TESTED")
print("Original training-dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("LIBERO action calibration: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 37 BLOCK 2 RESEARCH CLOSURE COMPLETE")
