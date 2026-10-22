"""Day 36 Block 4: final scientific evidence and daily closure.

Review evidence from all four Day 36 research blocks.
Produce the final gate review, daily research report,
advisor progress summary and research closure note.

Commit and push only the five designated artifacts.

No checkpoint loading, inference, adapter conditioning,
optimizer, simulator rollout or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "6d9d515"

SCRIPT = "experiments/day36/04_close_day36.py"
EVIDENCE = "outputs/day36/04_final_gate_review.json"
NOTE = "notes/day36_block4_final_research_closure.md"

SOURCES = {
    "day35": "outputs/day35/04_final_gate_review.json",
    "block1": "outputs/day36/01_inference_input_boundary.json",
    "block2": "outputs/day36/02_meta_checkpoint_compatibility.json",
    "block3_loading": "outputs/day36/03_real_checkpoint_loading.json",
    "block3_inference":
        "outputs/day36/03b_unconditioned_inference_pilot.json",
}

EXPECTED_KEYS = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "observation.language.tokens",
    "observation.language.attention_mask",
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
    output = subprocess.check_output(
        [
            "git", "status", "--porcelain",
            "--untracked-files=all",
        ],
        cwd=ROOT,
        text=True,
    )
    return set(output.splitlines())


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def save_new(relative, contents):
    path = ROOT / relative

    require(
        not path.exists() and not path.is_symlink(),
        "Refusing to overwrite: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(contents.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository is not synchronized",
)

require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged files",
)

require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 3 closing commit verified")
print("PASS: GitHub synchronization verified")
print("PASS: Git author verified")
print("PASS: closure script parses")
print("PASS: working-tree scope verified")


section("1. LOAD RESEARCH EVIDENCE")

records = {
    key: load_json(path)
    for key, path in SOURCES.items()
}

day35 = records["day35"]
b1 = records["block1"]
b2 = records["block2"]
b3_load = records["block3_loading"]
b3_infer = records["block3_inference"]

require(
    day35["status"] == "DAY35_EVIDENCE_REVIEW_PASSED",
    "Day 35 not fully reviewed",
)

require(
    day35["completed_blocks"] == [1, 2, 3, 4],
    "Day 35 not fully closed",
)

require(
    b1["status"] ==
    "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Day 36 Block 1 incomplete",
)

require(
    b2["status"] ==
    "META_ARCHITECTURE_DIAGNOSTIC_COMPLETED",
    "Day 36 Block 2 incomplete",
)

require(
    b3_load["status"] ==
    "CPU_CHECKPOINT_LOADING_DIAGNOSTIC_COMPLETED",
    "Block 3 checkpoint experiment incomplete",
)

require(
    b3_infer["status"] ==
    "UNCONDITIONED_INFERENCE_PILOT_RECORDED",
    "Block 3 inference experiment incomplete",
)

expected_baselines = {
    "block1": "71ca382",
    "block2": "a063cc7",
    "block3_loading": "3bd90ae",
    "block3_inference": "3bd90ae",
}

for name, baseline in expected_baselines.items():
    require(
        records[name]["baseline_commit"] == baseline,
        "Incorrect recorded baseline: " + name,
    )

for name, record in records.items():
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name,
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter unexpectedly authorized: " + name,
    )

    require(
        record["training_readiness"] is False,
        "Training readiness unexpectedly promoted: " + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate changed in " + name,
        )

    print("PASS: verified", name)

print("PASS: scientific restrictions retained across all evidence")


section("2. VERIFY BLOCK 1 — LOCAL INPUT BOUNDARY")

require(
    b1["input_allowlist_verified_in_isolated_test"] is True,
    "Local input boundary not verified",
)

require(
    b1["negative_tests_passed"] == 10,
    "Ten negative tests not verified",
)

test = b1["cpu_test"]

require(
    test["status"] ==
    "INFERENCE_ALLOWLIST_CPU_TEST_PASSED",
    "CPU input experiment incomplete",
)

require(
    set(test["allowlisted_inference_keys"]) == EXPECTED_KEYS,
    "Unexpected inference input keys",
)

require(
    test["processed_task_metadata_type"] == "list",
    "Unexpected processed task representation",
)

require(
    test["processed_task_metadata_excluded"] is True,
    "Task metadata leaked into input payload",
)

require(
    test["allowed_tensor_values_preserved"] is True,
    "Input tensor values changed unexpectedly",
)

require(
    len(test["negative_tests"]) == 10
    and all(
        item["status"] == "PASS"
        and item["rejected"] is True
        for item in test["negative_tests"]
    ),
    "A negative test did not reject its invalid input",
)

print("PASS: actual LIBERO observation CPU preprocessing")
print("PASS: strict five-tensor local allowlist")
print("PASS: ten contaminated/malformed inputs rejected")
print("PASS: raw task metadata excluded")
print("NOTE: global runtime enforcement remains unverified")


section("3. VERIFY BLOCK 2 — MODEL ARCHITECTURE")

meta = b2["meta_construction"]
comparison = b2["compatibility_comparison"]

require(
    meta["status"] == "META_MODEL_CONSTRUCTION_PASSED",
    "Meta model construction incomplete",
)

require(
    meta["model_construction_succeeded"] is True,
    "Model architecture was not constructed",
)

require(
    meta["state_dict_entries"] == 788,
    "Unexpected model tensor inventory",
)

require(
    comparison["comparison_executed"] is True,
    "Parameter comparison not executed",
)

require(
    comparison["checkpoint_tensor_count"] == 788
    and comparison["model_state_dict_count"] == 788,
    "Unexpected checkpoint/model tensor count",
)

require(
    comparison["all_keys_and_shapes_match"] is True,
    "Checkpoint/model key-shape mismatch",
)

require(
    comparison["missing_checkpoint_keys"] == []
    and comparison["unexpected_checkpoint_keys"] == []
    and comparison["shape_mismatches"] == [],
    "Parameter mismatch inventory not empty",
)

require(
    b2["architecture_key_shape_compatibility_verified"] is True,
    "Architecture compatibility not verified",
)

print("PASS: actual meta-device SmolVLA construction")
print("PASS: 788 checkpoint entries")
print("PASS: 788 matching model state_dict entries")
print("PASS: zero missing keys")
print("PASS: zero unexpected keys")
print("PASS: zero shape mismatches")


section("4. VERIFY BLOCK 3 — REAL CHECKPOINT LOADING")

loading = b3_load["load_result"]

require(
    b3_load["strict_cpu_checkpoint_loading_verified"] is True,
    "Strict checkpoint loading not verified",
)

require(
    loading["status"] == "STRICT_CPU_CHECKPOINT_LOAD_PASSED",
    "Checkpoint load did not pass",
)

for field in (
    "checkpoint_tensor_payload_loaded",
    "strict_state_dict_loading_succeeded",
    "assigned_model_parameters_on_cpu",
    "policy_eval_mode_enabled",
):
    require(
        loading[field] is True,
        "Incomplete checkpoint loading step: " + field,
    )

require(
    loading["loaded_tensor_count"] == 788,
    "Unexpected loaded checkpoint tensor count",
)

require(
    loading["loaded_model_state_entries"] == 788,
    "Unexpected loaded model tensor count",
)

require(
    loading["loaded_model_device_counts"] == {"cpu": 788},
    "Unexpected model tensor devices",
)

require(
    loading["loaded_model_dtype_counts"] == {
        "torch.bfloat16": 746,
        "torch.float32": 42,
    },
    "Unexpected checkpoint tensor dtypes",
)

require(
    len(loading["selected_tensor_numerical_checks"]) == 5,
    "Numerical spot checks missing",
)

require(
    all(
        entry["finite"] is True
        for entry in loading[
            "selected_tensor_numerical_checks"
        ].values()
    ),
    "Nonfinite tensor discovered in numerical checks",
)

print("PASS: actual checkpoint tensor payloads loaded")
print("PASS: strict model state_dict assignment")
print("PASS: all 788 entries on CPU")
print("PASS: 746 BF16 and 42 FP32 entries")
print("PASS: selected weights finite")


section("5. VERIFY BLOCK 3 — ACTUAL POLICY INFERENCE")

pilot = b3_infer["result"]

require(
    b3_infer["real_unconditioned_policy_action_generated"] is True,
    "Real policy output not verified",
)

require(
    pilot["status"] ==
    "REAL_UNCONDITIONED_POLICY_INFERENCE_PASSED",
    "Policy inference pilot did not pass",
)

for field in (
    "checkpoint_payload_loaded",
    "strict_checkpoint_assignment",
    "cpu_preprocessing_executed",
    "inference_allowlist_passed",
    "predict_action_chunk_invoked",
    "policy_action_chunk_generated",
):
    require(
        pilot[field] is True,
        "Policy inference stage incomplete: " + field,
    )

require(
    pilot["action_tensor_shape"] == [1, 50, 7],
    "Unexpected action shape",
)

require(
    pilot["action_tensor_dtype"] == "torch.float32",
    "Unexpected action dtype",
)

require(
    pilot["action_tensor_device"] == "cpu",
    "Unexpected action device",
)

require(
    set(pilot["allowed_input_keys"]) == EXPECTED_KEYS,
    "Inference payload included unexpected fields",
)

require(
    pilot["language_token_count"] == 20,
    "Unexpected diagnostic task token count",
)

numbers = [
    pilot["action_min"],
    pilot["action_max"],
    pilot["action_l2_norm"],
    *pilot["action_values_preview"],
]

require(
    all(
        isinstance(value, (int, float))
        and math.isfinite(value)
        for value in numbers
    ),
    "Action diagnostics contain nonfinite values",
)

require(
    pilot["action_min"] <= pilot["action_max"],
    "Action range invalid",
)

require(
    len(pilot["action_values_preview"]) == 7,
    "Unexpected action preview",
)

require(
    pilot["policy_actions_executed_in_environment"] is False,
    "Simulator/hardware action execution unexpectedly recorded",
)

require(
    pilot["dataset_normalization_stats_supplied"] is False,
    "Dataset normalization statistics were unexpectedly supplied",
)

print("PASS: real pretrained SmolVLA inference")
print("PASS: real predict_action_chunk execution")
print("PASS: five-tensor observation-only input")
print("PASS: finite float32 action chunk [1, 50, 7]")
print("Action minimum:", pilot["action_min"])
print("Action maximum:", pilot["action_max"])
print("Action L2 norm:", pilot["action_l2_norm"])
print("PASS: no simulated or physical robot execution")


section("6. FINAL SCIENTIFIC RESTRICTIONS")

for field in (
    "robotic_task_success_evaluated",
    "robot_action_executed_in_environment",
    "action_correctness_verified",
    "canonical_tokenizer_identity_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "live_causal_availability_verified",
    "oracle_free_runtime_dataflow_globally_verified",
    "global_policy_input_enforcement_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "optimizer_created",
    "training_performed",
    "training_readiness",
):
    require(
        b3_infer[field] is False,
        "Unsupported experimental claim: " + field,
    )

require(
    b3_infer["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

for gate in ("G5", "G6", "G7"):
    require(
        b3_infer["gates"][gate] == "UNVERIFIED",
        "Gate unexpectedly promoted",
    )

print("PASS: genuine unconditioned inference VERIFIED")
print("PASS: LIBERO task success NOT EVALUATED")
print("PASS: action scaling/calibration UNVERIFIED")
print("PASS: canonical tokenizer identity UNVERIFIED")
print("PASS: live task authenticity UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("7. DETERMINE REPORT DATE AND OUTPUT PATHS")

recorded_time = datetime.fromisoformat(
    b3_infer["execution_recorded_at"]
)

require(
    recorded_time.tzinfo is not None,
    "Inference timestamp missing timezone",
)

report_date = recorded_time.date().isoformat()

DAILY = f"reports/daily/{report_date}_day36.md"
PROGRESS = f"reports/daily/{report_date}_day36_progress.md"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE, DAILY, PROGRESS}

for relative in ARTIFACTS - {SCRIPT}:
    require(
        not (ROOT / relative).exists(),
        "Refusing to overwrite existing artifact: " + relative,
    )

print("Research date:", report_date)
print("Daily report:", DAILY)
print("Advisor summary:", PROGRESS)
print("PASS: output paths available")


section("8. CREATE FINAL STRUCTURED GATE REVIEW")

closing_time = datetime.now().astimezone().isoformat()

load_rss = round(
    loading["max_process_rss_kib"] / 1024
)

pilot_rss = round(
    pilot["max_process_rss_kib"] / 1024
)

next_priorities = [
    "Verify canonical tokenizer identity and task-tokenization assumptions",
    "Identify the checkpoint's intended observation and action normalization",
    "Trace inference-time preparation, image padding masks and postprocessing",
    "Reproduce the unconditioned action predictions across controlled seeds",
    "Establish action units and safe action scaling before execution",
    "Integrate observation-only inference into a controlled LIBERO rollout",
    "Measure task success and diagnose policy failures",
    "Independently establish non-oracle reasoning-source authenticity",
    "Keep reasoning-adapter conditioning disabled until G5/G6/G7 pass",
]

final = {
    "research_day": 36,
    "reporting_date": report_date,
    "closure_recorded_at": closing_time,
    "baseline_commit": BASELINE,
    "status": "DAY36_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "a063cc7",
        "block2": "3bd90ae",
        "block3": "6d9d515",
    },
    "local_inference_input_allowlist_verified": True,
    "local_inference_input_key_count": 5,
    "negative_input_tests_passed": 10,
    "processed_task_metadata_type": "list",
    "task_metadata_excluded_from_inference_payload": True,
    "meta_model_construction_verified": True,
    "model_state_dict_entries": 788,
    "checkpoint_tensor_entries": 788,
    "checkpoint_model_key_shape_agreement_verified": True,
    "missing_checkpoint_keys": 0,
    "unexpected_checkpoint_keys": 0,
    "shape_mismatches": 0,
    "checkpoint_payload_loading_verified": True,
    "strict_cpu_state_dict_loading_verified": True,
    "checkpoint_bf16_entries": 746,
    "checkpoint_fp32_entries": 42,
    "actual_unconditioned_cpu_inference_verified": True,
    "policy_method_executed": "predict_action_chunk",
    "action_tensor_shape": [1, 50, 7],
    "action_tensor_dtype": "torch.float32",
    "action_tensor_device": "cpu",
    "action_min": pilot["action_min"],
    "action_max": pilot["action_max"],
    "action_l2_norm": pilot["action_l2_norm"],
    "action_values_preview": pilot["action_values_preview"],
    "checkpoint_load_peak_process_rss_mib": load_rss,
    "inference_peak_process_rss_mib": pilot_rss,
    "dataset_normalization_stats_supplied": False,
    "action_scaling_calibration_verified": False,
    "action_correctness_verified": False,
    "robot_actions_executed": False,
    "robotic_task_success_evaluated": False,
    "canonical_tokenizer_identity_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "oracle_free_runtime_dataflow_globally_verified": False,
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
    "next_research_priorities": next_priorities,
    "source_evidence_sha256": {
        name: digest(ROOT / relative)
        for name, relative in SOURCES.items()
    },
}

save_new(EVIDENCE, json.dumps(final, indent=2))

print("PASS: final Day 36 gate review saved")


section("9. CREATE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 36 — MSc Thesis Daily Research Report

**Research date:** {report_date}

**Closure recorded:** {closing_time}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation

## 1. Research Objective

Progress from verified SmolVLA observation preprocessing
to genuine pretrained-model action prediction using the
local LIBERO checkpoint.

The research focused on:

1. Preventing unapproved information from entering a
   locally tested inference payload.
2. Matching the installed policy architecture to the checkpoint.
3. Loading the actual model weights.
4. Executing unconditioned policy inference.

This day did not evaluate task success or train a reasoning
adapter.

## 2. Initial Research Baseline

Day 35 established successful local tokenizer loading,
CPU observation preprocessing, checkpoint metadata
inspection, and preliminary inference-boundary analysis.

No checkpoint payload had been loaded or model action
generated at the end of Day 35.

Starting Git commit: `71ca382`.

## 3. Block 1 — Inference Input Boundary

**Commit:** `a063cc7`

Loaded the recorded LIBERO-Spatial observation and
executed CPU SmolVLA preprocessing.

Constructed a five-tensor inference payload:

| Tensor | Shape | Dtype |
|---|---|---|
| First RGB image | `[1,3,256,256]` | float32 |
| Second RGB image | `[1,3,256,256]` | float32 |
| Robot state | `[1,8]` | float32 |
| Language tokens | `[1,20]` | int64 |
| Attention mask | `[1,20]` | bool |

The processor represented the original task as a list
containing the instruction with a trailing newline.

The original instruction was checked before preprocessing,
and the resulting task metadata was excluded from the
inference tensor payload.

Ten adversarial input tests rejected malformed tensors,
gold-reasoning injection, future expert-action injection
and populated reward/action fields.

**Result:** Local inference boundary PASSED.

**Limitation:** Global enforcement throughout every
policy call remains unverified.

## 4. Block 2 — Architecture Compatibility

**Commit:** `3bd90ae`

Constructed the actual SmolVLA policy on PyTorch's
meta device using the available local backbone
configuration, with pretrained VLM weight loading disabled.

Compared state_dict parameter names and shapes with
the local Safetensors checkpoint.

| Check | Result |
|---|---|
| Model state_dict entries | 788 |
| Checkpoint tensor entries | 788 |
| Missing keys | 0 |
| Unexpected keys | 0 |
| Shape mismatches | 0 |

**Result:** Complete checkpoint/model key-and-shape
agreement verified in the tested configuration.

No real checkpoint tensors were loaded in this block.

## 5. Block 3A — Actual Checkpoint Loading

**Commit:** `6d9d515`

Loaded the real Safetensors tensor payload into CPU RAM
and performed strict model state_dict assignment
to the meta-constructed policy.

Results:

- Real checkpoint tensor payload: LOADED
- Strict state_dict loading: PASSED
- Loaded tensor entries: 788
- BF16 tensor entries: 746
- FP32 tensor entries: 42
- Final state_dict devices: all CPU
- Five selected projection tensors: finite
- Model evaluation mode: enabled

The checkpoint-loading subprocess recorded a peak RSS
of approximately **{load_rss:,} MiB**.

No policy inference was executed in the checkpoint-only test.

## 6. Block 3B — First Genuine Policy Inference

**Commit:** `6d9d515`

Executed a separate offline CPU experiment.

The pilot:

1. Constructed the policy with local backbone assets.
2. Loaded all 788 checkpoint tensors strictly.
3. Loaded the recorded LIBERO observation.
4. Applied the real SmolVLA CPU preprocessor.
5. Selected only five allowed observation/language tensors.
6. Executed `predict_action_chunk()`.
7. Validated the generated output tensor.

**Result: REAL UNCONDITIONED POLICY INFERENCE PASSED.**

| Measurement | Value |
|---|---|
| Output shape | `[1,50,7]` |
| Output dtype | float32 |
| Device | CPU |
| Minimum value | {pilot['action_min']:.8f} |
| Maximum value | {pilot['action_max']:.8f} |
| Action L2 norm | {pilot['action_l2_norm']:.8f} |
| Peak subprocess RSS | {pilot_rss:,} MiB |

First seven flattened action predictions:

`{pilot['action_values_preview']}`

The finite action tensor establishes that the loaded
pretrained policy can produce predictions in this
isolated observation-only pilot.

No action was executed in a simulator or robot.

## 7. Block 4 — Scientific Evidence Closure

Reviewed the original structured evidence from Blocks
1–3, including both separate Block 3 experiments.

Verified checkpoint-loading success, action tensor
properties, scientific limitations and research gates.

Created:

- Final structured gate review.
- Detailed daily research report.
- Advisor progress summary.
- Block 4 research closure note.

## 8. Main Scientific Achievements

Day 36 established a verified progression:

**Real observation preprocessing → local inference input
allowlist → matching policy architecture → actual weight
loading → genuine unconditioned action generation.**

This is a technical inference milestone.

It is not yet evidence that the policy correctly manipulates
objects, achieves LIBERO task success, or improves
reasoning–action faithfulness.

## 9. Limitations and Research Integrity

- Canonical tokenizer identity remains UNVERIFIED.
- Dataset normalization statistics were not supplied.
- Action scaling and physical units remain UNVERIFIED.
- Action correctness remains UNVERIFIED.
- No LIBERO rollout or task-success evaluation occurred.
- The instruction was a recorded diagnostic string,
  not independently authenticated live runtime input.
- Local input filtering was tested; global policy-input
  enforcement remains UNVERIFIED.
- No non-oracle reasoning generator was verified.
- No causal intervention or faithfulness-improvement
  measurement was conducted.
- Adapter conditioning remains DENIED.
- G5/G6/G7 remain UNVERIFIED.
- Training readiness remains FALSE.
- Optimizer steps remain ZERO.
- Learned training was NOT PERFORMED.

The process RSS measurements describe the tested
subprocesses, not a guaranteed GPU memory budget.

## 10. Final Scientific Gate Review

| Research requirement | Status |
|---|---|
| Local inference input allowlist | VERIFIED IN TEST |
| Ten invalid input rejections | PASSED |
| Meta-device policy construction | VERIFIED |
| Checkpoint/model key-shape match | VERIFIED |
| Strict CPU checkpoint loading | VERIFIED |
| Real unconditioned CPU policy inference | VERIFIED IN PILOT |
| Finite `[1,50,7]` action chunk | VERIFIED |
| Canonical tokenizer identity | UNVERIFIED |
| Action calibration | UNVERIFIED |
| LIBERO rollout/task success | NOT EVALUATED |
| Runtime task authenticity | UNVERIFIED |
| Non-oracle reasoning generator | UNVERIFIED |
| Global input enforcement | UNVERIFIED |
| Global adapter enforcement | UNVERIFIED |
| Adapter conditioning | DENIED |
| G5/G6/G7 | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |

## 11. Day 37 Research Priorities

Day 37 should shift from proving that inference runs
to validating the inference pipeline's semantics.

Priorities:

1. Verify tokenizer provenance and normalization assets.
2. Trace observation transforms and action postprocessing.
3. Verify action scaling, action units and expected ranges.
4. Establish reproducible action generation with controlled seeds.
5. Prepare controlled LIBERO rollout integration.
6. Measure actual task success independently before
   introducing reasoning conditioning.

## 12. Git History

- Block 1: `a063cc7`
- Block 2: `3bd90ae`
- Block 3: `6d9d515`
- Block 4: final closing commit
"""

save_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("10. CREATE ADVISOR PROGRESS SUMMARY")

advisor = f"""# MSc Thesis Advisor Progress — Day 36

**Date:** {report_date}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation

## Research Focus

Investigated whether the local pretrained SmolVLA
checkpoint could generate genuine actions from
recorded LIBERO-Spatial visual, robot-state and
language observations.

## Completed Work

**Inference input preparation:** Executed SmolVLA
CPU preprocessing and verified a local strict
five-tensor input boundary. Ten tests successfully
rejected malformed or unapproved inputs.

**Architecture verification:** Constructed SmolVLA
on the PyTorch meta device and compared its state_dict
against the local checkpoint. All 788 parameter keys
and shapes matched.

**Model loading:** Successfully loaded and strictly
assigned all 788 actual checkpoint tensor payloads
to the CPU model.

**Actual policy inference:** Invoked the real
`predict_action_chunk()` method with the recorded
LIBERO observation and produced a finite float32
action tensor of shape **[1,50,7]**.

The CPU inference subprocess reported a peak RSS
of approximately **{pilot_rss:,} MiB**.

## Main Result

**Genuine unconditioned SmolVLA policy inference
was successfully demonstrated.**

This establishes the feasibility of generating
pretrained-model action predictions in the local
environment.

It does not yet establish correctness of the actions,
valid normalization, or success in a LIBERO rollout.

## Current Limitations

- Canonical tokenizer provenance: UNVERIFIED
- Action normalization and scaling: UNVERIFIED
- Task success: NOT EVALUATED
- Live instruction authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global input enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Next Steps

Verify action postprocessing and normalization,
establish reproducible observation-to-action
inference, then integrate controlled LIBERO
rollouts to assess actual manipulation performance.

The reasoning–action faithfulness component will
be introduced only after its independent causal
and non-oracle evidence requirements are satisfied.
"""

save_new(PROGRESS, advisor)

print("PASS: advisor progress summary saved")


section("11. CREATE FINAL BLOCK 4 RESEARCH NOTE")

note = f"""# Day 36 Block 4 — Final Research Closure

**Date:** {report_date}

**Closure:** {closing_time}

**Starting commit:** `{BASELINE}`

## Experimental Evidence

- Block 1: isolated inference input boundary
- Block 2: meta-device architecture compatibility
- Block 3A: actual CPU checkpoint loading
- Block 3B: real unconditioned CPU action inference

## Confirmed Results

- Five allowed observation/language tensors.
- Ten invalid-input tests passed.
- Model/checkpoint tensor key-shape match: 788/788.
- Strict CPU checkpoint loading: verified.
- Real SmolVLA `predict_action_chunk()` execution: verified.
- Finite predicted action chunk: `[1,50,7]`.
- Inference peak subprocess RSS: {pilot_rss:,} MiB.

## Scientific Interpretation

Day 36 successfully advanced from preprocessing
to real pretrained policy action generation.

No action was executed in LIBERO or on hardware.
Task success, normalization correctness and
reasoning–action faithfulness remain unmeasured.

## Required Research Restrictions

- Canonical tokenizer identity: UNVERIFIED
- Action scaling: UNVERIFIED
- Live task authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global inference boundary enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Final Artifacts

- `{EVIDENCE}`
- `{DAILY}`
- `{PROGRESS}`

## Recommended Day 37 Direction

Investigate normalization, tokenizer identity,
action semantics and reproducible inference
before starting controlled LIBERO rollouts.

No reasoning conditioning is authorized.

## Evidence SHA-256 Fingerprints

""" + "\n".join(
    f"- `{name}`: `{digest(ROOT / path)}`"
    for name, path in SOURCES.items()
)

save_new(NOTE, note)

print("PASS: final Block 4 research note saved")


section("12. VERIFY EXACT ARTIFACT SCOPE")

require(
    status() == {"?? " + item for item in ARTIFACTS},
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid artifact: " + relative,
    )

    print("PASS:", relative)

print("PASS: exactly five Block 4 research artifacts")
print("PASS: prior experimental files unchanged")


section("13. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five files staged")
print("PASS: Git whitespace validation")


section("14. COMMIT FINAL DAY 36 RESEARCH")

run_git(
    "commit",
    "-m",
    "Day 36 Block 4: finalize real SmolVLA inference research",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Day 36 final commit:", commit)


section("15. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 36 — FINAL RESEARCH STATUS")

for block in range(1, 5):
    print(f"Block {block}: CLOSED")

print("Final commit:", commit)
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final scientific gate review: SAVED")
print("Block 4 research note: SAVED")

print("Local input boundary: VERIFIED IN TEST")
print("Checkpoint/model architecture match: VERIFIED")
print("Strict CPU checkpoint loading: VERIFIED")
print("Real unconditioned SmolVLA inference: VERIFIED")
print("Generated action tensor: [1, 50, 7]")

print("LIBERO task success: NOT EVALUATED")
print("Action normalization/calibration: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 36 RESEARCH CLOSURE COMPLETE")
