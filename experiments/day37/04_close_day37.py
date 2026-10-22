"""Day 37 Block 4 — final research evidence review and closure.

Review verified evidence from Blocks 1, 2 and 3.
Write the final scientific gate review, detailed daily report,
advisor summary and Block 4 research note.

Commit exactly five intended artifacts and push to GitHub.

No pretrained model loading, inference, robot execution,
reasoning adapter conditioning, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f57d7a4"

SCRIPT = "experiments/day37/04_close_day37.py"
EVIDENCE = "outputs/day37/04_final_gate_review.json"
NOTE = "notes/day37_block4_final_research_closure.md"

SOURCES = {
    "day36": "outputs/day36/04_final_gate_review.json",
    "block1": "outputs/day37/01_tokenizer_normalization_audit.json",
    "block1_typed": "outputs/day37/01b_typed_postprocessor.json",
    "block2_assets": "outputs/day37/02b_checkpoint_processor_assets.json",
    "block2_factory": "outputs/day37/02c_checkpoint_statistics_execution.json",
    "block2_restored": "outputs/day37/02e_restored_stats_diagnostic.json",
    "block2_input": "outputs/day37/02f_restored_processor_parity.json",
    "block2_output": "outputs/day37/02g_postprocessor_contract.json",
    "block3_preflight": "outputs/day37/03_preflight_normalized_inference.json",
    "block3_inference": "outputs/day37/03b_normalized_policy_inference.json",
    "block3_audit": "outputs/day37/03c_normalized_action_audit.json",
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


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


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

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("x", encoding="utf-8") as stream:
        stream.write(
            contents.rstrip("\n") + "\n"
        )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)

require(
    git("config", "user.email")
    == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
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
print("PASS: main synchronized with origin/main")
print("PASS: Git author verified")
print("PASS: working-tree scope verified")


section("1. LOAD PREVIOUS RESEARCH EVIDENCE")

records = {
    name: read_json(path)
    for name, path in SOURCES.items()
}

day36 = records["day36"]
b1 = records["block1"]
b1_typed = records["block1_typed"]
b2_assets = records["block2_assets"]
b2_factory = records["block2_factory"]
b2_restored = records["block2_restored"]
b2_input = records["block2_input"]
b2_output = records["block2_output"]
b3_preflight = records["block3_preflight"]
b3_inference = records["block3_inference"]
b3_audit = records["block3_audit"]

require(
    day36["status"] == "DAY36_EVIDENCE_REVIEW_PASSED",
    "Day 36 baseline incomplete",
)

require(
    day36["completed_blocks"] == [1, 2, 3, 4],
    "Day 36 not fully closed",
)

require(
    day36["actual_unconditioned_cpu_inference_verified"]
    is True,
    "Day 36 real inference not verified",
)

expected_baselines = {
    "block1": "9a65a1b",
    "block1_typed": "9a65a1b",
    "block2_assets": "a869145",
    "block2_factory": "a869145",
    "block2_input": "a869145",
    "block2_output": "a869145",
    "block3_preflight": "074aa4a",
    "block3_inference": "074aa4a",
    "block3_audit": "074aa4a",
}

for name, baseline in expected_baselines.items():
    require(
        records[name]["baseline_commit"] == baseline,
        "Incorrect experiment baseline: " + name,
    )

for name, record in records.items():
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps: " + name,
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning changed: " + name,
    )

    require(
        record["training_readiness"] is False,
        "Training readiness changed: " + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted: " + name,
        )

    print("PASS: verified", name)

print("PASS: scientific restrictions preserved throughout Day 37")


section("2. VERIFY BLOCK 1 — TOKENIZER AND NORMALIZATION")

require(
    b1["status"]
    == "TOKENIZER_NORMALIZATION_DIAGNOSTIC_COMPLETED",
    "Block 1 initial audit incomplete",
)

require(
    b1["original_vlm_identifier"]
    == "HuggingFaceTB/SmolVLM2-500M-Instruct",
    "Unexpected configured backbone",
)

require(
    b1_typed["status"]
    == "TYPED_POSTPROCESSOR_PROBE_RECORDED",
    "Block 1 corrected experiment missing",
)

typed = b1_typed["runtime_result"]

require(
    typed["status"]
    == "TYPED_POSTPROCESSOR_DIAGNOSTIC_COMPLETED",
    "Typed postprocessor diagnostic incomplete",
)

require(
    typed["no_stats_typed_probe"]["unchanged"] is True,
    "No-statistics output behavior not verified",
)

require(
    typed["synthetic_stats_probe"][
        "formula_agrees_within_1e_5"
    ] is True,
    "Synthetic normalization formula not verified",
)

require(
    typed["newline_tokenization"]["plain_token_count"] == 19,
    "Unexpected plain instruction token count",
)

require(
    typed["newline_tokenization"]["newline_token_count"] == 20,
    "Unexpected newline instruction token count",
)

print("PASS: local tokenizer assets inspected")
print("PASS: newline tokenization verified")
print("PASS: no-statistics postprocessor behavior verified")
print("PASS: artificial MEAN_STD formula verified")


section("3. VERIFY BLOCK 2 — SAVED PROCESSOR RESTORATION")

require(
    b2_assets["saved_processor_files_present"] is True,
    "Saved checkpoint processor files missing",
)

expected_stats = {
    "observation.state.mean": [8],
    "observation.state.std": [8],
    "action.mean": [7],
    "action.std": [7],
}

pre_tensors = b2_assets["processor_safetensors"][
    "preprocessor_tensors"
]["tensors"]

post_tensors = b2_assets["processor_safetensors"][
    "postprocessor_tensors"
]["tensors"]

require(
    set(pre_tensors) == set(expected_stats)
    and set(post_tensors) == set(expected_stats),
    "Unexpected saved-statistics inventory",
)

for key, shape in expected_stats.items():
    require(
        pre_tensors[key]["shape"] == shape
        and post_tensors[key]["shape"] == shape,
        "Statistics shape mismatch: " + key,
    )

    require(
        pre_tensors[key]["values"] ==
        post_tensors[key]["values"],
        "Saved pre/post statistics differ: " + key,
    )

    require(
        pre_tensors[key]["all_finite"] is True,
        "Nonfinite saved statistic: " + key,
    )

require(
    b2_factory["saved_statistics_factory_execution_verified"]
    is True,
    "Factory checkpoint-statistics test incomplete",
)

require(
    b2_factory["runtime_result"][
        "normalization_formula_verified"
    ] is True,
    "State normalization formula unverified",
)

require(
    b2_factory["runtime_result"][
        "unnormalization_formula_verified"
    ] is True,
    "Action unnormalization formula unverified",
)

require(
    b2_restored["runtime_result"][
        "all_restored_statistics_match_saved_values"
    ] is True,
    "Restored NumPy statistics did not match",
)

require(
    b2_input["runtime_result"][
        "input_tensor_parity_verified"
    ] is True,
    "Saved preprocessing parity unverified",
)

require(
    b2_output[
        "restored_action_postprocessing_parity_verified"
    ] is True,
    "Saved action postprocessing parity unverified",
)

require(
    b2_output["runtime_result"]["status"]
    == "SAVED_ACTION_POSTPROCESSOR_PARITY_PASSED",
    "Restored action postprocessor test incomplete",
)

print("PASS: four checkpoint-packaged statistics verified")
print("PASS: saved state mean/std dimensions = 8")
print("PASS: saved action mean/std dimensions = 7")
print("PASS: restored preprocessing numerical parity")
print("PASS: restored action postprocessing numerical parity")


section("4. VERIFY BLOCK 3 — REAL NORMALIZED INFERENCE")

require(
    b3_preflight["status"]
    == "NORMALIZED_INFERENCE_PREFLIGHT_PASSED",
    "Block 3 preflight incomplete",
)

require(
    b3_inference["status"]
    == "NORMALIZED_INFERENCE_PILOT_RECORDED",
    "Real inference evidence not recorded",
)

require(
    b3_inference["genuine_normalized_policy_inference_verified"]
    is True,
    "Real normalized inference not verified",
)

require(
    b3_inference[
        "actual_policy_action_postprocessing_verified"
    ] is True,
    "Real action postprocessing not verified",
)

r = b3_inference["runtime_result"]

require(
    r["status"]
    == "REAL_CHECKPOINT_NORMALIZED_INFERENCE_PASSED",
    "Actual normalized inference did not pass",
)

require(
    r["strict_checkpoint_assignment"] is True,
    "Strict model checkpoint loading not verified",
)

require(
    r["loaded_model_state_entries"] == 788,
    "Incorrect loaded model tensor count",
)

require(
    r["saved_state_normalization_verified"] is True,
    "Actual state normalization not verified",
)

require(
    r["predict_action_chunk_invoked"] is True,
    "Real policy method was not invoked",
)

require(
    r["raw_action_chunk_generated"] is True,
    "Raw action chunk missing",
)

require(
    r["saved_action_postprocessing_executed"] is True,
    "Real action postprocessing not executed",
)

require(
    r["action_postprocessing_formula_verified"] is True,
    "Action postprocessing formula not verified",
)

for name in ("raw_action", "postprocessed_action"):
    require(
        r[name]["shape"] == [1, 50, 7],
        "Unexpected action tensor shape: " + name,
    )

    require(
        r[name]["all_finite"] is True,
        "Nonfinite policy output: " + name,
    )

require(
    r["raw_postprocessed_values_differ"] is True,
    "Checkpoint postprocessing did not change action values",
)

require(
    b3_audit["status"]
    == "NORMALIZED_INFERENCE_ACTION_AUDIT_PASSED",
    "Independent action audit incomplete",
)

require(
    b3_audit["action_values_per_array"] == 350,
    "Action audit has incorrect tensor inventory",
)

require(
    b3_audit[
        "max_independent_postprocessing_formula_error"
    ] == 0.0,
    "Independent postprocessing formula error nonzero",
)

require(
    len(b3_audit["per_dimension_diagnostics"]) == 7,
    "Seven-dimensional action audit missing",
)

require(
    b3_audit["per_dimension_diagnostics"][6][
        "postprocessed_abs_gt_1_count"
    ] == 22,
    "Channel 6 diagnostic count changed",
)

raw = b3_audit["raw_action_summary"]
processed = b3_audit["postprocessed_action_summary"]

difference = b3_audit[
    "max_raw_postprocessed_abs_difference"
]

require(
    math.isclose(
        difference,
        1.9551135301589966,
        rel_tol=1e-6,
    ),
    "Unexpected raw/postprocessed difference",
)

print("PASS: strict loading of 788 pretrained weights")
print("PASS: genuine normalized SmolVLA inference")
print("PASS: saved action postprocessing executed")
print("PASS: raw action shape [1,50,7]")
print("PASS: postprocessed action shape [1,50,7]")
print("PASS: 350 predictions independently audited")
print("PASS: checkpoint action formula error = 0.0")
print("PASS: per-dimension statistics verified")
print("Peak process RSS MiB:", r["peak_process_rss_mib"])


section("5. FINAL SCIENTIFIC GATE REVIEW")

require(
    b3_inference["robot_actions_executed"] is False,
    "Robot actions were unexpectedly executed",
)

require(
    b3_inference["libero_task_success_evaluated"] is False,
    "Task success was unexpectedly evaluated",
)

require(
    b3_inference["action_correctness_verified"] is False,
    "Action correctness prematurely promoted",
)

require(
    b3_inference["actual_libero_action_calibration_verified"]
    is False,
    "LIBERO action calibration prematurely promoted",
)

require(
    b3_inference["canonical_tokenizer_identity_verified"]
    is False,
    "Tokenizer identity prematurely promoted",
)

require(
    b3_inference["non_oracle_reasoning_generator_verified"]
    is False,
    "Reasoning generator prematurely promoted",
)

require(
    b3_inference["global_policy_input_enforcement_verified"]
    is False,
    "Global input enforcement prematurely promoted",
)

print("Actual normalized policy inference: VERIFIED IN PILOT")
print("Saved action postprocessing: VERIFIED IN PILOT")
print("Original training dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Action dimensions/units/control semantics: UNVERIFIED")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global inference input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. CREATE FINAL DAY 37 GATE REVIEW")

inference_time = datetime.fromisoformat(
    b3_inference["execution_recorded_at"]
)

require(
    inference_time.tzinfo is not None,
    "Inference timestamp missing timezone",
)

report_date = inference_time.date().isoformat()
closed_at = datetime.now().astimezone().isoformat()

DAILY = f"reports/daily/{report_date}_day37.md"
PROGRESS = f"reports/daily/{report_date}_day37_progress.md"

ARTIFACTS = {
    SCRIPT,
    EVIDENCE,
    NOTE,
    DAILY,
    PROGRESS,
}

for name in ARTIFACTS - {SCRIPT}:
    require(
        not (ROOT / name).exists(),
        "Refusing to overwrite artifact: " + name,
    )

next_steps = [
    "Inspect the LIBERO action-space schema and controller implementation",
    "Identify the physical and control meaning of each of seven action dimensions",
    "Investigate action chunk length 50 versus n_action_steps=1",
    "Examine the gripper/control channel and out-of-range handling",
    "Check deterministic inference using fixed seeds and repeated observations",
    "Determine whether predictions require clipping or temporal selection",
    "Establish controlled LIBERO rollout readiness before action execution",
    "Preserve oracle-free and reasoning-adapter scientific restrictions",
]

final = {
    "research_day": 37,
    "reporting_date": report_date,
    "closure_recorded_at": closed_at,
    "baseline_commit": BASELINE,
    "status": "DAY37_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "a869145",
        "block2": "074aa4a",
        "block3": "f57d7a4",
    },
    "local_tokenizer_assets_fingerprinted": True,
    "newline_tokenization_difference_verified": True,
    "checkpoint_processor_artifacts_verified": True,
    "checkpoint_packaged_state_statistics_verified": True,
    "checkpoint_packaged_action_statistics_verified": True,
    "restored_preprocessor_numerical_parity_verified": True,
    "restored_postprocessor_numerical_parity_verified": True,
    "real_checkpoint_normalized_inference_verified": True,
    "strictly_loaded_checkpoint_tensor_entries": 788,
    "inference_method": "predict_action_chunk",
    "inference_device": "cpu",
    "raw_action_shape": [1, 50, 7],
    "postprocessed_action_shape": [1, 50, 7],
    "raw_action_summary": raw,
    "postprocessed_action_summary": processed,
    "max_raw_postprocessed_abs_difference": difference,
    "independent_unnormalization_formula_max_error": 0.0,
    "peak_inference_process_rss_mib":
        r["peak_process_rss_mib"],
    "per_dimension_action_diagnostics":
        b3_audit["per_dimension_diagnostics"],
    "original_training_dataset_provenance_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "libero_action_units_verified": False,
    "libero_action_calibration_verified": False,
    "libero_rollout_executed": False,
    "libero_task_success_evaluated": False,
    "reasoning_action_faithfulness_improvement_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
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
    "next_research_priorities": next_steps,
    "source_evidence_sha256": {
        name: digest(ROOT / path)
        for name, path in SOURCES.items()
    },
}

save_new(
    EVIDENCE,
    json.dumps(final, indent=2),
)

print("PASS: structured final gate review saved")
print("Report date:", report_date)


section("7. CREATE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 37 — MSc Thesis Daily Research Report

**Research date:** {report_date}

**Closed at:** {closed_at}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation

## 1. Research Objective

Validate the SmolVLA checkpoint's actual preprocessing and
postprocessing requirements, then rerun genuine pretrained
model inference with its checkpoint-packaged normalization
statistics.

Day 36 demonstrated pretrained action generation but
without supplying the saved dataset normalization statistics.

Day 37 investigated and corrected that limitation.

## 2. Block 1 — Tokenizer and Normalization Audit

**Commit:** `a869145`

Inspected the local tokenizer configuration and the
installed LeRobot processor implementation.

Verified the configured normalization mapping:

| Feature | Mode |
|---|---|
| VISUAL | IDENTITY |
| STATE | MEAN_STD |
| ACTION | MEAN_STD |

A synthetic postprocessor experiment without statistics
returned its action tensor unchanged.

With artificial mean/std values, the postprocessor
performed the expected transformation exactly.

The tested instruction contained 19 tokens without a
trailing newline and 20 tokens with the newline inserted
by the processor.

The local tokenizer's canonical pretrained provenance
remains independently unverified.

## 3. Block 2 — Checkpoint Normalization Restoration

**Commit:** `074aa4a`

Discovered these checkpoint-packaged processor files:

- `policy_preprocessor.json`
- `policy_postprocessor.json`
- `policy_preprocessor_step_5_normalizer_processor.safetensors`
- `policy_postprocessor_step_1_unnormalizer_processor.safetensors`

The saved statistics were:

| Statistic | Dimension |
|---|---|
| observation.state.mean | 8 |
| observation.state.std | 8 |
| action.mean | 7 |
| action.std | 7 |

All four statistics were finite and matched exactly
between the saved preprocessor and postprocessor.

The processor manifests explicitly referenced the
corresponding saved state files.

### Processor restoration

Both serialized processor pipelines were restored
with offline CPU/local-tokenizer overrides.

An initial diagnostic incorrectly required restored
statistics to be PyTorch tensors. The actual restored
values were NumPy arrays, and all values matched
the checkpoint tensors after conversion.

A second diagnostic passed a raw tensor to the
serialized postprocessor, which expected an
environment-transition dictionary.

After correcting that interface, the serialized
and factory-reconstructed processors produced
exactly matching outputs.

**Verified parity:**

- Both RGB camera tensors.
- Eight-dimensional normalized robot state.
- Language token IDs.
- Language attention mask.
- Synthetic 50-by-7 action postprocessing.

These corrections and their original failed tests
were preserved in the repository.

## 4. Block 3 — Genuine Checkpoint-Normalized Inference

**Commit:** `f57d7a4`

Executed an isolated CPU inference experiment using
the actual pretrained SmolVLA checkpoint.

The experiment:

1. Strictly loaded 788 checkpoint tensor entries.
2. Restored the saved checkpoint preprocessor.
3. Restored the saved checkpoint postprocessor.
4. Loaded the recorded LIBERO observation.
5. Applied saved robot-state normalization.
6. Enforced the tested five-tensor input allowlist.
7. Invoked genuine `predict_action_chunk()` inference.
8. Generated a finite raw action chunk.
9. Applied saved action unnormalization.
10. Generated a finite postprocessed action chunk.

### Model output

| Measurement | Raw predictions | Postprocessed predictions |
|---|---:|---:|
| Shape | [1,50,7] | [1,50,7] |
| Minimum | {raw['minimum']:.6f} | {processed['minimum']:.6f} |
| Maximum | {raw['maximum']:.6f} | {processed['maximum']:.6f} |
| L2 norm | {raw['l2_norm']:.6f} | {processed['l2_norm']:.6f} |

Peak inference process RSS:
**{r['peak_process_rss_mib']} MiB**

Maximum raw-to-postprocessed absolute difference:
**{difference:.8f}**

The independent action audit verified all 350 values
in each prediction array and recomputed the saved
action mean/std formula.

Maximum independent formula error: **0.0**.

### Action-channel diagnostic

There were 22 postprocessed values with absolute
magnitude greater than 1 in action dimension 6.

This is not automatically an invalid action. The
controller's required range, dimensions, units,
and any clipping requirements remain to be verified.

## 5. Block 4 — Scientific Evidence Review

Rechecked the original structured evidence across
the completed experimental blocks.

Prepared:

- Final scientific gate review.
- Detailed daily report.
- Advisor progress summary.
- Research closure note.

## 6. Main Research Achievement

Day 37 demonstrates the following actual pipeline:

**Recorded LIBERO observation → restored checkpoint
preprocessing → normalized SmolVLA model input →
genuine pretrained action generation →
restored checkpoint action postprocessing.**

This is a verified inference-pipeline milestone.

It does not demonstrate that the generated actions
are valid robot commands, that they achieve successful
manipulation, or that causal reasoning improves
reasoning–action faithfulness.

## 7. Remaining Scientific Limitations

- Original training-dataset provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- LIBERO action units and semantics: UNVERIFIED
- LIBERO action calibration: UNVERIFIED
- Action chunk execution contract: UNVERIFIED
- Simulator task success: NOT EVALUATED
- Runtime instruction authenticity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Global inference input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## 8. Recommended Day 38 Experiments

Day 38 should focus on LIBERO action-interface
semantics and the conditions required for a
controlled simulator evaluation.

Priority questions:

1. What does each of the seven action dimensions mean?
2. What ranges and units does the LIBERO controller expect?
3. How does the system interpret the final gripper channel?
4. Does the controller clip or transform actions?
5. How should a 50-step action chunk be executed when
   the configuration specifies `n_action_steps=1`?
6. Are predictions reproducible under controlled seeds?
7. What conditions must be verified before a live rollout?

No reasoning-adapter conditioning or optimizer training
should be authorized by this report.

## 9. Git History

- Block 1: `a869145`
- Block 2: `074aa4a`
- Block 3: `f57d7a4`
- Block 4: final closing commit

## 10. Evidence

Structured final review:

`{EVIDENCE}`

Primary genuine inference evidence:

`outputs/day37/03b_normalized_policy_inference.json`

Independent action audit:

`outputs/day37/03c_normalized_action_audit.json`
"""

save_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("8. CREATE ADVISOR PROGRESS SUMMARY")

advisor = f"""# MSc Thesis Advisor Progress — Day 37

**Date:** {report_date}

**Research topic:** Improving Causal Reasoning–Action
Faithfulness in Vision–Language–Action Models for
Robotic Manipulation

## Research Focus

Validated the checkpoint-specific preprocessing and
action postprocessing used by the pretrained SmolVLA
policy, then executed real normalized CPU inference.

## Completed Experiments

**1. Normalization investigation**

Confirmed that SmolVLA uses mean/std normalization
for robot states and predicted actions.

**2. Checkpoint processor restoration**

Identified and restored the checkpoint's saved
preprocessor, postprocessor, and normalization tensors.

The eight-dimensional state statistics and
seven-dimensional action statistics were consistent
between the saved processors.

The restored pipelines produced numerically identical
outputs to the factory-reconstructed processors
under the tested CPU inputs.

**3. Actual model inference**

Strictly loaded all 788 pretrained model tensor
entries and ran `predict_action_chunk()` on a
recorded LIBERO observation after applying the
saved normalization pipeline.

Generated finite raw and postprocessed action
chunks of shape **[1,50,7]**.

An independent audit verified all 350 predicted
values in each array and confirmed the checkpoint's
saved action-unnormalization transformation.

Maximum raw-to-postprocessed difference:
**{difference:.6f}**

Peak CPU process RSS:
**{r['peak_process_rss_mib']} MiB**

## Main Result

**Genuine pretrained SmolVLA inference with the
checkpoint's saved preprocessing and postprocessing
has been successfully demonstrated.**

This advances the work beyond Day 36, when the
policy generated actions without checkpoint-specific
normalization statistics.

## Current Limitations

The generated actions have not been executed inside
LIBERO, and task success has not been evaluated.

Action units, controller compatibility, tokenizer
provenance and non-oracle reasoning generation
remain unverified.

Adapter conditioning is disabled.
G5/G6/G7 remain unverified.
Training readiness is false.
Optimizer steps remain zero.

## Next Steps

Investigate LIBERO's seven-dimensional action-space
contract, controller scaling and clipping behavior,
gripper semantics, and action-chunk execution rules.

After these conditions are established, prepare
a controlled and reproducible LIBERO rollout.

No causal reasoning–action faithfulness improvement
is claimed at the current stage.
"""

save_new(PROGRESS, advisor)

print("PASS: advisor progress summary saved")


section("9. CREATE BLOCK 4 CLOSURE NOTE")

closure_note = f"""# Day 37 Block 4 — Final Scientific Closure

**Research date:** {report_date}

**Closure recorded:** {closed_at}

**Starting commit:** `{BASELINE}`

## Completed Work

Day 37 completed four research blocks:

1. Tokenizer and normalization audit.
2. Checkpoint statistics and serialized processor restoration.
3. Real checkpoint-normalized SmolVLA policy inference.
4. Final evidence verification and research reporting.

## Verified Milestones

- Saved checkpoint processor artifacts: VERIFIED
- State mean/std statistics: VERIFIED
- Action mean/std statistics: VERIFIED
- Serialized CPU processor restoration: VERIFIED IN TEST
- Preprocessor output parity: VERIFIED IN TEST
- Action postprocessor parity: VERIFIED IN TEST
- Actual pretrained normalized inference: VERIFIED IN PILOT
- Strict model loading: 788 tensor entries
- Raw action tensor: [1,50,7]
- Postprocessed action tensor: [1,50,7]
- Independent unnormalization formula error: 0.0
- Maximum raw/postprocessed difference: {difference:.8f}

## Restrictions

- Original training-dataset provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- Physical/control action semantics: UNVERIFIED
- LIBERO rollout: NOT EXECUTED
- Task success: NOT EVALUATED
- Reasoning–action faithfulness improvement: NOT VERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Day 38 Direction

Inspect and validate LIBERO action-space semantics
and action-chunk execution before controlled rollout.

## Evidence Fingerprints

""" + "\n".join(
    f"- `{name}`: `{digest(ROOT / path)}`"
    for name, path in SOURCES.items()
)

save_new(NOTE, closure_note)

print("PASS: Block 4 research note saved")


section("10. VERIFY EXACT FIVE-FILE ARTIFACT SCOPE")

require(
    status() == {
        "?? " + path
        for path in ARTIFACTS
    },
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    len(ARTIFACTS) == 5,
    "Expected exactly five Block 4 artifacts",
)

for name in sorted(ARTIFACTS):
    path = ROOT / name

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid research artifact: " + name,
    )

    print("PASS:", name)

print("PASS: exactly five intended artifacts")
print("PASS: prior experiment files unchanged")


section("11. STAGE AND COMMIT")

run_git(
    "add",
    "--",
    *sorted(ARTIFACTS),
)

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged artifacts",
)

run_git(
    "diff",
    "--cached",
    "--check",
)

run_git(
    "diff",
    "--cached",
    "--stat",
)

print("PASS: exact five-file staging allowlist")
print("PASS: Git whitespace validation")

run_git(
    "commit",
    "-m",
    "Day 37 Block 4: finalize normalized SmolVLA inference research",
)

commit = git(
    "rev-parse",
    "--short",
    "HEAD",
)

print("PASS: Day 37 final commit:", commit)


section("12. PUSH TO PRIVATE GITHUB")

run_git(
    "push",
    "origin",
    "main",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)

require(
    not status(),
    "Working tree is not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 37 — FINAL RESEARCH STATUS")

for block in range(1, 5):
    print(f"Block {block}: CLOSED")

print("Final commit:", commit)
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final scientific gate review: SAVED")
print("Block 4 research note: SAVED")

print("Checkpoint processor statistics: VERIFIED")
print("Restored processor numerical parity: VERIFIED")
print("Real normalized SmolVLA inference: VERIFIED IN PILOT")
print("Raw and postprocessed action shapes: [1,50,7]")
print("Independent numerical action audit: PASSED")

print("LIBERO action units/calibration: UNVERIFIED")
print("LIBERO task success: NOT EVALUATED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 37 RESEARCH CLOSURE COMPLETE")
