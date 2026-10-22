"""Day 36 Block 3 — verify actual weight loading and inference.

Close the CPU checkpoint-loading and unconditioned action-generation
experiments. Preserve experimental limitations and commit only
the six intended artifacts.

This script does not load model weights or execute policy inference.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3bd90ae"

LOAD_SCRIPT = "experiments/day36/03_test_real_checkpoint_loading.py"
INFER_SCRIPT = "experiments/day36/03b_probe_unconditioned_inference.py"
CLOSE_SCRIPT = "experiments/day36/03_close_real_inference.py"

LOAD_JSON = "outputs/day36/03_real_checkpoint_loading.json"
INFER_JSON = "outputs/day36/03b_unconditioned_inference_pilot.json"

NOTE = "notes/day36_block3_real_checkpoint_inference.md"

ARTIFACTS = {
    LOAD_SCRIPT,
    INFER_SCRIPT,
    CLOSE_SCRIPT,
    LOAD_JSON,
    INFER_JSON,
    NOTE,
}

INITIAL = ARTIFACTS - {NOTE}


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
            ["git", "status", "--porcelain", "--untracked-files=all"],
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

    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 3 — REAL INFERENCE RESEARCH CLOSURE")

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
    "Git repository not synchronized",
)

require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    status() == {"?? " + item for item in INITIAL},
    "Unexpected working-tree changes: " + repr(sorted(status())),
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite research note",
)

for name in (LOAD_SCRIPT, INFER_SCRIPT, CLOSE_SCRIPT):
    ast.parse(
        (ROOT / name).read_text(encoding="utf-8")
    )

print("PASS: Block 2 closing commit verified")
print("PASS: main synchronized with origin/main")
print("PASS: Git author verified")
print("PASS: three Python scripts parse")
print("PASS: exactly five initial untracked artifacts")


section("1. VERIFY PREVIOUS RESEARCH BASELINE")

b1 = read_json(
    "outputs/day36/01_inference_input_boundary.json"
)

b2 = read_json(
    "outputs/day36/02_meta_checkpoint_compatibility.json"
)

require(
    b1["status"] ==
    "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Block 1 evidence incomplete",
)

require(
    b1["negative_tests_passed"] == 10,
    "Block 1 negative tests incomplete",
)

require(
    b2["architecture_key_shape_compatibility_verified"] is True,
    "Block 2 architecture comparison incomplete",
)

require(
    b2["meta_construction"]["state_dict_entries"] == 788,
    "Unexpected previous model tensor count",
)

for record in (b1, b2):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps in previous evidence",
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Previous adapter authorization unexpectedly changed",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted",
        )

print("PASS: local inference-boundary evidence")
print("PASS: 10 input-rejection tests")
print("PASS: 788/788 model/checkpoint key-shape match")
print("PASS: prior scientific restrictions preserved")


section("2. VERIFY REAL CPU CHECKPOINT LOADING")

loading = read_json(LOAD_JSON)

require(
    loading["research_day"] == 36
    and loading["block"] == 3
    and loading["substep"] == "real_checkpoint_cpu_loading",
    "Incorrect checkpoint experiment identity",
)

require(
    loading["baseline_commit"] == BASELINE,
    "Incorrect loading experiment baseline",
)

require(
    loading["status"] ==
    "CPU_CHECKPOINT_LOADING_DIAGNOSTIC_COMPLETED",
    "Checkpoint loading diagnostic incomplete",
)

require(
    loading["strict_cpu_checkpoint_loading_verified"] is True,
    "Real checkpoint loading was not verified",
)

load = loading["load_result"]

require(
    load["status"] == "STRICT_CPU_CHECKPOINT_LOAD_PASSED",
    "Strict checkpoint loading did not pass",
)

for field in (
    "config_loaded",
    "model_meta_constructed",
    "checkpoint_tensor_payload_loaded",
    "strict_state_dict_loading_succeeded",
    "assigned_model_parameters_on_cpu",
    "policy_eval_mode_enabled",
):
    require(
        load[field] is True,
        "Loading step incomplete: " + field,
    )

require(
    load["loaded_tensor_count"] == 788,
    "Incorrect loaded tensor count",
)

require(
    load["loaded_model_state_entries"] == 788,
    "Incorrect loaded model state_dict count",
)

require(
    load["loaded_model_device_counts"] == {"cpu": 788},
    "Unexpected model tensor devices",
)

require(
    load["loaded_model_dtype_counts"] == {
        "torch.bfloat16": 746,
        "torch.float32": 42,
    },
    "Unexpected loaded tensor dtype distribution",
)

selected = load["selected_tensor_numerical_checks"]

require(
    len(selected) == 5,
    "Expected five selected projection checks",
)

for name, entry in selected.items():
    require(
        entry["finite"] is True,
        "Nonfinite selected tensor: " + name,
    )

require(
    load["policy_forward_executed"] is False,
    "Checkpoint-only experiment unexpectedly ran inference",
)

require(
    load["policy_actions_generated"] is False,
    "Checkpoint-only experiment unexpectedly generated actions",
)

print("PASS: real checkpoint tensor payload deserialized")
print("PASS: strict model state_dict assignment")
print("PASS: 788 tensors assigned to CPU")
print("PASS: 746 BF16 and 42 FP32 tensor entries")
print("PASS: five selected projection tensors finite")
print("PASS: checkpoint-only experiment did not run inference")


section("3. VERIFY REAL UNCONDITIONED POLICY INFERENCE")

pilot = read_json(INFER_JSON)

require(
    pilot["research_day"] == 36
    and pilot["block"] == 3
    and pilot["substep"] == "real_unconditioned_inference_pilot",
    "Incorrect inference experiment identity",
)

require(
    pilot["baseline_commit"] == BASELINE,
    "Incorrect inference baseline",
)

require(
    pilot["status"] == "UNCONDITIONED_INFERENCE_PILOT_RECORDED",
    "Inference pilot evidence incomplete",
)

require(
    pilot["real_unconditioned_policy_action_generated"] is True,
    "Real policy action generation not recorded",
)

require(
    pilot["offline_cpu_experiment"] is True,
    "Unexpected inference environment",
)

result = pilot["result"]

require(
    result["status"] ==
    "REAL_UNCONDITIONED_POLICY_INFERENCE_PASSED",
    "Real inference pilot did not pass",
)

require(
    result["stage"] == "completed",
    "Inference pilot did not complete",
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
        result[field] is True,
        "Incomplete inference stage: " + field,
    )

require(
    result["action_tensor_shape"] == [1, 50, 7],
    "Unexpected action tensor shape",
)

require(
    result["action_tensor_dtype"] == "torch.float32",
    "Unexpected action dtype",
)

require(
    result["action_tensor_device"] == "cpu",
    "Unexpected action device",
)

expected_keys = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "observation.language.tokens",
    "observation.language.attention_mask",
}

require(
    set(result["allowed_input_keys"]) == expected_keys,
    "Unexpected inference input keys",
)

require(
    result["language_token_count"] == 20,
    "Unexpected language token count",
)

values = [
    result["action_min"],
    result["action_max"],
    result["action_l2_norm"],
    *result["action_values_preview"],
]

require(
    all(isinstance(x, (int, float)) and math.isfinite(x)
        for x in values),
    "Nonfinite recorded action summary",
)

require(
    result["action_min"] <= result["action_max"],
    "Invalid action value range",
)

require(
    result["action_l2_norm"] > 0,
    "Unexpected zero or invalid action norm",
)

require(
    len(result["action_values_preview"]) == 7,
    "Unexpected action preview length",
)

require(
    result["max_process_rss_kib"] > 0,
    "Missing process RSS measurement",
)

print("PASS: real SmolVLA predict_action_chunk invocation")
print("PASS: strictly loaded checkpoint used for inference")
print("PASS: five allowed observation/language tensors")
print("PASS: finite, nonempty float32 action tensor")
print("PASS: action tensor shape [1, 50, 7]")
print("PASS: CPU device")
print("Action minimum:", result["action_min"])
print("Action maximum:", result["action_max"])
print("Action L2 norm:", result["action_l2_norm"])
print("First seven flattened values:", result["action_values_preview"])
print(
    "Peak inference subprocess RSS MiB:",
    round(result["max_process_rss_kib"] / 1024),
)


section("4. VERIFY INTERPRETATION AND RESEARCH GATES")

require(
    result["policy_actions_executed_in_environment"] is False,
    "Unexpected simulator action execution",
)

require(
    result["dataset_normalization_stats_supplied"] is False,
    "Unexpected normalization dataset statistics",
)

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
        pilot[field] is False,
        "Unsupported scientific claim: " + field,
    )

require(
    pilot["optimizer_steps"] == 0,
    "Unexpected inference-pilot optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        pilot["gates"][gate] == "UNVERIFIED",
        "Research gate prematurely promoted",
    )

print("PASS: policy inference VERIFIED in isolated pilot")
print("PASS: no LIBERO rollout or task-success measurement")
print("PASS: raw action correctness remains UNVERIFIED")
print("PASS: dataset normalization statistics NOT SUPPLIED")
print("PASS: canonical tokenizer provenance UNVERIFIED")
print("PASS: global input enforcement UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("5. CREATE BLOCK 3 RESEARCH NOTE")

loading_date = datetime.fromisoformat(
    loading["execution_recorded_at"]
)
pilot_date = datetime.fromisoformat(
    pilot["execution_recorded_at"]
)

require(
    loading_date.tzinfo is not None
    and pilot_date.tzinfo is not None,
    "Experimental timestamps must have timezone information",
)

note = f"""# Day 36 Block 3 — Real Checkpoint Loading and SmolVLA Inference

**Checkpoint experiment:** {loading['execution_recorded_at']}

**Inference experiment:** {pilot['execution_recorded_at']}

**Git baseline:** `{BASELINE}`

## Research Objective

Test whether the locally available SmolVLA checkpoint
can be loaded into the matching policy architecture
and used to generate an actual action chunk from a
recorded LIBERO observation.

The experiment is a genuine pretrained-model
inference pilot, not a robotic rollout or
reasoning–action faithfulness evaluation.

## Experiment A — Actual Checkpoint Loading

The checkpoint was deserialized and assigned to a
meta-constructed `SmolVLAPolicy` using strict
`load_state_dict(..., assign=True)`.

Results:

| Check | Result |
|---|---|
| Checkpoint tensor payload loaded | PASS |
| Strict parameter assignment | PASS |
| Tensor entries | 788 |
| CPU-resident model state entries | 788 |
| BF16 entries | 746 |
| FP32 entries | 42 |
| Five selected projection tensors finite | PASS |
| Policy evaluation mode | Enabled |

The checkpoint-loading experiment reported a peak
process RSS of approximately
{round(load['max_process_rss_kib'] / 1024):,} MiB.

Peak RSS is a process-specific observation; it
is not a guarantee of full resident model memory
or future GPU memory requirements.

## Experiment B — Actual Unconditioned Inference

The independent pilot:

1. Constructed SmolVLA using the local backbone configuration.
2. Strictly loaded the real checkpoint weights.
3. Reconstructed the recorded LIBERO observation.
4. Executed the existing CPU preprocessing pipeline.
5. Submitted only five allowlisted tensors.
6. Invoked the real `predict_action_chunk()` method.
7. Validated the returned numeric action tensor.

### Result

**Real unconditioned policy inference: PASSED**

| Measurement | Value |
|---|---|
| Method | `predict_action_chunk()` |
| Action chunk shape | `[1, 50, 7]` |
| Tensor dtype | `torch.float32` |
| Device | CPU |
| Minimum value | {result['action_min']:.8f} |
| Maximum value | {result['action_max']:.8f} |
| L2 norm | {result['action_l2_norm']:.8f} |
| Peak process RSS | {round(result['max_process_rss_kib'] / 1024):,} MiB |

First seven flattened action predictions:

`{result['action_values_preview']}`

These are numeric outputs of the pretrained policy.
They are not established as calibrated, unnormalized,
physically valid, safe, or successful robot commands.

## Input and Task Provenance

The input contained the five previously tested
observation/language tensors:

- Two RGB camera observations.
- Eight-dimensional robot state.
- Language token IDs.
- Language attention mask.

The test used a recorded LIBERO episode and a
diagnostic task instruction.

The task string was specified in the pilot code;
independent live-runtime instruction authenticity
was not verified.

The local tokenizer was used, but its exact canonical
pretrained identity remains unverified.

No dataset normalization statistics were supplied
to the preprocessing/postprocessing factory.

The tested inference call excluded future expert actions,
gold reasoning, reward labels, and reasoning-adapter
conditioning.

Global policy-input enforcement remains unverified.

## Scientific Interpretation

Block 3 advances the project from architectural
compatibility to **successful pretrained policy
weight loading and actual action generation**.

However, a finite action tensor alone does not
demonstrate correct manipulation behavior.

No actions were executed in LIBERO or on hardware.
No environment success metric was measured.
No comparison with expert actions was performed.
No reasoning–action faithfulness improvement
was demonstrated.

## Current Gate Decision

| Requirement | Status |
|---|---|
| Checkpoint architecture keys and shapes | VERIFIED |
| Strict checkpoint weight loading | VERIFIED |
| Actual CPU unconditioned policy inference | VERIFIED IN PILOT |
| Finite action chunk `[1,50,7]` | VERIFIED |
| Canonical tokenizer provenance | UNVERIFIED |
| Action scaling and calibration | UNVERIFIED |
| LIBERO rollout performance | NOT EVALUATED |
| Runtime instruction authenticity | UNVERIFIED |
| Non-oracle reasoning generator | UNVERIFIED |
| Live causal availability | UNVERIFIED |
| Oracle-free global runtime dataflow | UNVERIFIED |
| Global input enforcement | UNVERIFIED |
| Global adapter enforcement | UNVERIFIED |
| Adapter conditioning | DENIED |
| G5/G6/G7 | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | ZERO |
| Learned training | NOT PERFORMED |

## Next Research Priorities

1. Verify tokenizer and dataset normalization assumptions.
2. Inspect inference-time preparation and postprocessing.
3. Determine whether the returned actions require unnormalization.
4. Establish a reproducible recorded-observation inference baseline.
5. Integrate a controlled LIBERO rollout without oracle inputs.
6. Evaluate action validity and task success independently.
7. Keep reasoning-adapter conditioning denied until
   the scientific gates are satisfied.

## Evidence Fingerprints

- Checkpoint-loading script SHA-256:
  `{digest(ROOT / LOAD_SCRIPT)}`
- Checkpoint-loading JSON SHA-256:
  `{digest(ROOT / LOAD_JSON)}`
- Inference-pilot script SHA-256:
  `{digest(ROOT / INFER_SCRIPT)}`
- Inference-pilot JSON SHA-256:
  `{digest(ROOT / INFER_JSON)}`
"""

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 3 research note saved")


section("6. VALIDATE EXACT RESEARCH ARTIFACT SCOPE")

require(
    status() == {"?? " + name for name in ARTIFACTS},
    "Unexpected files before commit: " + repr(sorted(status())),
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

print("PASS: exactly six expected Block 3 artifacts")
print("PASS: no unrelated repository modifications")


section("7. STAGE AND COMMIT")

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

print("PASS: exact six-file staging allowlist")
print("PASS: Git whitespace validation")

run_git(
    "commit",
    "-m",
    "Day 36 Block 3: verify real SmolVLA checkpoint and inference",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 3 committed")
print("Commit:", commit)


section("8. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Push synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 36 BLOCK 3 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)

print("Real checkpoint tensor loading: VERIFIED")
print("Strict model state_dict assignment: VERIFIED")
print("Real pretrained policy inference: VERIFIED IN PILOT")
print("Finite action chunk: [1, 50, 7]")
print("LIBERO task performance: NOT EVALUATED")
print("Action scaling/calibration: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 36 BLOCK 3 RESEARCH CLOSURE COMPLETE")
