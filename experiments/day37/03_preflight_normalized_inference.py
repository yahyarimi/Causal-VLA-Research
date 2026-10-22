"""Day 37 Block 3 — preflight for checkpoint-normalized inference.

Read-only source and evidence audit. Identifies the exact
successful Day 36 inference implementation and the verified
Day 37 processor-restoration results.

No model loading, inference, simulation, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"

BASELINE = "074aa4a"

SCRIPT = "experiments/day37/03_preflight_normalized_inference.py"
OUTPUT = "outputs/day37/03_preflight_normalized_inference.json"

DAY36_SCRIPT = (
    "experiments/day36/03b_probe_unconditioned_inference.py"
)

SOURCE_FILES = {
    "day36_inference": ROOT / DAY36_SCRIPT,
    "smolvla_model": (
        ROOT.parent
        / "third_party/lerobot/src/lerobot/policies/smolvla"
        / "modeling_smolvla.py"
    ),
    "smolvla_processor": (
        ROOT.parent
        / "third_party/lerobot/src/lerobot/policies/smolvla"
        / "processor_smolvla.py"
    ),
}

SEARCH_TERMS = {
    "day36_inference": [
        "SmolVLAConfig",
        "SmolVLAPolicy",
        "load_vlm_weights",
        "load_state_dict",
        "predict_action_chunk",
        "make_smolvla_pre_post_processors",
        "read_local_observation_instruction",
        "build_instruction_tensor_audit",
        "allowed_input_keys",
        "dataset_stats",
    ],
    "smolvla_model": [
        "def predict_action_chunk",
        "def _prepare_batch",
        "def _get_action_chunk",
    ],
    "smolvla_processor": [
        "def make_smolvla_pre_post_processors",
        "make_default_policy_processor_steps",
        "dataset_stats",
    ],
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


def status():
    return set(
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 3 — NORMALIZED INFERENCE PREFLIGHT")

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
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Block 2 closing commit 074aa4a verified")
print("PASS: main synchronized with origin/main")
print("PASS: clean research baseline")
print("PASS: new experiment isolated")


section("1. VERIFY PREVIOUS SUCCESSFUL MODEL INFERENCE")

day36 = read_json(
    "outputs/day36/04_final_gate_review.json"
)

require(
    day36["status"] == "DAY36_EVIDENCE_REVIEW_PASSED",
    "Day 36 closing review incomplete",
)

require(
    day36["actual_unconditioned_cpu_inference_verified"] is True,
    "Previous genuine inference not verified",
)

require(
    day36["strict_cpu_state_dict_loading_verified"] is True,
    "Previous checkpoint weight loading not verified",
)

require(
    day36["action_tensor_shape"] == [1, 50, 7],
    "Unexpected prior action shape",
)

print("PASS: real checkpoint loading previously verified")
print("PASS: actual SmolVLA predict_action_chunk verified")
print("PASS: prior action output shape [1, 50, 7]")


section("2. VERIFY RESTORED CHECKPOINT PROCESSORS")

pre = read_json(
    "outputs/day37/02f_restored_processor_parity.json"
)

post = read_json(
    "outputs/day37/02g_postprocessor_contract.json"
)

require(
    pre["runtime_result"][
        "restored_statistics_exactly_match_checkpoint"
    ] is True,
    "Restored statistics not verified",
)

require(
    pre["runtime_result"]["input_tensor_parity_verified"] is True,
    "Five-tensor preprocessing parity not verified",
)

require(
    post["runtime_result"]["status"] ==
    "SAVED_ACTION_POSTPROCESSOR_PARITY_PASSED",
    "Restored postprocessor parity not verified",
)

require(
    post["restored_action_postprocessing_parity_verified"] is True,
    "Saved action postprocessor parity not verified",
)

checkpoint_files = [
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
]

checkpoint_inventory = {}

for name in checkpoint_files:
    path = CHECKPOINT / name

    require(
        path.is_file() and not path.is_symlink(),
        "Missing checkpoint component: " + name,
    )

    checkpoint_inventory[name] = {
        "size_bytes": path.stat().st_size,
    }

    print("PASS:", name)

print("PASS: restored preprocessor five-tensor parity")
print("PASS: restored postprocessor numerical parity")


section("3. EXAMINE THE EXACT WORKING DAY 36 SOURCE")

source_evidence = {}

for label, path in SOURCE_FILES.items():
    require(
        path.is_file(),
        "Missing implementation file: " + str(path),
    )

    text = path.read_text(encoding="utf-8")
    ast.parse(text)

    lines = text.splitlines()
    terms = SEARCH_TERMS[label]

    matches = []

    for index, line in enumerate(lines):
        if any(term in line for term in terms):
            matches.append(index)

    # Show bounded, merged windows rather than printing the
    # entire inference script or model source.
    windows = []

    for index in matches[:35]:
        start = max(0, index - 3)
        end = min(len(lines), index + 6)

        if windows and start <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])

    snippets = []

    for start, end in windows:
        snippet = "\n".join(
            f"{i + 1:4d}: {lines[i]}"
            for i in range(start, end)
        )

        snippets.append(snippet)

    source_evidence[label] = {
        "path": str(path),
        "sha256": fingerprint(path),
        "total_lines": len(lines),
        "matching_lines": len(matches),
        "snippets": snippets,
    }

    print("\nSOURCE:", label)
    print("File:", path)
    print("Matching lines:", len(matches))

    # Cap terminal output for practical review.
    for snippet in snippets[:10]:
        print("---")
        print(snippet[:1900])

require(
    source_evidence["day36_inference"]["matching_lines"] > 0,
    "Could not locate earlier inference logic",
)

print("\nPASS: existing successful inference source inspected")
print("PASS: LeRobot policy and processor source inspected")


section("4. RECORD EXPERIMENTAL SAFETY GATES")

require(
    day36["optimizer_steps"] == 0,
    "Previous optimizer steps unexpectedly changed",
)

for evidence in (pre, post):
    require(
        evidence["optimizer_steps"] == 0,
        "Unexpected optimizer activity",
    )

    require(
        evidence["adapter_conditioning_authorized"] is False,
        "Unexpected adapter authorization",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            evidence["gates"][gate] == "UNVERIFIED",
            "Scientific gate unexpectedly promoted",
        )

print("Checkpoint-associated preprocessing: VERIFIED IN TEST")
print("Checkpoint-associated postprocessing: VERIFIED IN TEST")
print("Previous unconditioned inference: VERIFIED")
print("Combined normalized model inference: NOT YET EXECUTED")
print("Canonical tokenizer identity: UNVERIFIED")
print("LIBERO action calibration: UNVERIFIED")
print("Robot task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE BLOCK 3 PREFLIGHT EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 3,
    "substep": "normalized_inference_preflight",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "NORMALIZED_INFERENCE_PREFLIGHT_PASSED",
    "previous_checkpoint_weight_loading_verified": True,
    "previous_real_unconditioned_inference_verified": True,
    "saved_preprocessing_parity_verified": True,
    "saved_action_postprocessing_parity_verified": True,
    "checkpoint_file_inventory": checkpoint_inventory,
    "working_inference_source": source_evidence,
    "checkpoint_normalized_model_inference_executed": False,
    "model_weights_loaded_this_step": False,
    "robot_actions_executed": False,
    "action_correctness_verified": False,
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

path = ROOT / OUTPUT

with path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected changes after preflight",
)

print("PASS: Block 3 preflight evidence saved")
print("PASS: checkpoint model weights not loaded")
print("PASS: no inference or simulator action")
print("PASS: no optimizer or training")
print("PASS: scientific restrictions preserved")

section("DAY 37 BLOCK 3 PREFLIGHT COMPLETE")
