"""Day 24 Block 2: deterministic encoder verification without training."""

from pathlib import Path
from collections import Counter
import copy
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reasoning.semantic_encoder import (
    FIELDS,
    FiveFieldSemanticEncoder,
)

import torch
from src.reasoning.learned_state_adapter import ReasoningStateAdapter


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(relative):
    return json.loads((ROOT / relative).read_text())


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


print("=" * 68)
print("DAY 24 BLOCK 2 — FIVE-FIELD ENCODER VERIFICATION")
print("=" * 68)

require(
    git("rev-parse", "--short", "HEAD") == "75ac493",
    "Unexpected Block 1 baseline"
)

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Git branches not synchronized"
)

annotations = load(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)["accepted_annotations"]

manifest = load(
    "outputs/day21/03_episode_level_split_manifest.json"
)

contract = load(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

split_map = {
    x["global_episode_id"]: x["split"]
    for x in manifest["assignments"]
}

encoded_targets = {
    x["packet_id"]: x["targets"]
    for x in contract["encoded_annotation_targets"]
}

encoder = FiveFieldSemanticEncoder.fit_train_only(
    annotations, split_map
)

require(
    encoder.vocab_sizes == (5, 4, 5, 6, 5),
    "Unexpected train-only vocabulary sizes"
)

print("PASS: five train-only vocabularies")
print("Fields:", FIELDS)
print("Sizes with reserved <unk>:", encoder.vocab_sizes)


print("\n1. VERIFY APPROVED REFERENCE ENCODINGS")

results = []
counts = Counter()

for annotation in annotations:
    episode = (
        f"{annotation['task_file']}::"
        f"{annotation['episode_id']}"
    )

    split = split_map[episode]

    result = encoder.encode_approved_reference(
        annotation,
        offline_gold_diagnostic=True
    )

    require(len(result["reasoning_ids"]) == 5,
            "Incorrect encoded dimensionality")

    require(all(
        0 <= index < size
        for index, size in zip(
            result["reasoning_ids"],
            encoder.vocab_sizes
        )
    ), "Out-of-range embedding index")

    masks = result["component_masks"]
    targets = encoded_targets[annotation["packet_id"]]

    expected = {
        "q": targets["q"]["mask"],
        "e": targets["e"]["mask"],
        "rho_subject": targets["rho"]["subject"]["mask"],
        "rho_relation": targets["rho"]["relation"]["mask"],
        "rho_reference": targets["rho"]["reference"]["mask"],
        "u_arm": targets["u"]["arm_intention"]["mask"],
        "u_gripper": targets["u"]["gripper_intention"]["mask"],
        "g": targets["g"]["mask"],
    }

    require(masks == expected,
            "Day 22 supervision mask mismatch")

    if split == "train":
        require(not result["unknown_fields"],
                "Unknown category in TRAIN reference")

    if not masks["u_gripper"]:
        counts["masked_gripper"] += 1

    counts[split] += 1

    results.append({
        "packet_id": annotation["packet_id"],
        "split": split,
        "reasoning_ids": result["reasoning_ids"],
        "unknown_fields": result["unknown_fields"],
        "component_masks": masks,
    })

require(counts["train"] == 8, "Incorrect TRAIN count")
require(counts["validation"] == 1, "Incorrect validation count")
require(counts["test"] == 1, "Incorrect test count")
require(counts["masked_gripper"] == 10,
        "Unexpected approved gripper mask")

print("PASS: ten approved references encoded")
print("PASS: exact Day 22 component masks preserved")
print("PASS: gripper remains masked")


print("\n2. VERIFY NEGATIVE TESTS")

negative_tests = 0

try:
    encoder.encode_approved_reference(annotations[0])
except PermissionError:
    negative_tests += 1

unapproved = copy.deepcopy(annotations[0])
unapproved["accepted_ground_truth"] = False

try:
    encoder.encode_approved_reference(
        unapproved, offline_gold_diagnostic=True
    )
except ValueError:
    negative_tests += 1

oov = copy.deepcopy(annotations[0])
oov["reasoning"]["e"] = "unseen_test_object"

encoded_oov = encoder.encode_approved_reference(
    oov, offline_gold_diagnostic=True
)

require(
    encoded_oov["reasoning_ids"][1] == 0
    and "e" in encoded_oov["unknown_fields"],
    "Unknown-category fallback failed"
)
negative_tests += 1

try:
    FiveFieldSemanticEncoder({"q": ["<unk>"]})
except ValueError:
    negative_tests += 1

require(negative_tests == 4, "Negative tests incomplete")

print("PASS: four negative/unknown-handling tests")
print("PASS: no oracle inputs allowed by default")


print("\n3. VERIFY ADAPTER ON AVAILABLE COMPUTE")

device = "cpu"
gpu_details = None

if torch.cuda.is_available():
    try:
        free, total = torch.cuda.mem_get_info()

        gpu_details = {
            "total_mib": round(total / 1048576),
            "free_mib_before": round(free / 1048576),
        }

        if free >= 256 * 1048576:
            device = "cuda"
    except RuntimeError as error:
        gpu_details = {"cuda_check_error": str(error)}

adapter = ReasoningStateAdapter(
    vocab_sizes=encoder.vocab_sizes,
    hidden_size=960,
)

ids = torch.tensor(
    [results[0]["reasoning_ids"]],
    dtype=torch.long,
)

try:
    adapter = adapter.to(device)
    ids = ids.to(device)

    adapter.eval()

    with torch.inference_mode():
        output = adapter(ids)

except RuntimeError as error:
    if device != "cuda":
        raise

    gpu_details["execution_fallback_reason"] = str(error)

    torch.cuda.empty_cache()
    device = "cpu"

    adapter = adapter.cpu()
    ids = ids.cpu()

    with torch.inference_mode():
        output = adapter(ids)

require(tuple(output.shape) == (1, 960),
        "Incorrect adapter output shape")

require(torch.count_nonzero(output).item() == 0,
        "Zero-initialized adapter changed baseline")

print("PASS: real adapter accepted approved five-field IDs")
print("PASS: zero-initialization output remains exactly zero")
print("Compute device:", device)
print("GPU:", gpu_details)


print("\n4. SAVE EVIDENCE — NO TRAINING")

report = {
    "day": 24,
    "block": 2,
    "baseline_commit": "75ac493",
    "status": "ENCODER_DIAGNOSTIC_TESTS_PASSED",
    "fields": list(FIELDS),
    "vocabularies": encoder.vocabularies,
    "vocab_sizes": list(encoder.vocab_sizes),
    "records": results,
    "negative_tests_passed": negative_tests,
    "compute_device": device,
    "gpu_details": gpu_details,
    "zero_initialized_adapter_identity": True,
    "approved_inference_input_source": False,
    "gold_annotation_usage": "offline_reference_diagnostics_only",
    "training_performed": False,
    "optimizer_steps": 0,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

output_path = ROOT / (
    "outputs/day24/02_five_field_encoder_verification.json"
)

if output_path.exists():
    raise RuntimeError("Evidence output already exists")

output_path.write_text(
    json.dumps(report, indent=2) + "\n"
)

print("PASS: reproducible evidence saved")
print("Training performed: NO")
print("Optimizer steps: ZERO")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Block 2: TESTED; GIT CLOSURE PENDING")
