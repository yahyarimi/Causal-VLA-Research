"""Day 37 Block 2b — inspect checkpoint-packaged processor statistics.

Read saved processor manifests and their own Safetensors files.
Compare tensor names, shapes and values without executing SmolVLA.

This is a read-only provenance/compatibility investigation.
No model weights, inference, robot execution, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"
BASELINE = "a869145"

SCRIPT = "experiments/day37/02b_inspect_checkpoint_processor_assets.py"
OUTPUT = "outputs/day37/02b_checkpoint_processor_assets.json"

FILES = {
    "preprocessor_config": "policy_preprocessor.json",
    "postprocessor_config": "policy_postprocessor.json",
    "preprocessor_tensors":
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "postprocessor_tensors":
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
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


section("DAY 37 BLOCK 2B — SAVED PROCESSOR STATISTICS")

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

expected_untracked = {
    "?? experiments/day37/02_trace_normalization_statistics.py",
    "?? outputs/day37/02_normalization_statistics_trace.json",
    "?? " + SCRIPT,
}

require(
    status() == expected_untracked,
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite previous evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

previous = json.loads(
    (ROOT / "outputs/day37/02_normalization_statistics_trace.json")
    .read_text(encoding="utf-8")
)

require(
    previous["status"] == "NORMALIZATION_STATISTICS_TRACE_COMPLETED",
    "Earlier Block 2 trace not completed",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected previous optimizer activity",
)

require(
    previous["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Block 1 commit verified")
print("PASS: Block 2 initial trace verified")
print("PASS: GitHub synchronization verified")


section("1. VERIFY FOUR PROCESSOR ARTIFACTS")

inventory = {}

for label, filename in FILES.items():
    path = CHECKPOINT / filename

    require(
        path.is_file() and not path.is_symlink(),
        "Missing checkpoint processor artifact: " + filename,
    )

    inventory[label] = {
        "filename": filename,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "present": True,
    }

    print(
        "PASS:", filename,
        "| bytes:", path.stat().st_size,
    )

print(
    "NOTE: these are checkpoint-adjacent processor files, "
    "not the main policy weight file."
)


section("2. INSPECT SAVED PROCESSOR MANIFESTS")

manifest_data = {}

for label in (
    "preprocessor_config",
    "postprocessor_config",
):
    path = CHECKPOINT / FILES[label]

    require(
        path.stat().st_size <= 2 * 1024 * 1024,
        "Processor configuration unexpectedly large",
    )

    data = json.loads(path.read_text(encoding="utf-8"))
    manifest_data[label] = data

    print("\nMANIFEST:", FILES[label])

    if isinstance(data, dict):
        print("Top-level keys:", sorted(map(str, data.keys())))
    else:
        print("Top-level type:", type(data).__name__)

    rendered = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    )

    print("Manifest excerpt:")
    print(rendered[:3500])

    if len(rendered) > 3500:
        print("... excerpt truncated ...")


section("3. READ PROCESSOR SAFETENSORS")

try:
    import torch
    from safetensors import safe_open
except ImportError as error:
    raise RuntimeError(
        "PyTorch/safetensors unavailable in the active environment"
    ) from error

tensor_records = {}
loaded_small_tensors = {}

MAX_ELEMENTS_PER_TENSOR = 100000
MAX_TOTAL_ELEMENTS = 500000
loaded_elements = 0

for label in (
    "preprocessor_tensors",
    "postprocessor_tensors",
):
    path = CHECKPOINT / FILES[label]
    tensors = {}
    small = {}

    print("\nSAFETENSORS:", FILES[label])

    with safe_open(
        str(path),
        framework="pt",
        device="cpu",
    ) as reader:
        keys = sorted(reader.keys())
        metadata = reader.metadata()

        print("Tensor entries:", len(keys))
        print("Metadata:", metadata)

        require(
            len(keys) <= 2000,
            "Unexpectedly large processor tensor inventory",
        )

        for name in keys:
            shape = list(reader.get_slice(name).get_shape())
            n_elements = math.prod(shape)

            record = {
                "shape": shape,
                "num_elements": n_elements,
                "values_inspected": False,
            }

            if (
                n_elements <= MAX_ELEMENTS_PER_TENSOR
                and loaded_elements + n_elements <= MAX_TOTAL_ELEMENTS
            ):
                tensor = reader.get_tensor(name)
                loaded_elements += n_elements

                record["dtype"] = str(tensor.dtype)
                record["values_inspected"] = True
                record["all_finite"] = bool(
                    torch.isfinite(tensor.float()).all()
                )

                if n_elements:
                    record["minimum"] = float(
                        tensor.float().min().item()
                    )
                    record["maximum"] = float(
                        tensor.float().max().item()
                    )

                # Save small vectors to test equality between
                # preprocessor and postprocessor statistics.
                if n_elements <= 64:
                    record["values"] = (
                        tensor.detach()
                        .float()
                        .reshape(-1)
                        .tolist()
                    )

                small[name] = tensor.detach().clone()

            tensors[name] = record

            print(
                "TENSOR:", name,
                "| shape:", shape,
                "| dtype:", record.get("dtype", "not loaded"),
                "| finite:", record.get("all_finite", "not checked"),
            )

            if "values" in record:
                print("  values:", record["values"])

    tensor_records[label] = {
        "tensor_count": len(keys),
        "metadata": metadata,
        "tensors": tensors,
    }

    loaded_small_tensors[label] = small


section("4. COMPARE NORMALIZATION TENSORS")

pre = loaded_small_tensors["preprocessor_tensors"]
post = loaded_small_tensors["postprocessor_tensors"]

common = sorted(set(pre) & set(post))
comparisons = []

for name in common:
    left = pre[name].float()
    right = post[name].float()

    same_shape = left.shape == right.shape

    exact_equal = (
        same_shape
        and torch.equal(left, right)
    )

    comparison = {
        "name": name,
        "shape_equal": bool(same_shape),
        "values_exactly_equal": bool(exact_equal),
    }

    if same_shape and left.numel():
        comparison["maximum_absolute_difference"] = float(
            (left - right).abs().max().item()
        )

    comparisons.append(comparison)

print("Common tensor names:", len(common))

for comparison in comparisons[:40]:
    print(
        "COMPARE:",
        comparison["name"],
        "| same shape:", comparison["shape_equal"],
        "| equal values:", comparison["values_exactly_equal"],
        "| max diff:",
        comparison.get("maximum_absolute_difference"),
    )

pre_only = sorted(
    set(tensor_records["preprocessor_tensors"]["tensors"])
    - set(tensor_records["postprocessor_tensors"]["tensors"])
)

post_only = sorted(
    set(tensor_records["postprocessor_tensors"]["tensors"])
    - set(tensor_records["preprocessor_tensors"]["tensors"])
)

print("Preprocessor-only tensor names:", pre_only[:30])
print("Postprocessor-only tensor names:", post_only[:30])

print(
    "NOTE: matching tensors are evidence of consistency, "
    "not by themselves proof of original training provenance."
)


section("5. CHECK STATE/ACTION STATISTICS CANDIDATES")

feature_checks = {}

for feature, expected_dimension in (
    ("observation.state", 8),
    ("action", 7),
):
    hits = []

    for origin, record in tensor_records.items():
        for name, descriptor in record["tensors"].items():
            if feature not in name:
                continue

            hits.append({
                "origin": origin,
                "tensor_name": name,
                "shape": descriptor["shape"],
                "num_elements": descriptor["num_elements"],
                "dimension_match": (
                    descriptor["num_elements"] == expected_dimension
                ),
                "finite": descriptor.get("all_finite"),
            })

    feature_checks[feature] = {
        "expected_dimension": expected_dimension,
        "matching_name_records": hits,
        "feature_presence_in_saved_tensors": bool(hits),
    }

    print("\nFEATURE:", feature)
    print("Expected dimension:", expected_dimension)
    print("Matching saved tensor entries:", len(hits))

    for hit in hits:
        print(
            " ", hit["origin"],
            "|", hit["tensor_name"],
            "|", hit["shape"],
            "| dimension match:", hit["dimension_match"],
        )

print(
    "NOTE: serialized tensor names may use a different "
    "feature-key format; this check is not exhaustive."
)


section("6. RECORD SCIENTIFIC PROVENANCE STATUS")

print("Checkpoint-adjacent processor artifacts: VERIFIED")
print("Saved processor tensor inventories: INSPECTED")
print("Processor manifest relationships: RECORDED")
print("Numerical statistics compatibility: DIAGNOSTIC")
print("Processor restoration/execution: NOT YET TESTED")
print("Original training-dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("LIBERO action calibration: UNVERIFIED")
print("Day 36 actual policy inference: PREVIOUSLY VERIFIED")
print("Robot rollout: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "saved_checkpoint_processor_assets",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "CHECKPOINT_PROCESSOR_ASSET_INSPECTION_COMPLETED",
    "checkpoint_directory": str(CHECKPOINT),
    "processor_artifact_inventory": inventory,
    "processor_manifests": manifest_data,
    "processor_safetensors": tensor_records,
    "common_small_tensor_comparisons": comparisons,
    "preprocessor_only_keys": pre_only,
    "postprocessor_only_keys": post_only,
    "feature_statistics_candidates": feature_checks,
    "saved_processor_files_present": True,
    "saved_processor_restoration_verified": False,
    "checkpoint_training_statistics_provenance_verified": False,
    "actual_state_normalization_verified": False,
    "actual_action_unnormalization_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "libero_action_calibration_verified": False,
    "model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
    "robot_actions_executed": False,
    "non_oracle_reasoning_generator_verified": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

expected_final = expected_untracked | {"?? " + OUTPUT}

require(
    status() == expected_final,
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

print("PASS: Block 2b processor asset evidence saved")
print("PASS: checkpoint model weights not loaded")
print("PASS: no policy inference or robot execution")
print("PASS: no training or optimizer activity")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2B INSPECTION COMPLETE")
