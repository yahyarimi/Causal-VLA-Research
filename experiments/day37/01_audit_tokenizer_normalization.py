"""Day 37 Block 1: tokenizer and normalization investigation.

Inspect local tokenizer provenance, normalization configuration,
processor implementation, candidate statistics and the actual
postprocessor response to synthetic action tensors.

No checkpoint loading, policy inference, simulator execution,
adapter conditioning, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "9a65a1b"

SCRIPT = "experiments/day37/01_audit_tokenizer_normalization.py"
OUTPUT = "outputs/day37/01_tokenizer_normalization_audit.json"

CHECKPOINT_DIR = ROOT.parent / "checkpoints/smolvla_libero"
TOKENIZER_DIR = ROOT.parent / "checkpoints/smolvlm_backbone_assets"
LEROBOT_DIR = ROOT.parent / "third_party/lerobot/src/lerobot"

SOURCE_FILES = {
    "configuration": LEROBOT_DIR /
        "policies/smolvla/configuration_smolvla.py",
    "processor": LEROBOT_DIR /
        "policies/smolvla/processor_smolvla.py",
    "model": LEROBOT_DIR /
        "policies/smolvla/modeling_smolvla.py",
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


def load_json(path):
    require(path.is_file(), "Missing JSON: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def sha_file(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def section(label):
    print("\n" + "=" * 68)
    print(label)
    print("=" * 68)


section("DAY 37 BLOCK 1 — TOKENIZER AND NORMALIZATION AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 36 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Day 37 evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

prior = load_json(
    ROOT / "outputs/day36/04_final_gate_review.json"
)

require(
    prior["status"] == "DAY36_EVIDENCE_REVIEW_PASSED",
    "Day 36 closing evidence incomplete",
)
require(
    prior["completed_blocks"] == [1, 2, 3, 4],
    "Day 36 blocks were not all closed",
)
require(
    prior["actual_unconditioned_cpu_inference_verified"] is True,
    "Previous genuine inference evidence not recorded",
)
require(
    prior["action_tensor_shape"] == [1, 50, 7],
    "Unexpected Day 36 action tensor",
)
require(
    prior["dataset_normalization_stats_supplied"] is False,
    "Earlier normalization assumption changed",
)
require(
    prior["optimizer_steps"] == 0,
    "Unexpected earlier optimizer steps",
)
require(
    prior["adapter_conditioning_authorized"] is False,
    "Unexpected adapter authorization",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly changed",
    )

print("PASS: Day 36 closing commit verified")
print("PASS: actual CPU inference baseline verified")
print("PASS: prior scientific restrictions retained")
print("PASS: working-tree scope verified")


section("1. INSPECT LOCAL TOKENIZER AND CONFIGURATION ASSETS")

require(
    (CHECKPOINT_DIR / "config.json").is_file(),
    "SmolVLA policy configuration missing",
)
require(
    (TOKENIZER_DIR / "tokenizer.json").is_file(),
    "Local tokenizer.json missing",
)
require(
    (TOKENIZER_DIR / "config.json").is_file(),
    "Local backbone config.json missing",
)

policy_config = load_json(CHECKPOINT_DIR / "config.json")

require(
    policy_config.get("type") == "smolvla",
    "Unexpected checkpoint policy type",
)

original_vlm_id = policy_config.get("vlm_model_name")

require(
    original_vlm_id == "HuggingFaceTB/SmolVLM2-500M-Instruct",
    "Original VLM identifier differs from previous experiments",
)

assets = {}

for name in (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "processor_config.json",
    "preprocessor_config.json",
    "generation_config.json",
):
    path = TOKENIZER_DIR / name

    if path.is_file() and not path.is_symlink():
        assets[name] = {
            "present": True,
            "size_bytes": path.stat().st_size,
            "sha256": sha_file(path),
        }
    else:
        assets[name] = {"present": False}

for name, info in assets.items():
    print(
        name,
        "|",
        "PRESENT" if info["present"] else "ABSENT",
        "|",
        info.get("size_bytes", ""),
    )

tokenizer_metadata = {}

for name in (
    "tokenizer_config.json",
    "special_tokens_map.json",
):
    path = TOKENIZER_DIR / name

    if path.is_file():
        metadata = load_json(path)

        # Only store concise provenance-relevant entries.
        keys = (
            "tokenizer_class",
            "model_max_length",
            "name_or_path",
            "auto_map",
            "bos_token",
            "eos_token",
            "pad_token",
            "unk_token",
        )

        tokenizer_metadata[name] = {
            key: repr(metadata[key])[:350]
            for key in keys
            if key in metadata
        }

print("Original backbone identifier:", original_vlm_id)
print(
    "NOTE: local asset hashes establish reproducibility, "
    "not canonical pretrained identity."
)


section("2. INSPECT CONFIGURED NORMALIZATION AND ACTION FEATURES")

def collect_related(obj, path="", depth=0):
    matches = []

    if depth > 7:
        return matches

    if isinstance(obj, dict):
        for key, value in obj.items():
            current = f"{path}.{key}" if path else key

            if any(
                term in str(key).lower()
                for term in (
                    "norm", "stat", "action",
                    "state", "feature",
                    "processor",
                )
            ):
                matches.append({
                    "path": current,
                    "value_preview": repr(value)[:450],
                })

            matches.extend(
                collect_related(value, current, depth + 1)
            )

    elif isinstance(obj, list):
        for index, value in enumerate(obj[:12]):
            matches.extend(
                collect_related(
                    value,
                    f"{path}[{index}]",
                    depth + 1,
                )
            )

    return matches[:100]


config_matches = collect_related(policy_config)

for match in config_matches[:25]:
    print(
        "CONFIG:",
        match["path"],
        "=", match["value_preview"][:180],
    )

require(
    policy_config["output_features"]["action"]["shape"] == [7],
    "Configured action feature shape changed",
)

print("PASS: action feature dimension is 7")


section("3. SEARCH BOUNDED LOCAL NORMALIZATION CANDIDATES")

# A filename match is not proof that the file belongs to
# this checkpoint. Never automatically select candidate stats.

candidate_roots = [
    CHECKPOINT_DIR,
    TOKENIZER_DIR,
    ROOT.parent / "datasets",
    ROOT.parent / "data",
]

candidates = []
visited = 0
limit = 2000

for root in candidate_roots:
    if not root.is_dir():
        continue

    base_depth = len(root.parts)

    for current, dirs, files in os.walk(root):
        depth = len(Path(current).parts) - base_depth

        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".")
            and d not in (
                "images", "frames", "videos",
                "node_modules", "__pycache__",
            )
        )

        if depth >= 3:
            dirs[:] = []

        visited += 1

        if visited > limit:
            break

        for filename in sorted(files):
            lower = filename.lower()

            if (
                ("stat" in lower or "normaliz" in lower)
                and lower.endswith((".json", ".npz", ".yaml", ".yml"))
            ):
                path = Path(current) / filename

                candidates.append({
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "checkpoint_association_verified": False,
                })

        if len(candidates) >= 80:
            break

    if visited > limit or len(candidates) >= 80:
        break

print("Candidate normalization files:", len(candidates))

for item in candidates[:15]:
    print("CANDIDATE:", item["path"])

print(
    "NOTE: candidate filename matches do not establish "
    "training-statistics provenance."
)


section("4. EXAMINE INSTALLED PROCESSOR SOURCE")

source_audit = {}

pattern = re.compile(
    r"normaliz|unnormaliz|dataset_stats|postprocess|"
    r"action.*(scale|stat)|stats.*action",
    flags=re.IGNORECASE,
)

for name, path in SOURCE_FILES.items():
    require(path.is_file(), "Missing source: " + str(path))

    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()

    matches = []

    for number, line in enumerate(lines, start=1):
        if pattern.search(line):
            matches.append({
                "line": number,
                "text": line.strip()[:220],
            })

    source_audit[name] = {
        "path": str(path),
        "sha256": sha_file(path),
        "total_lines": len(lines),
        "matching_line_count": len(matches),
        "matching_lines": matches[:45],
    }

    print(
        name,
        "| lines:", len(lines),
        "| normalization/action-stat references:", len(matches),
    )

    for item in matches[:12]:
        print(
            " SOURCE L" + str(item["line"]) + ":",
            item["text"][:150],
        )

print(
    "NOTE: source references indicate possible transforms, "
    "not proof that they ran during Day 36."
)


section("5. RUN OFFLINE PROCESSOR AND SYNTHETIC ACTION PROBE")

child_code = r'''
import json
import sys
import traceback
from pathlib import Path

checkpoint_dir = Path(sys.argv[1])
asset_dir = Path(sys.argv[2])

result = {
    "status": "NOT_STARTED",
    "tokenizer_loaded": False,
    "processor_factory_constructed": False,
    "postprocessor_probe_attempted": False,
    "postprocessor_probe_succeeded": False,
    "dataset_stats_supplied": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_action_executed": False,
    "optimizer_steps": 0,
}

def describe(value):
    info = {
        "class": type(value).__name__,
        "module": type(value).__module__,
        "repr_preview": repr(value)[:700],
    }

    for attr in ("steps", "processors", "_steps", "_processors"):
        try:
            entries = getattr(value, attr, None)

            if isinstance(entries, (tuple, list)):
                info[attr] = [
                    type(item).__name__
                    for item in entries[:30]
                ]
                break
        except Exception:
            pass

    return info

try:
    import torch
    from transformers import GPT2Tokenizer

    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.processor_smolvla import (
        make_smolvla_pre_post_processors,
    )

    tokenizer = GPT2Tokenizer.from_pretrained(
        str(asset_dir),
        local_files_only=True,
    )

    instruction = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    encoded = tokenizer(
        instruction,
        add_special_tokens=True,
    )["input_ids"]

    result["tokenizer_loaded"] = True
    result["tokenizer_class"] = type(tokenizer).__name__
    result["tokenizer_vocab_size"] = len(tokenizer)
    result["instruction_token_count"] = len(encoded)
    result["instruction_token_ids"] = encoded[:48]
    result["tokenizer_special_ids"] = {
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
    }

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint_dir)
    )

    config.device = "cpu"
    config.vlm_model_name = str(asset_dir)

    mapping = getattr(config, "normalization_mapping", None)

    result["normalization_mapping_class"] = (
        type(mapping).__name__
    )
    result["normalization_mapping_repr"] = repr(mapping)[:1200]

    pre, post = make_smolvla_pre_post_processors(
        config,
        dataset_stats=None,
    )

    result["processor_factory_constructed"] = True
    result["preprocessor"] = describe(pre)
    result["postprocessor"] = describe(post)

    # Synthetic diagnostic, NOT model output and NOT a
    # calibrated robot action.
    synthetic = torch.linspace(
        -1.0, 1.0, steps=350, dtype=torch.float32
    ).reshape(1, 50, 7)

    original = synthetic.detach().clone()

    result["postprocessor_probe_attempted"] = True

    try:
        with torch.inference_mode():
            output = post({"action": synthetic.clone()})

        result["postprocessor_return_type"] = (
            type(output).__name__
        )

        if isinstance(output, dict):
            candidate = output.get("action")
            result["postprocessor_output_keys"] = sorted(
                str(key) for key in output
            )
        else:
            candidate = output

        if isinstance(candidate, torch.Tensor):
            result["postprocessor_output_shape"] = list(
                candidate.shape
            )
            result["postprocessor_output_dtype"] = str(
                candidate.dtype
            )
            result["postprocessor_output_finite"] = bool(
                torch.isfinite(candidate).all()
            )

            if (
                candidate.shape == original.shape
                and torch.isfinite(candidate).all()
            ):
                difference = (
                    candidate.detach().float()
                    - original.float()
                )

                result["postprocessor_max_abs_difference"] = float(
                    difference.abs().max().item()
                )

                result["postprocessor_values_equal_in_probe"] = bool(
                    torch.equal(
                        candidate.detach().cpu(),
                        original,
                    )
                )

            result["postprocessor_probe_succeeded"] = True
        else:
            result["postprocessor_probe_error"] = (
                "No action tensor in returned value"
            )

    except Exception as error:
        result["postprocessor_probe_error_type"] = (
            type(error).__name__
        )
        result["postprocessor_probe_error"] = str(error)[:900]

    result["status"] = "OFFLINE_PROCESSOR_SEMANTICS_AUDIT_COMPLETED"

except Exception as error:
    result["status"] = "PROCESSOR_SEMANTICS_AUDIT_FAILED"
    result["failed_error_type"] = type(error).__name__
    result["failed_error_message"] = str(error)[:900]
    result["traceback_tail"] = traceback.format_exc()[-1300:]

print("DAY37_PROCESSOR_RESULT=" + json.dumps(result), flush=True)
'''

env = os.environ.copy()
env.update({
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_MODE": "disabled",
    "OMP_NUM_THREADS": "4",
})

completed = subprocess.run(
    [
        sys.executable,
        "-B",
        "-c",
        child_code,
        str(CHECKPOINT_DIR),
        str(TOKENIZER_DIR),
    ],
    cwd=ROOT,
    env=env,
    capture_output=True,
    text=True,
    timeout=120,
    check=False,
)

marker = "DAY37_PROCESSOR_RESULT="

lines = [
    line[len(marker):]
    for line in completed.stdout.splitlines()
    if line.startswith(marker)
]

if completed.returncode == 0 and len(lines) == 1:
    dynamic = json.loads(lines[0])
else:
    dynamic = {
        "status": "PROCESSOR_DIAGNOSTIC_PROCESS_FAILED",
        "returncode": completed.returncode,
        "stderr_tail": completed.stderr[-1000:],
        "stdout_tail": completed.stdout[-500:],
        "tokenizer_loaded": False,
        "processor_factory_constructed": False,
        "postprocessor_probe_attempted": False,
        "postprocessor_probe_succeeded": False,
        "model_weights_loaded": False,
        "policy_inference_executed": False,
    }

print("Dynamic audit:", dynamic["status"])

if dynamic.get("tokenizer_loaded"):
    print("Tokenizer class:", dynamic["tokenizer_class"])
    print("Tokenizer vocabulary:", dynamic["tokenizer_vocab_size"])
    print(
        "Standalone instruction token count:",
        dynamic["instruction_token_count"],
    )

if dynamic.get("processor_factory_constructed"):
    print(
        "Configured normalization mapping:",
        dynamic["normalization_mapping_repr"],
    )
    print("Preprocessor:", dynamic["preprocessor"]["class"])
    print("Postprocessor:", dynamic["postprocessor"]["class"])

    for name in ("preprocessor", "postprocessor"):
        for attr in ("steps", "processors", "_steps", "_processors"):
            if attr in dynamic[name]:
                print(
                    name + " stages:",
                    dynamic[name][attr],
                )

print(
    "Synthetic action postprocessor attempted:",
    dynamic.get("postprocessor_probe_attempted"),
)
print(
    "Synthetic action postprocessor succeeded:",
    dynamic.get("postprocessor_probe_succeeded"),
)

if dynamic.get("postprocessor_probe_succeeded"):
    print(
        "Returned action shape:",
        dynamic.get("postprocessor_output_shape"),
    )
    print(
        "Values equal to synthetic input:",
        dynamic.get("postprocessor_values_equal_in_probe"),
    )
    print(
        "Maximum observed absolute difference:",
        dynamic.get("postprocessor_max_abs_difference"),
    )

if dynamic.get("postprocessor_probe_error"):
    print(
        "Postprocessor diagnostic:",
        dynamic["postprocessor_probe_error"],
    )

if dynamic.get("failed_error_message"):
    print(
        "Processor construction error:",
        dynamic["failed_error_message"],
    )

print(
    "NOTE: standalone tokenizer token count need not "
    "equal the processor's formatted token count."
)

print(
    "NOTE: even an identity-like synthetic postprocessor "
    "result does not establish correct LIBERO action scaling."
)


section("6. RECORD SCIENTIFIC INTERPRETATION")

tokenizer_provenance_verified = False
normalization_statistics_authenticated = False
action_calibration_verified = False

print("Local tokenizer asset fingerprints: RECORDED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Checkpoint-associated dataset statistics: UNVERIFIED")
print("Action normalization/calibration: UNVERIFIED")
print("Day 36 unconditioned inference: PREVIOUSLY VERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE BLOCK 1 EXPERIMENTAL EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 1,
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "TOKENIZER_NORMALIZATION_DIAGNOSTIC_COMPLETED",
    "original_vlm_identifier": original_vlm_id,
    "tokenizer_asset_directory": str(TOKENIZER_DIR),
    "tokenizer_asset_fingerprints": assets,
    "tokenizer_metadata_excerpts": tokenizer_metadata,
    "policy_configuration_related_fields": config_matches,
    "normalization_file_candidates": candidates,
    "candidate_search_directories_visited": visited,
    "candidate_search_truncated": (
        visited > limit or len(candidates) >= 80
    ),
    "installed_source_audit": source_audit,
    "dynamic_processor_diagnostic": dynamic,
    "canonical_tokenizer_identity_verified":
        tokenizer_provenance_verified,
    "checkpoint_dataset_statistics_authenticated":
        normalization_statistics_authenticated,
    "action_scaling_calibration_verified":
        action_calibration_verified,
    "actual_model_weights_loaded_this_block": False,
    "policy_inference_executed_this_block": False,
    "robot_actions_executed": False,
    "previous_day_cpu_inference_verified": True,
    "global_policy_input_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_globally_verified": False,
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

require(
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository changes: " + repr(sorted(status())),
)

print("PASS: Day 37 Block 1 diagnostic evidence saved")
print("PASS: no previous evidence overwritten")
print("PASS: no checkpoint model weights loaded")
print("PASS: no simulator execution or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 1 DIAGNOSTIC COMPLETE")
