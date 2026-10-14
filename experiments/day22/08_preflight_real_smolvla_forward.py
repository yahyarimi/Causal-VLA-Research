from pathlib import Path
import inspect
import json
import re
import subprocess

import h5py

CHECKPOINT = Path(
    "/home/abbayahayya/msc_thesis/checkpoints/smolvla_libero"
)

PROJECT = Path.home() / "msc_thesis/project"

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

OUT_JSON = Path(
    "outputs/day22/08_real_smolvla_forward_preflight.json"
)

OUT_NOTE = Path(
    "notes/day22_block3_real_forward_preflight.md"
)

EXPECTED_HEAD = "ed8efff"

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def safe_text(path):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return None

print("=" * 72)
print("DAY 22 BLOCK 3 — REAL SMOLVLA FORWARD PREFLIGHT")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    ).splitlines()
))

allowed = {
    "?? experiments/day22/08_preflight_real_smolvla_forward.py",
    "?? notes/day22_block3_real_forward_preflight.md",
    "?? outputs/day22/08_real_smolvla_forward_preflight.json",
    "?? outputs/day22/08_real_smolvla_forward_preflight.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint ed8efff")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Checkpoint metadata only
# ---------------------------------------------------------

req(
    CHECKPOINT.exists(),
    "checkpoint directory missing"
)

config_path = CHECKPOINT / "config.json"

req(
    config_path.exists(),
    "checkpoint config.json missing"
)

config = json.loads(
    config_path.read_text()
)

print()
print("CHECKPOINT CONFIG")
print(json.dumps(config, indent=2, sort_keys=True))

checkpoint_files = []

for path in sorted(
    CHECKPOINT.iterdir()
):
    if path.is_file():
        checkpoint_files.append({
            "name":
                path.name,

            "size_bytes":
                path.stat().st_size,
        })

print()
print("CHECKPOINT FILES")

for row in checkpoint_files:
    print(
        f"  {row['name']}  {row['size_bytes']}"
    )

# ---------------------------------------------------------
# 3. Find prior WORKING project examples
# ---------------------------------------------------------

search_terms = [
    "SmolVLAPolicy.from_pretrained",
    "from_pretrained(",
    "make_pre_post_processors",
    "policy_preprocessor",
    "preprocessor(",
    "smolvla_libero",
    "OBS_LANGUAGE_TOKENS",
    "observation.images",
    "observation.state",
]

hits = []

for root_name in [
    "experiments",
    "src",
    "scripts",
]:
    root = PROJECT / root_name

    if not root.exists():
        continue

    for path in sorted(
        root.rglob("*.py")
    ):
        if "experiments/day22" in str(path):
            continue

        text = safe_text(path)

        if text is None:
            continue

        lines = text.splitlines()

        matching_lines = []

        for i, line in enumerate(
            lines,
            start=1,
        ):
            if any(
                term.lower() in line.lower()
                for term in search_terms
            ):
                matching_lines.append(i)

        if not matching_lines:
            continue

        # Merge small neighborhoods around matches.
        ranges = []

        for line_no in matching_lines:
            start = max(
                1,
                line_no - 8,
            )

            end = min(
                len(lines),
                line_no + 12,
            )

            ranges.append(
                (start, end)
            )

        merged = []

        for start, end in ranges:
            if (
                not merged
                or start > merged[-1][1] + 1
            ):
                merged.append(
                    [start, end]
                )
            else:
                merged[-1][1] = max(
                    merged[-1][1],
                    end,
                )

        for start, end in merged[:8]:
            excerpt_lines = []

            for i in range(
                start,
                end + 1,
            ):
                content = lines[i - 1]

                if content:
                    excerpt_lines.append(
                        f"{i:04d}: {content}"
                    )
                else:
                    excerpt_lines.append(
                        f"{i:04d}:"
                    )

            excerpt = "\n".join(
                excerpt_lines
            )

            hits.append({
                "path":
                    str(path),

                "start_line":
                    start,

                "end_line":
                    end,

                "excerpt":
                    excerpt,
            })

print()
print("=" * 72)
print("PRIOR PROJECT LOADING / PREPROCESSING EXCERPTS")
print("=" * 72)

for row in hits[:30]:
    print()
    print(
        f"{row['path']} "
        f"L{row['start_line']}-L{row['end_line']}"
    )
    print(row["excerpt"])

print()
print(
    f"PASS: captured {len(hits)} prior loading/preprocessing excerpts"
)

# ---------------------------------------------------------
# 4. Inspect current LeRobot loader/preprocessor APIs
# ---------------------------------------------------------

api_info = {}

try:
    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    api_info[
        "SmolVLAPolicy.from_pretrained_signature"
    ] = str(
        inspect.signature(
            SmolVLAPolicy.from_pretrained
        )
    )

    api_info[
        "SmolVLAPolicy.init_signature"
    ] = str(
        inspect.signature(
            SmolVLAPolicy.__init__
        )
    )

    print()
    print(
        "SmolVLAPolicy.from_pretrained"
        + api_info[
            "SmolVLAPolicy.from_pretrained_signature"
        ]
    )

    print(
        "SmolVLAPolicy.__init__"
        + api_info[
            "SmolVLAPolicy.init_signature"
        ]
    )

except Exception as e:
    api_info[
        "SmolVLAPolicy_import_error"
    ] = repr(e)

    print(
        "INFO: SmolVLAPolicy API inspection error:",
        repr(e),
    )

# Discover processor-related functions without invoking them.
processor_api = []

import lerobot
lerobot_root = Path(
    lerobot.__file__
).resolve().parent

for path in sorted(
    lerobot_root.rglob("*.py")
):
    if not any(
        token in path.name.lower()
        for token in [
            "processor",
            "factory",
            "policy",
        ]
    ):
        continue

    text = safe_text(path)

    if text is None:
        continue

    for pattern in [
        r"def\s+make_pre_post_processors\s*\(",
        r"class\s+\w*Processor\w*\s*[\(:]",
        r"def\s+from_pretrained\s*\(",
    ]:
        for match in re.finditer(
            pattern,
            text,
        ):
            line_no = (
                text[:match.start()]
                .count("\n")
                + 1
            )

            line = text.splitlines()[
                line_no - 1
            ].strip()

            processor_api.append({
                "path":
                    str(path),

                "line":
                    line_no,

                "text":
                    line,
            })

print()
print("=" * 72)
print("PROCESSOR / FACTORY API CANDIDATES")
print("=" * 72)

for row in processor_api[:60]:
    print(
        f"{row['path']}:{row['line']}: "
        f"{row['text']}"
    )

# ---------------------------------------------------------
# 5. Resolve one TRAIN annotation only
# ---------------------------------------------------------

accepted_doc = json.loads(
    ACCEPTED.read_text()
)

split_doc = json.loads(
    SPLIT.read_text()
)

assignments = {
    x["global_episode_id"]:
        x["split"]
    for x in split_doc["assignments"]
}

train_annotation = None

for ann in accepted_doc[
    "accepted_annotations"
]:
    gid = (
        f"{ann['task_file']}::"
        f"{ann['episode_id']}"
    )

    if assignments[gid] == "train":
        train_annotation = ann
        break

req(
    train_annotation is not None,
    "no accepted train annotation found"
)

gid = (
    f"{train_annotation['task_file']}::"
    f"{train_annotation['episode_id']}"
)

req(
    assignments[gid] == "train",
    "selected annotation is not train split"
)

print()
print("=" * 72)
print("SELECTED TRAIN ANNOTATION")
print("=" * 72)

print(
    json.dumps(
        train_annotation,
        indent=2,
        sort_keys=True,
    )
)

# ---------------------------------------------------------
# 6. Inspect exact source HDF5 sample shapes/keys
# ---------------------------------------------------------

h5_path = (
    DATA
    / train_annotation["task_file"]
)

req(
    h5_path.exists(),
    "selected HDF5 task file missing"
)

episode_id = train_annotation[
    "episode_id"
]

t = int(
    train_annotation["t"]
)

hdf5_info = {
    "file":
        str(h5_path),

    "episode":
        episode_id,

    "timestep":
        t,

    "datasets":
        {},
}

with h5py.File(
    h5_path,
    "r",
) as f:

    g = f["data"][episode_id]

    req(
        0 <= t < g["actions"].shape[0],
        "annotation timestep out of range"
    )

    for key in sorted(
        g.keys()
    ):
        obj = g[key]

        if isinstance(
            obj,
            h5py.Dataset
        ):
            hdf5_info[
                "datasets"
            ][key] = {
                "shape":
                    list(obj.shape),

                "dtype":
                    str(obj.dtype),
            }

        elif isinstance(
            obj,
            h5py.Group
        ):
            for subkey in sorted(
                obj.keys()
            ):
                subobj = obj[subkey]

                if isinstance(
                    subobj,
                    h5py.Dataset
                ):
                    hdf5_info[
                        "datasets"
                    ][f"{key}/{subkey}"] = {
                        "shape":
                            list(subobj.shape),

                        "dtype":
                            str(subobj.dtype),
                    }

    action = g["actions"][t]

    hdf5_info[
        "selected_action_shape"
    ] = list(action.shape)

    hdf5_info[
        "selected_action_dtype"
    ] = str(action.dtype)

print()
print("=" * 72)
print("SELECTED REAL HDF5 SAMPLE METADATA")
print("=" * 72)

print(
    json.dumps(
        hdf5_info,
        indent=2,
        sort_keys=True,
    )
)

# ---------------------------------------------------------
# 7. Extract checkpoint feature expectations
# ---------------------------------------------------------

feature_expectations = {
    "input_features":
        config.get(
            "input_features"
        ),

    "output_features":
        config.get(
            "output_features"
        ),

    "chunk_size":
        config.get(
            "chunk_size"
        ),

    "n_action_steps":
        config.get(
            "n_action_steps"
        ),

    "max_state_dim":
        config.get(
            "max_state_dim"
        ),

    "max_action_dim":
        config.get(
            "max_action_dim"
        ),
}

print()
print("=" * 72)
print("CHECKPOINT FEATURE EXPECTATIONS")
print("=" * 72)

print(
    json.dumps(
        feature_expectations,
        indent=2,
        sort_keys=True,
    )
)

# ---------------------------------------------------------
# 8. Save preflight artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block3_real_smolvla_forward_preflight_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-15",

    "starting_commit":
        EXPECTED_HEAD,

    "checkpoint": {
        "path":
            str(CHECKPOINT),

        "config":
            config,

        "files":
            checkpoint_files,
    },

    "prior_project_examples":
        hits,

    "loader_api":
        api_info,

    "processor_api_candidates":
        processor_api,

    "selected_train_annotation":
        train_annotation,

    "selected_train_global_episode_id":
        gid,

    "hdf5_sample":
        hdf5_info,

    "checkpoint_feature_expectations":
        feature_expectations,

    "scientific_boundaries": {
        "checkpoint_weights_loaded":
            False,

        "smolvla_instantiated":
            False,

        "smolvla_forward_executed":
            False,

        "native_loss_computed":
            False,

        "reasoning_loss_computed":
            False,

        "backward_executed":
            False,

        "optimizer_step_executed":
            False,

        "training_steps":
            0,

        "simulator_actions":
            0,
    },

    "gate_status": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified_pending_real_forward_verification",

        "G5_parameter_isolation":
            "unverified",

        "G6_controls_and_metrics":
            "unverified",

        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True,
    ) + "\n"
)

OUT_NOTE.write_text(
"""# Day 22 Block 3 — Real SmolVLA Forward Preflight

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 15, 2026.

**Starting checkpoint:** `ed8efff`.

This preflight resolves the exact local checkpoint configuration,
previous project loading/preprocessing examples, current LeRobot API
surface, and one accepted TRAIN annotation's real HDF5 source metadata.

No model weights are loaded in this step.

No SmolVLA forward pass, native loss, reasoning loss, backward pass,
optimizer step, or simulator action occurs.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED pending real forward verification.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
""".rstrip() + "\n"
)

print()
print("PASS: checkpoint metadata inspected without loading tensors")
print("PASS: prior project loader/preprocessor examples captured")
print("PASS: current LeRobot API candidates inspected")
print("PASS: selected accepted annotation belongs to TRAIN split")
print("PASS: real HDF5 source metadata captured")
print("PASS: checkpoint feature expectations captured")
print("PASS: no checkpoint weights loaded")
print("PASS: no SmolVLA instantiation/forward/loss/backward")
print("PASS: no optimizer step or training")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED pending real forward verification")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 3 REAL FORWARD PREFLIGHT: PASS")
