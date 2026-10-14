from pathlib import Path
import json
import os
import re
import subprocess

PROJECT = Path.home() / "msc_thesis/project"
MSC_ROOT = Path.home() / "msc_thesis"

MODEL_SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/modeling_smolvla.py"
)

CONFIG_SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/configuration_smolvla.py"
)

OUT_JSON = Path(
    "outputs/day22/07_real_smolvla_integration_discovery.json"
)

OUT_NOTE = Path(
    "notes/day22_block3_real_smolvla_integration_discovery.md"
)

EXPECTED_HEAD = "86c2b7b"

MAX_TEXT_BYTES = 2_000_000

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def safe_read(path):
    try:
        if path.stat().st_size > MAX_TEXT_BYTES:
            return None

        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return None

print("=" * 72)
print("DAY 22 BLOCK 3 — REAL SMOLVLA INTEGRATION PATH DISCOVERY")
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

status = git(
    "status",
    "--porcelain=v1",
    "--untracked-files=all"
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
    "?? experiments/day22/07_discover_real_smolvla_integration_path.py",
    "?? notes/day22_block3_real_smolvla_integration_discovery.md",
    "?? outputs/day22/07_real_smolvla_integration_discovery.json",
    "?? outputs/day22/07_real_smolvla_integration_discovery.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes before discovery: "
    + repr(sorted(status - allowed)),
)

print("PASS: starting checkpoint 86c2b7b")
print("PASS: working tree clean")

# ---------------------------------------------------------
# 2. Search prior project code for actual SmolVLA loading
# ---------------------------------------------------------

search_roots = [
    PROJECT / "experiments",
    PROJECT / "src",
    PROJECT / "scripts",
]

patterns = [
    re.compile(
        r"SmolVLAPolicy",
        re.IGNORECASE,
    ),
    re.compile(
        r"from_pretrained",
        re.IGNORECASE,
    ),
    re.compile(
        r"smolvla",
        re.IGNORECASE,
    ),
    re.compile(
        r"pretrained_path",
        re.IGNORECASE,
    ),
    re.compile(
        r"pretrained_name_or_path",
        re.IGNORECASE,
    ),
]

prior_loading_hits = []

for root in search_roots:
    if not root.exists():
        continue

    for path in sorted(
        root.rglob("*.py")
    ):
        # Exclude current Day 22 scripts from being mistaken
        # for previously established model-loading evidence.
        if (
            "experiments/day22"
            in str(path)
        ):
            continue

        text = safe_read(path)

        if text is None:
            continue

        lines = text.splitlines()

        for i, line in enumerate(
            lines,
            start=1,
        ):
            if any(
                p.search(line)
                for p in patterns
            ):
                prior_loading_hits.append({
                    "path":
                        str(path),

                    "line":
                        i,

                    "text":
                        line.strip()[:400],
                })

print(
    f"PASS: discovered {len(prior_loading_hits)} "
    "prior SmolVLA/loading references"
)

# ---------------------------------------------------------
# 3. Search likely local checkpoint/cache locations
#
# Metadata only:
# - directory/file names
# - sizes
# No model tensors are loaded.
# ---------------------------------------------------------

candidate_roots = [
    Path.home() / ".cache/huggingface/hub",
    Path.home() / ".cache/lerobot",
    MSC_ROOT / "checkpoints",
    MSC_ROOT / "models",
    MSC_ROOT / "pretrained",
    PROJECT / "checkpoints",
    PROJECT / "models",
]

checkpoint_name_patterns = [
    "smolvla",
    "lerobot",
]

checkpoint_candidates = []

for root in candidate_roots:
    if not root.exists():
        continue

    # Avoid recursively indexing arbitrary huge cache content.
    for current, dirs, files in os.walk(root):
        current_path = Path(current)

        depth = len(
            current_path.relative_to(root).parts
        )

        if depth > 5:
            dirs[:] = []
            continue

        name_lower = current_path.name.lower()
        path_lower = str(current_path).lower()

        is_candidate_dir = any(
            token in path_lower
            for token in checkpoint_name_patterns
        )

        interesting_files = []

        for filename in files:
            lower = filename.lower()

            if (
                lower in {
                    "config.json",
                    "policy_config.json",
                    "preprocessor_config.json",
                }
                or lower.endswith(
                    (
                        ".safetensors",
                        ".bin",
                        ".pt",
                        ".pth",
                    )
                )
            ):
                f = current_path / filename

                try:
                    size = f.stat().st_size
                except Exception:
                    size = None

                interesting_files.append({
                    "name":
                        filename,
                    "size_bytes":
                        size,
                })

        if (
            is_candidate_dir
            and interesting_files
        ):
            checkpoint_candidates.append({
                "path":
                    str(current_path),

                "files":
                    interesting_files,
            })

print(
    f"PASS: discovered {len(checkpoint_candidates)} "
    "local SmolVLA/checkpoint candidate directories"
)

# ---------------------------------------------------------
# 4. Inspect exact policy-loading API
# ---------------------------------------------------------

req(
    MODEL_SOURCE.exists(),
    "modeling_smolvla.py missing"
)

model_text = MODEL_SOURCE.read_text()

loading_lines = []

for i, line in enumerate(
    model_text.splitlines(),
    start=1,
):
    low = line.lower()

    if any(
        token in low
        for token in [
            "from_pretrained",
            "pretrained",
            "class smolvlapolicy",
            "def __init__",
            "config:",
        ]
    ):
        loading_lines.append({
            "line":
                i,
            "text":
                line.strip(),
        })

print("PASS: SmolVLAPolicy loading-related source inspected")

# ---------------------------------------------------------
# 5. Verify native model exposes prefix/suffix internally
# ---------------------------------------------------------

required_source_fragments = [
    "prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(",
    "suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(",
    "inputs_embeds=[prefix_embs, suffix_embs]",
    "(_, suffix_out), _ = self.vlm_with_expert.forward(",
    "v_t = self.action_out_proj(suffix_out)",
    'losses = F.mse_loss(u_t, v_t, reduction="none")',
]

for fragment in required_source_fragments:
    req(
        fragment in model_text,
        "missing native source fragment: "
        + fragment
    )

print("PASS: native prefix construction confirmed")
print("PASS: native suffix construction confirmed")
print("PASS: joint VLM/expert forward confirmed")
print("PASS: native action projection and MSE path confirmed")

# ---------------------------------------------------------
# 6. Determine project-local integration strategy
#
# We do NOT modify third_party source.
#
# Safest verification strategy:
# - instantiate real SmolVLAPolicy from an existing local checkpoint
# - register a temporary forward hook on vlm_with_expert
# - capture prefix_out emitted by the real joint forward
# - compute native policy.forward() loss unchanged
# - feed detached/non-detached prefix representation to project-local
#   reasoning head in controlled verification
#
# Hooking avoids rewriting the native action-loss equation.
# ---------------------------------------------------------

integration_strategy = {
    "third_party_source_modification_required":
        False,

    "native_policy_forward_must_remain_callable":
        True,

    "native_action_loss_source":
        "SmolVLAPolicy.forward -> VLAFlowMatching.forward",

    "reasoning_feature":
        "prefix_out from real vlm_with_expert.forward",

    "feature_capture_method":
        "temporary project-side forward hook",

    "action_suffix_used_as_reasoning_input":
        False,

    "future_observation_used":
        False,

    "reasoning_module":
        "src/causal_vla/reasoning_loss.py",

    "required_real_verification": [
        "load locally available pretrained SmolVLAPolicy",
        "construct one permitted current-time batch",
        "execute native policy.forward with fixed noise/time where possible",
        "capture real prefix_out",
        "verify native loss finite",
        "compute masked reasoning loss",
        "verify lambda_reason=0 equals native loss",
        "verify additive total loss",
        "execute backward without optimizer.step",
    ],

    "not_allowed_during_g4_verification": [
        "optimizer.step",
        "multi-step training",
        "validation/test annotation supervision",
        "future observation as policy input",
        "replacement of native flow-matching MSE",
        "sixth gripper reasoning field",
    ],
}

# ---------------------------------------------------------
# 7. Select strongest checkpoint candidate
#
# Do not guess if none exists.
# ---------------------------------------------------------

def candidate_score(row):
    score = 0

    p = row["path"].lower()

    if "smolvla" in p:
        score += 100

    if "lerobot" in p:
        score += 20

    filenames = {
        x["name"].lower()
        for x in row["files"]
    }

    if "config.json" in filenames:
        score += 20

    if any(
        x.endswith(".safetensors")
        for x in filenames
    ):
        score += 30

    return score

checkpoint_candidates = sorted(
    checkpoint_candidates,
    key=lambda x: (
        -candidate_score(x),
        x["path"],
    )
)

selected_candidate = (
    checkpoint_candidates[0]
    if checkpoint_candidates
    else None
)

if selected_candidate is not None:
    print()
    print("TOP LOCAL CHECKPOINT CANDIDATE")
    print(
        "  "
        + selected_candidate["path"]
    )

    for item in selected_candidate["files"][:20]:
        print(
            "  - "
            + item["name"]
            + "  "
            + str(item["size_bytes"])
        )
else:
    print()
    print(
        "INFO: no local SmolVLA checkpoint candidate "
        "was conclusively discovered"
    )

# ---------------------------------------------------------
# 8. Save discovery artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block3_real_smolvla_integration_discovery_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "prior_loading_references":
        prior_loading_hits,

    "checkpoint_candidates":
        checkpoint_candidates,

    "selected_checkpoint_candidate":
        selected_candidate,

    "native_loading_source_hits":
        loading_lines,

    "native_source_contract": {
        "prefix_constructed":
            True,

        "suffix_constructed":
            True,

        "joint_forward":
            True,

        "native_action_projection":
            True,

        "native_flow_matching_mse":
            True,
    },

    "integration_strategy":
        integration_strategy,

    "scientific_boundaries": {
        "model_weights_loaded":
            False,

        "smolvla_forward_executed":
            False,

        "native_loss_computed":
            False,

        "reasoning_loss_on_real_prefix_computed":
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

# ---------------------------------------------------------
# 9. Note
# ---------------------------------------------------------

selected_text = (
    selected_candidate["path"]
    if selected_candidate is not None
    else "NONE CONCLUSIVELY FOUND"
)

OUT_NOTE.write_text(
f"""# Day 22 Block 3 — Real SmolVLA Integration Discovery

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `86c2b7b`.

## Purpose

Identify the real local SmolVLA loading path and define the smallest
project-side verification strategy for G4.

## Native pathway

The real SmolVLA source still exposes the verified sequence:

`prefix -> suffix -> joint VLM/expert forward -> action projection -> native MSE`

The native action-loss equation will not be rewritten.

## Integration strategy

The preferred verification strategy is project-side instrumentation:

1. load an already available local pretrained SmolVLA checkpoint;
2. execute the native policy forward;
3. temporarily capture the real `prefix_out` representation from the
   existing joint VLM/expert forward;
4. evaluate the project-local five-field reasoning head;
5. combine it additively with the untouched native action loss;
6. test backward only;
7. perform no optimizer step.

This avoids modifying the third-party SmolVLA source for the G4 proof.

## Selected local checkpoint candidate

`{selected_text}`

This discovery artifact does not claim the candidate is usable until the
next verification actually loads it successfully.

## Current scientific boundary

No model weights were loaded.

No SmolVLA forward pass occurred.

No native SmolVLA loss was computed.

No real-prefix reasoning loss was computed.

No backward or optimizer step occurred.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED pending real forward verification.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
""".rstrip() + "\n"
)

print()
print("PASS: real SmolVLA integration strategy defined")
print("PASS: native flow-matching loss will remain untouched")
print("PASS: project-side prefix capture strategy selected")
print("PASS: no future observation allowed")
print("PASS: no validation/test supervision allowed")
print("PASS: no third-party source modification required")
print("PASS: no model weights loaded")
print("PASS: no SmolVLA forward/native loss/backward executed")
print("PASS: no optimizer step or training step")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED pending real forward verification")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 3 REAL INTEGRATION DISCOVERY: PASS")
