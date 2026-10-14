from pathlib import Path
import json
import os
import subprocess
import sys
import time

# Force local-only model/processor resolution.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import h5py
import numpy as np
import psutil
import torch
import torch.nn.functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# Make project-local module importable.
PROJECT = Path.home() / "msc_thesis/project"

if str(PROJECT / "src") not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT / "src"),
    )

from causal_vla.reasoning_loss import (
    IGNORE_INDEX,
    FiveFieldReasoningHead,
    ReasoningHeadSizes,
    combine_native_and_reasoning_loss,
    reasoning_loss_per_sample,
)

CHECKPOINT = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    Path.home()
    / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

DATA = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
)

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

CONTRACT = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

OUT_JSON = Path(
    "outputs/day22/09_real_smolvla_native_reasoning_forward.json"
)

OUT_NOTE = Path(
    "notes/day22_block3_real_native_reasoning_forward.md"
)

EXPECTED_HEAD = "65821c8"

PACKET_ID = "task00_demo_0_slot1_t0019"

LAMBDA_REASON = 0.25

FIXED_TIME = 0.5

FIXED_SEED = 220709


def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()


def gib(x):
    return float(x) / (1024 ** 3)


print("=" * 72)
print("DAY 22 BLOCK 3 — REAL SMOLVLA NATIVE + REASONING FORWARD")
print("=" * 72)

# ============================================================
# 1. Repository gate
# ============================================================

req(
    git("rev-parse", "--short", "HEAD")
    == EXPECTED_HEAD,
    "unexpected HEAD",
)

req(
    git("rev-parse", "--short", "origin/main")
    == EXPECTED_HEAD,
    "unexpected origin/main",
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    ).splitlines(),
))

allowed = {
    "?? experiments/day22/09_real_smolvla_native_reasoning_forward.py",
    "?? notes/day22_block3_real_native_reasoning_forward.md",
    "?? outputs/day22/09_real_smolvla_native_reasoning_forward.json",
    "?? outputs/day22/09_real_smolvla_native_reasoning_forward.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed)),
)

print("PASS: starting checkpoint 65821c8")
print("PASS: no unexpected working-tree changes")

# ============================================================
# 2. Required local assets
# ============================================================

required_paths = [
    CHECKPOINT / "config.json",
    CHECKPOINT / "model.safetensors",
    BACKBONE / "config.json",
    BACKBONE / "tokenizer.json",
    RUNTIME / "policy_preprocessor.json",
    RUNTIME / "policy_postprocessor.json",
    ACCEPTED,
    SPLIT,
    CONTRACT,
]

for path in required_paths:
    req(
        path.exists(),
        f"required local asset missing: {path}",
    )

print("PASS: all checkpoint/backbone/processor assets available locally")

available_ram = gib(
    psutil.virtual_memory().available
)

print(
    f"INFO: available RAM before model load = "
    f"{available_ram:.2f} GiB"
)

req(
    available_ram >= 6.0,
    "less than 6 GiB RAM available for controlled CPU forward",
)

# ============================================================
# 3. Resolve one accepted TRAIN annotation only
# ============================================================

accepted_doc = json.loads(
    ACCEPTED.read_text()
)

split_doc = json.loads(
    SPLIT.read_text()
)

contract = json.loads(
    CONTRACT.read_text()
)

assignments = {
    x["global_episode_id"]: x["split"]
    for x in split_doc["assignments"]
}

matches = [
    x
    for x in accepted_doc["accepted_annotations"]
    if x["packet_id"] == PACKET_ID
]

req(
    len(matches) == 1,
    "expected exactly one selected accepted annotation",
)

ann = matches[0]

gid = (
    f"{ann['task_file']}::"
    f"{ann['episode_id']}"
)

req(
    assignments[gid] == "train",
    "selected annotation is not from train split",
)

req(
    ann["accepted_ground_truth"] is True,
    "selected annotation is not accepted ground truth",
)

req(
    ann["researcher_approval"]["approval_confirmed"]
    is True,
    "selected annotation lacks researcher approval",
)

t = int(
    ann["t"]
)

print("PASS: selected annotation is accepted TRAIN supervision")
print(f"PASS: packet = {PACKET_ID}")
print(f"PASS: timestep = {t}")

# ============================================================
# 4. Construct one real current-time observation and
#    one real 50-step expert action chunk
#
# No observation_(t+1), reward, or done is used.
# ============================================================

h5_path = (
    DATA
    / ann["task_file"]
)

req(
    h5_path.exists(),
    "real HDF5 task file missing",
)

with h5py.File(
    h5_path,
    "r",
) as f:

    episode = f[
        "data"
    ][
        ann["episode_id"]
    ]

    T = int(
        episode["actions"].shape[0]
    )

    chunk_size_expected = 50

    req(
        t + chunk_size_expected <= T,
        (
            "selected transition does not provide "
            "a complete 50-step action chunk"
        ),
    )

    agentview_np = (
        episode["obs/agentview_rgb"][t]
        .astype(np.uint8)
    )

    wrist_np = (
        episode["obs/eye_in_hand_rgb"][t]
        .astype(np.uint8)
    )

    ee_pos = (
        episode["obs/ee_pos"][t]
        .astype(np.float32)
    )

    ee_ori = (
        episode["obs/ee_ori"][t]
        .astype(np.float32)
    )

    ee_states = (
        episode["obs/ee_states"][t]
        .astype(np.float32)
    )

    gripper = (
        episode["obs/gripper_states"][t]
        .astype(np.float32)
    )

    action_chunk_np = (
        episode["actions"][
            t:
            t + chunk_size_expected
        ]
        .astype(np.float32)
    )

req(
    agentview_np.shape == (128, 128, 3),
    "unexpected agentview shape",
)

req(
    wrist_np.shape == (128, 128, 3),
    "unexpected wrist shape",
)

req(
    ee_pos.shape == (3,),
    "unexpected ee_pos shape",
)

req(
    ee_ori.shape == (3,),
    "unexpected ee_ori shape",
)

req(
    ee_states.shape == (6,),
    "unexpected ee_states shape",
)

req(
    gripper.shape == (2,),
    "unexpected gripper state shape",
)

req(
    action_chunk_np.shape == (50, 7),
    "unexpected action chunk shape",
)

req(
    np.allclose(
        ee_states,
        np.concatenate(
            [
                ee_pos,
                ee_ori,
            ]
        ),
        atol=1e-6,
    ),
    (
        "ee_states is not equal to "
        "concat(ee_pos, ee_ori)"
    ),
)

state_np = np.concatenate(
    [
        ee_states,
        gripper,
    ]
).astype(np.float32)

req(
    state_np.shape == (8,),
    "constructed state is not 8-D",
)

req(
    np.isfinite(state_np).all(),
    "constructed state is nonfinite",
)

req(
    np.isfinite(action_chunk_np).all(),
    "expert action chunk is nonfinite",
)

print("PASS: real ee_states = concat(ee_pos, ee_ori)")
print("PASS: real state constructed as 6-D ee state + 2-D gripper = 8-D")
print("PASS: complete real expert action chunk shape = [50,7]")
print("PASS: no future observation/reward/done loaded")

# ============================================================
# 5. Convert stored 128x128 images into the checkpoint's
#    declared 256x256 observation interface.
#
# HDF5 stores 128x128 frames.
# The checkpoint interface declares 256x256.
# We apply deterministic bilinear compatibility resizing,
# then the verified LIBERO 180-degree camera convention.
#
# This is a compatibility transformation for G4 loss-path
# verification, not a claim about exact original dataset
# image resampling used during pretraining.
# ============================================================

def prepare_image(array):
    x = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        / 255.0
    )

    x = F.interpolate(
        x,
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    )

    # Official LIBERO processor convention verified on Day 8.
    x = torch.flip(
        x,
        dims=[2, 3],
    )

    return x.contiguous()


agentview = prepare_image(
    agentview_np
)

wrist = prepare_image(
    wrist_np
)

req(
    tuple(agentview.shape)
    == (1, 3, 256, 256),
    "agentview model-interface shape mismatch",
)

req(
    tuple(wrist.shape)
    == (1, 3, 256, 256),
    "wrist model-interface shape mismatch",
)

print("PASS: current-time agentview prepared as [1,3,256,256]")
print("PASS: current-time wrist image prepared as [1,3,256,256]")

# ============================================================
# 6. Load verified offline policy configuration/processors
# ============================================================

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"

# Use downloaded local SmolVLM backbone assets.
# Do not initialize from the internet.
config.load_vlm_weights = False

config.vlm_model_name = str(
    BACKBONE
)

req(
    int(config.chunk_size) == 50,
    "checkpoint chunk_size changed",
)

req(
    tuple(config.output_features["action"].shape)
    == (7,),
    "checkpoint action dimension changed",
)

preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)

print("PASS: offline SmolVLA processor pipeline loaded")

# ============================================================
# 7. Build policy training batch
# ============================================================

raw_batch = {
    "observation.images.image":
        agentview,

    "observation.images.image2":
        wrist,

    "observation.state":
        torch.from_numpy(
            state_np
        ).unsqueeze(0),

    "task":
        [
            ann[
                "language_instruction"
            ]
        ],

    "action":
        torch.from_numpy(
            action_chunk_np
        ).unsqueeze(0),
}

batch = preprocessor(
    raw_batch
)

required_batch_keys = [
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "observation.language.tokens",
    "observation.language.attention_mask",
    "action",
]

for key in required_batch_keys:
    req(
        key in batch,
        f"processed training batch missing {key}",
    )

    req(
        torch.is_tensor(
            batch[key]
        ),
        f"processed batch field is not tensor: {key}",
    )

    req(
        torch.isfinite(
            batch[key]
        ).all().item(),
        f"processed batch field nonfinite: {key}",
    )

req(
    tuple(
        batch[
            "observation.state"
        ].shape
    )
    in {
        (1, 8),
        (1, 1, 8),
    },
    "processed state shape unexpected",
)

req(
    tuple(
        batch["action"].shape
    )
    == (1, 50, 7),
    (
        "processed action must retain "
        "shape [1,50,7]"
    ),
)

# Full chunk, no episode padding.
batch["action_is_pad"] = torch.zeros(
    (1, 50),
    dtype=torch.bool,
)

print("PASS: policy preprocessor produced current-time training batch")
print(
    "PASS: processed action shape = "
    + str(
        list(
            batch["action"].shape
        )
    )
)
print(
    "PASS: processed state shape = "
    + str(
        list(
            batch[
                "observation.state"
            ].shape
        )
    )
)
print(
    "PASS: language tokens shape = "
    + str(
        list(
            batch[
                "observation.language.tokens"
            ].shape
        )
    )
)

# ============================================================
# 8. Load pretrained SmolVLA checkpoint
# ============================================================

print()
print("Loading real pretrained SmolVLA checkpoint...")

load_start = time.perf_counter()

policy = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

policy.eval()
policy.reset()

# Freeze every pretrained parameter for this G4 verification.
# We are verifying native loss + auxiliary integration,
# not training the base policy.
for parameter in policy.parameters():
    parameter.requires_grad_(False)

load_seconds = (
    time.perf_counter()
    - load_start
)

print(
    f"PASS: pretrained SmolVLA loaded in "
    f"{load_seconds:.2f}s"
)

print(
    "INFO: process RSS after load = "
    f"{gib(psutil.Process().memory_info().rss):.2f} GiB"
)

# ============================================================
# 9. Verify processed action against native prepare_action
# ============================================================

prepared_action = (
    policy.prepare_action(
        batch
    )
)

req(
    tuple(
        prepared_action.shape
    )
    == (1, 50, 32),
    (
        "native prepare_action did not pad "
        "real [1,50,7] actions to [1,50,32]"
    ),
)

print("PASS: native prepare_action output shape = [1,50,32]")

# ============================================================
# 10. Fixed flow-matching noise/time
# ============================================================

torch.manual_seed(
    FIXED_SEED
)

noise = torch.randn_like(
    prepared_action
)

time_tensor = torch.full(
    (1,),
    FIXED_TIME,
    dtype=prepared_action.dtype,
    device=prepared_action.device,
)

req(
    torch.isfinite(noise).all().item(),
    "fixed noise nonfinite",
)

print(
    "PASS: fixed native flow-matching "
    f"noise/time prepared (seed={FIXED_SEED}, t={FIXED_TIME})"
)

# ============================================================
# 11. Capture REAL contextualized prefix_out from the
#     unmodified native joint VLM/expert forward
# ============================================================

captured = {}

# IMPORTANT:
# VLAFlowMatching.forward calls:
#
#     self.vlm_with_expert.forward(...)
#
# directly rather than:
#
#     self.vlm_with_expert(...)
#
# PyTorch register_forward_hook() only fires through
# Module.__call__, so it cannot observe this direct .forward()
# invocation. For this controlled project-side verification,
# temporarily wrap the existing bound forward method itself.
#
# The original method is called unchanged, its return value is
# captured, and the original method is restored immediately.

vlm_with_expert = (
    policy.model.vlm_with_expert
)

original_vlm_forward = (
    vlm_with_expert.forward
)


def _describe_runtime_object(obj):
    if torch.is_tensor(obj):
        return (
            "Tensor"
            + str(list(obj.shape))
            + ":"
            + str(obj.dtype)
        )

    if isinstance(obj, (tuple, list)):
        children = [
            _describe_runtime_object(x)
            for x in obj
        ]

        return (
            type(obj).__name__
            + "(len="
            + str(len(obj))
            + ")["
            + ", ".join(children)
            + "]"
        )

    if obj is None:
        return "None"

    return type(obj).__name__


def capturing_vlm_forward(
    *args,
    **kwargs,
):
    output = original_vlm_forward(
        *args,
        **kwargs,
    )

    print(
        "INFO: actual vlm_with_expert.forward "
        "return structure:"
    )

    print(
        "  "
        + _describe_runtime_object(
            output
        )
    )

    # Mirror the exact native SmolVLA unpacking:
    #
    #     (_, suffix_out), _ = vlm_with_expert.forward(...)
    #
    # Do not assume list vs tuple. If native unpacking works,
    # this unpacking must work as well.
    try:
        streams, auxiliary = output
        prefix_candidate, suffix_candidate = streams

    except Exception as exc:
        raise RuntimeError(
            "could not reproduce native "
            "vlm_with_expert return unpacking; "
            "actual structure = "
            + _describe_runtime_object(
                output
            )
        ) from exc

    print(
        "INFO: native first stream = "
        + _describe_runtime_object(
            prefix_candidate
        )
    )

    print(
        "INFO: native suffix stream = "
        + _describe_runtime_object(
            suffix_candidate
        )
    )

    print(
        "INFO: native auxiliary output = "
        + _describe_runtime_object(
            auxiliary
        )
    )

    if torch.is_tensor(
        prefix_candidate
    ):
        captured[
            "prefix_out"
        ] = (
            prefix_candidate
            .detach()
            .float()
            .cpu()
        )

        print(
            "PASS: genuine tensor prefix_out captured"
        )

    elif prefix_candidate is None:
        captured[
            "prefix_out_is_none"
        ] = True

        print(
            "INFO: native forward returns prefix stream as None"
        )

    else:
        captured[
            "prefix_out_non_tensor_type"
        ] = type(
            prefix_candidate
        ).__name__

        print(
            "INFO: native prefix stream is non-tensor type "
            + type(
                prefix_candidate
            ).__name__
        )

    return output


vlm_with_expert.forward = (
    capturing_vlm_forward
)

print()
print(
    "PASS: temporary project-side "
    "vlm_with_expert.forward wrapper installed"
)

print(
    "Running genuine native SmolVLA "
    "training-loss forward..."
)

forward_start = time.perf_counter()

try:
    with torch.no_grad():
        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):
            native_loss, native_loss_dict = (
                policy.forward(
                    batch,
                    noise=noise,
                    time=time_tensor,
                    reduction="mean",
                )
            )

finally:
    vlm_with_expert.forward = (
        original_vlm_forward
    )

print(
    "PASS: original vlm_with_expert.forward "
    "restored after native forward"
)

forward_seconds = (
    time.perf_counter()
    - forward_start
)

req(
    torch.is_tensor(native_loss),
    "native policy forward did not return tensor loss",
)

req(
    native_loss.ndim == 0,
    "native loss is not scalar",
)

req(
    torch.isfinite(
        native_loss
    ).item(),
    "native SmolVLA loss is nonfinite",
)

if "prefix_out" not in captured:
    if captured.get(
        "prefix_out_is_none",
        False,
    ):
        raise RuntimeError(
            "native vlm_with_expert.forward returned "
            "prefix stream as None; do not fabricate "
            "a contextualized prefix representation"
        )

    raise RuntimeError(
        "native vlm_with_expert.forward did not expose "
        "a tensor prefix stream; inspect the runtime "
        "structure printed above before choosing a "
        "reasoning feature source"
    )

prefix_out = captured[
    "prefix_out"
]

req(
    prefix_out.ndim == 3,
    (
        "real prefix_out must have "
        "shape [B,L,H]"
    ),
)

req(
    prefix_out.shape[0] == 1,
    "real prefix batch dimension mismatch",
)

req(
    torch.isfinite(
        prefix_out
    ).all().item(),
    "captured real prefix contains nonfinite values",
)

print(
    f"PASS: genuine native SmolVLA forward completed "
    f"in {forward_seconds:.2f}s"
)

print(
    f"PASS: native flow-matching loss = "
    f"{native_loss.item():.8f}"
)

print(
    "PASS: real contextualized prefix_out shape = "
    + str(
        list(
            prefix_out.shape
        )
    )
)

# ============================================================
# 12. Project-local five-field reasoning head on real prefix
#
# Simple mean pooling is used only as a controlled G4
# integration probe. No claim that it is optimal.
# ============================================================

pooled_prefix = (
    prefix_out.mean(
        dim=1
    )
)

hidden_size = int(
    pooled_prefix.shape[-1]
)

vocabs = contract[
    "vocabularies"
]

sizes = ReasoningHeadSizes(
    q=len(vocabs["q"]),
    e=len(vocabs["e_train_only"]),
    rho_subject=len(
        vocabs[
            "rho_subject_train_only"
        ]
    ),
    rho_relation=len(
        vocabs["rho_relation"]
    ),
    rho_reference=len(
        vocabs[
            "rho_reference_train_only"
        ]
    ),
    u_arm=len(
        vocabs["u_arm"]
    ),
    u_gripper=len(
        vocabs["u_gripper"]
    ),
    g=len(vocabs["g"]),
)

torch.manual_seed(
    FIXED_SEED + 1
)

reasoning_head = (
    FiveFieldReasoningHead(
        hidden_size=hidden_size,
        sizes=sizes,
    )
)

reasoning_head.train()

reason_logits = reasoning_head(
    pooled_prefix
)

# ============================================================
# 13. Encode the accepted five-field target
# ============================================================

def label_id(
    label,
    vocabulary,
):
    if label == "uncertain":
        return IGNORE_INDEX

    req(
        label in vocabulary,
        (
            f"accepted train label {label!r} "
            "absent from verified vocabulary"
        ),
    )

    return vocabulary.index(
        label
    )


reason = ann[
    "reasoning"
]

targets = {
    "q":
        torch.tensor(
            [
                label_id(
                    reason["q"],
                    vocabs["q"],
                )
            ],
            dtype=torch.long,
        ),

    "e":
        torch.tensor(
            [
                label_id(
                    reason["e"],
                    vocabs[
                        "e_train_only"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "rho_subject":
        torch.tensor(
            [
                label_id(
                    reason[
                        "rho"
                    ][
                        "subject"
                    ],
                    vocabs[
                        "rho_subject_train_only"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "rho_relation":
        torch.tensor(
            [
                label_id(
                    reason[
                        "rho"
                    ][
                        "relation"
                    ],
                    vocabs[
                        "rho_relation"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "rho_reference":
        torch.tensor(
            [
                label_id(
                    reason[
                        "rho"
                    ][
                        "reference"
                    ],
                    vocabs[
                        "rho_reference_train_only"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "u_arm":
        torch.tensor(
            [
                label_id(
                    reason[
                        "u"
                    ][
                        "arm_intention"
                    ],
                    vocabs[
                        "u_arm"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "u_gripper":
        torch.tensor(
            [
                label_id(
                    reason[
                        "u"
                    ][
                        "gripper_intention"
                    ],
                    vocabs[
                        "u_gripper"
                    ],
                )
            ],
            dtype=torch.long,
        ),

    "g":
        torch.tensor(
            [
                label_id(
                    reason["g"],
                    vocabs["g"],
                )
            ],
            dtype=torch.long,
        ),
}

req(
    targets[
        "u_gripper"
    ].item()
    == IGNORE_INDEX,
    (
        "accepted uncertain gripper target "
        "must remain masked"
    ),
)

reason_per_sample, details = (
    reasoning_loss_per_sample(
        reason_logits,
        targets,
    )
)

req(
    reason_per_sample.shape == (1,),
    "reasoning loss shape mismatch",
)

req(
    torch.isfinite(
        reason_per_sample
    ).all().item(),
    "reasoning loss nonfinite",
)

req(
    int(
        details[
            "valid_field_count"
        ][0].item()
    )
    == 5,
    (
        "selected accepted annotation "
        "should supervise all five semantic fields"
    ),
)

req(
    not bool(
        details[
            "u_gripper_mask"
        ].any().item()
    ),
    "uncertain gripper target became active",
)

reason_loss = (
    reason_per_sample.mean()
)

print(
    f"PASS: real-prefix reasoning loss = "
    f"{reason_loss.item():.8f}"
)

print("PASS: q/e/rho/u/g = 5 active semantic fields")
print("PASS: u.gripper remains masked inside u")

# ============================================================
# 14. Exact native-compatibility and additive integration
# ============================================================

native_scalar = (
    native_loss.detach().float()
)

combined_zero = (
    combine_native_and_reasoning_loss(
        native_scalar,
        reason_loss,
        lambda_reason=0.0,
    )
)

req(
    torch.equal(
        combined_zero.detach(),
        native_scalar,
    ),
    (
        "lambda_reason=0 failed exact "
        "native-loss compatibility"
    ),
)

combined = (
    combine_native_and_reasoning_loss(
        native_scalar,
        reason_loss,
        lambda_reason=LAMBDA_REASON,
    )
)

expected_combined = (
    native_scalar
    + LAMBDA_REASON
    * reason_loss
)

req(
    torch.allclose(
        combined,
        expected_combined,
        atol=0.0,
        rtol=0.0,
    ),
    "combined loss is not exactly additive",
)

req(
    torch.isfinite(
        combined
    ).item(),
    "combined loss nonfinite",
)

print(
    "PASS: lambda_reason=0 exactly "
    "recovers genuine native SmolVLA loss"
)

print(
    f"PASS: L_total = L_native + "
    f"{LAMBDA_REASON} * L_reason"
)

print(
    f"PASS: combined controlled loss = "
    f"{combined.item():.8f}"
)

# ============================================================
# 15. Controlled backward through reasoning head ONLY
#
# Native pretrained model is frozen and its genuine native
# loss was evaluated under no_grad.
#
# This verifies auxiliary gradient availability without
# performing a SmolVLA optimizer update.
# ============================================================

reasoning_head.zero_grad(
    set_to_none=True
)

combined.backward()

reasoning_grads = [
    p.grad
    for p in reasoning_head.parameters()
    if p.grad is not None
]

req(
    reasoning_grads,
    "reasoning head received no gradients",
)

req(
    all(
        torch.isfinite(g).all().item()
        for g in reasoning_grads
    ),
    "reasoning-head gradient nonfinite",
)

gripper_weight_grad = (
    reasoning_head
    .u_gripper_head
    .weight
    .grad
)

gripper_bias_grad = (
    reasoning_head
    .u_gripper_head
    .bias
    .grad
)

req(
    (
        gripper_weight_grad is None
        or torch.count_nonzero(
            gripper_weight_grad
        ).item() == 0
    ),
    "masked gripper weight received gradient",
)

req(
    (
        gripper_bias_grad is None
        or torch.count_nonzero(
            gripper_bias_grad
        ).item() == 0
    ),
    "masked gripper bias received gradient",
)

base_model_grad_count = sum(
    1
    for p in policy.parameters()
    if p.grad is not None
)

req(
    base_model_grad_count == 0,
    (
        "frozen pretrained SmolVLA "
        "unexpectedly accumulated gradients"
    ),
)

print("PASS: controlled backward executed through reasoning head")
print("PASS: reasoning-head gradients finite")
print("PASS: masked gripper subhead gradient remains zero")
print("PASS: frozen pretrained SmolVLA accumulated zero gradients")

# ============================================================
# 16. No optimizer / no action inference / no simulator
# ============================================================

optimizer_step_executed = False
action_inference_executed = False
simulator_action_executed = False

# ============================================================
# 17. Save evidence
# ============================================================

result = {
    "schema_version":
        "day22_block3_real_smolvla_native_reasoning_forward_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-15",

    "starting_commit":
        EXPECTED_HEAD,

    "checkpoint": {
        "path":
            str(CHECKPOINT),

        "weights_loaded":
            True,

        "device":
            "cpu",

        "local_files_only":
            True,

        "load_seconds":
            load_seconds,
    },

    "real_source_transition": {
        "packet_id":
            PACKET_ID,

        "global_episode_id":
            gid,

        "split":
            "train",

        "task_file":
            ann["task_file"],

        "episode_id":
            ann["episode_id"],

        "t":
            t,

        "episode_length":
            T,

        "future_observation_loaded":
            False,

        "reward_loaded":
            False,

        "done_loaded":
            False,
    },

    "real_batch": {
        "stored_agentview_shape":
            list(
                agentview_np.shape
            ),

        "stored_wrist_shape":
            list(
                wrist_np.shape
            ),

        "policy_agentview_shape":
            list(
                agentview.shape
            ),

        "policy_wrist_shape":
            list(
                wrist.shape
            ),

        "raw_state_shape":
            list(
                state_np.shape
            ),

        "raw_action_chunk_shape":
            list(
                action_chunk_np.shape
            ),

        "processed_action_shape":
            list(
                batch[
                    "action"
                ].shape
            ),

        "native_padded_action_shape":
            list(
                prepared_action.shape
            ),

        "action_padding_count":
            0,

        "image_compatibility_resize":
            "128x128 -> 256x256 bilinear",

        "libero_camera_flip_180":
            True,

        "exact_original_pretraining_resize_claimed":
            False,
    },

    "native_forward": {
        "executed":
            True,

        "fixed_seed":
            FIXED_SEED,

        "fixed_time":
            FIXED_TIME,

        "native_loss":
            float(
                native_scalar.item()
            ),

        "loss_finite":
            True,

        "forward_seconds":
            forward_seconds,

        "native_loss_dict":
            native_loss_dict,

        "prefix_out_shape":
            list(
                prefix_out.shape
            ),

        "prefix_pooling":
            "simple mean over prefix token dimension for controlled integration probe",

        "optimal_pooling_claimed":
            False,
    },

    "reasoning_integration": {
        "semantic_fields":
            [
                "q",
                "e",
                "rho",
                "u",
                "g",
            ],

        "accepted_train_annotation_used":
            True,

        "validation_annotation_used":
            False,

        "test_annotation_used":
            False,

        "real_prefix_used":
            True,

        "action_suffix_used_as_reasoning_input":
            False,

        "future_observation_used":
            False,

        "reasoning_loss":
            float(
                reason_loss.detach().item()
            ),

        "valid_semantic_field_count":
            int(
                details[
                    "valid_field_count"
                ][0].item()
            ),

        "gripper_target_masked":
            True,

        "lambda_reason":
            LAMBDA_REASON,

        "lambda_zero_exact_native_compatibility":
            True,

        "combined_loss":
            float(
                combined.detach().item()
            ),

        "additive_equation_verified":
            True,
    },

    "gradient_verification": {
        "backward_executed":
            True,

        "backward_scope":
            "project-local reasoning head only",

        "reasoning_head_gradients_finite":
            True,

        "masked_gripper_gradient_zero":
            True,

        "pretrained_smolvla_parameters_frozen":
            True,

        "pretrained_smolvla_parameter_grad_count":
            base_model_grad_count,

        "optimizer_step_executed":
            optimizer_step_executed,
    },

    "scientific_boundaries": {
        "native_smolvla_training_forward_executed":
            True,

        "native_smolvla_loss_numerically_computed":
            True,

        "policy_action_inference_executed":
            action_inference_executed,

        "simulator_action_executed":
            simulator_action_executed,

        "optimizer_step_executed":
            optimizer_step_executed,

        "pretrained_parameter_update_executed":
            False,

        "learned_adapter_training_steps":
            0,

        "full_training_run_executed":
            False,

        "third_party_smolvla_source_modified":
            False,
    },

    "gate_status_after_real_forward": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified_pending_independent_real_forward_audit",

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
f"""# Day 22 Block 3 — Real SmolVLA Native + Reasoning Forward

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 15, 2026.

**Starting checkpoint:** `65821c8`.

## Real source

Accepted TRAIN annotation:

`{PACKET_ID}`

The current observation at `t={t}` and a complete 50-step expert
action chunk beginning at the same timestep were used.

No observation_(t+1), reward, or done signal was used.

## Native SmolVLA loss

The genuine pretrained checkpoint was loaded locally.

The unmodified native `SmolVLAPolicy.forward()` path was executed with
fixed flow-matching noise and time.

Native loss:

`{float(native_scalar.item()):.8f}`

No native loss equation was replaced.

## Real prefix reasoning integration

The real contextualized prefix stream produced by the existing
`vlm_with_expert.forward()` call was captured project-side without
modifying third-party SmolVLA source.

A simple mean over prefix tokens was used only for this controlled
integration probe. No optimal pooling claim is made.

The auxiliary schema remains exactly:

`(q,e,rho,u,g)`

The gripper intention remains inside `u` and is masked because its
accepted label is uncertain.

## Combined objective

The tested contract is:

`L_total = L_native + lambda_reason * L_reason`

with `lambda_reason={LAMBDA_REASON}`.

Setting `lambda_reason=0` reproduced the genuine native loss exactly.

## Gradient boundary

One backward pass was executed through the project-local reasoning head
only.

The pretrained SmolVLA model was frozen and accumulated zero parameter
gradients.

No optimizer step or pretrained parameter update occurred.

No action inference or simulator action occurred.

## Gate state

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED pending independent audit of this real-forward
evidence.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
""".rstrip() + "\n"
)

print()
print("=" * 72)
print("REAL-FORWARD VERIFICATION SUMMARY")
print("=" * 72)
print(
    f"native_loss:       {native_scalar.item():.8f}"
)
print(
    f"reasoning_loss:    {reason_loss.item():.8f}"
)
print(
    f"combined_loss:     {combined.item():.8f}"
)
print(
    "prefix_out_shape: "
    + str(
        list(prefix_out.shape)
    )
)
print()
print("PASS: genuine pretrained SmolVLA weights loaded locally")
print("PASS: genuine native training-loss forward executed")
print("PASS: genuine native flow-matching loss finite")
print("PASS: real current-time prefix representation captured")
print("PASS: accepted TRAIN reasoning target used")
print("PASS: validation/test annotations not used")
print("PASS: no future observation/reward/done used")
print("PASS: exact five-field schema preserved")
print("PASS: no sixth gripper field")
print("PASS: uncertain gripper target remains masked")
print("PASS: lambda_reason=0 exactly recovers native SmolVLA loss")
print("PASS: additive native + reasoning loss verified")
print("PASS: controlled reasoning-head backward succeeded")
print("PASS: pretrained SmolVLA accumulated zero gradients")
print("PASS: no optimizer step")
print("PASS: no pretrained parameter update")
print("PASS: no policy action inference")
print("PASS: no simulator action")
print("PASS: no third-party SmolVLA source modified")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED pending independent real-forward audit")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 3 REAL NATIVE + REASONING FORWARD: PASS")
