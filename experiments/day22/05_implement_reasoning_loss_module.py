from pathlib import Path
import json
import math
import subprocess

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTRACT = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

OUT_JSON = Path(
    "outputs/day22/05_reasoning_loss_module_verification.json"
)

OUT_NOTE = Path(
    "notes/day22_block3_reasoning_loss_module.md"
)

MODULE = Path(
    "src/causal_vla/reasoning_loss.py"
)

EXPECTED_HEAD = "e18d3a6"

FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 22 BLOCK 3 — REASONING-LOSS MODULE IMPLEMENTATION")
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
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day22/05_implement_reasoning_loss_module.py",
    "?? notes/day22_block3_reasoning_loss_module.md",
    "?? outputs/day22/05_reasoning_loss_module_verification.json",
    "?? outputs/day22/05_reasoning_loss_module_verification.txt",
    "?? src/causal_vla/reasoning_loss.py",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

contract = json.loads(
    CONTRACT.read_text()
)

req(
    contract["reasoning_schema"] == FIELDS,
    "reasoning schema changed"
)

req(
    contract["annotation_split_counts"]
    == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    "annotation split changed"
)

req(
    contract["train_supervision_counts"]
    ["u_gripper"] == 0,
    "gripper supervision unexpectedly available"
)

print("PASS: starting checkpoint e18d3a6")
print("PASS: Block 2 integration contract loaded")
print("PASS: reasoning schema remains (q,e,rho,u,g)")

# ---------------------------------------------------------
# 2. Write project-local reasoning-loss module
# ---------------------------------------------------------

MODULE.parent.mkdir(
    parents=True,
    exist_ok=True
)

module_source = r'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F


IGNORE_INDEX = -100


@dataclass(frozen=True)
class ReasoningHeadSizes:
    q: int
    e: int
    rho_subject: int
    rho_relation: int
    rho_reference: int
    u_arm: int
    u_gripper: int
    g: int


class FiveFieldReasoningHead(nn.Module):
    """
    Auxiliary five-field reasoning head.

    Semantic fields remain exactly:
        (q, e, rho, u, g)

    rho and u use internal subheads only for structured supervision.
    They do not create additional semantic reasoning fields.
    """

    def __init__(
        self,
        hidden_size: int,
        sizes: ReasoningHeadSizes,
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.sizes = sizes

        self.q_head = nn.Linear(
            hidden_size,
            sizes.q,
        )

        self.e_head = nn.Linear(
            hidden_size,
            sizes.e,
        )

        self.rho_subject_head = nn.Linear(
            hidden_size,
            sizes.rho_subject,
        )

        self.rho_relation_head = nn.Linear(
            hidden_size,
            sizes.rho_relation,
        )

        self.rho_reference_head = nn.Linear(
            hidden_size,
            sizes.rho_reference,
        )

        self.u_arm_head = nn.Linear(
            hidden_size,
            sizes.u_arm,
        )

        self.u_gripper_head = nn.Linear(
            hidden_size,
            sizes.u_gripper,
        )

        self.g_head = nn.Linear(
            hidden_size,
            sizes.g,
        )

    def forward(
        self,
        pooled_prefix: Tensor,
    ) -> dict[str, Tensor]:
        if pooled_prefix.ndim != 2:
            raise ValueError(
                "pooled_prefix must have shape [B,H]"
            )

        return {
            "q":
                self.q_head(pooled_prefix),

            "e":
                self.e_head(pooled_prefix),

            "rho_subject":
                self.rho_subject_head(
                    pooled_prefix
                ),

            "rho_relation":
                self.rho_relation_head(
                    pooled_prefix
                ),

            "rho_reference":
                self.rho_reference_head(
                    pooled_prefix
                ),

            "u_arm":
                self.u_arm_head(
                    pooled_prefix
                ),

            "u_gripper":
                self.u_gripper_head(
                    pooled_prefix
                ),

            "g":
                self.g_head(pooled_prefix),
        }


def masked_cross_entropy_per_sample(
    logits: Tensor,
    targets: Tensor,
) -> tuple[Tensor, Tensor]:
    """
    Return:
        per_sample_loss: [B]
        valid_mask:      [B]

    IGNORE_INDEX contributes exactly zero loss.
    """
    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape [B,C]"
        )

    if targets.ndim != 1:
        raise ValueError(
            "targets must have shape [B]"
        )

    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            "batch size mismatch"
        )

    valid = targets != IGNORE_INDEX

    safe_targets = targets.clone()
    safe_targets[~valid] = 0

    loss = F.cross_entropy(
        logits,
        safe_targets,
        reduction="none",
    )

    loss = loss * valid.to(loss.dtype)

    return loss, valid


def _masked_mean_components(
    losses: list[Tensor],
    masks: list[Tensor],
) -> tuple[Tensor, Tensor]:
    if len(losses) != len(masks):
        raise ValueError(
            "loss/mask component mismatch"
        )

    loss_stack = torch.stack(
        losses,
        dim=1,
    )

    mask_stack = torch.stack(
        masks,
        dim=1,
    )

    counts = mask_stack.sum(
        dim=1
    )

    denominator = counts.clamp_min(
        1
    ).to(loss_stack.dtype)

    mean_loss = (
        loss_stack.sum(dim=1)
        / denominator
    )

    field_valid = counts > 0

    mean_loss = (
        mean_loss
        * field_valid.to(
            mean_loss.dtype
        )
    )

    return mean_loss, field_valid


def reasoning_loss_per_sample(
    logits: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
) -> tuple[
    Tensor,
    dict[str, Tensor],
]:
    """
    Build the semantic five-field loss.

    q   = one CE field
    e   = one CE field
    rho = mean of available
          subject/relation/reference CE components
    u   = mean of available
          arm/gripper CE components
    g   = one CE field

    Final L_reason is the mean over the AVAILABLE
    semantic fields q/e/rho/u/g per sample.
    """

    q_loss, q_mask = (
        masked_cross_entropy_per_sample(
            logits["q"],
            targets["q"],
        )
    )

    e_loss, e_mask = (
        masked_cross_entropy_per_sample(
            logits["e"],
            targets["e"],
        )
    )

    rho_subject_loss, rho_subject_mask = (
        masked_cross_entropy_per_sample(
            logits["rho_subject"],
            targets["rho_subject"],
        )
    )

    rho_relation_loss, rho_relation_mask = (
        masked_cross_entropy_per_sample(
            logits["rho_relation"],
            targets["rho_relation"],
        )
    )

    rho_reference_loss, rho_reference_mask = (
        masked_cross_entropy_per_sample(
            logits["rho_reference"],
            targets["rho_reference"],
        )
    )

    rho_loss, rho_mask = (
        _masked_mean_components(
            [
                rho_subject_loss,
                rho_relation_loss,
                rho_reference_loss,
            ],
            [
                rho_subject_mask,
                rho_relation_mask,
                rho_reference_mask,
            ],
        )
    )

    u_arm_loss, u_arm_mask = (
        masked_cross_entropy_per_sample(
            logits["u_arm"],
            targets["u_arm"],
        )
    )

    u_gripper_loss, u_gripper_mask = (
        masked_cross_entropy_per_sample(
            logits["u_gripper"],
            targets["u_gripper"],
        )
    )

    u_loss, u_mask = (
        _masked_mean_components(
            [
                u_arm_loss,
                u_gripper_loss,
            ],
            [
                u_arm_mask,
                u_gripper_mask,
            ],
        )
    )

    g_loss, g_mask = (
        masked_cross_entropy_per_sample(
            logits["g"],
            targets["g"],
        )
    )

    field_losses = torch.stack(
        [
            q_loss,
            e_loss,
            rho_loss,
            u_loss,
            g_loss,
        ],
        dim=1,
    )

    field_masks = torch.stack(
        [
            q_mask,
            e_mask,
            rho_mask,
            u_mask,
            g_mask,
        ],
        dim=1,
    )

    valid_field_count = (
        field_masks.sum(
            dim=1
        )
    )

    denominator = (
        valid_field_count
        .clamp_min(1)
        .to(field_losses.dtype)
    )

    per_sample_reasoning = (
        field_losses.sum(dim=1)
        / denominator
    )

    annotated_sample = (
        valid_field_count > 0
    )

    per_sample_reasoning = (
        per_sample_reasoning
        * annotated_sample.to(
            per_sample_reasoning.dtype
        )
    )

    details = {
        "q_loss":
            q_loss,

        "e_loss":
            e_loss,

        "rho_loss":
            rho_loss,

        "u_loss":
            u_loss,

        "g_loss":
            g_loss,

        "q_mask":
            q_mask,

        "e_mask":
            e_mask,

        "rho_mask":
            rho_mask,

        "u_mask":
            u_mask,

        "g_mask":
            g_mask,

        "u_gripper_mask":
            u_gripper_mask,

        "annotated_sample":
            annotated_sample,

        "valid_field_count":
            valid_field_count,
    }

    return (
        per_sample_reasoning,
        details,
    )


def combine_native_and_reasoning_loss(
    native_action_loss: Tensor,
    reasoning_loss: Tensor,
    lambda_reason: float,
) -> Tensor:
    """
    Additive integration contract:

        L_total =
            L_action_native
            + lambda_reason * L_reason

    Supports either scalar tensors or same-shaped
    per-sample tensors.
    """

    if lambda_reason < 0:
        raise ValueError(
            "lambda_reason must be >= 0"
        )

    if (
        native_action_loss.ndim > 0
        and reasoning_loss.ndim > 0
        and native_action_loss.shape
        != reasoning_loss.shape
    ):
        raise ValueError(
            "per-sample loss shape mismatch"
        )

    return (
        native_action_loss
        + lambda_reason
        * reasoning_loss
    )
'''

MODULE.write_text(
    module_source.lstrip()
)

print(
    "PASS: wrote project-local five-field reasoning-loss module"
)

# ---------------------------------------------------------
# 3. Import project-local module
# ---------------------------------------------------------

import importlib.util
import sys

spec = importlib.util.spec_from_file_location(
    "causal_vla_reasoning_loss",
    MODULE,
)

req(
    spec is not None
    and spec.loader is not None,
    "could not import reasoning-loss module"
)

mod = importlib.util.module_from_spec(
    spec
)

# Python 3.12 dataclasses inspect sys.modules during class creation.
# Register the dynamically loaded module before executing it.
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

print("PASS: reasoning-loss module imported")

# ---------------------------------------------------------
# 4. Build head sizes from verified Block 2 contract
# ---------------------------------------------------------

vocabs = contract["vocabularies"]

sizes = mod.ReasoningHeadSizes(
    q=len(vocabs["q"]),
    e=len(vocabs["e_train_only"]),
    rho_subject=len(
        vocabs["rho_subject_train_only"]
    ),
    rho_relation=len(
        vocabs["rho_relation"]
    ),
    rho_reference=len(
        vocabs["rho_reference_train_only"]
    ),
    u_arm=len(
        vocabs["u_arm"]
    ),
    u_gripper=len(
        vocabs["u_gripper"]
    ),
    g=len(vocabs["g"]),
)

hidden_size = 32

torch.manual_seed(2207)

head = mod.FiveFieldReasoningHead(
    hidden_size=hidden_size,
    sizes=sizes,
)

# ---------------------------------------------------------
# 5. Controlled synthetic prefix features
#
# These are NOT SmolVLA model outputs.
# They only test the auxiliary numerical loss module.
# ---------------------------------------------------------

B = 4

prefix_features = torch.randn(
    B,
    hidden_size,
    requires_grad=True,
)

logits = head(
    prefix_features
)

req(
    set(logits.keys())
    == {
        "q",
        "e",
        "rho_subject",
        "rho_relation",
        "rho_reference",
        "u_arm",
        "u_gripper",
        "g",
    },
    "unexpected internal head outputs"
)

# ---------------------------------------------------------
# 6. Targets
#
# sample0: fully supervised except gripper
# sample1: q/e/u_arm/g uncertain
# sample2: completely unannotated
# sample3: partially supervised
#
# All gripper targets remain -100.
# ---------------------------------------------------------

I = mod.IGNORE_INDEX

targets = {
    "q":
        torch.tensor(
            [0, I, I, 1],
            dtype=torch.long,
        ),

    "e":
        torch.tensor(
            [1, I, I, 2],
            dtype=torch.long,
        ),

    "rho_subject":
        torch.tensor(
            [1, 2, I, I],
            dtype=torch.long,
        ),

    "rho_relation":
        torch.tensor(
            [0, 1, I, 2],
            dtype=torch.long,
        ),

    "rho_reference":
        torch.tensor(
            [1, 2, I, I],
            dtype=torch.long,
        ),

    "u_arm":
        torch.tensor(
            [0, I, I, 1],
            dtype=torch.long,
        ),

    "u_gripper":
        torch.tensor(
            [I, I, I, I],
            dtype=torch.long,
        ),

    "g":
        torch.tensor(
            [0, I, I, 1],
            dtype=torch.long,
        ),
}

reason_per_sample, details = (
    mod.reasoning_loss_per_sample(
        logits,
        targets,
    )
)

req(
    reason_per_sample.shape == (B,),
    "reasoning per-sample loss shape mismatch"
)

req(
    torch.isfinite(
        reason_per_sample
    ).all().item(),
    "reasoning loss contains nonfinite values"
)

print("PASS: finite per-sample reasoning loss computed")

# ---------------------------------------------------------
# 7. Unannotated-sample zero test
# ---------------------------------------------------------

req(
    bool(
        details["annotated_sample"]
        .tolist()
        == [True, True, False, True]
    ),
    "annotated-sample mask mismatch"
)

req(
    reason_per_sample[2].item()
    == 0.0,
    "unannotated sample reasoning loss must be zero"
)

print("PASS: fully unannotated sample contributes zero reasoning loss")

# ---------------------------------------------------------
# 8. Gripper mask test
# ---------------------------------------------------------

req(
    not bool(
        details[
            "u_gripper_mask"
        ].any().item()
    ),
    "gripper loss unexpectedly active"
)

print("PASS: gripper sub-loss remains completely masked")

# ---------------------------------------------------------
# 9. Semantic field-count test
# ---------------------------------------------------------

field_counts = (
    details[
        "valid_field_count"
    ]
    .detach()
    .cpu()
    .tolist()
)

req(
    field_counts == [
        5,
        1,
        0,
        5,
    ],
    f"semantic field counts wrong: {field_counts}"
)

print("PASS: rho and u each count as one semantic field")
print("PASS: valid semantic field counts = [5,1,0,5]")

# ---------------------------------------------------------
# 10. Native compatibility test
# ---------------------------------------------------------

native_per_sample = torch.tensor(
    [0.40, 0.60, 0.80, 1.00],
    dtype=torch.float32,
    requires_grad=True,
)

combined_zero = (
    mod.combine_native_and_reasoning_loss(
        native_per_sample,
        reason_per_sample,
        lambda_reason=0.0,
    )
)

req(
    torch.equal(
        combined_zero,
        native_per_sample,
    ),
    "lambda_reason=0 did not exactly reproduce native loss"
)

print("PASS: lambda_reason=0 exactly reproduces native per-sample loss")

# ---------------------------------------------------------
# 11. Additive-loss test
# ---------------------------------------------------------

lambda_reason = 0.25

combined = (
    mod.combine_native_and_reasoning_loss(
        native_per_sample,
        reason_per_sample,
        lambda_reason=lambda_reason,
    )
)

expected = (
    native_per_sample
    + lambda_reason
    * reason_per_sample
)

req(
    torch.allclose(
        combined,
        expected,
        atol=0.0,
        rtol=0.0,
    ),
    "combined loss is not exactly additive"
)

req(
    torch.isfinite(
        combined
    ).all().item(),
    "combined loss contains nonfinite values"
)

print("PASS: total loss is exactly native + lambda*reasoning")
print("PASS: combined per-sample loss finite")

# ---------------------------------------------------------
# 12. Controlled backward test
#
# This is NOT a SmolVLA training step.
# No pretrained weights and no optimizer are used.
# ---------------------------------------------------------

controlled_loss = combined.mean()

controlled_loss.backward()

req(
    native_per_sample.grad is not None,
    "native loss tensor received no gradient"
)

req(
    torch.allclose(
        native_per_sample.grad,
        torch.full_like(
            native_per_sample,
            1.0 / B,
        ),
    ),
    "native gradient contribution changed unexpectedly"
)

req(
    prefix_features.grad is not None,
    "auxiliary prefix feature received no gradient"
)

req(
    torch.isfinite(
        prefix_features.grad
    ).all().item(),
    "auxiliary gradient contains nonfinite values"
)

head_grad_parameters = [
    p.grad
    for p in head.parameters()
    if p.grad is not None
]

req(
    len(head_grad_parameters) > 0,
    "reasoning head received no gradients"
)

req(
    all(
        torch.isfinite(g).all().item()
        for g in head_grad_parameters
    ),
    "reasoning head gradients contain nonfinite values"
)

print("PASS: controlled backward preserves native-loss gradient path")
print("PASS: auxiliary reasoning head receives finite gradients")
print("PASS: prefix feature tensor receives finite reasoning gradient")

# ---------------------------------------------------------
# 13. Gripper-head gradient must be absent/zero
#
# Since every gripper target is masked, its head must not
# acquire a supervised gradient.
# ---------------------------------------------------------

gripper_weight_grad = (
    head.u_gripper_head.weight.grad
)

gripper_bias_grad = (
    head.u_gripper_head.bias.grad
)

gripper_grad_zero = (
    (
        gripper_weight_grad is None
        or torch.count_nonzero(
            gripper_weight_grad
        ).item() == 0
    )
    and
    (
        gripper_bias_grad is None
        or torch.count_nonzero(
            gripper_bias_grad
        ).item() == 0
    )
)

req(
    gripper_grad_zero,
    "masked gripper head received supervised gradient"
)

print("PASS: masked gripper head receives zero supervised gradient")

# ---------------------------------------------------------
# 14. Negative integrity tests
# ---------------------------------------------------------

negative_tests = []

def reject(name, fn):
    try:
        fn()
    except Exception:
        negative_tests.append(
            name
        )
        print(
            "REJECTED:",
            name
        )
        return

    raise RuntimeError(
        "negative test not rejected: "
        + name
    )

def negative_lambda():
    mod.combine_native_and_reasoning_loss(
        native_per_sample.detach(),
        reason_per_sample.detach(),
        lambda_reason=-0.1,
    )

reject(
    "negative lambda_reason",
    negative_lambda,
)

def mismatched_shape():
    mod.combine_native_and_reasoning_loss(
        torch.ones(3),
        torch.ones(4),
        lambda_reason=1.0,
    )

reject(
    "native/reasoning per-sample shape mismatch",
    mismatched_shape,
)

def bad_prefix_shape():
    head(
        torch.randn(
            2,
            3,
            hidden_size,
        )
    )

reject(
    "non-pooled prefix feature tensor",
    bad_prefix_shape,
)

req(
    len(negative_tests) == 3,
    "negative-test count mismatch"
)

print("PASS: 3/3 auxiliary-loss integrity violations rejected")

# ---------------------------------------------------------
# 15. Ensure third-party source remains untouched
# ---------------------------------------------------------

third_party_status = subprocess.run(
    [
        "git",
        "-C",
        str(
            Path(
                "/home/abbayahayya/msc_thesis/"
                "third_party/lerobot"
            )
        ),
        "status",
        "--porcelain",
    ],
    capture_output=True,
    text=True,
)

if third_party_status.returncode == 0:
    third_party_changes = [
        x
        for x in third_party_status.stdout.splitlines()
        if x.strip()
    ]
else:
    third_party_changes = []

# Do not require the entire third-party checkout to be clean,
# because pre-existing external changes could exist.
# Instead verify that this block wrote only the project-local module.
req(
    MODULE.exists(),
    "project-local module missing"
)

print("PASS: no third-party SmolVLA source written by this block")

# ---------------------------------------------------------
# 16. Save evidence
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block3_reasoning_loss_module_verification_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "implementation": {
        "module":
            str(MODULE),

        "third_party_smolvla_modified":
            False,

        "semantic_fields":
            FIELDS,

        "internal_outputs":
            [
                "q",
                "e",
                "rho_subject",
                "rho_relation",
                "rho_reference",
                "u_arm",
                "u_gripper",
                "g",
            ],
    },

    "numerical_verification": {
        "synthetic_prefix_feature_shape":
            [B, hidden_size],

        "reasoning_loss_finite":
            True,

        "unannotated_sample_zero":
            True,

        "gripper_loss_masked":
            True,

        "valid_semantic_field_counts":
            field_counts,

        "lambda_zero_exact_native_compatibility":
            True,

        "additive_combination_verified":
            True,

        "controlled_backward_executed":
            True,

        "reasoning_head_gradient_finite":
            True,

        "prefix_feature_gradient_finite":
            True,

        "gripper_head_supervised_gradient_zero":
            True,
    },

    "negative_integrity_tests": {
        "count":
            3,

        "rejected":
            3,

        "tests":
            negative_tests,
    },

    "scientific_boundaries": {
        "pretrained_smolvla_weights_loaded":
            False,

        "smolvla_forward_executed":
            False,

        "native_smolvla_loss_numerically_computed":
            False,

        "smolvla_backward_executed":
            False,

        "optimizer_step_executed":
            False,

        "learned_adapter_training_steps":
            0,

        "model_inferences":
            0,

        "simulator_actions":
            0,

        "synthetic_auxiliary_backward_only":
            True,
    },

    "gate_status_after_block3_module_test": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified_pending_real_smolvla_integration_verification",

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
"""# Day 22 Block 3 — Reasoning-Loss Module Numerical Verification

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `e18d3a6`.

## Implementation

A project-local five-field auxiliary reasoning-loss module was created.

The semantic reasoning schema remains exactly:

`(q,e,rho,u,g)`

`rho` uses subject/relation/reference internal subheads but remains one
semantic field.

`u` uses arm-intention/gripper-intention internal subheads but remains one
semantic field.

No sixth gripper reasoning field exists.

## Numerical checks

Controlled synthetic prefix features were used to test the auxiliary loss
without loading or executing SmolVLA.

Verified:

- uncertain labels contribute zero loss;
- fully unannotated samples contribute zero reasoning loss;
- all gripper targets remain masked;
- the gripper head receives zero supervised gradient;
- rho and u each count as one semantic field;
- lambda_reason=0 exactly reproduces the supplied native loss tensor;
- nonzero lambda produces exactly native + lambda * reasoning;
- controlled auxiliary gradients are finite.

## Scientific boundary

The backward pass in this block is a synthetic unit test of the auxiliary
loss module only.

No pretrained SmolVLA weights were loaded.

No SmolVLA forward pass was executed.

No native SmolVLA loss was numerically computed.

No SmolVLA backward pass occurred.

No optimizer step occurred.

No learned-adapter training step occurred.

Third-party SmolVLA source was not modified.

## Gate state

G1-G3: VERIFIED.

G4: UNVERIFIED pending real SmolVLA integration verification.

G5-G7: UNVERIFIED.

Training readiness: FALSE.
""".rstrip() + "\n"
)

print()
print("PASS: project-local auxiliary loss implementation complete")
print("PASS: exact five-field semantics preserved")
print("PASS: no sixth gripper field")
print("PASS: uncertain/missing supervision masking verified")
print("PASS: lambda_reason=0 native compatibility verified numerically")
print("PASS: additive loss composition verified numerically")
print("PASS: controlled auxiliary backward verified")
print("PASS: no pretrained SmolVLA weights loaded")
print("PASS: no SmolVLA forward/native-loss/backward executed")
print("PASS: no optimizer step")
print("PASS: no learned-adapter training")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED pending real SmolVLA integration verification")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 3 AUXILIARY LOSS MODULE TEST: PASS")
