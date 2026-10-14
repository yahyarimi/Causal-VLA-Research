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
