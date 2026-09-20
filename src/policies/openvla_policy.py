"""
OpenVLA policy adapter for the MSc thesis.

This module connects the generic thesis VLAPolicy interface to
the official OpenVLA inference utilities.

Important distinction
---------------------

OpenVLA prediction:

    image + instruction
        -> raw model action

LIBERO execution:

    raw model action
        -> gripper normalization
        -> gripper sign inversion
        -> environment action

The official OpenVLA helper functions are used for the gripper
conversion so that the thesis code remains consistent with the
pinned OpenVLA evaluation implementation.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


from src.policies.vla_policy_interface import (
    PolicyInput,
    PolicyOutput,
    VLAPolicy,
)


# ==============================================================
# Constants
# ==============================================================

ACTION_DIM = 7


# ==============================================================
# Configuration
# ==============================================================

@dataclass(frozen=True)
class OpenVLAPolicyConfig:
    """
    Runtime configuration for the OpenVLA policy adapter.
    """

    base_vla_name: str

    unnorm_key: str

    center_crop: bool = False


# ==============================================================
# Official LIBERO action conversion
# ==============================================================

def openvla_model_action_to_libero(
    model_action: np.ndarray,
) -> np.ndarray:
    """
    Convert the raw OpenVLA action into the final LIBERO action.

    OpenVLA's first six dimensions have already been decoded and
    dataset-unnormalized by predict_action().

    The final gripper dimension follows the dataset convention and
    therefore requires the same transformation used by the official
    OpenVLA LIBERO evaluation:

        normalize_gripper_action(..., binarize=True)
        invert_gripper_action(...)

    Final LIBERO convention:

        -1 = open
        +1 = close
    """

    from experiments.robot.robot_utils import (
        invert_gripper_action,
        normalize_gripper_action,
    )


    action = np.asarray(
        model_action,
        dtype=np.float64,
    ).copy()


    if action.shape != (ACTION_DIM,):

        raise ValueError(
            f"Expected OpenVLA action shape "
            f"({ACTION_DIM},), got {action.shape}"
        )


    if not np.all(
        np.isfinite(action)
    ):

        raise ValueError(
            "OpenVLA action contains NaN or Inf."
        )


    # Official OpenVLA LIBERO post-processing.
    action = normalize_gripper_action(
        action,
        binarize=True,
    )


    action = invert_gripper_action(
        action
    )


    action = np.asarray(
        action,
        dtype=np.float32,
    )


    return action


# ==============================================================
# Generic OpenVLA policy
# ==============================================================

class OpenVLAPolicy(VLAPolicy):
    """
    Thesis-side OpenVLA policy wrapper.

    The actual model predictor is injected as a callable.

    This allows us to validate the full policy/action interface
    locally without loading OpenVLA-7B.

    On the remote GPU machine, the predictor will be backed by
    the official get_vla_action() implementation.
    """

    supports_reasoning = False


    def __init__(
        self,
        predictor: Callable[
            [np.ndarray, str],
            np.ndarray
        ],
        config: OpenVLAPolicyConfig,
    ):

        self.predictor = predictor

        self.config = config


    def predict(
        self,
        policy_input: PolicyInput,
    ) -> PolicyOutput:
        """
        Run one OpenVLA policy step.

        Parameters
        ----------
        policy_input.image
            OpenVLA-compatible LIBERO RGB image.

        policy_input.instruction
            Natural-language task instruction.

        policy_input.reasoning
            Must be None for the standard OpenVLA baseline.
        """

        if (
            policy_input.reasoning
            is not None
        ):

            raise ValueError(
                "Standard OpenVLA baseline does "
                "not consume explicit reasoning."
            )


        image = np.asarray(
            policy_input.image
        )


        if (
            image.ndim != 3
            or image.shape[-1] != 3
        ):

            raise ValueError(
                "Expected RGB image with shape "
                "(H, W, 3)."
            )


        # ------------------------------------------------------
        # Raw learned-model action
        # ------------------------------------------------------

        raw_model_action = (
            self.predictor(
                image,
                policy_input.instruction,
            )
        )


        raw_model_action = (
            self.validate_action(
                raw_model_action
            )
        )


        # ------------------------------------------------------
        # Convert to LIBERO environment convention
        # ------------------------------------------------------

        env_action = (
            openvla_model_action_to_libero(
                raw_model_action
            )
        )


        env_action = (
            self.validate_action(
                env_action
            )
        )


        return PolicyOutput(
            action=env_action,

            reasoning_used=None,

            metadata={
                "policy_type":
                    "openvla_baseline",

                "base_vla_name":
                    self.config.base_vla_name,

                "unnorm_key":
                    self.config.unnorm_key,

                "center_crop":
                    self.config.center_crop,

                "instruction":
                    policy_input.instruction,

                "image_shape":
                    tuple(
                        image.shape
                    ),

                "raw_model_action":
                    np.asarray(
                        raw_model_action,
                        dtype=np.float64,
                    ).tolist(),

                "libero_action":
                    np.asarray(
                        env_action,
                        dtype=np.float64,
                    ).tolist(),
            },
        )


# ==============================================================
# Official OpenVLA predictor backend
# ==============================================================

class OfficialOpenVLAPredictor:
    """
    Thin wrapper around the official pinned OpenVLA
    get_vla_action() helper.

    This class does NOT load model weights.

    The already-loaded model and processor are supplied by the
    remote execution script.
    """

    def __init__(
        self,
        vla,
        processor,
        config: OpenVLAPolicyConfig,
    ):

        self.vla = vla

        self.processor = processor

        self.config = config


    def __call__(
        self,
        image: np.ndarray,
        instruction: str,
    ) -> np.ndarray:
        """
        Run official OpenVLA inference and return the raw model-space
        action before LIBERO-specific gripper post-processing.
        """

        from experiments.robot.openvla_utils import (
            get_vla_action,
        )


        obs = {
            "full_image":
                np.asarray(
                    image,
                    dtype=np.uint8,
                )
        }


        action = get_vla_action(
            self.vla,
            self.processor,
            self.config.base_vla_name,
            obs,
            instruction,
            self.config.unnorm_key,
            center_crop=(
                self.config.center_crop
            ),
        )


        action = np.asarray(
            action,
            dtype=np.float32,
        )


        if action.shape != (ACTION_DIM,):

            raise ValueError(
                f"Official OpenVLA returned "
                f"shape {action.shape}; "
                f"expected ({ACTION_DIM},)."
            )


        return action
