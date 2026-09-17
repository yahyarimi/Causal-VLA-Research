"""
Reusable VLA policy interface for the MSc thesis.

The purpose of this module is to separate:

    simulator
        from
    policy implementation

so LIBERO does not need to know whether actions come from:

- manually specified actions
- a mock policy
- OpenVLA
- a reasoning-conditioned VLA
- a causal intervention experiment

Future causal interface:

    image + instruction + reasoning
        -> policy
        -> 7-D robot action
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


ACTION_DIM = 7


@dataclass
class PolicyInput:
    """
    Canonical input passed to a VLA policy.
    """

    image: np.ndarray
    instruction: str
    reasoning: Optional[str] = None


@dataclass
class PolicyOutput:
    """
    Canonical output returned by a VLA policy.
    """

    action: np.ndarray

    reasoning_used: Optional[str] = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


class VLAPolicy(ABC):
    """
    Abstract interface shared by all thesis policies.
    """

    supports_reasoning: bool = False

    @abstractmethod
    def predict(
        self,
        policy_input: PolicyInput,
    ) -> PolicyOutput:
        """
        Produce one 7-D robot action.
        """
        raise NotImplementedError


    @staticmethod
    def validate_action(
        action: np.ndarray,
    ) -> np.ndarray:
        """
        Ensure that a returned action satisfies
        the LIBERO action-interface contract.
        """

        action = np.asarray(
            action,
            dtype=np.float32,
        )

        if action.shape != (ACTION_DIM,):
            raise ValueError(
                f"Expected action shape "
                f"({ACTION_DIM},), "
                f"got {action.shape}"
            )

        if not np.all(np.isfinite(action)):
            raise ValueError(
                "Action contains NaN or Inf."
            )

        return action


class MockVLAPolicy(VLAPolicy):
    """
    Lightweight policy used for testing the
    simulator-policy interface without loading
    OpenVLA-7B.

    It returns a predetermined 7-D action.
    """

    supports_reasoning = False

    def __init__(
        self,
        action: np.ndarray,
    ):

        self.action = self.validate_action(
            action
        )


    def predict(
        self,
        policy_input: PolicyInput,
    ) -> PolicyOutput:

        if policy_input.reasoning is not None:
            raise ValueError(
                "Mock baseline policy does not "
                "consume explicit reasoning."
            )

        return PolicyOutput(
            action=self.action.copy(),
            reasoning_used=None,
            metadata={
                "policy_type": "mock_baseline",
                "instruction": (
                    policy_input.instruction
                ),
                "image_shape": (
                    policy_input.image.shape
                ),
            },
        )


class MockReasoningVLAPolicy(VLAPolicy):
    """
    Diagnostic policy demonstrating the future
    reasoning-conditioned interface.

    IMPORTANT:
    This is NOT a learned model.

    It exists only to verify that explicit
    reasoning can be passed through the policy
    interface independently of the simulator.
    """

    supports_reasoning = True

    def __init__(
        self,
        default_action: np.ndarray,
    ):

        self.default_action = (
            self.validate_action(
                default_action
            )
        )


    def predict(
        self,
        policy_input: PolicyInput,
    ) -> PolicyOutput:

        if policy_input.reasoning is None:
            raise ValueError(
                "Reasoning-conditioned policy "
                "requires explicit reasoning."
            )

        return PolicyOutput(
            action=self.default_action.copy(),
            reasoning_used=(
                policy_input.reasoning
            ),
            metadata={
                "policy_type":
                    "mock_reasoning_policy",
                "instruction":
                    policy_input.instruction,
                "image_shape":
                    policy_input.image.shape,
            },
        )
