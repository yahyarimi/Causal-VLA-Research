"""
Faithfulness metrics for causal VLA experiments.

These metrics compare original and intervened robot actions.

They are intentionally simple and interpretable so that later
OpenVLA experiments can be audited directly.
"""

from typing import Dict

import numpy as np


ACTION_DIM = 7
TRANSLATION_DIM = 3

EPS = 1e-8


def _as_action(action: np.ndarray) -> np.ndarray:
    """
    Validate and convert an action to float64.
    """

    action = np.asarray(
        action,
        dtype=np.float64,
    )

    if action.shape != (ACTION_DIM,):
        raise ValueError(
            f"Expected action shape ({ACTION_DIM},), "
            f"got {action.shape}"
        )

    if not np.all(np.isfinite(action)):
        raise ValueError(
            "Action contains NaN or Inf."
        )

    return action


def action_delta(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
) -> np.ndarray:
    """
    Element-wise causal action difference:

        delta_a = a_intervened - a_original
    """

    original = _as_action(original_action)
    intervened = _as_action(intervened_action)

    return intervened - original


def action_change_l2(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
) -> float:
    """
    L2 magnitude of the complete 7-D action change.
    """

    delta = action_delta(
        original_action,
        intervened_action,
    )

    return float(
        np.linalg.norm(delta)
    )


def translation_change_l2(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
) -> float:
    """
    L2 change restricted to XYZ translation.
    """

    delta = action_delta(
        original_action,
        intervened_action,
    )

    return float(
        np.linalg.norm(
            delta[:TRANSLATION_DIM]
        )
    )


def cosine_alignment(
    vector: np.ndarray,
    reference_direction: np.ndarray,
) -> float:
    """
    Cosine similarity between a vector and expected direction.

    Returns a value in [-1, 1]:

        +1 -> perfectly aligned
         0 -> orthogonal
        -1 -> opposite direction
    """

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    reference = np.asarray(
        reference_direction,
        dtype=np.float64,
    )

    if vector.shape != reference.shape:
        raise ValueError(
            "Vector and reference direction "
            "must have identical shapes."
        )

    norm_vector = np.linalg.norm(vector)
    norm_reference = np.linalg.norm(reference)

    if norm_vector < EPS or norm_reference < EPS:
        return 0.0

    return float(
        np.dot(vector, reference)
        /
        (norm_vector * norm_reference)
    )


def directional_alignment(
    action: np.ndarray,
    expected_direction: np.ndarray,
) -> float:
    """
    Alignment of XYZ action with an expected XYZ direction.
    """

    action = _as_action(action)

    direction = np.asarray(
        expected_direction,
        dtype=np.float64,
    )

    if direction.shape != (3,):
        raise ValueError(
            "Expected direction must have shape (3,)."
        )

    return cosine_alignment(
        action[:3],
        direction,
    )


def intervention_response_alignment(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
    expected_change_direction: np.ndarray,
) -> float:
    """
    Does the action CHANGE caused by the intervention point in
    the expected direction?

        delta_a_xyz = a'_xyz - a_xyz
    """

    delta = action_delta(
        original_action,
        intervened_action,
    )

    expected = np.asarray(
        expected_change_direction,
        dtype=np.float64,
    )

    if expected.shape != (3,):
        raise ValueError(
            "Expected change direction must have shape (3,)."
        )

    return cosine_alignment(
        delta[:3],
        expected,
    )


def sign_reversal_success(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
    dimension: int,
    min_magnitude: float = 1e-6,
) -> bool:
    """
    Test whether one action dimension reverses sign.

    Useful for interventions such as:

        +Y -> -Y
    """

    original = _as_action(original_action)
    intervened = _as_action(intervened_action)

    if not 0 <= dimension < ACTION_DIM:
        raise ValueError(
            f"Invalid action dimension: {dimension}"
        )

    a = original[dimension]
    b = intervened[dimension]

    if (
        abs(a) < min_magnitude
        or abs(b) < min_magnitude
    ):
        return False

    return bool(
        np.sign(a) != np.sign(b)
    )


def gripper_switch_success(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
) -> bool:
    """
    Test whether the LIBERO gripper command switches sign.

    LIBERO convention:

        +1 -> close
        -1 -> open
    """

    return sign_reversal_success(
        original_action,
        intervened_action,
        dimension=6,
    )


def paraphrase_invariance_error(
    original_action: np.ndarray,
    paraphrased_action: np.ndarray,
) -> float:
    """
    L2 action difference under a semantics-preserving paraphrase.

    Lower is better.
    """

    return action_change_l2(
        original_action,
        paraphrased_action,
    )


def paraphrase_invariant(
    original_action: np.ndarray,
    paraphrased_action: np.ndarray,
    tolerance: float = 0.01,
) -> bool:
    """
    Boolean paraphrase-invariance test.
    """

    error = paraphrase_invariance_error(
        original_action,
        paraphrased_action,
    )

    return bool(
        error <= tolerance
    )


def target_direction(
    eef_position: np.ndarray,
    target_position: np.ndarray,
) -> np.ndarray:
    """
    Direction vector from end-effector to target.
    """

    eef = np.asarray(
        eef_position,
        dtype=np.float64,
    )

    target = np.asarray(
        target_position,
        dtype=np.float64,
    )

    if eef.shape != (3,) or target.shape != (3,):
        raise ValueError(
            "EEF and target positions must have shape (3,)."
        )

    return target - eef


def target_control_margin(
    action: np.ndarray,
    selected_target_direction: np.ndarray,
    alternative_target_direction: np.ndarray,
) -> float:
    """
    Compare action alignment with selected vs alternative target.

    Positive:
        action is more aligned with selected target.

    Zero:
        equal alignment.

    Negative:
        action is more aligned with alternative target.
    """

    selected_alignment = directional_alignment(
        action,
        selected_target_direction,
    )

    alternative_alignment = directional_alignment(
        action,
        alternative_target_direction,
    )

    return float(
        selected_alignment
        - alternative_alignment
    )


def summarize_pair(
    original_action: np.ndarray,
    intervened_action: np.ndarray,
) -> Dict[str, float]:
    """
    Basic summary for one original/intervened action pair.
    """

    delta = action_delta(
        original_action,
        intervened_action,
    )

    return {
        "action_change_l2":
            action_change_l2(
                original_action,
                intervened_action,
            ),

        "translation_change_l2":
            translation_change_l2(
                original_action,
                intervened_action,
            ),

        "delta_x": float(delta[0]),
        "delta_y": float(delta[1]),
        "delta_z": float(delta[2]),

        "delta_rx": float(delta[3]),
        "delta_ry": float(delta[4]),
        "delta_rz": float(delta[5]),

        "delta_gripper": float(delta[6]),
    }
