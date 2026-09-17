"""
Day 3 - OpenVLA Action Pipeline Inspection

This script reproduces the mathematical action-processing pipeline used by
OpenVLA without loading the 7B model.

Pipeline:

physical action
    -> percentile normalization
    -> clipping
    -> uniform discretization
    -> action-bin decoding
    -> physical action reconstruction

IMPORTANT:
The q01/q99 values below are illustrative diagnostic statistics.
They are NOT claimed to be the official LIBERO-Spatial checkpoint statistics.
"""

import numpy as np


# ==============================================================
# Configuration
# ==============================================================

ACTION_DIM = 7

N_BIN_EDGES = 256

MIN_ACTION = -1.0
MAX_ACTION = 1.0

EPS = 1e-8


# OpenVLA / OXE EEF_POS convention:
#
# first six dimensions -> normalize
# gripper dimension    -> do not percentile-normalize

NORMALIZATION_MASK = np.array(
    [True, True, True, True, True, True, False],
    dtype=bool,
)


# ==============================================================
# Illustrative dataset statistics
# ==============================================================

# These values are intentionally synthetic.
# Their purpose is to verify the mathematics of the pipeline.

q01 = np.array(
    [-0.05, -0.05, -0.04, -0.10, -0.10, -0.10, 0.0],
    dtype=np.float64,
)

q99 = np.array(
    [0.05, 0.05, 0.04, 0.10, 0.10, 0.10, 1.0],
    dtype=np.float64,
)


# Example physical robot action.

physical_action = np.array(
    [
        0.020,    # +X
        -0.030,   # -Y
        0.010,    # +Z
        0.040,    # rotation X
        -0.020,   # rotation Y
        0.060,    # rotation Z
        1.000,    # gripper absolute representation
    ],
    dtype=np.float64,
)


# ==============================================================
# Utility functions
# ==============================================================

def normalize_action(action, low, high, mask):
    """
    Reproduce OpenVLA BOUNDS_Q99 normalization.
    """

    normalized = action.copy()

    continuous = (
        2.0 * (action - low) / (high - low + EPS)
        - 1.0
    )

    continuous = np.clip(
        continuous,
        MIN_ACTION,
        MAX_ACTION,
    )

    normalized[mask] = continuous[mask]

    return normalized


def create_action_bins():
    """
    Reproduce OpenVLA uniform action bins.
    """

    bins = np.linspace(
        MIN_ACTION,
        MAX_ACTION,
        N_BIN_EDGES,
    )

    bin_centers = (
        bins[:-1] + bins[1:]
    ) / 2.0

    return bins, bin_centers


def discretize_action(normalized_action, bins):
    """
    Reproduce the discretization logic used by ActionTokenizer.
    """

    clipped = np.clip(
        normalized_action,
        MIN_ACTION,
        MAX_ACTION,
    )

    digitized = np.digitize(
        clipped,
        bins,
    )

    return digitized


def decode_bins(digitized, bin_centers):
    """
    Reproduce action-token decoding into normalized values.
    """

    indices = digitized - 1

    indices = np.clip(
        indices,
        0,
        len(bin_centers) - 1,
    )

    return bin_centers[indices]


def unnormalize_action(
    normalized_action,
    low,
    high,
    mask,
):
    """
    Reproduce OpenVLA action unnormalization.
    """

    reconstructed = normalized_action.copy()

    physical = (
        0.5
        * (normalized_action + 1.0)
        * (high - low)
        + low
    )

    reconstructed[mask] = physical[mask]

    return reconstructed


# ==============================================================
# Execute pipeline
# ==============================================================

print("=" * 80)
print("DAY 3 - OPENVLA ACTION PIPELINE")
print("=" * 80)


print("\nPhysical action")
print(physical_action)


normalized_action = normalize_action(
    physical_action,
    q01,
    q99,
    NORMALIZATION_MASK,
)

print("\nNormalized action")
print(normalized_action)


bins, bin_centers = create_action_bins()

print("\nNumber of bin edges:")
print(len(bins))

print("\nNumber of bin centers:")
print(len(bin_centers))

print("\nFirst five bin centers:")
print(bin_centers[:5])

print("\nLast five bin centers:")
print(bin_centers[-5:])


digitized_action = discretize_action(
    normalized_action,
    bins,
)

print("\nDiscretized action indices")
print(digitized_action)


decoded_normalized_action = decode_bins(
    digitized_action,
    bin_centers,
)

print("\nDecoded normalized action")
print(decoded_normalized_action)


reconstructed_action = unnormalize_action(
    decoded_normalized_action,
    q01,
    q99,
    NORMALIZATION_MASK,
)

print("\nReconstructed physical action")
print(reconstructed_action)


# ==============================================================
# Error analysis
# ==============================================================

error = reconstructed_action - physical_action

abs_error = np.abs(error)


print("\nReconstruction error")
print(error)

print("\nAbsolute reconstruction error")
print(abs_error)

print("\nMaximum absolute error:")
print(abs_error.max())


print("\nPer-dimension comparison")
print("-" * 80)

names = [
    "dx",
    "dy",
    "dz",
    "dRx",
    "dRy",
    "dRz",
    "gripper",
]

for i, name in enumerate(names):

    print(
        f"{name:8s} "
        f"physical={physical_action[i]: .6f}   "
        f"normalized={normalized_action[i]: .6f}   "
        f"bin={digitized_action[i]:3d}   "
        f"decoded={decoded_normalized_action[i]: .6f}   "
        f"reconstructed={reconstructed_action[i]: .6f}   "
        f"abs_error={abs_error[i]:.8f}"
    )


print("\nNormalization mask:")
print(NORMALIZATION_MASK)


print("\nInterpretation:")
print(
    "The first six action dimensions are percentile-normalized. "
    "The final gripper dimension bypasses percentile normalization."
)

print(
    "Any small reconstruction difference in the continuous dimensions "
    "is caused by discrete action binning."
)


print("\n" + "=" * 80)
print("ACTION PIPELINE TEST COMPLETE")
print("=" * 80)
