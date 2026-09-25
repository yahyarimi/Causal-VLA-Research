"""
September 25 Catch-Up — Block 1
State-0 cross-session reproducibility audit.

Compares:
1. Day-8 original state-0 observation.
2. Day-9 closed-loop initial observation.
3. Day-10 newly exported state-0 observation.

No simulator is launched.
No model is loaded.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


HOME = Path.home()
PROJECT = HOME / "msc_thesis/project"

DAY8 = (
    PROJECT
    / "outputs/day08/"
      "libero_spatial_task00_state00_raw.npz"
)

DAY9 = (
    PROJECT
    / "outputs/day09/short_closed_loop/"
      "step_000_observation.npz"
)

DAY10 = (
    PROJECT
    / "outputs/day10/multistate_observations/"
      "task_00_state_00.npz"
)

REPORT = (
    PROJECT
    / "outputs/day10/"
      "state00_cross_session_reproducibility.json"
)


def sha256(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(
        x.tobytes()
    ).hexdigest()


def load(path):
    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        return {
            "agent":
                data[
                    "agentview_image"
                ].copy(),

            "wrist":
                data[
                    "wrist_image"
                ].copy(),

            "eef":
                data[
                    "eef_position"
                ].astype(
                    np.float64
                ),

            "quat":
                data[
                    "eef_quaternion"
                ].astype(
                    np.float64
                ),

            "gripper":
                data[
                    "gripper_qpos"
                ].astype(
                    np.float64
                ),
        }


def compare_array(a, b):

    a64 = a.astype(
        np.float64
    )

    b64 = b.astype(
        np.float64
    )

    diff = (
        b64 - a64
    )

    return {
        "exact_equal":
            bool(
                np.array_equal(
                    a,
                    b
                )
            ),

        "mean_abs_difference":
            float(
                np.mean(
                    np.abs(
                        diff
                    )
                )
            ),

        "max_abs_difference":
            float(
                np.max(
                    np.abs(
                        diff
                    )
                )
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        diff ** 2
                    )
                )
            ),

        "fraction_elements_changed":
            float(
                np.mean(
                    a != b
                )
            ),
    }


sources = {
    "day8": load(DAY8),
    "day9": load(DAY9),
    "day10": load(DAY10),
}


print("=" * 78)
print("STATE-0 CROSS-SESSION REPRODUCIBILITY AUDIT")
print("=" * 78)


for name, data in sources.items():

    print(f"\n{name.upper()}")

    print(
        "Agent SHA256:",
        sha256(
            data["agent"]
        ),
    )

    print(
        "Wrist SHA256:",
        sha256(
            data["wrist"]
        ),
    )

    print(
        "EEF:",
        data["eef"].tolist(),
    )

    print(
        "Quaternion:",
        data["quat"].tolist(),
    )

    print(
        "Gripper:",
        data["gripper"].tolist(),
    )


pairs = [
    ("day8", "day9"),
    ("day8", "day10"),
    ("day9", "day10"),
]


report = {
    "sources": {},
    "comparisons": {},
}


for name, data in sources.items():

    report[
        "sources"
    ][name] = {
        "agent_sha256":
            sha256(
                data["agent"]
            ),

        "wrist_sha256":
            sha256(
                data["wrist"]
            ),

        "eef":
            data["eef"].tolist(),

        "quaternion":
            data["quat"].tolist(),

        "gripper":
            data["gripper"].tolist(),
    }


for left, right in pairs:

    print(
        "\n" + "-" * 78
    )

    print(
        f"{left.upper()} vs "
        f"{right.upper()}"
    )


    comparison = {
        "agent":
            compare_array(
                sources[left][
                    "agent"
                ],
                sources[right][
                    "agent"
                ],
            ),

        "wrist":
            compare_array(
                sources[left][
                    "wrist"
                ],
                sources[right][
                    "wrist"
                ],
            ),

        "eef_l2":
            float(
                np.linalg.norm(
                    sources[left][
                        "eef"
                    ]
                    -
                    sources[right][
                        "eef"
                    ]
                )
            ),

        "quat_l2":
            float(
                np.linalg.norm(
                    sources[left][
                        "quat"
                    ]
                    -
                    sources[right][
                        "quat"
                    ]
                )
            ),

        "gripper_l2":
            float(
                np.linalg.norm(
                    sources[left][
                        "gripper"
                    ]
                    -
                    sources[right][
                        "gripper"
                    ]
                )
            ),
    }


    report[
        "comparisons"
    ][
        f"{left}_vs_{right}"
    ] = comparison


    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )


with open(
    REPORT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


print(
    "\nReport saved:",
    REPORT,
)

print(
    "\nREPRODUCIBILITY AUDIT COMPLETE"
)
