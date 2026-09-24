"""
Day 9: Inspect the actual nested LIBERO / robosuite action interface.

Purpose:
- Trace the wrapper hierarchy.
- Locate the real action specification.
- Inspect action-space bounds without executing an action.
- Inspect each available step() implementation.

No learned action is executed.
"""

import inspect
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "egl")


HOME = Path.home()
PROJECT = HOME / "msc_thesis/project"
OPENVLA = HOME / "msc_thesis/third_party/openvla"
OUTPUT = PROJECT / "outputs/day09"

OUTPUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OPENVLA))


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
)


DAY8_REPORT = (
    PROJECT
    / "outputs/day08"
    / "first_smolvla_inference_report.json"
)

REPORT_PATH = (
    OUTPUT
    / "nested_action_interface_audit.json"
)


print("=" * 78)
print("DAY 9: NESTED LIBERO ACTION-INTERFACE AUDIT")
print("=" * 78)


with open(
    DAY8_REPORT,
    "r",
    encoding="utf-8",
) as f:
    previous = json.load(f)


learned_action = np.asarray(
    previous["predicted_action"],
    dtype=np.float32,
)

assert learned_action.shape == (7,)
assert np.all(np.isfinite(learned_action))


print("\nDay-8 learned action:")
print(learned_action.tolist())


suite = benchmark.get_benchmark_dict()[
    "libero_spatial"
]()

task = suite.get_task(0)

env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=256,
)


def class_name(obj):
    return (
        f"{type(obj).__module__}."
        f"{type(obj).__name__}"
    )


def safe_get_action_spec(obj):
    if not hasattr(obj, "action_spec"):
        return None

    value = getattr(obj, "action_spec")

    if callable(value):
        value = value()

    return value


def safe_get_action_space(obj):
    if not hasattr(obj, "action_space"):
        return None

    return getattr(obj, "action_space")


try:

    # --------------------------------------------------
    # Discover wrapper hierarchy
    # --------------------------------------------------

    objects = []

    queue = [
        ("env", env)
    ]

    visited = set()


    while queue:

        label, obj = queue.pop(0)

        if obj is None:
            continue

        object_id = id(obj)

        if object_id in visited:
            continue

        visited.add(object_id)

        objects.append(
            (label, obj)
        )

        # Common wrapper attributes.
        for attr in [
            "env",
            "_env",
            "wrapped_env",
            "unwrapped",
        ]:

            try:
                child = getattr(
                    obj,
                    attr,
                    None,
                )
            except Exception:
                child = None

            if (
                child is not None
                and child is not obj
            ):
                queue.append(
                    (
                        f"{label}.{attr}",
                        child,
                    )
                )


    print("\nDiscovered environment objects:")

    for label, obj in objects:

        print(
            f"{label}: {class_name(obj)}"
        )


    # --------------------------------------------------
    # Inspect relevant attributes
    # --------------------------------------------------

    object_reports = []

    discovered_bounds = None
    discovered_source = None


    for label, obj in objects:

        print("\n" + "-" * 78)

        print(
            f"OBJECT: {label}"
        )

        print(
            f"CLASS: {class_name(obj)}"
        )

        entry = {
            "label":
                label,

            "class":
                class_name(obj),
        }


        # ----------------------------------------------
        # action_dim
        # ----------------------------------------------

        action_dim = getattr(
            obj,
            "action_dim",
            None,
        )

        entry["action_dim"] = (
            int(action_dim)
            if isinstance(
                action_dim,
                (int, np.integer),
            )
            else repr(action_dim)
        )

        print(
            "action_dim:",
            action_dim,
        )


        # ----------------------------------------------
        # action_spec
        # ----------------------------------------------

        try:

            action_spec = (
                safe_get_action_spec(obj)
            )

            print(
                "action_spec:",
                repr(action_spec),
            )

            if (
                action_spec is not None
                and isinstance(
                    action_spec,
                    (tuple, list),
                )
                and len(action_spec) == 2
            ):

                low = np.asarray(
                    action_spec[0],
                    dtype=np.float32,
                )

                high = np.asarray(
                    action_spec[1],
                    dtype=np.float32,
                )

                entry[
                    "action_spec_low"
                ] = low.tolist()

                entry[
                    "action_spec_high"
                ] = high.tolist()

                print(
                    "action_spec low:",
                    low.tolist(),
                )

                print(
                    "action_spec high:",
                    high.tolist(),
                )

                if (
                    low.shape
                    == learned_action.shape
                    and high.shape
                    == learned_action.shape
                ):

                    discovered_bounds = (
                        low,
                        high,
                    )

                    discovered_source = (
                        f"{label}.action_spec"
                    )

        except Exception as exc:

            entry[
                "action_spec_error"
            ] = repr(exc)

            print(
                "action_spec error:",
                repr(exc),
            )


        # ----------------------------------------------
        # action_space
        # ----------------------------------------------

        try:

            action_space = (
                safe_get_action_space(obj)
            )

            print(
                "action_space:",
                repr(action_space),
            )

            if action_space is not None:

                low = getattr(
                    action_space,
                    "low",
                    None,
                )

                high = getattr(
                    action_space,
                    "high",
                    None,
                )

                if (
                    low is not None
                    and high is not None
                ):

                    low = np.asarray(
                        low,
                        dtype=np.float32,
                    )

                    high = np.asarray(
                        high,
                        dtype=np.float32,
                    )

                    entry[
                        "action_space_low"
                    ] = low.tolist()

                    entry[
                        "action_space_high"
                    ] = high.tolist()

                    print(
                        "action_space low:",
                        low.tolist(),
                    )

                    print(
                        "action_space high:",
                        high.tolist(),
                    )

                    if (
                        low.shape
                        == learned_action.shape
                        and high.shape
                        == learned_action.shape
                    ):

                        discovered_bounds = (
                            low,
                            high,
                        )

                        discovered_source = (
                            f"{label}.action_space"
                        )

        except Exception as exc:

            entry[
                "action_space_error"
            ] = repr(exc)

            print(
                "action_space error:",
                repr(exc),
            )


        # ----------------------------------------------
        # step source
        # ----------------------------------------------

        try:

            source_file = (
                inspect.getsourcefile(
                    type(obj).step
                )
            )

            entry[
                "step_source_file"
            ] = source_file

            print(
                "step source file:",
                source_file,
            )

            source = inspect.getsource(
                type(obj).step
            )

            print(
                "\nstep() implementation:"
            )

            for line in (
                source
                .splitlines()[:80]
            ):
                print(line)

        except Exception as exc:

            entry[
                "step_source_error"
            ] = repr(exc)

            print(
                "step source unavailable:",
                repr(exc),
            )


        object_reports.append(
            entry
        )


    # --------------------------------------------------
    # Require actual bounds before continuing
    # --------------------------------------------------

    print("\n" + "=" * 78)
    print("BOUND DISCOVERY")
    print("=" * 78)


    if discovered_bounds is None:

        print(
            "No 7-D action bounds were discovered."
        )

        print(
            "\nAction-related attributes on "
            "the discovered objects:"
        )

        for label, obj in objects:

            names = sorted(
                name
                for name in dir(obj)
                if "action" in name.lower()
                or "control" in name.lower()
            )

            print(
                f"\n{label}:"
            )

            for name in names:
                print(" ", name)

        raise RuntimeError(
            "Could not locate the real 7-D action bounds."
        )


    low, high = discovered_bounds


    print(
        "Bounds discovered from:",
        discovered_source,
    )

    print(
        "Lower bounds:",
        low.tolist(),
    )

    print(
        "Upper bounds:",
        high.tolist(),
    )


    below = np.flatnonzero(
        learned_action < low
    ).tolist()

    above = np.flatnonzero(
        learned_action > high
    ).tolist()

    outside = sorted(
        set(
            below + above
        )
    )


    candidate = np.clip(
        learned_action,
        low,
        high,
    )


    difference = (
        candidate - learned_action
    )


    print(
        "\nOut-of-bound indices:",
        outside,
    )

    print(
        "\nCandidate bounded action:",
        candidate.tolist(),
    )

    print(
        "\nBounding difference:",
        difference.tolist(),
    )


    report = {
        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "instruction":
            instruction,

        "environment_objects":
            object_reports,

        "bounds_source":
            discovered_source,

        "action_low":
            low.tolist(),

        "action_high":
            high.tolist(),

        "learned_action":
            learned_action.tolist(),

        "below_bound_indices":
            below,

        "above_bound_indices":
            above,

        "out_of_bound_indices":
            outside,

        "candidate_bounded_action":
            candidate.tolist(),

        "bounding_difference":
            difference.tolist(),

        "learned_action_executed":
            False,
    }


    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )


    print(
        "\nReport saved:"
    )

    print(REPORT_PATH)


    print("\n" + "=" * 78)

    print(
        "NESTED ACTION-INTERFACE AUDIT PASSED"
    )

    print(
        "No learned action executed."
    )

    print("=" * 78)


finally:

    env.close()
