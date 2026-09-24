"""
Day 9: Verify the actual LIBERO action interface.

Objectives:
1. Inspect the action space exposed by the installed simulator.
2. Compare the genuine Day-8 SmolVLA prediction with those bounds.
3. Inspect the simulator wrapper responsible for env.step().
4. Calculate a bounded candidate action without executing it.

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

OPENVLA = (
    HOME / "msc_thesis/third_party/openvla"
)

OUTPUT = PROJECT / "outputs/day09"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OPENVLA))


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


INFERENCE_REPORT = (
    PROJECT
    / "outputs/day08"
    / "first_smolvla_inference_report.json"
)


OUTPUT_REPORT = (
    OUTPUT
    / "libero_action_space_audit.json"
)


print("=" * 75)
print("DAY 9: LIBERO ACTION-SPACE AUDIT")
print("=" * 75)


# ---------------------------------------------------
# Load genuine Day-8 learned action
# ---------------------------------------------------

with open(
    INFERENCE_REPORT,
    "r",
    encoding="utf-8",
) as f:

    previous = json.load(f)


assert previous["inference_executed"] is True


learned_action = np.asarray(
    previous["predicted_action"],
    dtype=np.float32,
)


assert learned_action.shape == (7,)
assert np.all(np.isfinite(learned_action))


print("\nDay-8 genuine learned action:")

print(learned_action.tolist())


# ---------------------------------------------------
# Construct the same LIBERO environment
# ---------------------------------------------------

suite = benchmark.get_benchmark_dict()[
    "libero_spatial"
]()


task = suite.get_task(0)


env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=256,
)


try:

    print("\nEnvironment class:")

    print(
        f"{type(env).__module__}."
        f"{type(env).__name__}"
    )


    print("\nEnvironment MRO:")

    for cls in type(env).__mro__:

        print(
            f"- {cls.__module__}."
            f"{cls.__name__}"
        )


    # ------------------------------------------------
    # Action dimension
    # ------------------------------------------------

    action_dim = getattr(
        env,
        "action_dim",
        None,
    )


    print(
        "\nDeclared action_dim:",
        action_dim
    )


    # ------------------------------------------------
    # Action specification
    # ------------------------------------------------

    action_spec = getattr(
        env,
        "action_spec",
        None,
    )


    if callable(action_spec):

        action_spec = action_spec()


    if action_spec is None:

        raise RuntimeError(
            "Environment does not expose action_spec."
        )


    if (
        not isinstance(action_spec, (tuple, list))
        or len(action_spec) != 2
    ):

        raise RuntimeError(
            "Unexpected action_spec representation: "
            f"{repr(action_spec)}"
        )


    action_low = np.asarray(
        action_spec[0],
        dtype=np.float32,
    )


    action_high = np.asarray(
        action_spec[1],
        dtype=np.float32,
    )


    print("\nAction lower bounds:")

    print(action_low.tolist())


    print("\nAction upper bounds:")

    print(action_high.tolist())


    print(
        "\nAction bound shapes:",
        action_low.shape,
        action_high.shape,
    )


    if action_dim is not None:

        assert learned_action.size == int(
            action_dim
        )


    assert action_low.shape == learned_action.shape

    assert action_high.shape == learned_action.shape


    # ------------------------------------------------
    # Check the learned action
    # ------------------------------------------------

    below = np.flatnonzero(
        learned_action < action_low
    ).tolist()


    above = np.flatnonzero(
        learned_action > action_high
    ).tolist()


    outside = sorted(
        set(below + above)
    )


    print(
        "\nLearned-action components "
        "outside simulator bounds:"
    )

    print(outside)


    bounded_action = np.clip(
        learned_action,
        action_low,
        action_high,
    )


    bounding_difference = (
        bounded_action - learned_action
    )


    print("\nBounded candidate action:")

    print(
        bounded_action.tolist()
    )


    print(
        "\nBounding difference:"
    )

    print(
        bounding_difference.tolist()
    )


    # ------------------------------------------------
    # Inspect official dummy action
    # ------------------------------------------------

    dummy_action = np.asarray(
        get_libero_dummy_action(
            "openvla"
        ),
        dtype=np.float32,
    )


    print("\nOfficial OpenVLA dummy action:")

    print(dummy_action.tolist())


    print(
        "\nDummy action within bounds:",
        bool(
            np.all(
                dummy_action >= action_low
            )
            and
            np.all(
                dummy_action <= action_high
            )
        ),
    )


    # ------------------------------------------------
    # Inspect step implementation
    # ------------------------------------------------

    print("\nEnvironment step implementation:")


    try:

        step_source_file = (
            inspect.getsourcefile(
                type(env).step
            )
        )

    except Exception:

        step_source_file = None


    print(
        "Source file:",
        step_source_file
    )


    try:

        step_source = inspect.getsource(
            type(env).step
        )

        print(
            "\nFirst 100 lines:"
        )

        for line in (
            step_source
            .splitlines()[:100]
        ):

            print(line)

    except Exception as exc:

        step_source = None

        print(
            "Source inspection unavailable:",
            repr(exc)
        )


    # ------------------------------------------------
    # Save audit
    # ------------------------------------------------

    report = {
        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "task_suite":
            "libero_spatial",

        "task_id":
            0,

        "instruction":
            instruction,

        "environment_class":
            (
                f"{type(env).__module__}."
                f"{type(env).__name__}"
            ),

        "action_dim":
            (
                int(action_dim)
                if action_dim is not None
                else None
            ),

        "action_low":
            action_low.tolist(),

        "action_high":
            action_high.tolist(),

        "learned_action":
            learned_action.tolist(),

        "below_bound_indices":
            below,

        "above_bound_indices":
            above,

        "out_of_bound_indices":
            outside,

        "candidate_bounded_action":
            bounded_action.tolist(),

        "bounding_difference":
            bounding_difference.tolist(),

        "dummy_action":
            dummy_action.tolist(),

        "step_source_file":
            step_source_file,

        "learned_action_executed":
            False,

        "simulator_state_changed":
            False,
    }


    with open(
        OUTPUT_REPORT,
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

    print(OUTPUT_REPORT)


    print("\n" + "=" * 75)

    print("ACTION-SPACE AUDIT COMPLETE")

    print("No learned action executed.")

    print("=" * 75)


finally:

    env.close()
