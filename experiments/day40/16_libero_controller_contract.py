"""Day 40 Block 4: fresh LIBERO controller characterization.

Inspect the installed controller and execute bounded diagnostic
commands in simulation. No learned policy actions are executed.
No historical demonstration-state restoration is claimed.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import sys
import json
import inspect
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LIBERO_ROOT = (
    Path.home() / "msc_thesis/third_party/LIBERO"
)

sys.path.insert(0, str(LIBERO_ROOT))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

OUT = ROOT / (
    "outputs/day40/16_libero_controller_contract.json"
)

TASK_ID = 0
INIT_STATE_ID = 0
SEED = 0
PROBE_STEPS = 3


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def section(title):

    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def json_value(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)):
        return value

    if value is None:
        return None

    if isinstance(value, (tuple, list)):
        return [json_value(x) for x in value]

    return str(value)


def observation_state(obs):

    required = {
        "robot0_eef_pos",
        "robot0_gripper_qpos",
    }

    require(
        required.issubset(obs),
        "Required robot observation keys missing"
    )

    eef = np.asarray(
        obs["robot0_eef_pos"],
        dtype=np.float64
    ).copy()

    gripper = np.asarray(
        obs["robot0_gripper_qpos"],
        dtype=np.float64
    ).copy()

    require(
        eef.shape == (3,)
        and gripper.size > 0
        and np.isfinite(eef).all()
        and np.isfinite(gripper).all(),
        "Invalid simulator robot state"
    )

    return eef, gripper


def main():

    section("DAY 40 BLOCK 4 — LIBERO CONTROLLER CONTRACT")

    require(
        not OUT.exists(),
        "Evidence already exists"
    )

    require(
        git("rev-parse", "--short", "HEAD")
        == "dedf9e9",
        "Unexpected starting checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    section("1. RECOVER INSTALLED LIBERO ENVIRONMENT")

    print("MUJOCO_GL:", os.environ.get("MUJOCO_GL"))

    print(
        "Environment source:",
        inspect.getfile(OffScreenRenderEnv)
    )

    suites = benchmark.get_benchmark_dict()

    require(
        "libero_spatial" in suites,
        "LIBERO-Spatial benchmark unavailable"
    )

    suite = suites["libero_spatial"]()

    task = suite.get_task(TASK_ID)

    bddl = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )

    require(
        bddl.is_file(),
        "Task BDDL file missing"
    )

    init_states = suite.get_task_init_states(
        TASK_ID
    )

    require(
        len(init_states) > INIT_STATE_ID,
        "Requested initial state unavailable"
    )

    print("Task ID:", TASK_ID)
    print("Task:", task.name)
    print("Instruction:", task.language)
    print("BDDL:", bddl)
    print("Initial state ID:", INIT_STATE_ID)

    print("PASS: benchmark and task recovered")

    section("2. CREATE FRESH OFFSCREEN SIMULATOR")

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=128,
        camera_widths=128,
    )

    try:

        def reset_environment():

            env.seed(SEED)

            env.reset()

            obs = env.set_init_state(
                init_states[INIT_STATE_ID]
            )

            require(
                isinstance(obs, dict),
                "Unexpected initial observation type"
            )

            observation_state(obs)

            return obs

        initial_obs = reset_environment()

        print("Observation keys:")
        print(sorted(initial_obs))

        print("PASS: fresh simulator initialization")

        section("3. INSPECT ACTUAL ACTION BOUNDS")

        underlying = env.env

        spec = underlying.action_spec

        if callable(spec):
            spec = spec()

        low, high = [
            np.asarray(x, dtype=np.float64)
            for x in spec
        ]

        require(
            low.shape == high.shape == (7,),
            "Unexpected simulator action dimensions"
        )

        require(
            np.isfinite(low).all()
            and np.isfinite(high).all()
            and np.all(low < high),
            "Invalid simulator action bounds"
        )

        require(
            np.all(low <= 0)
            and np.all(high >= 0),
            "Zero diagnostic action not permitted"
        )

        print("Action dimension:", len(low))
        print("Lower bounds:", low.tolist())
        print("Upper bounds:", high.tolist())

        print("PASS: actual simulator action specification")

        section("4. INSPECT ROBOT CONTROLLER")

        require(
            len(underlying.robots) == 1,
            "Unexpected robot inventory"
        )

        robot = underlying.robots[0]

        controller = robot.controller
        gripper = robot.gripper

        controller_details = {}

        for name in (
            "name",
            "control_dim",
            "control_delta",
            "input_min",
            "input_max",
            "output_min",
            "output_max",
            "position_limits",
            "orientation_limits",
            "impedance_mode",
            "use_ori",
        ):

            if hasattr(controller, name):

                value = json_value(
                    getattr(controller, name)
                )

                controller_details[name] = value

                print(name + ":", value)

        print(
            "Controller class:",
            type(controller).__name__
        )

        print(
            "Controller source:",
            inspect.getfile(type(controller))
        )

        print(
            "Gripper class:",
            type(gripper).__name__
        )

        gripper_source = inspect.getsource(
            type(gripper).format_action
        )

        print("\nGripper action transformation:")
        print(gripper_source)

        scale_source = None

        if hasattr(controller, "scale_action"):

            scale_source = inspect.getsource(
                controller.scale_action
            )

            print("\nController action scaling:")
            print(scale_source)

        section("5. EXECUTE BOUNDED SIMULATOR PROBES")

        zero = np.zeros(7, dtype=np.float64)

        positive_x = zero.copy()
        negative_x = zero.copy()

        positive_x[0] = min(0.25, high[0])
        negative_x[0] = max(-0.25, low[0])

        positive_gripper = zero.copy()
        negative_gripper = zero.copy()

        positive_gripper[-1] = min(1.0, high[-1])
        negative_gripper[-1] = max(-1.0, low[-1])

        probes = {
            "zero": zero,
            "positive_x": positive_x,
            "negative_x": negative_x,
            "positive_gripper": positive_gripper,
            "negative_gripper": negative_gripper,
        }

        results = {}

        reference_eef = None
        reference_gripper = None

        total_steps = 0

        for name, action in probes.items():

            obs = reset_environment()

            before_eef, before_gripper = (
                observation_state(obs)
            )

            if reference_eef is None:

                reference_eef = before_eef.copy()

                reference_gripper = before_gripper.copy()

            reset_eef_error = float(
                np.max(
                    np.abs(
                        before_eef - reference_eef
                    )
                )
            )

            reset_gripper_error = float(
                np.max(
                    np.abs(
                        before_gripper
                        - reference_gripper
                    )
                )
            )

            require(
                np.all(action >= low)
                and np.all(action <= high),
                "Probe action outside controller bounds"
            )

            trajectory = []

            print("\nPROBE:", name)
            print("Command:", action.tolist())

            for step in range(PROBE_STEPS):

                obs, reward, done, info = env.step(
                    action.copy()
                )

                after_eef, after_gripper = (
                    observation_state(obs)
                )

                total_steps += 1

                trajectory.append({
                    "step": step + 1,
                    "eef_position": after_eef.tolist(),
                    "gripper_qpos":
                        after_gripper.tolist(),
                    "reward": float(reward),
                    "done": bool(done),
                })

                if done:
                    break

            eef_delta = after_eef - before_eef

            gripper_delta = (
                after_gripper - before_gripper
            )

            results[name] = {
                "action": action.tolist(),
                "executed_steps": len(trajectory),
                "initial_eef_position":
                    before_eef.tolist(),
                "initial_gripper_qpos":
                    before_gripper.tolist(),
                "final_eef_position":
                    after_eef.tolist(),
                "final_gripper_qpos":
                    after_gripper.tolist(),
                "eef_displacement_vector":
                    eef_delta.tolist(),
                "eef_displacement_l2": float(
                    np.linalg.norm(eef_delta)
                ),
                "gripper_joint_change":
                    gripper_delta.tolist(),
                "reset_eef_max_error":
                    reset_eef_error,
                "reset_gripper_max_error":
                    reset_gripper_error,
                "trajectory": trajectory,
            }

            print("Initial EEF:", before_eef.tolist())
            print("Final EEF:", after_eef.tolist())
            print("EEF change:", eef_delta.tolist())

            print(
                "EEF displacement L2:",
                float(np.linalg.norm(eef_delta))
            )

            print(
                "Gripper joint change:",
                gripper_delta.tolist()
            )

            print(
                "Reset EEF max error:",
                reset_eef_error
            )

            print(
                "Reset gripper max error:",
                reset_gripper_error
            )

            print("Executed steps:", len(trajectory))

        section("6. SUMMARIZE OBSERVED CONTROLLER RESPONSE")

        zero_delta = np.asarray(
            results["zero"]["eef_displacement_vector"]
        )

        pos_delta = np.asarray(
            results["positive_x"][
                "eef_displacement_vector"
            ]
        )

        neg_delta = np.asarray(
            results["negative_x"][
                "eef_displacement_vector"
            ]
        )

        corrected_positive = pos_delta - zero_delta

        corrected_negative = neg_delta - zero_delta

        max_reset_eef_error = max(
            r["reset_eef_max_error"]
            for r in results.values()
        )

        max_reset_gripper_error = max(
            r["reset_gripper_max_error"]
            for r in results.values()
        )

        print(
            "Zero-reference EEF change:",
            zero_delta.tolist()
        )

        print(
            "Positive X minus zero response:",
            corrected_positive.tolist()
        )

        print(
            "Negative X minus zero response:",
            corrected_negative.tolist()
        )

        print(
            "Positive gripper response:",
            results["positive_gripper"][
                "gripper_joint_change"
            ]
        )

        print(
            "Negative gripper response:",
            results["negative_gripper"][
                "gripper_joint_change"
            ]
        )

        print(
            "Maximum reset EEF discrepancy:",
            max_reset_eef_error
        )

        print(
            "Maximum reset gripper discrepancy:",
            max_reset_gripper_error
        )

        print("Diagnostic simulator steps:", total_steps)

        section("7. SAVE CONTROLLER CHARACTERIZATION")

        report = {
            "day": 40,
            "block": 4,
            "starting_commit": git("rev-parse", "HEAD"),
            "status":
                "LIBERO_CONTROLLER_PROBES_COMPLETED",
            "benchmark": "libero_spatial",
            "task_id": TASK_ID,
            "task_name": task.name,
            "instruction": task.language,
            "initial_state_id": INIT_STATE_ID,
            "seed": SEED,
            "bddl_path": str(bddl),
            "renderer": os.environ.get("MUJOCO_GL"),
            "controller_class":
                type(controller).__name__,
            "controller_details": controller_details,
            "controller_scale_action_source":
                scale_source,
            "gripper_class": type(gripper).__name__,
            "gripper_format_action_source":
                gripper_source,
            "action_dimension": 7,
            "action_low": low.tolist(),
            "action_high": high.tolist(),
            "action_spec_verified": True,
            "probe_results": results,
            "maximum_reset_eef_error":
                max_reset_eef_error,
            "maximum_reset_gripper_error":
                max_reset_gripper_error,
            "positive_x_minus_zero_response":
                corrected_positive.tolist(),
            "negative_x_minus_zero_response":
                corrected_negative.tolist(),
            "diagnostic_simulator_steps":
                total_steps,
            "historical_demo_state_restored": False,
            "full_simulator_reset_equivalence_verified":
                False,
            "controller_semantics_reviewed": False,
            "learned_policy_actions_executed": 0,
            "additional_optimizer_steps": 0,
            "arc_evaluated": False,
            "cpsr_evaluated": False,
            "runtime_inference_authorized": False,
            "general_training_authorized": False,
            "training_readiness": False,
        }

        with OUT.open("x", encoding="utf-8") as f:

            json.dump(
                report,
                f,
                indent=2,
                allow_nan=False
            )

            f.write("\n")

        print("PASS: controller evidence saved")
        print("Output:", OUT.relative_to(ROOT))

    finally:

        env.close()

        print("PASS: simulator closed")

    print("\nFINAL EXPERIMENT STATUS: PASS")
    print("Learned policy actions executed: ZERO")
    print("Additional optimizer steps: ZERO")
    print("ARC evaluated: NO")
    print("CPSR evaluated: NO")


if __name__ == "__main__":
    main()
