"""Day 40 Block 4: stabilized simulator ARC controls.

Investigate object-position synchronization and repeat the
original approach criterion after fixed stabilization.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import sys
import json
import hashlib
import importlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

previous = importlib.import_module("17_validate_approach_arc")

require = previous.require
section = previous.section
git = previous.git

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SOURCE = ROOT / "outputs/day40/17_validate_approach_arc.json"
OUT = ROOT / "outputs/day40/18_stabilized_approach_arc.json"

SETTLE_STEPS = 20
POSITION_TOLERANCE = 1e-6


def main():

    section("DAY 40 BLOCK 4 — STABILIZED ARC CONTROLS")

    require(not OUT.exists(), "Evidence already exists")

    require(
        git("rev-parse", "--short", "HEAD") == "3dc4a82",
        "Unexpected starting commit"
    )

    old = json.loads(SOURCE.read_text())

    require(
        old["status"] == "APPROACH_ARC_CONTROL_EXPERIMENT_COMPLETED"
        and old["criterion_supported_by_all_controls"] is False,
        "Previous negative evidence missing"
    )

    target = old["target_object"]
    target_key = target + "_pos"

    state_ids = old["initial_state_ids"]
    horizon = old["execution_horizon"]
    epsilon = old["criterion_threshold_m"]
    motion_limit = old["target_motion_limit_m"]
    reset_tolerance = old["reset_tolerance"]
    amplitude = old["command_amplitude"]

    require(
        horizon == 3
        and epsilon == 0.001
        and motion_limit == 0.002
        and state_ids == [0, 1, 2],
        "Original protocol changed"
    )

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(old["task_id"])

    bddl = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder / task.bddl_file
    )

    require(
        hashlib.sha256(bddl.read_bytes()).hexdigest()
        == old["bddl_sha256"],
        "Task BDDL changed"
    )

    states = suite.get_task_init_states(old["task_id"])

    print("Target:", target)
    print("Stabilization steps:", SETTLE_STEPS)
    print("ARC horizon:", horizon)
    print("ARC threshold:", epsilon)
    print("Target motion limit:", motion_limit)

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=128,
        camera_widths=128
    )

    settling_steps = 0
    diagnostic_steps = 0

    try:

        def body_identity():

            underlying = env.env
            sim = underlying.sim

            mapping = getattr(underlying, "obj_body_id", {})

            if target in mapping:

                body_id = int(mapping[target])

            else:

                matches = []

                for i in range(sim.model.nbody):

                    name = sim.model.body_id2name(i)

                    if name in (target, target + "_main"):
                        matches.append(i)

                require(
                    len(matches) == 1,
                    "Target body identity could not be resolved uniquely"
                )

                body_id = matches[0]

            body_name = sim.model.body_id2name(body_id)

            require(
                body_name.startswith(target),
                "Unexpected target body identity"
            )

            return body_id, body_name

        def geometry(obs):

            sim = env.env.sim
            body_id, body_name = body_identity()

            eef = previous.position(obs, "robot0_eef_pos")
            observed = previous.position(obs, target_key)

            physical = np.asarray(
                sim.data.body_xpos[body_id],
                dtype=np.float64
            ).copy()

            require(
                physical.shape == (3,)
                and np.isfinite(physical).all(),
                "Invalid MuJoCo body position"
            )

            return {
                "eef": eef.tolist(),
                "observed_target": observed.tolist(),
                "physical_target": physical.tolist(),
                "body_name": body_name,
                "observation_body_discrepancy_m": float(
                    np.linalg.norm(observed - physical)
                ),
                "distance_m": float(
                    np.linalg.norm(eef - observed)
                ),
            }

        def snapshot(obs):

            sim = env.env.sim
            robot = env.env.robots[0]

            values = {
                "simulator_state": np.asarray(
                    sim.get_state().flatten(),
                    dtype=np.float64
                ).copy(),
                "actuator_control": np.asarray(
                    sim.data.ctrl, dtype=np.float64
                ).copy(),
                "eef_position": previous.position(
                    obs, "robot0_eef_pos"
                ),
                "target_position": previous.position(
                    obs, target_key
                ),
                "gripper_qpos": np.asarray(
                    obs["robot0_gripper_qpos"],
                    dtype=np.float64
                ).copy(),
                "gripper_current_action": np.asarray(
                    robot.gripper.current_action,
                    dtype=np.float64
                ).copy(),
            }

            for name in ("goal_pos", "goal_ori"):

                value = getattr(robot.controller, name, None)

                if value is not None:
                    values["controller_" + name] = np.asarray(
                        value, dtype=np.float64
                    ).copy()

            require(
                all(np.isfinite(v).all() for v in values.values()),
                "Nonfinite initial simulator snapshot"
            )

            return values

        def compare_snapshots(reference, actual):

            require(
                reference.keys() == actual.keys(),
                "Snapshot inventory mismatch"
            )

            return {
                key: float(
                    np.max(np.abs(reference[key] - actual[key]))
                ) if reference[key].size else 0.0
                for key in reference
            }

        def initialize(state_id):

            nonlocal settling_steps

            env.seed(old["seed"])
            env.reset()
            obs = env.set_init_state(states[state_id])

            before = geometry(obs)

            trajectory = [before]

            zero = np.zeros(7, dtype=np.float64)

            for step in range(SETTLE_STEPS):

                obs, reward, done, info = env.step(zero.copy())

                settling_steps += 1
                trajectory.append(geometry(obs))

                require(
                    not done,
                    "Episode terminated during stabilization"
                )

            after = trajectory[-1]

            print(
                "Initial observation/body discrepancy (mm):",
                1000 * before["observation_body_discrepancy_m"]
            )

            print(
                "First-step observation/body discrepancy (mm):",
                1000 * trajectory[1]["observation_body_discrepancy_m"]
            )

            print(
                "Post-settle observation/body discrepancy (mm):",
                1000 * after["observation_body_discrepancy_m"]
            )

            print(
                "Physical target motion during settling (mm):",
                1000 * np.linalg.norm(
                    np.asarray(after["physical_target"])
                    - np.asarray(before["physical_target"])
                )
            )

            return obs, trajectory

        section("1. EXECUTE STABILIZED MATCHED CONTROLS")

        results = {}

        for state_id in state_ids:

            print("\nINITIAL STATE:", state_id)

            records = {}
            reference = None
            direction = None

            for name in ("zero", "approach", "retreat"):

                print("\nCONTROL:", name)

                obs, stabilization = initialize(state_id)

                initial = geometry(obs)
                actual_snapshot = snapshot(obs)

                if reference is None:

                    reference = actual_snapshot

                    direction = (
                        np.asarray(initial["observed_target"])
                        - np.asarray(initial["eef"])
                    )

                    norm = float(np.linalg.norm(direction))

                    require(
                        norm > 0.05,
                        "Target too close for approach diagnostic"
                    )

                    direction /= norm

                reset_errors = compare_snapshots(
                    reference, actual_snapshot
                )

                matched = all(
                    value <= reset_tolerance
                    for value in reset_errors.values()
                )

                action = np.zeros(7, dtype=np.float64)

                if name == "approach":
                    action[:3] = amplitude * direction

                elif name == "retreat":
                    action[:3] = -amplitude * direction

                spec = env.env.action_spec

                if callable(spec):
                    spec = spec()

                low, high = map(np.asarray, spec)

                require(
                    np.all(action >= low)
                    and np.all(action <= high),
                    "Diagnostic action outside controller bounds"
                )

                trajectory = [initial]
                terminated = False

                for step in range(horizon):

                    obs, reward, done, info = env.step(
                        action.copy()
                    )

                    diagnostic_steps += 1
                    trajectory.append(geometry(obs))

                    if done:
                        terminated = True
                        break

                final = trajectory[-1]

                observed_motion = max(
                    float(np.linalg.norm(
                        np.asarray(r["observed_target"])
                        - np.asarray(initial["observed_target"])
                    ))
                    for r in trajectory
                )

                physical_motion = max(
                    float(np.linalg.norm(
                        np.asarray(r["physical_target"])
                        - np.asarray(initial["physical_target"])
                    ))
                    for r in trajectory
                )

                discrepancy = max(
                    r["observation_body_discrepancy_m"]
                    for r in trajectory
                )

                progress = (
                    initial["distance_m"] - final["distance_m"]
                )

                records[name] = {
                    "action": action.tolist(),
                    "stabilization_trajectory": stabilization,
                    "evaluation_trajectory": trajectory,
                    "raw_progress_m": progress,
                    "maximum_observed_target_motion_m":
                        observed_motion,
                    "maximum_physical_target_motion_m":
                        physical_motion,
                    "maximum_observation_body_discrepancy_m":
                        discrepancy,
                    "reset_errors": reset_errors,
                    "measured_reset_matched": matched,
                    "executed_steps": len(trajectory) - 1,
                    "terminated": terminated,
                }

                print("Measured reset matched:", matched)
                print("Reset discrepancies:", reset_errors)
                print("Raw progress (mm):", 1000 * progress)
                print("Observed target motion (mm):",
                      1000 * observed_motion)
                print("Physical target motion (mm):",
                      1000 * physical_motion)

            def valid(record):

                return (
                    record["measured_reset_matched"]
                    and not record["terminated"]
                    and record["executed_steps"] == horizon
                    and record["maximum_observed_target_motion_m"]
                        <= motion_limit
                    and record["maximum_physical_target_motion_m"]
                        <= motion_limit
                    and record["maximum_observation_body_discrepancy_m"]
                        <= POSITION_TOLERANCE
                )

            zero = records["zero"]

            for name, record in records.items():

                corrected = (
                    record["raw_progress_m"]
                    - zero["raw_progress_m"]
                )

                evaluable = valid(zero) and valid(record)

                consistency = (
                    int(corrected >= epsilon)
                    if evaluable else None
                )

                record["corrected_progress_m"] = corrected
                record["evaluable"] = evaluable
                record["approach_consistency"] = consistency

                print(
                    "CRITERION:", name,
                    "| Corrected progress (mm):",
                    f"{1000 * corrected:+.6f}",
                    "| Evaluable:", evaluable,
                    "| Consistency:", consistency
                )

            results[str(state_id)] = records

        section("2. SUMMARIZE ARC CONTROL RESULTS")

        summary = {}

        for name in ("approach", "retreat", "zero"):

            rows = [
                records[name] for records in results.values()
            ]

            valid_rows = [
                r for r in rows if r["evaluable"]
            ]

            consistent = sum(
                r["approach_consistency"] == 1
                for r in valid_rows
            )

            summary[name] = {
                "total_cases": len(rows),
                "evaluable_cases": len(valid_rows),
                "unevaluable_cases": len(rows) - len(valid_rows),
                "consistent_cases": consistent,
                "consistency_rate_percent": (
                    100.0 * consistent / len(valid_rows)
                    if valid_rows else None
                ),
                "maximum_physical_target_motion_m": max(
                    r["maximum_physical_target_motion_m"]
                    for r in rows
                ),
            }

            print(name.upper(), "|", summary[name])

        supported = (
            all(
                summary[name]["evaluable_cases"] == len(state_ids)
                for name in summary
            )
            and summary["approach"]["consistent_cases"] == len(state_ids)
            and summary["retreat"]["consistent_cases"] == 0
            and summary["zero"]["consistent_cases"] == 0
        )

        valid_count = sum(
            r["evaluable_cases"] for r in summary.values()
        )

        print("\nPrevious evaluable cases: 0 / 9")
        print("Current evaluable cases:", valid_count, "/ 9")
        print("Criterion supported by controls:", supported)
        print("Stabilization steps:", settling_steps)
        print("Diagnostic steps:", diagnostic_steps)

        section("3. PRESERVE STABILIZED ARC EVIDENCE")

        report = {
            "day": 40,
            "block": 4,
            "starting_commit": git("rev-parse", "HEAD"),
            "status": "STABILIZED_ARC_CONTROLS_COMPLETED",
            "previous_evidence_sha256": hashlib.sha256(
                SOURCE.read_bytes()
            ).hexdigest(),
            "target_object": target,
            "task_id": old["task_id"],
            "initial_state_ids": state_ids,
            "stabilization_steps_per_control": SETTLE_STEPS,
            "observation_body_tolerance_m": POSITION_TOLERANCE,
            "execution_horizon": horizon,
            "criterion_threshold_m": epsilon,
            "target_motion_limit_m": motion_limit,
            "reset_tolerance": reset_tolerance,
            "command_amplitude": amplitude,
            "results": results,
            "control_summary": summary,
            "criterion_supported_by_all_controls": supported,
            "evaluable_control_cases": valid_count,
            "stabilization_steps": settling_steps,
            "diagnostic_steps": diagnostic_steps,
            "full_reset_equivalence_verified": False,
            "historical_demo_state_restored": False,
            "model_arc_evaluated": False,
            "cpsr_evaluated": False,
            "learned_policy_actions_executed": 0,
            "additional_optimizer_steps": 0,
            "training_readiness": False,
            "limitations": [
                "Exploratory fixed stabilization period",
                "One task and three benchmark states",
                "Object-center approach criterion only",
                "Privileged simulator geometry used by controls",
                "Measured reset matching is not full equivalence",
                "No learned-policy evaluation",
            ],
        }

        with OUT.open("x", encoding="utf-8") as f:

            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")

        print("PASS: stabilized ARC evidence saved")
        print("Output:", OUT.relative_to(ROOT))

    finally:

        env.close()
        print("PASS: simulator closed")

    print("\nFINAL EXPERIMENT STATUS: PASS")
    print("Criterion supported by controls:", supported)
    print("Model ARC evaluated: NO")
    print("CPSR evaluated: NO")


if __name__ == "__main__":
    main()
