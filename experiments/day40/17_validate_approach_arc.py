"""Day 40 Block 4: geometric approach-consistency criterion.

Validate an exploratory ARC criterion using independent
positive, negative and zero-command simulator controls.
No learned-policy evaluation or historical-state restoration.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import sys
import json
import re
import hashlib
import subprocess
from importlib.metadata import version

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(Path.home() / "msc_thesis/third_party/LIBERO")
)

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

OUT = ROOT / "outputs/day40/17_validate_approach_arc.json"
SOURCE = ROOT / "outputs/day40/16_libero_controller_contract.json"

TASK_ID = 0
STATE_IDS = (0, 1, 2)
SEED = 0
HORIZON = 3
AMPLITUDE = 0.25
EPSILON = 0.001
TARGET_MOTION_LIMIT = 0.002
RESET_TOLERANCE = 1e-8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def position(obs, key):
    value = np.asarray(obs[key], dtype=np.float64).copy()

    require(
        value.shape == (3,) and np.isfinite(value).all(),
        "Invalid position: " + key
    )

    return value


def main():

    section("DAY 40 BLOCK 4 — APPROACH ARC VALIDATION")

    require(not OUT.exists(), "Evidence already exists")

    require(
        git("rev-parse", "--short", "HEAD") == "972bd14",
        "Unexpected starting commit"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    section("1. RECOVER VERIFIED CONTROLLER CONTRACT")

    source = SOURCE.read_bytes()
    contract = json.loads(source)

    require(
        contract["status"] == "LIBERO_CONTROLLER_PROBES_COMPLETED"
        and contract["diagnostic_simulator_steps"] == 15,
        "Controller characterization missing"
    )

    low = np.asarray(contract["action_low"], dtype=np.float64)
    high = np.asarray(contract["action_high"], dtype=np.float64)

    print("PASS: previous controller evidence recovered")

    section("2. IDENTIFY TARGET FROM INDEPENDENT BDDL GOAL")

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(TASK_ID)

    bddl = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder / task.bddl_file
    )

    text = bddl.read_text()

    goal_parts = re.split(
        r"\(\s*:goal\b", text,
        maxsplit=1, flags=re.IGNORECASE
    )

    require(len(goal_parts) == 2, "BDDL goal section missing")

    goal = goal_parts[1]

    matches = re.findall(
        r"\(\s*on\s+([^\s()]+)\s+([^\s()]+)\s*\)",
        goal,
        flags=re.IGNORECASE
    )

    require(
        len(matches) == 1,
        "Expected exactly one On goal predicate; found: "
        + str(matches)
    )

    target, destination = matches[0]

    require(
        "black_bowl" in target.lower()
        and "plate" in destination.lower(),
        "Unexpected target or destination"
    )

    target_key = target + "_pos"

    print("Instruction:", task.language)
    print("Target object:", target)
    print("Destination:", destination)
    print("Target observation key:", target_key)
    print("PASS: target independently identified from BDDL")

    init_states = suite.get_task_init_states(TASK_ID)

    require(
        len(init_states) > max(STATE_IDS),
        "Required initial states unavailable"
    )

    section("3. PREDEFINE GEOMETRIC CONSISTENCY CRITERION")

    print("Criterion: approach_object")
    print("Minimum corrected progress:", EPSILON, "m")
    print("Maximum permitted target motion:", TARGET_MOTION_LIMIT, "m")
    print("Execution horizon:", HORIZON)
    print("Initial state IDs:", STATE_IDS)

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=128,
        camera_widths=128
    )

    try:

        actual_spec = env.env.action_spec

        if callable(actual_spec):
            actual_spec = actual_spec()

        actual_low, actual_high = [
            np.asarray(x, dtype=np.float64)
            for x in actual_spec
        ]

        require(
            np.array_equal(actual_low, low)
            and np.array_equal(actual_high, high),
            "Controller action bounds changed"
        )

        require(
            env.env.robots[0].controller.name == "OSC_POSE",
            "Unexpected controller"
        )


        def reset_state(state_id):

            env.seed(SEED)
            env.reset()

            obs = env.set_init_state(init_states[state_id])

            require(
                target_key in obs,
                "Target object observation unavailable"
            )

            return obs

        def snapshot(obs):

            # Recover the current simulator after every reset.
            sim = env.env.sim

            require(
                hasattr(sim, 'data'),
                'Current simulator has no active data binding'
            )

            state = np.asarray(
                sim.get_state().flatten(),
                dtype=np.float64
            ).copy()

            snapshot_values = {
                "simulator_state": state,
                "actuator_control": np.asarray(
                    sim.data.ctrl, dtype=np.float64
                ).copy(),
                "eef_position": position(
                    obs, "robot0_eef_pos"
                ),
                "target_position": position(
                    obs, target_key
                ),
                "gripper_qpos": np.asarray(
                    obs["robot0_gripper_qpos"],
                    dtype=np.float64
                ).copy(),
            }

            gripper = env.env.robots[0].gripper

            if hasattr(gripper, "current_action"):

                snapshot_values["gripper_current_action"] = (
                    np.asarray(
                        gripper.current_action,
                        dtype=np.float64
                    ).copy()
                )

            require(
                all(
                    np.isfinite(v).all()
                    for v in snapshot_values.values()
                ),
                "Nonfinite initial state"
            )

            return snapshot_values

        def compare_snapshots(reference, current):

            require(
                reference.keys() == current.keys(),
                "Snapshot inventory mismatch"
            )

            return {
                key: float(
                    np.max(np.abs(reference[key] - current[key]))
                ) if reference[key].size else 0.0
                for key in reference
            }

        def run_probe(state_id, name, action, reference):

            obs = reset_state(state_id)
            initial = snapshot(obs)

            errors = compare_snapshots(reference, initial)

            matched = all(
                value <= RESET_TOLERANCE
                for value in errors.values()
            )

            require(
                action.shape == (7,)
                and np.all(action >= low)
                and np.all(action <= high),
                "Diagnostic action outside verified bounds"
            )

            eef_before = position(obs, "robot0_eef_pos")
            target_before = position(obs, target_key)

            distance_before = float(
                np.linalg.norm(eef_before - target_before)
            )

            trajectory = []
            target_motions = []
            terminated = False

            for step in range(HORIZON):

                obs, reward, done, info = env.step(action.copy())

                eef_after = position(obs, "robot0_eef_pos")
                target_after = position(obs, target_key)

                distance_after = float(
                    np.linalg.norm(eef_after - target_after)
                )

                target_motion = float(
                    np.linalg.norm(target_after - target_before)
                )

                target_motions.append(target_motion)

                trajectory.append({
                    "step": step + 1,
                    "eef_position": eef_after.tolist(),
                    "target_position": target_after.tolist(),
                    "target_distance": distance_after,
                    "target_motion": target_motion,
                    "reward": float(reward),
                    "done": bool(done),
                })

                if done:
                    terminated = True
                    break

            progress = distance_before - distance_after

            result = {
                "probe": name,
                "action": action.tolist(),
                "initial_eef_position": eef_before.tolist(),
                "initial_target_position": target_before.tolist(),
                "initial_distance": distance_before,
                "final_distance": distance_after,
                "raw_progress_m": progress,
                "maximum_target_motion_m": max(target_motions),
                "reset_errors": errors,
                "measured_reset_matched": matched,
                "executed_steps": len(trajectory),
                "terminated": terminated,
                "trajectory": trajectory,
            }

            print(
                name,
                "| Progress (mm):", f"{1000 * progress:+.6f}",
                "| Reset matched:", matched,
                "| Target motion (mm):",
                f"{1000 * max(target_motions):.6f}"
            )

            return result

        section("4. EXECUTE MATCHED DIAGNOSTIC CONTROLS")

        results = {}
        total_steps = 0

        for state_id in STATE_IDS:

            print("\nINITIAL STATE:", state_id)

            reference_obs = reset_state(state_id)
            reference = snapshot(reference_obs)

            eef = position(reference_obs, "robot0_eef_pos")
            target_pos = position(reference_obs, target_key)

            direction = target_pos - eef
            initial_distance = float(np.linalg.norm(direction))

            require(
                initial_distance > 0.05,
                "Target too close for approach diagnostic"
            )

            direction /= initial_distance

            zero = np.zeros(7, dtype=np.float64)
            approach = zero.copy()
            retreat = zero.copy()

            approach[:3] = AMPLITUDE * direction
            retreat[:3] = -AMPLITUDE * direction

            probes = {
                "zero": zero,
                "approach": approach,
                "retreat": retreat,
            }

            print("Initial EEF:", eef.tolist())
            print("Initial target:", target_pos.tolist())
            print("Initial distance:", initial_distance)
            print("Approach direction:", direction.tolist())

            records = {}

            for name, action in probes.items():

                records[name] = run_probe(
                    state_id, name, action, reference
                )

                total_steps += records[name]["executed_steps"]

            reference_progress = records["zero"]["raw_progress_m"]

            zero_valid = (
                records["zero"]["measured_reset_matched"]
                and records["zero"]["executed_steps"] == HORIZON
                and not records["zero"]["terminated"]
                and records["zero"]["maximum_target_motion_m"]
                    <= TARGET_MOTION_LIMIT
            )

            for name, record in records.items():

                evaluable = (
                    zero_valid
                    and record["measured_reset_matched"]
                    and record["executed_steps"] == HORIZON
                    and not record["terminated"]
                    and record["maximum_target_motion_m"]
                        <= TARGET_MOTION_LIMIT
                )

                corrected = (
                    record["raw_progress_m"] - reference_progress
                )

                consistency = (
                    int(corrected >= EPSILON)
                    if evaluable else None
                )

                record["corrected_progress_m"] = corrected
                record["evaluable"] = evaluable
                record["approach_consistency"] = consistency

                print(
                    "CRITERION:", name,
                    "| Corrected progress (mm):",
                    f"{1000 * corrected:+.6f}",
                    "| Consistency:", consistency,
                    "| Evaluable:", evaluable
                )

            results[str(state_id)] = records

        section("5. SUMMARIZE CRITERION VALIDATION")

        summary = {}

        for name in ("approach", "retreat", "zero"):

            records = [
                state[name] for state in results.values()
            ]

            valid = [
                r for r in records if r["evaluable"]
            ]

            consistent = sum(
                r["approach_consistency"] == 1
                for r in valid
            )

            summary[name] = {
                "total_cases": len(records),
                "evaluable_cases": len(valid),
                "unevaluable_cases": len(records) - len(valid),
                "consistent_cases": consistent,
                "consistency_rate_percent": (
                    100.0 * consistent / len(valid)
                    if valid else None
                ),
                "mean_corrected_progress_m": (
                    float(np.mean([
                        r["corrected_progress_m"] for r in valid
                    ])) if valid else None
                ),
            }

            print(name.upper(), "|", summary[name])

        controls_supported = (
            summary["approach"]["evaluable_cases"] == len(STATE_IDS)
            and summary["approach"]["consistent_cases"] == len(STATE_IDS)
            and summary["retreat"]["evaluable_cases"] == len(STATE_IDS)
            and summary["retreat"]["consistent_cases"] == 0
            and summary["zero"]["evaluable_cases"] == len(STATE_IDS)
            and summary["zero"]["consistent_cases"] == 0
        )

        print("\nCriterion supported by all controls:", controls_supported)
        print("Diagnostic simulator steps:", total_steps)

        section("6. SAVE GEOMETRIC CRITERION EVIDENCE")

        report = {
            "day": 40,
            "block": 4,
            "starting_commit": git("rev-parse", "HEAD"),
            "status": "APPROACH_ARC_CONTROL_EXPERIMENT_COMPLETED",
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "benchmark": "libero_spatial",
            "task_id": TASK_ID,
            "task_name": task.name,
            "instruction": task.language,
            "bddl_sha256": hashlib.sha256(
                bddl.read_bytes()
            ).hexdigest(),
            "target_object": target,
            "destination_object": destination,
            "initial_state_ids": list(STATE_IDS),
            "seed": SEED,
            "criterion": "approach_object",
            "criterion_threshold_m": EPSILON,
            "target_motion_limit_m": TARGET_MOTION_LIMIT,
            "reset_tolerance": RESET_TOLERANCE,
            "execution_horizon": HORIZON,
            "command_amplitude": AMPLITUDE,
            "results": results,
            "control_summary": summary,
            "criterion_supported_by_all_controls": controls_supported,
            "diagnostic_simulator_steps": total_steps,
            "environment_versions": {
                name: version(name)
                for name in ("numpy", "robosuite", "mujoco", "bddl")
            },
            "historical_demo_state_restored": False,
            "full_simulator_reset_equivalence_verified": False,
            "learned_policy_actions_executed": 0,
            "model_arc_evaluated": False,
            "cpsr_evaluated": False,
            "additional_optimizer_steps": 0,
            "runtime_inference_authorized": False,
            "training_readiness": False,
            "limitations": [
                "Exploratory threshold and horizon",
                "One task and three fresh benchmark states",
                "Object center rather than validated grasp point",
                "Measured state matching is not full reset equivalence",
                "Zero-reference corrected progress is relative",
                "Controls use privileged simulator geometry",
                "No learned-policy or counterfactual success evaluation",
                "Other reasoning stages are not validated",
            ],
        }

        with OUT.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")

        print("PASS: criterion validation evidence saved")
        print("Output:", OUT.relative_to(ROOT))

    finally:
        env.close()
        print("PASS: simulator closed")

    print("\nFINAL EXPERIMENT STATUS: PASS")
    print("Criterion supported by controls:", controls_supported)
    print("Learned policy actions executed: ZERO")
    print("Model ARC evaluated: NO")
    print("CPSR evaluated: NO")


if __name__ == "__main__":
    main()
