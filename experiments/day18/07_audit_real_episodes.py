from pathlib import Path
import json
import h5py
import numpy as np

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
OUT = Path("outputs/day18/07_real_episode_audit.json")

files = sorted(DATA.glob("*.hdf5"))
assert len(files) == 10

required = {
    "actions", "dones", "rewards",
    "robot_states", "states", "obs"
}

def clean(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return str(v)

result = {
    "schema_version": "day18_block2_real_episode_audit_v1",
    "scheduled_research_date": "2026-10-03",
    "actual_catchup_execution_date": "2026-10-07",
    "files": [],
}

all_lengths = []
all_last_actions = []
total_episodes = 0
total_steps = 0

print("=" * 72)
print("DAY 18 BLOCK 2 — REAL EPISODE/ACTION AUDIT")
print("=" * 72)

for path in files:
    with h5py.File(path, "r") as f:
        assert "data" in f
        data = f["data"]

        demos = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        file_lengths = []
        final_rewards = []
        final_dones = []

        data_attrs = {
            str(k): clean(v)
            for k, v in data.attrs.items()
        }

        for demo_name in demos:
            demo = data[demo_name]

            assert required <= set(demo.keys()), (
                path.name, demo_name, demo.keys()
            )

            T = demo["actions"].shape[0]

            assert demo["actions"].shape == (T, 7)
            assert demo["dones"].shape == (T,)
            assert demo["rewards"].shape == (T,)
            assert demo["robot_states"].shape[0] == T
            assert demo["states"].shape[0] == T

            obs = demo["obs"]

            expected_obs = {
                "agentview_rgb",
                "eye_in_hand_rgb",
                "ee_ori",
                "ee_pos",
                "ee_states",
                "gripper_states",
                "joint_states",
            }

            assert expected_obs <= set(obs.keys())

            for key in expected_obs:
                assert obs[key].shape[0] == T, (
                    path.name, demo_name, key
                )

            actions = demo["actions"][:]
            dones = demo["dones"][:]
            rewards = demo["rewards"][:]

            all_last_actions.append(actions[:, -1])
            file_lengths.append(T)
            all_lengths.append(T)

            total_steps += T
            total_episodes += 1

            final_rewards.append(int(rewards[-1]))
            final_dones.append(int(dones[-1]))

        entry = {
            "file": path.name,
            "episode_count": len(demos),
            "timestep_count": int(sum(file_lengths)),
            "min_episode_length": int(min(file_lengths)),
            "max_episode_length": int(max(file_lengths)),
            "mean_episode_length": float(np.mean(file_lengths)),
            "terminal_reward_1_count":
                int(sum(x == 1 for x in final_rewards)),
            "terminal_done_1_count":
                int(sum(x == 1 for x in final_dones)),
            "data_attributes": data_attrs,
        }

        result["files"].append(entry)

        print(
            path.name,
            "| episodes:", len(demos),
            "| steps:", sum(file_lengths),
            "| length:", min(file_lengths),
            "-", max(file_lengths),
            "| final reward=1:",
            entry["terminal_reward_1_count"],
            "| final done=1:",
            entry["terminal_done_1_count"],
        )

last = np.concatenate(all_last_actions)

result["summary"] = {
    "hdf5_file_count": len(files),
    "total_episode_count": total_episodes,
    "total_timestep_count": total_steps,
    "min_episode_length": int(min(all_lengths)),
    "max_episode_length": int(max(all_lengths)),
    "mean_episode_length": float(np.mean(all_lengths)),
    "action_dimension": 7,
    "action_last_dimension": {
        "min": float(np.min(last)),
        "max": float(np.max(last)),
        "mean": float(np.mean(last)),
        "unique_values_rounded_6":
            sorted(set(np.round(last, 6).tolist()))[:100],
        "unique_value_count_rounded_6":
            len(set(np.round(last, 6).tolist())),
        "semantic_interpretation":
            "not yet assigned; requires source-code verification",
    },
    "observation_keys_verified": [
        "agentview_rgb",
        "eye_in_hand_rgb",
        "ee_ori",
        "ee_pos",
        "ee_states",
        "gripper_states",
        "joint_states",
    ],
    "expert_action_semantics_verified": False,
    "real_reasoning_annotations_accepted": 0,
    "real_episode_safe_splits_verified": False,
    "model_inferences": 0,
    "training_steps": 0,
    "simulator_actions": 0,
}

OUT.write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)

print()
print("HDF5 files:", len(files))
print("Real demonstration groups:", total_episodes)
print("Total timesteps:", total_steps)
print(
    "Episode length range:",
    min(all_lengths), "-", max(all_lengths)
)
print("Action dimension: 7")
print(
    "Action final-dimension range:",
    float(np.min(last)),
    "to",
    float(np.max(last)),
)
print(
    "Action final-dimension unique values:",
    len(set(np.round(last, 6).tolist())),
)
print()
print("PASS: real episode groups enumerated")
print("PASS: timestep alignment verified")
print("PASS: observation/action structures verified")
print("PASS: action semantics NOT inferred")
print("PASS: zero inference/training/simulation")
print("DAY 18 BLOCK 2 REAL EPISODE AUDIT: PASS")
