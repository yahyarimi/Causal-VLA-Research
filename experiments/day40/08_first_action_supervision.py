"""Day 40 Block 2: temporally restricted supervision.

Use only the approved t-to-t+1 reference transition.
Retain native 50-action tensor shape.
Replace remaining normalized action positions with zeros.
No full policy loading, optimization or runtime authorization.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from collections import Counter
import sys
import json
import importlib

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors

previous = importlib.import_module(
    "02_offline_pilot_data_loader"
)

native = importlib.import_module(
    "03_native_preprocessor_integration"
)

OUT = ROOT / (
    "outputs/day40/08_first_action_supervision.json"
)

HORIZON = 50
ACTION_DIM = 7

REQUIRED_COMPONENTS = (
    "q",
    "e",
    "rho_subject",
    "rho_relation",
    "rho_reference",
    "u_arm",
    "g",
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


class FirstActionPilotDataset:

    """Offline reference-conditioned first-action dataset."""

    def __init__(self):

        self.source = previous.OfflinePilotDataset()

        self.encoder = self.source.encoder

        self.config = PreTrainedConfig.from_pretrained(
            str(native.CHECKPOINT),
            local_files_only=True
        )

        self.config.device = "cpu"
        self.config.load_vlm_weights = False

        self.config.vlm_model_name = str(
            native.BACKBONE
        )

        require(
            int(self.config.chunk_size) == HORIZON,
            "Unexpected native chunk size"
        )

        require(
            tuple(
                self.config.output_features["action"].shape
            ) == (ACTION_DIM,),
            "Unexpected action dimensions"
        )

        require(
            not self.config.adapt_to_pi_aloha,
            "Unexpected additional action transformation"
        )

        self.preprocessor, _ = make_pre_post_processors(
            self.config,
            pretrained_path=str(native.RUNTIME)
        )

    def get_batch(self, packet_id):

        if packet_id not in self.source.annotations:
            raise KeyError("Unknown annotation packet")

        ann = self.source.annotations[packet_id]

        gid = (
            f"{ann['task_file']}::"
            f"{ann['episode_id']}"
        )

        if self.source.split_map[gid] != "train":

            raise PermissionError(
                "Only TRAIN references are permitted"
            )

        encoded = self.encoder.encode_approved_reference(
            ann,
            offline_gold_diagnostic=True
        )

        require(
            encoded["training_input_approved"] is False,
            "Unexpected general training authorization"
        )

        require(
            not encoded["unknown_fields"],
            "Unknown TRAIN reasoning category"
        )

        masks = encoded["component_masks"]

        if not all(
            masks[field]
            for field in REQUIRED_COMPONENTS
        ):

            raise ValueError(
                "Incomplete semantic reference"
            )

        require(
            masks["u_gripper"] is False,
            "Unexpected gripper reasoning supervision"
        )

        t = ann["t"]

        require(
            type(t) is int
            and t >= 0
            and ann["t_plus_1"] == t + 1,
            "Invalid annotated transition"
        )

        path = (
            previous.DATA / ann["task_file"]
        ).resolve()

        require(
            path.parent == previous.DATA
            and path.is_file(),
            "Invalid dataset path"
        )

        with h5py.File(path, "r") as f:

            episode = f["data"][ann["episode_id"]]

            require(
                t < episode["actions"].shape[0],
                "Action timestep out of range"
            )

            agent = episode["obs/agentview_rgb"][t]
            wrist = episode["obs/eye_in_hand_rgb"][t]

            ee = episode["obs/ee_states"][t].astype(
                np.float32
            )

            gripper = episode[
                "obs/gripper_states"
            ][t].astype(np.float32)

            # Read only the current expert action.
            first_action = episode["actions"][t].astype(
                np.float32
            )

            remaining = int(
                episode["actions"].shape[0] - t
            )

        require(ee.shape == (6,), "Invalid EE state")

        require(
            gripper.shape == (2,),
            "Invalid gripper state"
        )

        require(
            first_action.shape == (ACTION_DIM,),
            "Invalid first expert action"
        )

        require(
            np.isfinite(first_action).all(),
            "Nonfinite expert action"
        )

        state = np.concatenate([ee, gripper])

        require(
            np.isfinite(state).all(),
            "Nonfinite robot state"
        )

        # Preserve the required native action tensor shape.
        raw_actions = torch.zeros(
            (1, HORIZON, ACTION_DIM),
            dtype=torch.float32
        )

        raw_actions[0, 0] = torch.from_numpy(
            first_action
        )

        raw = {
            "observation.images.image":
                self.source.prepare_image(agent),

            "observation.images.image2":
                self.source.prepare_image(wrist),

            "observation.state":
                torch.from_numpy(state).unsqueeze(0),

            "task": [ann["language_instruction"]],

            "action": raw_actions,
        }

        batch = self.preprocessor(
            native.clone_batch(raw)
        )

        require(
            batch["action"].shape
            == (1, HORIZON, ACTION_DIM),
            "Unexpected normalized action shape"
        )

        # Replace all remaining action positions with
        # fixed zeros AFTER native normalization.
        batch["action"] = batch["action"].clone()
        batch["action"][:, 1:, :] = 0.0

        # True denotes an excluded action position.
        action_is_pad = torch.ones(
            (1, HORIZON),
            dtype=torch.bool
        )

        action_is_pad[:, 0] = False

        batch["action_is_pad"] = action_is_pad

        require(
            torch.isfinite(batch["action"]).all().item(),
            "Nonfinite normalized actions"
        )

        require(
            torch.count_nonzero(
                batch["action"][:, 1:, :]
            ).item() == 0,
            "Nonzero placeholder action detected"
        )

        require(
            (~action_is_pad).sum().item() == 1,
            "Incorrect number of supervised positions"
        )

        forbidden = {
            "reference_reasoning",
            "reasoning_ids",
            "offline_gold_reasoning",
            "future_observations",
            "reward",
            "done",
        }

        require(
            not forbidden.intersection(batch),
            "Unexpected native batch information"
        )

        return {
            "packet_id": packet_id,
            "native_batch": batch,
            "reasoning_ids": torch.tensor(
                [encoded["reasoning_ids"]],
                dtype=torch.long
            ),
            "component_masks": masks,
            "subtask": ann["reasoning"]["q"],
            "timestep": t,
            "remaining_episode_actions": remaining,
            "offline_reference_only": True,
            "training_input_approved": False,
            "inference_input_approved": False,
        }


def main():

    torch.set_num_threads(2)

    print("=" * 68)
    print("DAY 40 BLOCK 2 — FIRST-ACTION SUPERVISION")
    print("=" * 68)

    require(not OUT.exists(), "Evidence already exists")

    dataset = FirstActionPilotDataset()

    records = []
    excluded = []
    held_out_rejected = 0

    print("\n1. CONSTRUCT TEMPORALLY RESTRICTED BATCHES")

    for packet, ann in dataset.source.annotations.items():

        gid = f"{ann['task_file']}::{ann['episode_id']}"

        split = dataset.source.split_map[gid]

        if split != "train":

            try:
                dataset.get_batch(packet)

            except PermissionError:
                held_out_rejected += 1

            else:
                raise RuntimeError(
                    "Held-out reference admitted"
                )

            continue

        try:

            sample = dataset.get_batch(packet)

        except ValueError as error:

            if str(error) != "Incomplete semantic reference":
                raise

            excluded.append({
                "packet_id": packet,
                "reason": str(error),
            })

            print("EXCLUDED:", packet, "|", str(error))
            continue

        batch = sample["native_batch"]

        valid_positions = int(
            (~batch["action_is_pad"]).sum().item()
        )

        masked_positions = int(
            batch["action_is_pad"].sum().item()
        )

        record = {
            "packet_id": packet,
            "timestep": sample["timestep"],
            "subtask": sample["subtask"],
            "reasoning_ids":
                sample["reasoning_ids"][0].tolist(),
            "component_masks": sample["component_masks"],
            "remaining_episode_actions":
                sample["remaining_episode_actions"],
            "native_action_shape":
                list(batch["action"].shape),
            "valid_action_positions": valid_positions,
            "masked_action_positions": masked_positions,
            "normalized_first_action":
                batch["action"][0, 0].tolist(),
            "future_expert_actions_read": False,
            "offline_reference_only": True,
        }

        records.append(record)

        print(
            "PASS:", packet,
            "| Subtask:", sample["subtask"],
            "| Valid positions:", valid_positions,
            "| Masked positions:", masked_positions,
            "| Remaining actions:",
            sample["remaining_episode_actions"]
        )

    print("\n2. VERIFY SAMPLE ELIGIBILITY")

    require(
        len(records) == 7,
        "Unexpected eligible sample count"
    )

    require(
        len(excluded) == 1
        and excluded[0]["packet_id"]
        == "task04_demo_0_slot2_t0056",
        "Unexpected semantic exclusion"
    )

    require(
        held_out_rejected == 2,
        "Held-out exclusion incomplete"
    )

    recovered = [
        r["packet_id"]
        for r in records
        if r["remaining_episode_actions"] < HORIZON
    ]

    require(
        set(recovered) == {
            "task02_demo_0_slot3_t0120",
            "task08_demo_0_slot3_t0122",
        },
        "Incomplete-chunk recovery mismatch"
    )

    distribution = Counter(
        r["subtask"] for r in records
    )

    require(
        dict(distribution) == {
            "approach_object": 2,
            "align_for_grasp": 3,
            "align_for_place": 2,
        },
        "Unexpected subtask distribution"
    )

    unique_conditions = len({
        tuple(r["reasoning_ids"])
        for r in records
    })

    print("Eligible TRAIN samples:", len(records))
    print("Uncertain samples excluded:", len(excluded))
    print("Held-out samples rejected:", held_out_rejected)
    print("Recovered incomplete chunks:", len(recovered))
    print("Unique reasoning conditions:", unique_conditions)
    print("Subtask distribution:", dict(distribution))

    print("\n3. RECORD EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 2,
        "status": "FIRST_ACTION_SUPERVISION_PREPARED",
        "eligible_train_samples": len(records),
        "excluded_samples": excluded,
        "held_out_rejected": held_out_rejected,
        "recovered_incomplete_chunks": recovered,
        "subtask_distribution": dict(distribution),
        "unique_reasoning_conditions": unique_conditions,
        "vocabularies": dataset.encoder.vocabularies,
        "native_chunk_size": HORIZON,
        "supervised_action_positions": 1,
        "masked_action_positions": 49,
        "placeholder_value_normalized": 0.0,
        "future_expert_actions_read": False,
        "records": records,
        "native_masked_loss_executed": False,
        "full_policy_loaded": False,
        "optimizer_steps": 0,
        "training_performed": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: first-action supervision evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Native masked loss executed: NO")
    print("Additional optimizer steps: ZERO")
    print("General training readiness: FALSE")


if __name__ == "__main__":
    main()
