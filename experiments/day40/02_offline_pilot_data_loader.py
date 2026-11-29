"""Day 40: construct controlled offline pilot batches.

Reference-conditioned feasibility only.
No adapter injection, optimizer, training or runtime authorization.
"""

from pathlib import Path
import sys
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from src.reasoning.semantic_encoder import (
    FiveFieldSemanticEncoder,
)

DATA = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
).resolve()

OUT = ROOT / (
    "outputs/day40/02_offline_pilot_data_loader.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(relative):
    return json.loads((ROOT / relative).read_text())


class OfflinePilotDataset:

    def __init__(self):

        annotations = load(
            "outputs/day20/"
            "07_accepted_ground_truth_annotations.json"
        )["accepted_annotations"]

        manifest = load(
            "outputs/day21/"
            "03_episode_level_split_manifest.json"
        )

        self.split_map = {
            x["global_episode_id"]: x["split"]
            for x in manifest["assignments"]
        }

        require(
            len(self.split_map) == len(manifest["assignments"]),
            "Duplicate episode assignments"
        )

        self.annotations = {
            a["packet_id"]: a for a in annotations
        }

        require(
            len(self.annotations) == len(annotations),
            "Duplicate annotation identifiers"
        )

        self.encoder = (
            FiveFieldSemanticEncoder.fit_train_only(
                annotations, self.split_map
            )
        )

        require(
            self.encoder.vocab_sizes == (5, 4, 5, 6, 5),
            "Unexpected semantic vocabulary"
        )

    @staticmethod
    def prepare_image(array):

        require(
            array.shape == (128, 128, 3),
            "Invalid image shape"
        )

        require(
            array.dtype == np.uint8,
            "Unexpected image dtype"
        )

        tensor = (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float() / 255.0
        )

        tensor = F.interpolate(
            tensor,
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )

        return torch.flip(
            tensor, dims=[2, 3]
        ).contiguous()

    def get_batch(self, packet_id):

        if packet_id not in self.annotations:
            raise KeyError("Unknown annotation packet")

        ann = self.annotations[packet_id]

        gid = (
            f"{ann['task_file']}::"
            f"{ann['episode_id']}"
        )

        if self.split_map[gid] != "train":
            raise PermissionError(
                "Only TRAIN samples are permitted"
            )

        encoded = self.encoder.encode_approved_reference(
            ann,
            offline_gold_diagnostic=True
        )

        require(
            encoded["training_input_approved"] is False,
            "Unexpected training authorization"
        )

        require(
            not encoded["unknown_fields"],
            "Unknown TRAIN semantic category"
        )

        require(
            not encoded["component_masks"]["u_gripper"],
            "Unsupported gripper reasoning label"
        )

        path = (DATA / ann["task_file"]).resolve()

        require(
            path.parent == DATA and path.is_file(),
            "Invalid HDF5 path"
        )

        t = ann["t"]

        require(
            type(t) is int and t >= 0,
            "Invalid timestep"
        )

        with h5py.File(path, "r") as f:

            episode = f["data"][ann["episode_id"]]

            if t + 50 > episode["actions"].shape[0]:
                raise ValueError(
                    "Incomplete 50-step action chunk"
                )

            agent = episode["obs/agentview_rgb"][t]
            wrist = episode["obs/eye_in_hand_rgb"][t]

            ee = episode["obs/ee_states"][t].astype(
                np.float32
            )

            gripper = episode[
                "obs/gripper_states"
            ][t].astype(np.float32)

            actions = episode[
                "actions"
            ][t:t+50].astype(np.float32)

        require(ee.shape == (6,), "Invalid EE state")
        require(gripper.shape == (2,), "Invalid gripper state")
        require(actions.shape == (50, 7), "Invalid action chunk")

        state = np.concatenate([ee, gripper])

        instruction = ann["language_instruction"]

        require(
            isinstance(instruction, str)
            and bool(instruction.strip()),
            "Invalid task instruction"
        )

        policy_inputs = {
            "observation.images.image":
                self.prepare_image(agent),
            "observation.images.image2":
                self.prepare_image(wrist),
            "observation.state":
                torch.from_numpy(state).unsqueeze(0),
            "task": [instruction],
        }

        reference = {
            "reasoning_ids": torch.tensor(
                [encoded["reasoning_ids"]],
                dtype=torch.long
            ),
            "component_masks": encoded["component_masks"],
            "offline_gold_reference_only": True,
        }

        targets = {
            "action": torch.from_numpy(
                actions
            ).unsqueeze(0),
            "action_is_pad": torch.zeros(
                (1, 50), dtype=torch.bool
            ),
        }

        return {
            "packet_id": packet_id,
            "policy_inputs": policy_inputs,
            "reference_reasoning": reference,
            "supervision_targets": targets,
            "training_input_approved": False,
            "inference_input_approved": False,
        }


def main():

    print("=" * 68)
    print("DAY 40 — OFFLINE PILOT DATA LOADER")
    print("=" * 68)

    require(not OUT.exists(), "Evidence already exists")

    dataset = OfflinePilotDataset()

    feasibility = load(
        "outputs/day40/01_train_data_feasibility.json"
    )

    results = []

    print("\n1. CONSTRUCT COMPLETE PILOT BATCHES")

    for record in feasibility["records"]:

        if not record["complete_action_chunk"]:
            continue

        batch = dataset.get_batch(record["packet_id"])

        inputs = batch["policy_inputs"]
        reference = batch["reference_reasoning"]
        targets = batch["supervision_targets"]

        require(
            set(inputs) == {
                "observation.images.image",
                "observation.images.image2",
                "observation.state",
                "task",
            },
            "Unexpected policy input"
        )

        for key in (
            "observation.images.image",
            "observation.images.image2"
        ):
            tensor = inputs[key]

            require(
                tensor.shape == (1, 3, 256, 256),
                "Incorrect image tensor shape"
            )

            require(
                tensor.dtype == torch.float32,
                "Incorrect image dtype"
            )

            require(
                torch.isfinite(tensor).all().item(),
                "Nonfinite image tensor"
            )

            require(
                tensor.min().item() >= 0
                and tensor.max().item() <= 1,
                "Image outside expected range"
            )

        require(
            inputs["observation.state"].shape == (1, 8),
            "Invalid state shape"
        )

        require(
            torch.isfinite(
                inputs["observation.state"]
            ).all().item(),
            "Nonfinite state"
        )

        ids = reference["reasoning_ids"]

        require(ids.shape == (1, 5), "Invalid ID shape")
        require(ids.dtype == torch.long, "Invalid ID dtype")

        require(
            ids[0].tolist() == record["reasoning_ids"],
            "Semantic encoding mismatch"
        )

        require(
            reference["component_masks"]
            == record["component_masks"],
            "Semantic mask mismatch"
        )

        require(
            targets["action"].shape == (1, 50, 7),
            "Incorrect target shape"
        )

        require(
            torch.isfinite(targets["action"]).all().item(),
            "Nonfinite expert target"
        )

        require(
            targets["action_is_pad"].shape == (1, 50)
            and targets["action_is_pad"].dtype == torch.bool
            and not targets["action_is_pad"].any().item(),
            "Invalid padding mask"
        )

        results.append({
            "packet_id": batch["packet_id"],
            "reasoning_ids": ids[0].tolist(),
            "policy_input_keys": sorted(inputs),
            "action_shape": list(targets["action"].shape),
            "component_masks": reference["component_masks"],
            "training_input_approved": False,
            "inference_input_approved": False,
        })

        print("PASS:", batch["packet_id"])

    require(len(results) == 6, "Unexpected pilot sample count")

    print("\n2. VERIFY EXCLUSION CONTROLS")

    controls = Counter()

    for packet, ann in dataset.annotations.items():

        gid = f"{ann['task_file']}::{ann['episode_id']}"

        split = dataset.split_map[gid]

        if split != "train":

            try:
                dataset.get_batch(packet)

            except PermissionError:
                controls[split + "_rejected"] += 1

            else:
                raise RuntimeError(
                    "Held-out sample was admitted"
                )

    for record in feasibility["records"]:

        if record["complete_action_chunk"]:
            continue

        try:
            dataset.get_batch(record["packet_id"])

        except ValueError as error:

            require(
                str(error)
                == "Incomplete 50-step action chunk",
                "Unexpected rejection reason"
            )

            controls["incomplete_rejected"] += 1

        else:
            raise RuntimeError(
                "Incomplete chunk was admitted"
            )

    try:
        dataset.get_batch("nonexistent_packet")

    except KeyError:
        controls["unknown_packet_rejected"] += 1

    else:
        raise RuntimeError("Unknown packet was admitted")

    require(
        dict(controls) == {
            "validation_rejected": 1,
            "test_rejected": 1,
            "incomplete_rejected": 2,
            "unknown_packet_rejected": 1,
        },
        "Exclusion controls incomplete"
    )

    print(json.dumps(dict(controls), indent=2))

    unique_conditions = len({
        tuple(r["reasoning_ids"])
        for r in results
    })

    print("\n3. SUMMARIZE PILOT DATA")

    print("Complete pilot batches:", len(results))
    print("Unique semantic conditions:", unique_conditions)
    print("Exclusion controls passed:", sum(controls.values()))
    print("Policy inputs separated from expert targets: YES")
    print("Reference reasoning explicitly identified: YES")

    report = {
        "day": 40,
        "block": 1,
        "status": "OFFLINE_PILOT_BATCHES_VERIFIED",
        "pilot_samples": len(results),
        "unique_semantic_conditions": unique_conditions,
        "vocab_sizes": list(dataset.encoder.vocab_sizes),
        "vocabularies": dataset.encoder.vocabularies,
        "exclusion_controls": dict(controls),
        "records": results,
        "policy_loaded": False,
        "adapter_injection": False,
        "training_input_approved": False,
        "inference_input_approved": False,
        "optimizer_steps": 0,
        "training_performed": False,
        "g5_status": "UNVERIFIED",
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print("\nPASS: pilot data evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Optimizer steps: ZERO")
    print("Training readiness: FALSE")


if __name__ == "__main__":
    main()
