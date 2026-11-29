"""Day 40: verify native SmolVLA preprocessing of pilot batches.

No full policy loading, adapter injection, optimization or training.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import sys
import json
import importlib
import copy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors

OfflinePilotDataset = importlib.import_module(
    "02_offline_pilot_data_loader"
).OfflinePilotDataset

CHECKPOINT = (
    Path.home() / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    Path.home() / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    Path.home() / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

OUT = ROOT / (
    "outputs/day40/03_native_preprocessor_integration.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(relative):
    return json.loads((ROOT / relative).read_text())


def clone_batch(batch):
    return {
        key: value.clone()
        if isinstance(value, torch.Tensor)
        else copy.deepcopy(value)
        for key, value in batch.items()
    }


def describe_tensors(batch):

    result = {}

    for key, value in batch.items():

        if isinstance(value, torch.Tensor):

            require(
                value.device.type == "cpu",
                f"Unexpected tensor device: {key}"
            )

            if value.is_floating_point():

                require(
                    torch.isfinite(value).all().item(),
                    f"Nonfinite processed tensor: {key}"
                )

            result[key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }

    return result


def main():

    torch.set_num_threads(2)

    print("=" * 68)
    print("DAY 40 — NATIVE PREPROCESSOR INTEGRATION")
    print("=" * 68)

    require(not OUT.exists(), "Evidence already exists")

    print("\n1. LOAD LOCAL PRETRAINED CONFIGURATION")

    for path in (CHECKPOINT, BACKBONE, RUNTIME):
        require(path.is_dir(), f"Missing directory: {path}")

    config = PreTrainedConfig.from_pretrained(
        str(CHECKPOINT),
        local_files_only=True
    )

    config.device = "cpu"
    config.load_vlm_weights = False
    config.vlm_model_name = str(BACKBONE)

    require(
        int(config.chunk_size) == 50,
        "Unexpected action chunk size"
    )

    require(
        tuple(config.output_features["action"].shape) == (7,),
        "Unexpected action dimension"
    )

    preprocessor, _ = make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME)
    )

    print("PASS: local checkpoint configuration")
    print("PASS: saved native processors loaded")
    print("Processing device: CPU")
    print("Action chunk size:", config.chunk_size)

    print("\n2. RECOVER VERIFIED PILOT SAMPLES")

    dataset = OfflinePilotDataset()

    pilot = load(
        "outputs/day40/02_offline_pilot_data_loader.json"
    )

    require(
        pilot["pilot_samples"] == 6,
        "Unexpected pilot sample count"
    )

    records = []
    deterministic_verified = False

    print("\n3. PROCESS ALL SIX PILOT BATCHES")

    for record in pilot["records"]:

        packet = record["packet_id"]

        sample = dataset.get_batch(packet)

        require(
            sample["training_input_approved"] is False
            and sample["inference_input_approved"] is False,
            "Unexpected authorization"
        )

        raw = {
            **sample["policy_inputs"],
            "action": sample["supervision_targets"]["action"],
        }

        require(
            set(raw) == {
                "observation.images.image",
                "observation.images.image2",
                "observation.state",
                "task",
                "action",
            },
            "Unexpected raw batch fields"
        )

        batch = preprocessor(clone_batch(raw))

        require(
            batch["action"].shape == (1, 50, 7),
            "Processed action shape mismatch"
        )

        require(
            batch["observation.state"].shape == (1, 8),
            "Processed state shape mismatch"
        )

        for key in (
            "observation.images.image",
            "observation.images.image2",
        ):

            require(
                batch[key].ndim == 4
                and batch[key].shape[0] == 1
                and batch[key].shape[1] == 3,
                f"Processed image shape mismatch: {key}"
            )

        token_key = "observation.language.tokens"
        mask_key = "observation.language.attention_mask"

        require(
            token_key in batch and mask_key in batch,
            "Native language tensors missing"
        )

        tokens = batch[token_key]
        attention = batch[mask_key]

        require(
            tokens.ndim == 2
            and tokens.shape[0] == 1
            and tokens.dtype == torch.long,
            "Invalid language tokens"
        )

        require(
            attention.shape == tokens.shape,
            "Language attention-mask mismatch"
        )

        require(
            torch.all(
                (attention == 0) | (attention == 1)
            ).item(),
            "Nonbinary attention mask"
        )

        require(
            attention.any().item(),
            "No active language tokens"
        )

        forbidden = {
            "reference_reasoning",
            "reasoning_ids",
            "offline_gold_reasoning",
            "reward",
            "done",
            "future_observations",
        }

        require(
            not forbidden.intersection(batch.keys()),
            "Unexpected information in processed batch"
        )

        padding_mask = sample[
            "supervision_targets"
        ]["action_is_pad"].clone()

        if "action_is_pad" in batch:

            require(
                torch.equal(
                    batch["action_is_pad"],
                    padding_mask
                ),
                "Processor changed padding mask"
            )

        batch["action_is_pad"] = padding_mask

        require(
            padding_mask.shape == (1, 50)
            and padding_mask.dtype == torch.bool
            and not padding_mask.any().item(),
            "Unexpected padding"
        )

        tensor_schema = describe_tensors(batch)

        # Verify one repeated preprocessing operation
        # under identical inputs and configuration.
        if not deterministic_verified:

            repeated = preprocessor(clone_batch(raw))
            repeated["action_is_pad"] = padding_mask.clone()

            require(
                set(batch) == set(repeated),
                "Repeated batch keys differ"
            )

            for key, value in batch.items():

                other = repeated[key]

                if isinstance(value, torch.Tensor):

                    require(
                        isinstance(other, torch.Tensor)
                        and value.dtype == other.dtype
                        and torch.equal(value, other),
                        f"Repeated tensor mismatch: {key}"
                    )

            deterministic_verified = True

            print("PASS: repeated preprocessing is exact")

        normalized_action = batch["action"]

        action_difference = float(
            (
                normalized_action.float()
                - raw["action"].float()
            ).abs().max().item()
        )

        records.append({
            "packet_id": packet,
            "tensor_schema": tensor_schema,
            "processed_keys": sorted(batch.keys()),
            "active_language_tokens": int(
                attention.sum().item()
            ),
            "max_absolute_action_preprocessing_change":
                action_difference,
            "reference_reasoning_in_native_batch": False,
        })

        print(
            "PASS:", packet,
            "| Active tokens:", int(attention.sum().item()),
            "| Action preprocessing change:",
            round(action_difference, 6)
        )

    require(len(records) == 6, "Incomplete verification")

    require(
        deterministic_verified,
        "Deterministic control not completed"
    )

    print("\n4. SAVE EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 1,
        "status": "NATIVE_PREPROCESSOR_INTEGRATION_VERIFIED",
        "checkpoint": str(CHECKPOINT),
        "processor_directory": str(RUNTIME),
        "compute_device": "cpu",
        "verified_pilot_batches": len(records),
        "deterministic_preprocessing_control": True,
        "reference_reasoning_excluded_from_native_batch": True,
        "records": records,
        "full_policy_loaded": False,
        "adapter_injection": False,
        "native_loss_executed": False,
        "optimizer_steps": 0,
        "training_performed": False,
        "g5_status": "UNVERIFIED",
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: six native-preprocessed pilot batches")
    print("PASS: finite processed tensors")
    print("PASS: language tokenization")
    print("PASS: reference reasoning remains separate")
    print("PASS: experimental evidence saved")

    print("Output:", OUT.relative_to(ROOT))
    print("Optimizer steps: ZERO")
    print("Training readiness: FALSE")


if __name__ == "__main__":
    main()
