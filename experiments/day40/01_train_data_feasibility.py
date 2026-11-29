"""Day 40: integrated offline TRAIN data feasibility.

No policy loading, adapter injection, optimizer, or training.
Reference reasoning remains restricted to offline diagnostics.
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

from src.reasoning.semantic_encoder import (
    FiveFieldSemanticEncoder,
)

DATA = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
).resolve()

OUT = ROOT / "outputs/day40/01_train_data_feasibility.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(relative):
    return json.loads((ROOT / relative).read_text())


print("=" * 68)
print("DAY 40 — INTEGRATED TRAIN DATA FEASIBILITY")
print("=" * 68)

require(not OUT.exists(), "Evidence already exists")

annotations = load(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)["accepted_annotations"]

manifest = load(
    "outputs/day21/03_episode_level_split_manifest.json"
)

split_map = {
    x["global_episode_id"]: x["split"]
    for x in manifest["assignments"]
}

encoder = FiveFieldSemanticEncoder.fit_train_only(
    annotations, split_map
)

require(
    encoder.vocab_sizes == (5, 4, 5, 6, 5),
    "Unexpected vocabulary sizes"
)

train = [
    a for a in annotations
    if split_map[
        f"{a['task_file']}::{a['episode_id']}"
    ] == "train"
]

require(len(train) == 8, "Unexpected TRAIN annotation count")
require(
    len({a["packet_id"] for a in train}) == len(train),
    "Duplicate packet identifiers"
)

print("PASS: eight approved TRAIN references")
print("Vocabulary sizes:", encoder.vocab_sizes)

print("\n1. VERIFY TRAIN DATA COMPATIBILITY")

records = []

for ann in train:
    packet = ann["packet_id"]
    t = ann["t"]

    require(
        type(t) is int and t >= 0,
        f"Invalid timestep: {packet}"
    )

    encoded = encoder.encode_approved_reference(
        ann,
        offline_gold_diagnostic=True
    )

    ids = encoded["reasoning_ids"]

    require(
        len(ids) == 5 and all(
            0 < i < size
            for i, size in zip(ids, encoder.vocab_sizes)
        ),
        f"Invalid TRAIN encoding: {packet}"
    )

    require(
        encoded["training_input_approved"] is False,
        "Unexpected training authorization"
    )

    require(
        encoded["component_masks"]["u_gripper"] is False,
        f"Unsupported gripper label: {packet}"
    )

    path = (DATA / ann["task_file"]).resolve()

    require(
        path.parent == DATA and path.is_file(),
        f"Invalid dataset path: {packet}"
    )

    with h5py.File(path, "r") as f:
        ep = f["data"][ann["episode_id"]]

        actions = ep["actions"]

        require(
            actions.ndim == 2 and actions.shape[1] == 7,
            f"Invalid action schema: {packet}"
        )

        require(
            t < actions.shape[0],
            f"Timestep exceeds episode: {packet}"
        )

        expected = {
            "obs/agentview_rgb": (128, 128, 3),
            "obs/eye_in_hand_rgb": (128, 128, 3),
            "obs/ee_states": (6,),
            "obs/gripper_states": (2,),
        }

        for key, shape in expected.items():
            require(t < ep[key].shape[0],
                    f"Invalid observation index: {key}")

            value = ep[key][t]

            require(
                value.shape == shape,
                f"Invalid observation shape: {key}"
            )

            require(
                np.isfinite(value).all(),
                f"Nonfinite observation: {key}"
            )

        remaining = int(actions.shape[0] - t)
        complete = remaining >= 50

        if complete:
            target = actions[t:t+50]

            require(
                target.shape == (50, 7),
                f"Action chunk mismatch: {packet}"
            )

            require(
                np.isfinite(target).all(),
                f"Nonfinite action target: {packet}"
            )

    record = {
        "packet_id": packet,
        "split": "train",
        "timestep": t,
        "reasoning_ids": ids,
        "component_masks": encoded["component_masks"],
        "remaining_actions": remaining,
        "complete_action_chunk": complete,
        "offline_diagnostic_only": True,
        "training_input_approved": False,
    }

    records.append(record)

    print(
        packet,
        "| IDs:", ids,
        "| Remaining actions:", remaining,
        "| Complete chunk:", complete
    )

print("\n2. SUMMARIZE DATA AVAILABILITY")

counts = Counter(
    "complete" if r["complete_action_chunk"]
    else "incomplete"
    for r in records
)

print("TRAIN references:", len(records))
print("Complete 50-step chunks:", counts["complete"])
print("Incomplete chunks:", counts["incomplete"])

print("\n3. CHECK COMPUTE AVAILABILITY")

cuda = torch.cuda.is_available()

compute = {
    "cuda_available": cuda,
    "torch_version": torch.__version__,
}

if cuda:
    free, total = torch.cuda.mem_get_info()

    compute.update({
        "gpu": torch.cuda.get_device_name(),
        "free_mib": round(free / 1048576),
        "total_mib": round(total / 1048576),
    })

print(json.dumps(compute, indent=2))

print("\n4. SAVE OFFLINE FEASIBILITY EVIDENCE")

report = {
    "day": 40,
    "block": 1,
    "status": "OFFLINE_FEASIBILITY_AUDITED",
    "vocabularies": encoder.vocabularies,
    "vocab_sizes": list(encoder.vocab_sizes),
    "train_reference_count": len(records),
    "complete_action_chunks": counts["complete"],
    "incomplete_action_chunks": counts["incomplete"],
    "records": records,
    "compute": compute,
    "policy_loaded": False,
    "adapter_injection": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

with OUT.open("x", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")

print("PASS: offline feasibility evidence saved")
print("Output:", OUT.relative_to(ROOT))
print("Optimizer steps: ZERO")
print("Training readiness: FALSE")
