"""Day 40 Block 2: matched reasoning-control protocol.

Predefine experimental assignments and optimization schedules
before observing comparative learning results.

No model loading, optimization, or runtime authorization.
"""

from pathlib import Path
from collections import Counter
import hashlib
import random
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / (
    "outputs/day40/08_first_action_supervision.json"
)

OUT = ROOT / (
    "outputs/day40/10_matched_reasoning_protocol.json"
)

FIELDS = ("q", "e", "rho", "u", "g")

INIT_SEED = 4004
ORDER_SEED = 4010
SHUFFLE_SEED = 4011
LR = 1e-4
TIME = 0.5


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def main():

    print("=" * 68)
    print("DAY 40 BLOCK 2 — MATCHED REASONING PROTOCOL")
    print("=" * 68)

    require(not OUT.exists(), "Protocol already exists")

    source_bytes = SOURCE.read_bytes()

    evidence = json.loads(source_bytes)

    require(
        evidence["status"]
        == "FIRST_ACTION_SUPERVISION_PREPARED",
        "First-action evidence not verified"
    )

    records = sorted(
        evidence["records"],
        key=lambda r: r["packet_id"]
    )

    require(
        len(records) == 7,
        "Unexpected pilot sample count"
    )

    packets = [
        r["packet_id"] for r in records
    ]

    require(
        len(set(packets)) == len(packets),
        "Duplicate training packets"
    )

    factual = {
        r["packet_id"]: tuple(r["reasoning_ids"])
        for r in records
    }

    vocabularies = evidence["vocabularies"]

    sizes = tuple(
        len(vocabularies[field])
        for field in FIELDS
    )

    require(
        sizes == (5, 4, 5, 6, 5),
        "Unexpected vocabulary sizes"
    )

    for record in records:

        ids = factual[record["packet_id"]]

        require(
            len(ids) == 5
            and all(
                type(i) is int and 0 < i < size
                for i, size in zip(ids, sizes)
            ),
            "Invalid reasoning condition"
        )

        require(
            record["valid_action_positions"] == 1
            and record["masked_action_positions"] == 49,
            "Unexpected supervision horizon"
        )

        require(
            record["offline_reference_only"] is True,
            "Offline reference boundary missing"
        )

    print("\n1. VERIFY FACTUAL REASONING CONDITIONS")

    counts = Counter(factual.values())

    require(
        len(counts) == 4,
        "Unexpected semantic diversity"
    )

    for condition, count in sorted(counts.items()):

        print("IDs:", list(condition), "| Count:", count)

    print("PASS: seven factual references")
    print("PASS: four distinct reasoning conditions")

    print("\n2. CONSTRUCT CONSTANT-REASONING CONTROL")

    # Choose the most frequent observed condition.
    # Resolve ties lexicographically before training.
    constant_ids = min(
        counts,
        key=lambda ids: (-counts[ids], ids)
    )

    constant = {
        packet: constant_ids
        for packet in packets
    }

    require(
        len(set(constant.values())) == 1,
        "Constant control is not constant"
    )

    print("Constant IDs:", list(constant_ids))
    print("PASS: identical condition for every sample")

    print("\n3. CONSTRUCT SHUFFLED-REASONING CONTROL")

    rng = random.Random(SHUFFLE_SEED)

    shuffled = None
    donors = None

    for attempt in range(10000):

        candidate_donors = packets.copy()

        rng.shuffle(candidate_donors)

        candidate = {
            packet: factual[donor]
            for packet, donor in zip(
                packets, candidate_donors
            )
        }

        # Reject assignments retaining any exact
        # factual reasoning condition.
        if all(
            candidate[packet] != factual[packet]
            for packet in packets
        ):

            shuffled = candidate

            donors = dict(
                zip(packets, candidate_donors)
            )

            break

    require(
        shuffled is not None,
        "No valid shuffled assignment found"
    )

    require(
        Counter(shuffled.values()) == counts,
        "Shuffling changed reasoning frequencies"
    )

    require(
        sorted(donors.values()) == sorted(packets),
        "Donor assignment is not a permutation"
    )

    mismatch_count = sum(
        shuffled[packet] != factual[packet]
        for packet in packets
    )

    require(
        mismatch_count == len(packets),
        "Some factual conditions survived shuffling"
    )

    for packet in packets:

        print(
            packet,
            "| Factual:", list(factual[packet]),
            "| Shuffled:", list(shuffled[packet]),
            "| Donor:", donors[packet]
        )

    print("PASS: all seven exact conditions mismatched")
    print("PASS: reasoning frequencies preserved")

    print("\n4. PREDEFINE MATCHED TRAINING SCHEDULE")

    order = packets.copy()

    random.Random(ORDER_SEED).shuffle(order)

    training_schedule = []

    for index, packet in enumerate(order):

        entry = {
            "step": index + 1,
            "packet_id": packet,
            "noise_seed": 401100 + index,
            "flow_matching_time": TIME,
        }

        training_schedule.append(entry)

        print(
            "Step", entry["step"],
            "| Packet:", packet,
            "| Noise seed:", entry["noise_seed"]
        )

    evaluation_schedule = [
        {
            "packet_id": packet,
            "noise_seed": 401200 + index,
            "flow_matching_time": TIME,
        }
        for index, packet in enumerate(packets)
    ]

    require(
        {x["packet_id"] for x in training_schedule}
        == set(packets),
        "Training schedule incomplete"
    )

    require(
        not {
            x["noise_seed"]
            for x in training_schedule
        }.intersection({
            x["noise_seed"]
            for x in evaluation_schedule
        }),
        "Training and evaluation noise seeds overlap"
    )

    print("PASS: one matched pass over seven samples")
    print("PASS: separate evaluation noise seeds")

    print("\n5. RECORD PREDEFINED EXPERIMENTAL PROTOCOL")

    configurations = {
        "baseline": {
            "trainable_adapter": False,
            "reasoning_assignments": None,
            "optimizer_steps": 0,
        },
        "constant": {
            "trainable_adapter": True,
            "reasoning_assignments": constant,
            "optimizer_steps": 7,
        },
        "shuffled": {
            "trainable_adapter": True,
            "reasoning_assignments": shuffled,
            "optimizer_steps": 7,
        },
        "factual": {
            "trainable_adapter": True,
            "reasoning_assignments": factual,
            "optimizer_steps": 7,
        },
    }

    report = {
        "day": 40,
        "block": 2,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "MATCHED_REASONING_PROTOCOL_PREDEFINED",
        "source_evidence_sha256": hashlib.sha256(
            source_bytes
        ).hexdigest(),
        "vocabularies": vocabularies,
        "vocab_sizes": list(sizes),
        "eligible_train_samples": len(packets),
        "unique_reasoning_conditions": len(counts),
        "configurations": configurations,
        "constant_selection_rule":
            "most_frequent_observed_condition_lexicographic_tie",
        "shuffled_donors": donors,
        "shuffled_exact_condition_mismatches":
            mismatch_count,
        "shuffled_frequency_preserved": True,
        "adapter_initialization_seed": INIT_SEED,
        "sample_order_seed": ORDER_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "optimizer": "SGD",
        "learning_rate": LR,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "batch_size": 1,
        "epochs": 1,
        "training_schedule": training_schedule,
        "evaluation_schedule": evaluation_schedule,
        "evaluation_split": "train",
        "supervised_action_positions": 1,
        "masked_action_positions": 49,
        "compute_device": "cpu",
        "autocast_dtype": "bfloat16",
        "planned_total_optimizer_steps": 21,
        "executed_optimizer_steps": 0,
        "full_policy_loaded": False,
        "training_performed": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "limitations": [
            "Seven TRAIN transitions only",
            "One predefined shuffled assignment",
            "One adapter initialization seed",
            "One pass through the pilot dataset",
            "Offline reference reasoning only",
            "No held-out generalization assessment",
            "No ARC or CPSR evaluation",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: matched reasoning protocol saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Experimental configurations:", len(configurations))
    print("Planned optimizer updates: 21")
    print("Executed optimizer updates: ZERO")
    print("General training readiness: FALSE")
    print("\nFINAL PROTOCOL STATUS: PASS")


if __name__ == "__main__":
    main()
