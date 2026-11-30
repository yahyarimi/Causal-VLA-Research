"""Day 40 Block 4: native action decoding and expert parity.

Decode existing generated first actions using the native
SmolVLA postprocessor and compare against original LIBERO
expert-action coordinates.

No model loading, optimization or robot execution.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import sys
import json
import math
import hashlib
import importlib
import subprocess

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import h5py

from lerobot.policies.factory import make_pre_post_processors

first_action = importlib.import_module(
    "08_first_action_supervision"
)

previous = importlib.import_module(
    "05_real_semantic_native_gradient"
)

require = previous.require
section = previous.section
git = previous.git

SOURCE = ROOT / (
    "outputs/day40/14_generated_action_evaluation.json"
)

OUT = ROOT / (
    "outputs/day40/15_decoded_action_evaluation.json"
)

TOLERANCE = 1e-5


def distance(a, b):

    return float(
        (a.double() - b.double()).norm().item()
    )


def mean(values):

    values = list(values)

    require(
        bool(values)
        and all(math.isfinite(x) for x in values),
        "Invalid mean values"
    )

    return math.fsum(values) / len(values)


def main():

    torch.set_num_threads(2)

    section("DAY 40 BLOCK 4 — NATIVE ACTION DECODING")

    require(not OUT.exists(), "Evidence already exists")

    require(
        git("rev-parse", "--short", "HEAD") == "7133b7a",
        "Unexpected starting checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    section("1. RECOVER COMMITTED GENERATED-ACTION EVIDENCE")

    source_bytes = SOURCE.read_bytes()

    committed_bytes = subprocess.check_output(
        [
            "git", "show",
            "HEAD:outputs/day40/14_generated_action_evaluation.json"
        ],
        cwd=ROOT
    )

    require(
        source_bytes == committed_bytes,
        "Generated-action evidence differs from Git"
    )

    evidence = json.loads(source_bytes)

    require(
        evidence["status"]
        == "GENERATED_ACTION_PILOT_COMPLETED",
        "Previous action-generation experiment not verified"
    )

    require(
        evidence["action_space"]
        == "normalized_policy_action_space",
        "Unexpected input action representation"
    )

    require(
        evidence["primary_generation_calls"] == 21
        and evidence["unique_train_transitions"] == 3,
        "Unexpected generated-action inventory"
    )

    print("PASS: committed generated-action evidence recovered")
    print("Existing generated actions: 21")

    section("2. LOAD NATIVE SMOLVLA ACTION POSTPROCESSOR")

    dataset = first_action.FirstActionPilotDataset()

    _, postprocessor = make_pre_post_processors(
        dataset.config,
        pretrained_path=str(previous.RUNTIME)
    )

    require(
        not dataset.config.adapt_to_pi_aloha,
        "Unexpected additional action transformation"
    )

    print("Native postprocessor:", type(postprocessor).__name__)
    print("PASS: native postprocessor loaded")

    def decode(action):

        require(
            action.shape == (7,)
            and torch.isfinite(action).all().item(),
            "Invalid normalized action"
        )

        with torch.no_grad():

            result = postprocessor(
                action.unsqueeze(0).clone()
            )

        require(
            isinstance(result, torch.Tensor),
            "Native postprocessor returned unexpected type: "
            + str(type(result))
        )

        require(
            result.shape == (1, 7),
            "Unexpected decoded action shape: "
            + str(result.shape)
        )

        result = (
            result[0].detach().float().cpu().clone()
        )

        require(
            torch.isfinite(result).all().item(),
            "Nonfinite decoded action"
        )

        return result

    section("3. VERIFY EXPERT-ACTION ROUND-TRIP PARITY")

    results = {}

    configurations = None

    max_roundtrip_error = 0.0

    repeat_max_error = 0.0

    decoded_count = 0

    for packet, record in evidence["per_sample_results"].items():

        sample = dataset.get_batch(packet)

        require(
            sample["offline_reference_only"] is True
            and sample["training_input_approved"] is False
            and sample["inference_input_approved"] is False,
            "Unexpected authorization"
        )

        ann = dataset.source.annotations[packet]

        data_root = first_action.previous.DATA.resolve()

        path = (
            data_root / ann["task_file"]
        ).resolve()

        require(
            path.parent == data_root and path.is_file(),
            "Invalid dataset path"
        )

        with h5py.File(path, "r") as f:

            episode = f["data"][ann["episode_id"]]

            raw_expert = torch.as_tensor(
                episode["actions"][ann["t"]],
                dtype=torch.float32
            ).clone()

        require(
            raw_expert.shape == (7,)
            and torch.isfinite(raw_expert).all().item(),
            "Invalid original expert action"
        )

        normalized_expert = torch.tensor(
            record["expert_first_action"],
            dtype=torch.float32
        )

        regenerated_expert = (
            sample["native_batch"]["action"][0, 0]
            .detach().float().cpu()
        )

        require(
            torch.equal(
                normalized_expert,
                regenerated_expert
            ),
            "Normalized expert evidence mismatch"
        )

        decoded_expert = decode(normalized_expert)

        error = float(
            (decoded_expert - raw_expert)
            .abs().max().item()
        )

        max_roundtrip_error = max(
            max_roundtrip_error, error
        )

        require(
            torch.allclose(
                decoded_expert,
                raw_expert,
                atol=TOLERANCE,
                rtol=TOLERANCE
            ),
            "Expert-action inverse transformation failed"
        )

        print("\nPACKET:", packet)
        print("Original expert:", raw_expert.tolist())
        print("Decoded expert:", decoded_expert.tolist())
        print("Round-trip max absolute error:", error)
        print("PASS: expert-action round-trip parity")

        if configurations is None:

            configurations = tuple(
                record["configurations"]
            )

        require(
            set(record["configurations"])
            == set(configurations),
            "Configuration inventory mismatch"
        )

        result = {
            "stage": record["stage"],
            "packet_id": packet,
            "original_expert_action": raw_expert.tolist(),
            "decoded_expert_action": decoded_expert.tolist(),
            "expert_roundtrip_max_error": error,
            "configurations": {},
            "within_adapter_comparisons": {},
        }

        decoded_actions = {}

        print("\nDECODE GENERATED ACTIONS")

        for name, configuration in record[
            "configurations"
        ].items():

            normalized = torch.tensor(
                configuration["generated_first_action"],
                dtype=torch.float32
            )

            decoded = decode(normalized)

            repeated = decode(normalized)

            repeat_error = float(
                (decoded - repeated).abs().max().item()
            )

            repeat_max_error = max(
                repeat_max_error, repeat_error
            )

            require(
                repeat_error == 0.0,
                "Action decoding is not reproducible"
            )

            decoded_count += 1

            decoded_actions[name] = decoded

            normalized_error = distance(
                normalized, normalized_expert
            )

            require(
                math.isclose(
                    normalized_error,
                    configuration["expert_action_l2_error"],
                    rel_tol=1e-6,
                    abs_tol=1e-6
                ),
                "Recorded normalized error mismatch"
            )

            decoded_error = distance(
                decoded, raw_expert
            )

            result["configurations"][name] = {
                "normalized_generated_action":
                    normalized.tolist(),
                "decoded_generated_action":
                    decoded.tolist(),
                "normalized_expert_l2_error":
                    normalized_error,
                "decoded_expert_l2_error":
                    decoded_error,
                "per_coordinate_absolute_error":
                    (decoded - raw_expert).abs().tolist(),
                "maximum_absolute_action_coordinate":
                    float(decoded.abs().max().item()),
            }

            print(
                name,
                "| Normalized L2:", f"{normalized_error:.8f}",
                "| Decoded L2:", f"{decoded_error:.8f}"
            )

            print("Decoded action:", decoded.tolist())

        for name, decoded in decoded_actions.items():

            result["configurations"][name][
                "decoded_baseline_sensitivity_l2"
            ] = distance(
                decoded, decoded_actions["baseline"]
            )

        for model in ("factual_only", "discriminative"):

            f_name = model + "_F"
            s_name = model + "_S"

            factual_error = result["configurations"][
                f_name
            ]["decoded_expert_l2_error"]

            shuffled_error = result["configurations"][
                s_name
            ]["decoded_expert_l2_error"]

            sensitivity = distance(
                decoded_actions[f_name],
                decoded_actions[s_name]
            )

            result["within_adapter_comparisons"][model] = {
                "decoded_action_sensitivity_l2":
                    sensitivity,
                "decoded_factual_expert_error":
                    factual_error,
                "decoded_shuffled_expert_error":
                    shuffled_error,
                "decoded_expert_error_gap":
                    shuffled_error - factual_error,
            }

            print(
                "INTERVENTION:", model,
                "| Decoded sensitivity:", sensitivity,
                "| Decoded expert-error gap:",
                shuffled_error - factual_error
            )

        results[packet] = result

    require(
        len(results) == 3 and decoded_count == 21,
        "Incomplete decoded-action inventory"
    )

    section("4. COMPARE NORMALIZED AND DECODED ACTION ERRORS")

    summary = {}

    for name in configurations:

        rows = [
            record["configurations"][name]
            for record in results.values()
        ]

        summary[name] = {
            "mean_normalized_expert_l2_error": mean(
                r["normalized_expert_l2_error"]
                for r in rows
            ),
            "mean_decoded_expert_l2_error": mean(
                r["decoded_expert_l2_error"]
                for r in rows
            ),
            "mean_decoded_baseline_sensitivity_l2": mean(
                r["decoded_baseline_sensitivity_l2"]
                for r in rows
            ),
            "maximum_absolute_action_coordinate": max(
                r["maximum_absolute_action_coordinate"]
                for r in rows
            ),
        }

        print(
            name,
            "| Normalized mean:",
            summary[name]["mean_normalized_expert_l2_error"],
            "| Decoded mean:",
            summary[name]["mean_decoded_expert_l2_error"]
        )

    normalized_ranking = sorted(
        summary,
        key=lambda name: summary[name][
            "mean_normalized_expert_l2_error"
        ]
    )

    decoded_ranking = sorted(
        summary,
        key=lambda name: summary[name][
            "mean_decoded_expert_l2_error"
        ]
    )

    print("\nNormalized ranking:")
    print(" < ".join(normalized_ranking))

    print("\nDecoded ranking:")
    print(" < ".join(decoded_ranking))

    print(
        "Ranking preserved:",
        normalized_ranking == decoded_ranking
    )

    section("5. SUMMARIZE DECODED REASONING INTERVENTIONS")

    intervention_summary = {}

    for model in ("factual_only", "discriminative"):

        rows = [
            record["within_adapter_comparisons"][model]
            for record in results.values()
        ]

        gaps = [
            r["decoded_expert_error_gap"]
            for r in rows
        ]

        intervention_summary[model] = {
            "mean_decoded_action_sensitivity_l2": mean(
                r["decoded_action_sensitivity_l2"]
                for r in rows
            ),
            "mean_decoded_factual_expert_error": mean(
                r["decoded_factual_expert_error"]
                for r in rows
            ),
            "mean_decoded_shuffled_expert_error": mean(
                r["decoded_shuffled_expert_error"]
                for r in rows
            ),
            "mean_decoded_expert_error_gap": mean(gaps),
            "factual_wins": sum(g > 0 for g in gaps),
            "shuffled_wins": sum(g < 0 for g in gaps),
            "exact_ties": sum(g == 0 for g in gaps),
        }

        print("\nMODEL:", model)

        for key, value in intervention_summary[model].items():

            print(key + ":", value)

    old = intervention_summary["factual_only"]

    new = intervention_summary["discriminative"]

    improvement = (
        old["mean_decoded_factual_expert_error"]
        - new["mean_decoded_factual_expert_error"]
    )

    gap_improvement = (
        new["mean_decoded_expert_error_gap"]
        - old["mean_decoded_expert_error_gap"]
    )

    print("\nDecoded factual error improvement:", improvement)
    print("Decoded expert-error gap improvement:", gap_improvement)

    section("6. SAVE VERIFIED ACTION-DECODING EVIDENCE")

    report = {
        "day": 40,
        "block": 4,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "NATIVE_ACTION_DECODING_VERIFIED",
        "source_evidence_sha256": hashlib.sha256(
            source_bytes
        ).hexdigest(),
        "evaluation_split": "train",
        "unique_train_transitions": 3,
        "decoded_generated_actions": decoded_count,
        "native_postprocessor": type(
            postprocessor
        ).__name__,
        "action_space": "original_libero_action_coordinates",
        "expert_roundtrip_verified": True,
        "expert_roundtrip_max_absolute_error":
            max_roundtrip_error,
        "decoding_repeat_max_absolute_error":
            repeat_max_error,
        "normalized_ranking": normalized_ranking,
        "decoded_ranking": decoded_ranking,
        "ranking_preserved":
            normalized_ranking == decoded_ranking,
        "per_sample_results": results,
        "configuration_summary": summary,
        "intervention_summary": intervention_summary,
        "discriminative_decoded_factual_error_improvement":
            improvement,
        "discriminative_decoded_gap_improvement":
            gap_improvement,
        "additional_model_generation_calls": 0,
        "additional_optimizer_steps": 0,
        "robot_actions_executed": 0,
        "controller_action_bounds_verified": False,
        "physical_action_semantics_verified": False,
        "arc_evaluated": False,
        "cpsr_evaluated": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "limitations": [
            "Three TRAIN transitions",
            "Existing offline reference-conditioned actions",
            "Decoded coordinates may have different physical meanings",
            "L2 is not a physical displacement metric",
            "Controller bounds and conventions not yet verified",
            "No clipping applied by this experiment",
            "No simulator execution",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(
            report, f,
            indent=2,
            allow_nan=False
        )

        f.write("\n")

    print("Expert round-trip max error:", max_roundtrip_error)
    print("Decoding repeat max error:", repeat_max_error)
    print("Decoded generated actions:", decoded_count)
    print("PASS: action-decoding evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Additional optimizer steps: ZERO")
    print("Robot actions executed: ZERO")
    print("ARC evaluated: NO")
    print("CPSR evaluated: NO")
    print("General training readiness: FALSE")
    print("\nFINAL EXPERIMENT STATUS: PASS")


if __name__ == "__main__":
    main()
