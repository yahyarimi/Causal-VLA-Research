"""Day 40 Block 3: offline generated-action evaluation.

Evaluate actual native SmolVLA action generation with fixed
checkpoints, matched observations and explicit generation noise.

No expert actions supplied during generation.
No optimizer updates, robot execution or runtime authorization.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYTHONUNBUFFERED"] = "1"

from pathlib import Path
from contextlib import contextmanager
import sys
import json
import math
import hashlib
import inspect
import importlib
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

previous = importlib.import_module(
    "05_real_semantic_native_gradient"
)

require = previous.require
section = previous.section
git = previous.git
fingerprint = previous.parameter_fingerprint

OUT = ROOT / (
    "outputs/day40/14_generated_action_evaluation.json"
)

GIB = 1024 ** 3

CONFIGURATIONS = (
    ("baseline", None, None),
    ("constant", "constant", "constant"),
    ("shuffled", "shuffled", "shuffled"),
    ("factual_only_F", "factual", "factual"),
    ("factual_only_S", "factual", "shuffled"),
    ("discriminative_F", "discriminative", "factual"),
    ("discriminative_S", "discriminative", "shuffled"),
)


def read_evidence(filename):

    return json.loads(
        (ROOT / "outputs/day40" / filename).read_text()
    )


def mean(values):

    values = list(values)

    require(
        bool(values)
        and all(math.isfinite(v) for v in values),
        "Invalid mean calculation"
    )

    return math.fsum(values) / len(values)


def worker():

    import torch

    from safetensors.torch import load_file

    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    from src.reasoning.learned_state_adapter import (
        ReasoningStateAdapter,
    )

    first_action = importlib.import_module(
        "08_first_action_supervision"
    )

    clone_batch = importlib.import_module(
        "03_native_preprocessor_integration"
    ).clone_batch

    torch.set_num_threads(2)

    require(not OUT.exists(), "Evidence already exists")

    section("1. RECOVER VERIFIED EXPERIMENTAL EVIDENCE")

    protocol = read_evidence(
        "10_matched_reasoning_protocol.json"
    )

    historical = read_evidence(
        "11_comparative_adapter_training.json"
    )

    discriminative = read_evidence(
        "13_reasoning_discriminative_training.json"
    )

    supervision = read_evidence(
        "08_first_action_supervision.json"
    )

    require(
        historical["status"]
        == "COMPARATIVE_OFFLINE_PILOT_COMPLETED"
        and discriminative["status"]
        == "REASONING_DISCRIMINATIVE_PILOT_COMPLETED",
        "Missing verified learning evidence"
    )

    protocol_path = ROOT / (
        "outputs/day40/10_matched_reasoning_protocol.json"
    )

    protocol_sha = hashlib.sha256(
        protocol_path.read_bytes()
    ).hexdigest()

    require(
        protocol_sha
        == historical["protocol_sha256"]
        == discriminative["protocol_sha256"],
        "Protocol fingerprint mismatch"
    )

    configs = protocol["configurations"]

    vocab_sizes = tuple(protocol["vocab_sizes"])

    stages = (
        "approach_object",
        "align_for_grasp",
        "align_for_place",
    )

    selected = {}

    for stage in stages:

        candidates = sorted(
            r["packet_id"]
            for r in supervision["records"]
            if r["subtask"] == stage
        )

        require(
            bool(candidates),
            "Missing eligible manipulation stage"
        )

        selected[stage] = candidates[0]

        print("SELECTED:", stage, "|", candidates[0])

    require(
        len(set(selected.values())) == 3,
        "Unexpected sample selection"
    )

    print("PASS: deterministic three-stage pilot selection")

    section("2. PREPARE OBSERVATIONS AND SEPARATE EXPERT TARGETS")

    dataset = first_action.FirstActionPilotDataset()

    observations = {}
    expert_actions = {}

    for stage, packet in selected.items():

        sample = dataset.get_batch(packet)

        batch = sample["native_batch"]

        require(
            sample["training_input_approved"] is False
            and sample["inference_input_approved"] is False,
            "Unexpected broader authorization"
        )

        require(
            sample["reasoning_ids"][0].tolist()
            == configs["factual"][
                "reasoning_assignments"
            ][packet],
            "Factual reference mismatch"
        )

        require(
            batch["action"].shape == (1, 50, 7)
            and not batch["action_is_pad"][0, 0].item()
            and batch["action_is_pad"][0, 1:].all().item(),
            "Invalid first-action supervision"
        )

        # Explicit allowlist: only observations and language.
        generation_batch = {
            key: value
            for key, value in batch.items()
            if key.startswith("observation.")
            or key == "task"
        }

        require(
            bool(generation_batch),
            "Empty generation batch"
        )

        require(
            not {
                "action",
                "action_is_pad",
                "reasoning_ids",
                "future_observations",
                "reference_reasoning",
                "reward",
                "done",
            }.intersection(generation_batch),
            "Forbidden generation input"
        )

        expert = (
            batch["action"][0, 0]
            .detach().float().cpu().clone()
        )

        require(
            expert.shape == (7,)
            and torch.isfinite(expert).all().item(),
            "Invalid expert evaluation target"
        )

        observations[packet] = clone_batch(
            generation_batch
        )

        expert_actions[packet] = expert

        print("PASS:", packet)
        print(
            "Generation input keys:",
            sorted(generation_batch)
        )

    print("PASS: expert actions isolated from generation inputs")

    section("3. LOAD REAL PRETRAINED SMOLVLA")

    policy = SmolVLAPolicy.from_pretrained(
        str(previous.CHECKPOINT),
        config=dataset.config,
        local_files_only=True,
        strict=True
    )

    policy.eval()
    policy.requires_grad_(False)
    policy.zero_grad(set_to_none=True)

    backbone_before = fingerprint(policy)

    require(
        backbone_before
        == historical["backbone_final"]
        == discriminative["backbone_after"],
        "Pretrained parameter fingerprint mismatch"
    )

    projection = policy.model.state_proj

    require(
        isinstance(projection, torch.nn.Linear)
        and projection.in_features == 32
        and projection.out_features == 960,
        "Unexpected state projection dimensions"
    )

    require(
        not dataset.config.adapt_to_pi_aloha,
        "Unexpected action-space conversion"
    )

    # Fail closed if the installed native generation API
    # does not expose explicit matched-noise control.
    generate_native = policy.predict_action_chunk

    signature = inspect.signature(generate_native)

    print("Native generation signature:", signature)

    require(
        "noise" in signature.parameters,
        "Native generation API lacks explicit noise argument"
    )

    require(
        callable(policy.reset),
        "Policy reset unavailable"
    )

    print("PASS: native action generation API verified")
    print("PASS: pretrained parameter fingerprint verified")

    section("4. LOAD ALL FOUR LEARNED ADAPTERS")

    checkpoint_records = {
        name: historical["results"][name]
        for name in ("constant", "shuffled", "factual")
    }

    checkpoint_records["discriminative"] = {
        "checkpoint_path":
            discriminative["checkpoint_path"],
        "checkpoint_sha256":
            discriminative["checkpoint_sha256"],
        "final_adapter_fingerprint":
            discriminative["candidate_final_fingerprint"],
    }

    adapters = {}
    adapter_fingerprints = {}
    checkpoint_hashes = {}

    for name, record in checkpoint_records.items():

        path = Path(record["checkpoint_path"])

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        require(
            actual_hash == record["checkpoint_sha256"],
            "Checkpoint file mismatch: " + name
        )

        adapter = ReasoningStateAdapter(
            vocab_sizes=vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        adapter.load_state_dict(
            load_file(str(path), device="cpu"),
            strict=True
        )

        adapter.eval()
        adapter.requires_grad_(False)

        actual_fingerprint = fingerprint(adapter)

        require(
            actual_fingerprint
            == record["final_adapter_fingerprint"],
            "Learned parameter mismatch: " + name
        )

        adapters[name] = adapter
        adapter_fingerprints[name] = actual_fingerprint
        checkpoint_hashes[name] = actual_hash

        print("PASS:", name, "| checkpoint verified")

    @contextmanager
    def condition_projection(adapter, ids):

        # Bounded experimental hook for offline diagnostics.
        # Historical runtime authorization remains unchanged.

        require(
            not projection._forward_hooks,
            "Unexpected existing projection hook"
        )

        require(
            all(
                not p.requires_grad
                for p in projection.parameters()
            ),
            "Unfrozen state projection"
        )

        calls = {"count": 0}

        def inject(module, inputs, output):

            calls["count"] += 1

            delta = adapter(ids)

            require(
                output.shape == delta.shape == (1, 960)
                and torch.isfinite(delta).all().item(),
                "Invalid learned conditioning"
            )

            return output + delta.to(
                device=output.device,
                dtype=output.dtype
            )

        handle = projection.register_forward_hook(inject)

        try:

            yield calls

            require(
                calls["count"] > 0,
                "Adapter not reached during action generation"
            )

        finally:

            handle.remove()

        require(
            not projection._forward_hooks,
            "Residual conditioning hook"
        )

    generation_calls = 0

    def get_ids(packet, assignment):

        values = configs[assignment][
            "reasoning_assignments"
        ][packet]

        require(
            len(values) == 5
            and all(
                type(i) is int and 0 < i < size
                for i, size in zip(values, vocab_sizes)
            ),
            "Invalid reasoning condition"
        )

        return torch.tensor(
            [values], dtype=torch.long
        )

    def generate(packet, seed, adapter_name=None,
                 assignment=None):

        nonlocal generation_calls

        batch = clone_batch(observations[packet])

        require(
            "action" not in batch
            and "action_is_pad" not in batch,
            "Expert action present during generation"
        )

        policy.reset()

        torch.manual_seed(seed)

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(seed)

        # Native diffusion/flow-matching noise has the
        # padded action dimension, not the expert dimension.
        noise = torch.randn(
            (1, 50, 32),
            generator=generator,
            dtype=torch.float32
        )

        noise_hash = hashlib.sha256(
            noise.numpy().tobytes()
        ).hexdigest()

        hook_calls = 0

        with torch.no_grad():

            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16
            ):

                if adapter_name is None:

                    actions = generate_native(
                        batch,
                        noise=noise.clone()
                    )

                else:

                    ids = get_ids(packet, assignment)

                    with condition_projection(
                        adapters[adapter_name],
                        ids
                    ) as calls:

                        actions = generate_native(
                            batch,
                            noise=noise.clone()
                        )

                    hook_calls = calls["count"]

        require(
            isinstance(actions, torch.Tensor)
            and actions.shape == (1, 50, 7),
            "Unexpected native generated action shape"
        )

        actions = actions.detach().float().cpu().clone()

        require(
            torch.isfinite(actions).all().item(),
            "Nonfinite generated actions"
        )

        generation_calls += 1

        policy.reset()

        return actions, noise_hash, hook_calls

    def distance(a, b):

        return float(
            (a - b).double().norm().item()
        )

    section("5. EXECUTE MATCHED NATIVE ACTION GENERATION")

    results = {}
    repeat_error = None

    for index, (stage, packet) in enumerate(selected.items()):

        seed = 401500 + index

        print("\nMANIPULATION STAGE:", stage)
        print("Packet:", packet)
        print("Generation seed:", seed)

        expert = expert_actions[packet]

        record = {
            "stage": stage,
            "packet_id": packet,
            "generation_noise_seed": seed,
            "expert_first_action": expert.tolist(),
            "configurations": {},
        }

        generated = {}

        expected_noise_hash = None

        for name, adapter_name, assignment in CONFIGURATIONS:

            actions, noise_hash, hook_calls = generate(
                packet,
                seed,
                adapter_name,
                assignment
            )

            if expected_noise_hash is None:

                expected_noise_hash = noise_hash

            require(
                noise_hash == expected_noise_hash,
                "Unmatched generation noise"
            )

            first = actions[0, 0].clone()

            generated[name] = first

            error = distance(first, expert)

            record["configurations"][name] = {
                "adapter": adapter_name,
                "reasoning_assignment": assignment,
                "reasoning_ids": (
                    None if assignment is None
                    else get_ids(
                        packet, assignment
                    )[0].tolist()
                ),
                "generated_action_shape":
                    list(actions.shape),
                "generated_first_action":
                    first.tolist(),
                "expert_action_l2_error": error,
                "projection_hook_calls": hook_calls,
                "generation_noise_sha256": noise_hash,
                "generated_chunk_sha256":
                    hashlib.sha256(
                        actions.numpy().tobytes()
                    ).hexdigest(),
            }

            print(
                name,
                "| Expert L2:", f"{error:.9f}",
                "| Hook calls:", hook_calls,
                "| First action:", first.tolist(),
                flush=True
            )

            if index == 0 and name == "baseline":

                repeated, repeat_hash, _ = generate(
                    packet, seed
                )

                require(
                    repeat_hash == noise_hash,
                    "Reproducibility noise mismatch"
                )

                repeat_error = float(
                    (actions - repeated).abs().max().item()
                )

                require(
                    repeat_error <= 1e-6,
                    "Native generation repeat control failed"
                )

                print(
                    "PASS: baseline generation repeat",
                    "| Maximum error:", repeat_error
                )

        for name, first in generated.items():

            record["configurations"][name][
                "baseline_action_sensitivity_l2"
            ] = distance(
                first,
                generated["baseline"]
            )

        comparisons = {}

        for model in ("factual_only", "discriminative"):

            f_name = model + "_F"
            s_name = model + "_S"

            factual_error = record["configurations"][
                f_name
            ]["expert_action_l2_error"]

            shuffled_error = record["configurations"][
                s_name
            ]["expert_action_l2_error"]

            sensitivity = distance(
                generated[f_name],
                generated[s_name]
            )

            comparisons[model] = {
                "factual_shuffled_action_sensitivity_l2":
                    sensitivity,
                "factual_expert_error": factual_error,
                "shuffled_expert_error": shuffled_error,
                "shuffled_minus_factual_expert_error":
                    shuffled_error - factual_error,
            }

            print(
                "INTERVENTION:", model,
                "| Action sensitivity:", sensitivity,
                "| Expert-error gap:",
                shuffled_error - factual_error
            )

        record["within_adapter_comparisons"] = comparisons

        results[packet] = record

    section("6. SUMMARIZE GENERATED-ACTION RESULTS")

    summary = {}

    for name, _, _ in CONFIGURATIONS:

        rows = [
            record["configurations"][name]
            for record in results.values()
        ]

        summary[name] = {
            "mean_expert_action_l2_error": mean(
                row["expert_action_l2_error"]
                for row in rows
            ),
            "mean_baseline_action_sensitivity_l2": mean(
                row["baseline_action_sensitivity_l2"]
                for row in rows
            ),
        }

        print(
            name,
            "| Mean expert L2:",
            summary[name]["mean_expert_action_l2_error"],
            "| Mean baseline sensitivity:",
            summary[name][
                "mean_baseline_action_sensitivity_l2"
            ]
        )

    intervention_summary = {}

    for model in ("factual_only", "discriminative"):

        rows = [
            record["within_adapter_comparisons"][model]
            for record in results.values()
        ]

        gaps = [
            row["shuffled_minus_factual_expert_error"]
            for row in rows
        ]

        intervention_summary[model] = {
            "mean_action_sensitivity_l2": mean(
                row[
                    "factual_shuffled_action_sensitivity_l2"
                ]
                for row in rows
            ),
            "mean_factual_expert_error": mean(
                row["factual_expert_error"]
                for row in rows
            ),
            "mean_shuffled_expert_error": mean(
                row["shuffled_expert_error"]
                for row in rows
            ),
            "mean_expert_error_gap": mean(gaps),
            "factual_wins": sum(g > 0 for g in gaps),
            "shuffled_wins": sum(g < 0 for g in gaps),
            "exact_ties": sum(g == 0 for g in gaps),
            "sample_count": len(rows),
        }

        print("\nMODEL:", model)

        for key, value in intervention_summary[model].items():

            print(key + ":", value)

    old = intervention_summary["factual_only"]
    new = intervention_summary["discriminative"]

    factual_error_improvement = (
        old["mean_factual_expert_error"]
        - new["mean_factual_expert_error"]
    )

    gap_improvement = (
        new["mean_expert_error_gap"]
        - old["mean_expert_error_gap"]
    )

    print(
        "\nDiscriminative factual action-error improvement:",
        factual_error_improvement
    )

    print(
        "Discriminative expert-error gap improvement:",
        gap_improvement
    )

    print(
        "Factual action-error improvement:",
        factual_error_improvement > 0
    )

    print(
        "Expert-action gap improvement:",
        gap_improvement > 0
    )

    section("7. VERIFY COMPLETE PARAMETER INTEGRITY")

    backbone_after = fingerprint(policy)

    require(
        backbone_after == backbone_before,
        "Pretrained parameter integrity failure"
    )

    for name, adapter in adapters.items():

        require(
            fingerprint(adapter)
            == adapter_fingerprints[name],
            "Learned checkpoint changed: " + name
        )

        print("PASS:", name, "| parameters unchanged")

    require(
        all(
            not p.requires_grad and p.grad is None
            for module in [policy, *adapters.values()]
            for p in module.parameters()
        ),
        "Unexpected parameter gradients"
    )

    require(
        not projection._forward_hooks,
        "Residual projection hook"
    )

    require(
        generation_calls == 22
        and repeat_error is not None,
        "Unexpected generation computation count"
    )

    print("PASS: all pretrained parameters unchanged")
    print("PASS: all learned parameters unchanged")
    print("Native action-generation calls:", generation_calls)
    print("Additional optimizer steps: ZERO")

    section("8. PRESERVE GENERATED-ACTION EVIDENCE")

    report = {
        "day": 40,
        "block": 3,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "GENERATED_ACTION_PILOT_COMPLETED",
        "evaluation_split": "train",
        "selection_rule":
            "lexicographically_first_packet_per_subtask",
        "selected_packets": selected,
        "unique_train_transitions": 3,
        "native_generation_api": str(signature),
        "native_generation_steps": getattr(
            dataset.config, "num_steps", None
        ),
        "compute_device": "cpu",
        "autocast_dtype": "bfloat16",
        "action_space": "normalized_policy_action_space",
        "primary_generation_calls": 21,
        "total_generation_calls": generation_calls,
        "baseline_repeat_max_error": repeat_error,
        "expert_actions_supplied_during_generation": False,
        "checkpoint_hashes": checkpoint_hashes,
        "adapter_fingerprints": adapter_fingerprints,
        "backbone_before": backbone_before,
        "backbone_after": backbone_after,
        "all_parameters_unchanged": True,
        "per_sample_results": results,
        "configuration_summary": summary,
        "intervention_summary": intervention_summary,
        "discriminative_factual_error_improvement":
            factual_error_improvement,
        "discriminative_expert_error_gap_improvement":
            gap_improvement,
        "additional_optimizer_steps": 0,
        "robot_actions_executed": 0,
        "arc_evaluated": False,
        "cpsr_evaluated": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "limitations": [
            "Three TRAIN transitions",
            "One generation noise realization per transition",
            "Offline gold-reference reasoning",
            "Normalized action-space distances",
            "Expert action is not a unique valid action",
            "No counterfactual expert-action target",
            "No simulator or real robot execution",
            "Action sensitivity alone is not causal faithfulness",
            "No held-out generalization assessment",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(
            report, f,
            indent=2,
            allow_nan=False
        )

        f.write("\n")

    print("PASS: generated-action evidence saved")
    print("Output:", OUT.relative_to(ROOT))


def supervisor():

    section("DAY 40 BLOCK 3 — GUARDED ACTION GENERATION")

    require(
        git("rev-parse", "--short", "HEAD") == "eaf22ed",
        "Unexpected starting Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    require(not OUT.exists(), "Evidence already exists")

    available = psutil.virtual_memory().available / GIB

    print("Initial available RAM GiB:", round(available, 3))

    if available < 8:

        print("BLOCKED: insufficient available RAM")
        return 2

    process = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker"
        ],
        cwd=ROOT,
        env=os.environ.copy()
    )

    guard = False
    peak = 0.0
    minimum = available

    try:

        while process.poll() is None:

            time.sleep(1)

            try:

                rss = (
                    psutil.Process(process.pid)
                    .memory_info().rss / GIB
                )

            except psutil.NoSuchProcess:

                break

            available = psutil.virtual_memory().available / GIB

            peak = max(peak, rss)
            minimum = min(minimum, available)

            if rss > 6.5 or available < 2.75:

                print("MEMORY GUARD: stopping worker")

                guard = True
                break

    finally:

        if process.poll() is None:

            process.terminate()

            try:

                process.wait(timeout=10)

            except subprocess.TimeoutExpired:

                process.kill()
                process.wait()

    code = process.wait()

    print("\nWorker exit code:", code)
    print("Memory guard triggered:", guard)
    print("Peak observed RSS GiB:", round(peak, 3))
    print("Minimum available RAM GiB:", round(minimum, 3))

    if guard or code != 0:

        print("GENERATED-ACTION EXPERIMENT NOT VERIFIED")
        return 1

    require(
        OUT.is_file(),
        "Generated-action evidence missing"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "GENERATED_ACTION_PILOT_COMPLETED"
        and report["total_generation_calls"] == 22,
        "Unexpected generated-action evidence"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Additional optimizer steps: ZERO")
    print("Robot actions executed: ZERO")
    print("General training readiness: FALSE")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:

        worker()

    else:

        sys.exit(supervisor())
