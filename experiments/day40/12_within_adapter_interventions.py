"""Day 40: fixed-checkpoint reasoning intervention experiment.

Compare reasoning assignments within each learned adapter.
No additional optimization or runtime policy authorization.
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

PROTOCOL = ROOT / (
    "outputs/day40/10_matched_reasoning_protocol.json"
)

TRAINING = ROOT / (
    "outputs/day40/11_comparative_adapter_training.json"
)

OUT = ROOT / (
    "outputs/day40/12_within_adapter_interventions.json"
)

CONDITIONS = ("factual", "shuffled", "constant")
GIB = 1024 ** 3


def mean(values):

    values = list(values)

    require(
        bool(values)
        and all(math.isfinite(v) for v in values),
        "Invalid evaluation values"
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

    section("1. RECOVER COMMITTED LEARNING EVIDENCE")

    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())

    require(
        training["status"]
        == "COMPARATIVE_OFFLINE_PILOT_COMPLETED"
        and training["total_optimizer_steps"] == 21,
        "Previous comparative training not verified"
    )

    require(
        hashlib.sha256(
            PROTOCOL.read_bytes()
        ).hexdigest() == training["protocol_sha256"],
        "Protocol fingerprint mismatch"
    )

    configs = protocol["configurations"]
    vocab_sizes = tuple(protocol["vocab_sizes"])

    original = protocol["evaluation_schedule"]

    additional = [
        {
            "packet_id": entry["packet_id"],
            "noise_seed": 401300 + i,
            "flow_matching_time": 0.75,
        }
        for i, entry in enumerate(original)
    ]

    schedules = {
        "original": original,
        "additional": additional,
    }

    packets = [
        entry["packet_id"] for entry in original
    ]

    require(
        len(packets) == len(set(packets)) == 7,
        "Unexpected evaluation sample count"
    )

    print("PASS: previous comparative evidence recovered")
    print("TRAIN transitions:", len(packets))
    print("Evaluation schedules:", len(schedules))

    section("2. RECOVER NATIVE FIRST-ACTION BATCHES")

    dataset = first_action.FirstActionPilotDataset()

    samples = {}

    for packet in packets:

        sample = dataset.get_batch(packet)
        batch = sample["native_batch"]

        require(
            sample["training_input_approved"] is False
            and sample["inference_input_approved"] is False,
            "Unexpected general authorization"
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
            and batch["action_is_pad"][0, 1:].all().item()
            and not batch["action"][:, 1:].count_nonzero().item(),
            "Invalid first-action supervision"
        )

        samples[packet] = batch

        print("PASS:", packet)

    section("3. LOAD AND FREEZE PRETRAINED SMOLVLA")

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
        backbone_before == training["backbone_final"],
        "Pretrained fingerprint mismatch"
    )

    projection = policy.model.state_proj

    require(
        isinstance(projection, torch.nn.Linear)
        and projection.in_features == 32
        and projection.out_features == 960,
        "Unexpected projection dimensions"
    )

    print("PASS: pretrained fingerprint verified")

    section("4. LOAD ALL THREE LEARNED CHECKPOINTS")

    adapters = {}
    adapter_before = {}
    checkpoint_hashes = {}

    for name in CONDITIONS:

        result = training["results"][name]

        path = Path(result["checkpoint_path"])

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        require(
            actual_hash == result["checkpoint_sha256"],
            "Checkpoint file integrity failure: " + name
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
            == result["final_adapter_fingerprint"],
            "Learned parameter mismatch: " + name
        )

        adapters[name] = adapter

        adapter_before[name] = actual_fingerprint

        checkpoint_hashes[name] = actual_hash

        print("PASS:", name, "| checkpoint verified")

    @contextmanager
    def condition_projection(adapter, ids):

        require(
            not projection._forward_hooks,
            "Unexpected existing hook"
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
                "Invalid reasoning conditioning"
            )

            return output + delta.to(
                device=output.device,
                dtype=output.dtype
            )

        handle = projection.register_forward_hook(
            inject
        )

        try:

            yield

            require(
                calls["count"] == 1,
                "Unexpected projection call count"
            )

        finally:

            handle.remove()

        require(
            not projection._forward_hooks,
            "Residual conditioning hook"
        )

    forward_count = 0
    cache_hits = 0

    def evaluate(entry, adapter=None, ids=None):

        nonlocal forward_count

        batch = clone_batch(
            samples[entry["packet_id"]]
        )

        prepared = policy.prepare_action(
            clone_batch(batch)
        )

        require(
            prepared.shape == (1, 50, 32),
            "Unexpected padded action dimensions"
        )

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(entry["noise_seed"])

        noise = torch.randn(
            prepared.shape,
            dtype=prepared.dtype,
            device=prepared.device,
            generator=generator
        )

        time_tensor = torch.full(
            (1,),
            entry["flow_matching_time"],
            dtype=prepared.dtype,
            device=prepared.device
        )

        with torch.no_grad():

            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16
            ):

                if adapter is None:

                    loss, _ = policy.forward(
                        batch,
                        noise=noise,
                        time=time_tensor,
                        reduction="mean"
                    )

                else:

                    reasoning_ids = torch.tensor(
                        [ids], dtype=torch.long
                    )

                    with condition_projection(
                        adapter, reasoning_ids
                    ):

                        loss, _ = policy.forward(
                            batch,
                            noise=noise,
                            time=time_tensor,
                            reduction="mean"
                        )

        require(
            loss.ndim == 0
            and torch.isfinite(loss).item(),
            "Invalid native intervention loss"
        )

        forward_count += 1

        return float(loss.item())

    section("5. EXECUTE MATCHED REASONING INTERVENTIONS")

    results = {}

    max_reproduction_error = 0.0

    for schedule_name, schedule in schedules.items():

        print("\nSCHEDULE:", schedule_name)

        results[schedule_name] = {}

        for entry in schedule:

            packet = entry["packet_id"]

            disabled = evaluate(entry)

            record = {
                "noise_seed": entry["noise_seed"],
                "flow_matching_time":
                    entry["flow_matching_time"],
                "conditioning_disabled": disabled,
                "adapters": {},
            }

            if schedule_name == "original":

                expected = training["results"][
                    "baseline"
                ]["evaluation_losses"][packet]

                error = abs(disabled - expected)

                max_reproduction_error = max(
                    max_reproduction_error, error
                )

                require(
                    error <= 1e-6,
                    "Original baseline loss not reproduced"
                )

            for adapter_name, adapter in adapters.items():

                losses = {}
                cache = {}

                for input_name in CONDITIONS:

                    ids = tuple(
                        configs[input_name][
                            "reasoning_assignments"
                        ][packet]
                    )

                    require(
                        len(ids) == 5
                        and all(
                            type(i) is int and 0 < i < size
                            for i, size in zip(ids, vocab_sizes)
                        ),
                        "Invalid intervention reasoning IDs"
                    )

                    if ids in cache:

                        cache_hits += 1

                    else:

                        cache[ids] = evaluate(
                            entry, adapter, ids
                        )

                    losses[input_name] = cache[ids]

                losses["conditioning_disabled"] = disabled

                record["adapters"][adapter_name] = losses

                if schedule_name == "original":

                    expected = training["results"][
                        adapter_name
                    ]["evaluation_losses"][packet]

                    error = abs(
                        losses[adapter_name] - expected
                    )

                    max_reproduction_error = max(
                        max_reproduction_error, error
                    )

                    require(
                        error <= 1e-6,
                        "Original trained loss not reproduced: "
                        + adapter_name
                    )

                print(
                    schedule_name,
                    "|", packet,
                    "| Adapter:", adapter_name,
                    "| F:", f"{losses['factual']:.8f}",
                    "| S:", f"{losses['shuffled']:.8f}",
                    "| C:", f"{losses['constant']:.8f}",
                    "| Off:", f"{disabled:.8f}",
                    flush=True
                )

            results[schedule_name][packet] = record

    print("PASS: original comparative losses reproduced")

    print(
        "Maximum reproduction error:",
        max_reproduction_error
    )

    section("6. CALCULATE WITHIN-ADAPTER LOSS MATRICES")

    summaries = {}

    for schedule_name, records in results.items():

        summaries[schedule_name] = {}

        print("\nSCHEDULE:", schedule_name)

        for adapter_name in CONDITIONS:

            rows = [
                record["adapters"][adapter_name]
                for record in records.values()
            ]

            means = {
                name: mean(row[name] for row in rows)
                for name in (
                    "factual",
                    "shuffled",
                    "constant",
                    "conditioning_disabled",
                )
            }

            summaries[schedule_name][adapter_name] = {
                "mean_losses": means,
                "shuffled_minus_factual":
                    means["shuffled"] - means["factual"],
                "constant_minus_factual":
                    means["constant"] - means["factual"],
                "disabled_minus_factual":
                    means["conditioning_disabled"]
                    - means["factual"],
                "factual_beats_shuffled_count": sum(
                    row["factual"] < row["shuffled"]
                    for row in rows
                ),
                "factual_beats_constant_count": sum(
                    row["factual"] < row["constant"]
                    for row in rows
                ),
            }

            print(
                f"{adapter_name.upper():10s}",
                f"| Factual={means['factual']:.9f}",
                f"| Shuffled={means['shuffled']:.9f}",
                f"| Constant={means['constant']:.9f}",
                f"| Disabled={means['conditioning_disabled']:.9f}"
            )

    section("7. CALCULATE POOLED INTERVENTION EFFECTS")

    pooled = {}

    for adapter_name in CONDITIONS:

        rows = [
            record["adapters"][adapter_name]
            for records in results.values()
            for record in records.values()
        ]

        gaps = [
            row["shuffled"] - row["factual"]
            for row in rows
        ]

        constant_gaps = [
            row["constant"] - row["factual"]
            for row in rows
        ]

        disabled_gaps = [
            row["conditioning_disabled"] - row["factual"]
            for row in rows
        ]

        pooled[adapter_name] = {
            "evaluation_cases": len(rows),
            "unique_train_transitions": 7,
            "mean_shuffled_minus_factual": mean(gaps),
            "mean_constant_minus_factual":
                mean(constant_gaps),
            "mean_disabled_minus_factual":
                mean(disabled_gaps),
            "factual_beats_shuffled": sum(
                value > 0 for value in gaps
            ),
            "factual_loses_to_shuffled": sum(
                value < 0 for value in gaps
            ),
            "factual_shuffled_ties": sum(
                value == 0 for value in gaps
            ),
            "factual_beats_constant": sum(
                value > 0 for value in constant_gaps
            ),
        }

        print(
            adapter_name.upper(),
            "| S-F:", mean(gaps),
            "| C-F:", mean(constant_gaps),
            "| Off-F:", mean(disabled_gaps),
            "| F beats S:",
            pooled[adapter_name]["factual_beats_shuffled"],
            "/", len(rows)
        )

    section("8. VERIFY ALL PARAMETER INTEGRITY")

    backbone_after = fingerprint(policy)

    require(
        backbone_after == backbone_before,
        "Pretrained parameter integrity failed"
    )

    for name, adapter in adapters.items():

        require(
            fingerprint(adapter) == adapter_before[name],
            "Learned adapter parameters changed"
        )

        require(
            all(
                not p.requires_grad and p.grad is None
                for p in adapter.parameters()
            ),
            "Unexpected adapter gradients"
        )

        print("PASS:", name, "| learned parameters unchanged")

    require(
        all(
            not p.requires_grad and p.grad is None
            for p in policy.parameters()
        ),
        "Unexpected pretrained gradients"
    )

    require(
        not projection._forward_hooks,
        "Residual state projection hook"
    )

    print("PASS: all pretrained parameters unchanged")
    print("PASS: no optimizer updates")
    print("Actual native forward calls:", forward_count)
    print("Duplicate evaluation cache hits:", cache_hits)

    section("9. PRESERVE INTERVENTION EVIDENCE")

    report = {
        "day": 40,
        "block": 2,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "FIXED_ADAPTER_INTERVENTIONS_COMPLETED",
        "evaluation_split": "train",
        "unique_train_transitions": 7,
        "evaluation_schedules": schedules,
        "checkpoint_hashes": checkpoint_hashes,
        "adapter_fingerprints": adapter_before,
        "backbone_before": backbone_before,
        "backbone_after": backbone_after,
        "all_parameters_unchanged": True,
        "original_results_reproduced": True,
        "max_reproduction_error": max_reproduction_error,
        "per_sample_results": results,
        "schedule_summaries": summaries,
        "pooled_intervention_effects": pooled,
        "actual_forward_calls": forward_count,
        "duplicate_evaluation_cache_hits": cache_hits,
        "additional_optimizer_steps": 0,
        "arc_evaluated": False,
        "cpsr_evaluated": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "limitations": [
            "Seven shared TRAIN transitions",
            "Two deterministic noise-time schedules",
            "Additional schedule changes both noise and time",
            "One learned checkpoint per training condition",
            "One fixed shuffled assignment",
            "Offline reference reasoning",
            "Disabled conditioning means no adapter hook",
            "Native loss rather than action-space faithfulness",
            "No held-out or manipulation performance evaluation",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")

    print("PASS: intervention evidence saved")
    print("Output:", OUT.relative_to(ROOT))


def supervisor():

    section("DAY 40 — GUARDED FIXED-ADAPTER INTERVENTIONS")

    require(
        git("rev-parse", "--short", "HEAD") == "1e6b532",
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

        print("BLOCKED: insufficient RAM")
        return 2

    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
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

        print("INTERVENTION EXPERIMENT NOT VERIFIED")
        return 1

    require(OUT.is_file(), "Missing experimental evidence")

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "FIXED_ADAPTER_INTERVENTIONS_COMPLETED"
        and report["additional_optimizer_steps"] == 0,
        "Unexpected evidence status"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Additional optimizer steps: ZERO")
    print("General training readiness: FALSE")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:
        worker()

    else:
        sys.exit(supervisor())
