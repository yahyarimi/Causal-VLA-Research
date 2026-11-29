"""Day 40 Block 2: matched comparative adapter optimization.

Seven TRAIN transitions, three trainable adapters, 21 updates.
Offline reference-conditioned first-action supervision only.
No general training or runtime inference authorization.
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
import gc
import json
import math
import hashlib
import tempfile
import subprocess
import importlib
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

OUT = ROOT / (
    "outputs/day40/11_comparative_adapter_training.json"
)

CHECKPOINT_DIR = (
    Path.home()
    / "msc_thesis/checkpoints/day40_offline_pilot"
    / "11_comparative_adapters"
)

GIB = 1024 ** 3

CONDITIONS = (
    "constant",
    "shuffled",
    "factual",
)


def worker():

    import torch

    from safetensors.torch import save_file, load_file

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

    require(
        not CHECKPOINT_DIR.exists(),
        "Comparative checkpoints already exist"
    )

    section("1. RECOVER PREDEFINED COMPARATIVE PROTOCOL")

    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)

    require(
        protocol["status"]
        == "MATCHED_REASONING_PROTOCOL_PREDEFINED",
        "Comparative protocol not verified"
    )

    require(
        protocol["optimizer"] == "SGD"
        and protocol["learning_rate"] == 1e-4
        and protocol["momentum"] == 0.0
        and protocol["weight_decay"] == 0.0
        and protocol["epochs"] == 1
        and protocol["batch_size"] == 1,
        "Unexpected optimization protocol"
    )

    require(
        protocol["evaluation_split"] == "train"
        and protocol["planned_total_optimizer_steps"] == 21,
        "Unexpected experimental scope"
    )

    configurations = protocol["configurations"]

    training_schedule = protocol["training_schedule"]

    evaluation_schedule = protocol["evaluation_schedule"]

    packets = [
        entry["packet_id"]
        for entry in evaluation_schedule
    ]

    require(
        len(packets) == 7
        and len(set(packets)) == 7
        and len(training_schedule) == 7
        and {
            entry["packet_id"]
            for entry in training_schedule
        } == set(packets),
        "Incomplete matched schedules"
    )

    vocab_sizes = tuple(
        protocol["vocab_sizes"]
    )

    require(
        vocab_sizes == (5, 4, 5, 6, 5),
        "Unexpected adapter vocabulary dimensions"
    )

    print("PASS: committed comparative protocol recovered")
    print("TRAIN samples:", len(packets))
    print("Planned optimizer updates: 21")

    section("2. PREPARE SEVEN MATCHED NATIVE BATCHES")

    dataset = first_action.FirstActionPilotDataset()

    samples = {}

    for packet in packets:

        sample = dataset.get_batch(packet)

        batch = sample["native_batch"]

        require(
            sample["reasoning_ids"][0].tolist()
            == configurations["factual"][
                "reasoning_assignments"
            ][packet],
            "Factual reference mismatch"
        )

        require(
            batch["action"].shape == (1, 50, 7)
            and batch["action_is_pad"].shape == (1, 50)
            and not batch["action_is_pad"][0, 0].item()
            and batch["action_is_pad"][0, 1:].all().item(),
            "Incorrect first-action supervision"
        )

        require(
            torch.count_nonzero(
                batch["action"][:, 1:, :]
            ).item() == 0,
            "Masked expert-action leakage"
        )

        require(
            sample["training_input_approved"] is False
            and sample["inference_input_approved"] is False,
            "Unexpected general authorization"
        )

        samples[packet] = sample

        print("PASS:", packet)

    section("3. LOAD ONE FROZEN PRETRAINED POLICY")

    policy = SmolVLAPolicy.from_pretrained(
        str(previous.CHECKPOINT),
        config=dataset.config,
        local_files_only=True,
        strict=True
    )

    policy.eval()
    policy.requires_grad_(False)
    policy.zero_grad(set_to_none=True)

    backbone_initial = fingerprint(policy)

    previous_report = json.loads(
        previous.OUT.read_text()
    )

    require(
        backbone_initial
        == previous_report["backbone_before"],
        "Pretrained parameter fingerprint mismatch"
    )

    projection = policy.model.state_proj

    require(
        isinstance(projection, torch.nn.Linear)
        and projection.in_features == 32
        and projection.out_features == 960,
        "Unexpected state projection"
    )

    frozen_parameters = list(policy.parameters())

    frozen_ids = {
        id(parameter)
        for parameter in frozen_parameters
    }

    frozen_storage = {
        parameter.untyped_storage().data_ptr()
        for parameter in frozen_parameters
        if parameter.numel()
    }

    require(
        all(
            not p.requires_grad
            for p in frozen_parameters
        ),
        "Pretrained policy not fully frozen"
    )

    print("PASS: real pretrained policy loaded")
    print("PASS: all pretrained parameters frozen")
    print("Pretrained SHA-256:", backbone_initial["sha256"])

    @contextmanager
    def offline_condition(adapter, reasoning_ids):

        # Experiment-local hook only. Historical runtime
        # adapter entrypoints remain unchanged and denied.

        require(
            not projection._forward_hooks,
            "Unexpected existing state projection hook"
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

            require(
                isinstance(output, torch.Tensor)
                and output.shape == (1, 960),
                "Unexpected state projection output"
            )

            delta = adapter(reasoning_ids)

            require(
                delta.shape == output.shape
                and torch.isfinite(delta).all().item(),
                "Invalid adapter conditioning"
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
                "Unexpected state projection call count"
            )

        finally:

            handle.remove()

        require(
            not projection._forward_hooks,
            "Conditioning hook was not removed"
        )

    def get_ids(condition, packet):

        ids = configurations[condition][
            "reasoning_assignments"
        ][packet]

        require(
            len(ids) == 5
            and all(
                type(i) is int and 0 < i < size
                for i, size in zip(ids, vocab_sizes)
            ),
            "Invalid reasoning assignment"
        )

        return torch.tensor(
            [ids], dtype=torch.long
        )

    def native_loss(entry, adapter=None, condition=None):

        packet = entry["packet_id"]

        batch = clone_batch(
            samples[packet]["native_batch"]
        )

        prepared = policy.prepare_action(
            clone_batch(batch)
        )

        require(
            prepared.shape == (1, 50, 32),
            "Unexpected native padded action shape"
        )

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(entry["noise_seed"])

        noise = torch.randn(
            prepared.shape,
            generator=generator,
            dtype=prepared.dtype,
            device=prepared.device
        )

        time_tensor = torch.full(
            (1,),
            entry["flow_matching_time"],
            dtype=prepared.dtype,
            device=prepared.device
        )

        del prepared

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

                ids = get_ids(condition, packet)

                with offline_condition(adapter, ids):

                    loss, _ = policy.forward(
                        batch,
                        noise=noise,
                        time=time_tensor,
                        reduction="mean"
                    )

        require(
            loss.ndim == 0
            and torch.isfinite(loss).item(),
            "Invalid native first-action loss"
        )

        return loss

    def evaluate(adapter=None, condition=None):

        if adapter is not None:

            adapter.eval()

        losses = {}

        with torch.no_grad():

            for entry in evaluation_schedule:

                packet = entry["packet_id"]

                loss = native_loss(
                    entry,
                    adapter=adapter,
                    condition=condition
                )

                value = float(loss.item())

                losses[packet] = value

                print(
                    "EVAL:", packet,
                    "| Loss:", f"{value:.9f}",
                    flush=True
                )

        mean = math.fsum(losses.values()) / len(losses)

        require(
            math.isfinite(mean),
            "Nonfinite mean evaluation loss"
        )

        return losses, mean

    section("4. EVALUATE FROZEN SMOLVLA BASELINE")

    baseline_losses, baseline_mean = evaluate()

    require(
        baseline_mean > 0,
        "Invalid baseline evaluation mean"
    )

    print("Baseline mean loss:", baseline_mean)

    results = {
        "baseline": {
            "trainable_parameters": 0,
            "optimizer_steps": 0,
            "evaluation_losses": baseline_losses,
            "mean_evaluation_loss": baseline_mean,
        }
    }

    initial_adapter_fingerprint = None

    CHECKPOINT_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    def train_condition(condition, stage):

        nonlocal initial_adapter_fingerprint

        section(
            "TRAIN CONDITION: " + condition.upper()
        )

        torch.manual_seed(
            protocol["adapter_initialization_seed"]
        )

        adapter = ReasoningStateAdapter(
            vocab_sizes=vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        adapter.train()

        parameters = list(adapter.parameters())

        parameter_ids = {
            id(p) for p in parameters
        }

        parameter_count = sum(
            p.numel() for p in parameters
        )

        require(
            parameter_count == 1000880,
            "Unexpected adapter parameter count"
        )

        require(
            len(parameter_ids) == len(parameters)
            and not parameter_ids.intersection(frozen_ids)
            and all(p.requires_grad for p in parameters),
            "Adapter parameter ownership failure"
        )

        require(
            not {
                p.untyped_storage().data_ptr()
                for p in parameters
                if p.numel()
            }.intersection(frozen_storage),
            "Adapter shares pretrained parameter storage"
        )

        before = fingerprint(adapter)

        if initial_adapter_fingerprint is None:

            initial_adapter_fingerprint = before

        require(
            before == initial_adapter_fingerprint,
            "Initial adapter parameters differ"
        )

        with torch.no_grad():

            for packet in packets:

                delta = adapter(
                    get_ids(condition, packet)
                )

                require(
                    torch.count_nonzero(delta).item() == 0,
                    "Initial adapter output is not zero"
                )

            # Confirm native zero-adapter identity using
            # a real matched evaluation forward pass.
            entry = evaluation_schedule[0]

            initial_loss = float(
                native_loss(
                    entry,
                    adapter=adapter,
                    condition=condition
                ).item()
            )

        require(
            abs(
                initial_loss
                - baseline_losses[entry["packet_id"]]
            ) <= 1e-6,
            "Zero-adapter baseline equivalence failed"
        )

        print("PASS: identical fresh adapter initialization")
        print("PASS: zero-initialization baseline equivalence")

        optimizer = torch.optim.SGD(
            parameters,
            lr=protocol["learning_rate"],
            momentum=0.0,
            weight_decay=0.0,
            foreach=False
        )

        optimizer_parameters = [
            p
            for group in optimizer.param_groups
            for p in group["params"]
        ]

        require(
            len(optimizer_parameters) == len(parameters)
            and {
                id(p) for p in optimizer_parameters
            } == parameter_ids,
            "Optimizer parameter allowlist mismatch"
        )

        print("PASS: optimizer exclusively owns adapter parameters")

        initial_parameters = {
            name: p.detach().clone()
            for name, p in adapter.named_parameters()
        }

        history = []

        for entry in training_schedule:

            optimizer.zero_grad(set_to_none=True)

            adapter.train()

            with torch.enable_grad():

                loss = native_loss(
                    entry,
                    adapter=adapter,
                    condition=condition
                )

                require(
                    loss.requires_grad,
                    "Native objective disconnected from adapter"
                )

                value = float(loss.detach().item())

                loss.backward()

            del loss

            require(
                all(
                    p.grad is None
                    for p in frozen_parameters
                ),
                "Frozen pretrained gradients detected"
            )

            squared_gradient_norm = 0.0

            upstream_nonzero = 0

            for name, parameter in adapter.named_parameters():

                if parameter.grad is None:

                    continue

                grad = parameter.grad.detach()

                require(
                    torch.isfinite(grad).all().item(),
                    "Nonfinite adapter gradient: " + name
                )

                squared_gradient_norm += float(
                    grad.float().square().sum().item()
                )

                if not name.startswith("projector.3."):

                    upstream_nonzero += int(
                        torch.count_nonzero(grad).item()
                    )

            gradient_norm = math.sqrt(
                squared_gradient_norm
            )

            require(
                math.isfinite(gradient_norm),
                "Invalid total adapter gradient norm"
            )

            if entry["step"] == 1:

                require(
                    gradient_norm > 0
                    and upstream_nonzero == 0,
                    "Unexpected initial adapter gradient pattern"
                )

            optimizer.step()

            require(
                all(
                    torch.isfinite(p).all().item()
                    for p in parameters
                ),
                "Nonfinite updated adapter parameter"
            )

            history.append({
                "step": entry["step"],
                "packet_id": entry["packet_id"],
                "reasoning_ids": get_ids(
                    condition,
                    entry["packet_id"]
                )[0].tolist(),
                "noise_seed": entry["noise_seed"],
                "flow_matching_time":
                    entry["flow_matching_time"],
                "native_loss_before_update": value,
                "gradient_norm": gradient_norm,
                "upstream_nonzero_gradient_elements":
                    upstream_nonzero,
            })

            print(
                f"{condition.upper()}",
                f"| Step {entry['step']}/7",
                f"| Loss={value:.9f}",
                f"| Grad={gradient_norm:.6f}",
                f"| Upstream nonzero={upstream_nonzero}",
                flush=True
            )

        require(
            len(history) == 7,
            "Unexpected optimizer update count"
        )

        optimizer.zero_grad(set_to_none=True)

        after = fingerprint(adapter)

        require(
            after != before,
            "Adapter parameters did not change"
        )

        update_norms = {}

        changed_tensors = []

        for name, parameter in adapter.named_parameters():

            difference = (
                parameter.detach()
                - initial_parameters[name]
            )

            update_norms[name] = float(
                difference.float().norm().item()
            )

            if not torch.equal(
                parameter.detach(),
                initial_parameters[name]
            ):

                changed_tensors.append(name)

        require(
            len(changed_tensors) > 0,
            "No actual learned parameter changes"
        )

        del initial_parameters

        print("PASS: seven genuine optimizer updates")
        print("Changed parameter tensors:", len(changed_tensors))

        section(
            "POST-TRAINING EVALUATION: "
            + condition.upper()
        )

        post_losses, post_mean = evaluate(
            adapter=adapter,
            condition=condition
        )

        reduction = (
            baseline_mean - post_mean
        )

        relative_reduction = (
            100.0 * reduction / baseline_mean
        )

        backbone_after = fingerprint(policy)

        require(
            backbone_after == backbone_initial,
            "Pretrained parameter integrity failure"
        )

        require(
            all(
                not p.requires_grad
                and p.grad is None
                for p in frozen_parameters
            ),
            "Frozen policy isolation failure"
        )

        require(
            not projection._forward_hooks,
            "Residual conditioning hook detected"
        )

        section(
            "SAVE AND RELOAD CHECKPOINT: "
            + condition.upper()
        )

        filename = condition + "_adapter.safetensors"

        checkpoint = stage / filename

        save_file(
            {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in adapter.state_dict().items()
            },
            str(checkpoint),
            metadata={
                "condition": condition,
                "optimizer_steps": "7",
                "scope": "offline_reference_pilot",
                "vocab_sizes": json.dumps(vocab_sizes),
            }
        )

        restored = ReasoningStateAdapter(
            vocab_sizes=vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        restored.load_state_dict(
            load_file(str(checkpoint), device="cpu"),
            strict=True
        )

        restored.eval()
        adapter.eval()

        require(
            fingerprint(restored) == after,
            "Learned checkpoint fingerprint mismatch"
        )

        conditioning_norms = {}

        with torch.no_grad():

            for packet in packets:

                ids = get_ids(condition, packet)

                expected = adapter(ids)
                actual = restored(ids)

                require(
                    torch.equal(expected, actual),
                    "Reloaded conditioning output mismatch"
                )

                conditioning_norms[packet] = float(
                    actual.norm().item()
                )

        checkpoint_sha = hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()

        print("PASS: learned checkpoint reload verified")
        print("PASS: pretrained parameters unchanged")
        print("Mean evaluation loss:", post_mean)
        print("Relative loss reduction (%):", relative_reduction)
        print("Checkpoint SHA-256:", checkpoint_sha)

        return {
            "trainable_parameters": parameter_count,
            "optimizer_steps": len(history),
            "training_history": history,
            "initial_adapter_fingerprint": before,
            "final_adapter_fingerprint": after,
            "changed_parameter_tensors": changed_tensors,
            "parameter_update_norms": update_norms,
            "upstream_parameters_changed": any(
                not name.startswith("projector.3.")
                for name in changed_tensors
            ),
            "zero_adapter_identity_verified": True,
            "baseline_reference_losses": baseline_losses,
            "mean_initial_evaluation_loss": baseline_mean,
            "evaluation_losses": post_losses,
            "mean_evaluation_loss": post_mean,
            "absolute_loss_reduction": reduction,
            "relative_loss_reduction_percent":
                relative_reduction,
            "conditioning_norms": conditioning_norms,
            "backbone_after": backbone_after,
            "checkpoint_path": str(
                CHECKPOINT_DIR / filename
            ),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_reload_verified": True,
        }

    with tempfile.TemporaryDirectory(
        dir=CHECKPOINT_DIR.parent
    ) as directory:

        stage = Path(directory) / "completed"
        stage.mkdir()

        for condition in CONDITIONS:

            results[condition] = train_condition(
                condition,
                stage
            )

            gc.collect()

        section("5. VERIFY COMPLETE EXPERIMENTAL INTEGRITY")

        total_steps = sum(
            result["optimizer_steps"]
            for result in results.values()
        )

        require(
            total_steps == 21,
            "Comparative optimizer budget mismatch"
        )

        require(
            all(
                results[name]["initial_adapter_fingerprint"]
                == initial_adapter_fingerprint
                for name in CONDITIONS
            ),
            "Matched initialization failure"
        )

        backbone_final = fingerprint(policy)

        require(
            backbone_final == backbone_initial,
            "Final pretrained parameter integrity failure"
        )

        require(
            not projection._forward_hooks,
            "Final conditioning hook cleanup failure"
        )

        print("PASS: all 21 optimizer updates completed")
        print("PASS: all initial adapter fingerprints identical")
        print("PASS: complete pretrained parameter integrity")

        section("6. COMPARE MATCHED EVALUATION RESULTS")

        for name in (
            "baseline", "constant", "shuffled", "factual"
        ):

            mean = results[name]["mean_evaluation_loss"]

            improvement = (
                100.0 * (baseline_mean - mean)
                / baseline_mean
            )

            print(
                f"{name.upper():10s}",
                f"| Mean loss: {mean:.9f}",
                f"| Reduction: {improvement:+.6f}%"
            )

        factual_mean = results["factual"][
            "mean_evaluation_loss"
        ]

        constant_gap = (
            results["constant"]["mean_evaluation_loss"]
            - factual_mean
        )

        shuffled_gap = (
            results["shuffled"]["mean_evaluation_loss"]
            - factual_mean
        )

        paired_differences = {}

        for control in ("constant", "shuffled"):

            differences = {
                packet: (
                    results[control]["evaluation_losses"][packet]
                    - results["factual"]["evaluation_losses"][packet]
                )
                for packet in packets
            }

            paired_differences[control] = {
                "per_packet_control_minus_factual": differences,
                "factual_lower_loss_count": sum(
                    value > 0
                    for value in differences.values()
                ),
                "factual_higher_loss_count": sum(
                    value < 0
                    for value in differences.values()
                ),
                "exact_tie_count": sum(
                    value == 0
                    for value in differences.values()
                ),
            }

        print("Constant minus factual loss:", constant_gap)
        print("Shuffled minus factual loss:", shuffled_gap)

        print(
            "Factual beats constant:",
            paired_differences["constant"][
                "factual_lower_loss_count"
            ],
            "/ 7"
        )

        print(
            "Factual beats shuffled:",
            paired_differences["shuffled"][
                "factual_lower_loss_count"
            ],
            "/ 7"
        )

        ranking = sorted(
            results,
            key=lambda name:
                results[name]["mean_evaluation_loss"]
        )

        print("Observed loss ranking:", " < ".join(ranking))

        section("7. PRESERVE COMPARATIVE EVIDENCE")

        report = {
            "day": 40,
            "block": 2,
            "starting_commit": git("rev-parse", "HEAD"),
            "status": "COMPARATIVE_OFFLINE_PILOT_COMPLETED",
            "protocol_sha256": hashlib.sha256(
                protocol_bytes
            ).hexdigest(),
            "vocabularies": protocol["vocabularies"],
            "configurations": configurations,
            "training_schedule": training_schedule,
            "evaluation_schedule": evaluation_schedule,
            "evaluation_split": "train",
            "compute_device": "cpu",
            "autocast_dtype": "bfloat16",
            "supervised_action_positions": 1,
            "optimizer": "SGD",
            "learning_rate": protocol["learning_rate"],
            "total_optimizer_steps": total_steps,
            "initialization_matched": True,
            "backbone_initial": backbone_initial,
            "backbone_final": backbone_final,
            "pretrained_parameters_unchanged": True,
            "results": results,
            "constant_minus_factual_loss": constant_gap,
            "shuffled_minus_factual_loss": shuffled_gap,
            "paired_differences": paired_differences,
            "observed_loss_ranking": ranking,
            "factual_lower_than_both_controls":
                constant_gap > 0 and shuffled_gap > 0,
            "comparative_pilot_completed": True,
            "general_training_authorized": False,
            "runtime_inference_authorized": False,
            "training_readiness": False,
            "held_out_generalization_verified": False,
            "causal_faithfulness_improvement_verified": False,
            "arc_evaluated": False,
            "cpsr_evaluated": False,
            "limitations": [
                "Seven TRAIN transitions only",
                "One training pass and initialization seed",
                "One fixed shuffled assignment",
                "Offline gold-reference reasoning",
                "Each control evaluated with its assigned IDs",
                "Evaluation noise differs but samples are shared",
                "Fixed flow-matching time of 0.5",
                "Masked placeholders can influence computation",
                "No action rollout or task-success evaluation",
            ],
        }

        require(
            not CHECKPOINT_DIR.exists(),
            "Checkpoint destination already exists"
        )

        stage.rename(CHECKPOINT_DIR)

        with OUT.open("x", encoding="utf-8") as f:

            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")

    print("PASS: three learned checkpoints preserved")
    print("Checkpoint directory:", CHECKPOINT_DIR)
    print("PASS: comparative evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Total optimizer steps:", total_steps)
    print("General training readiness: FALSE")


def supervisor():

    section("DAY 40 BLOCK 2 — GUARDED COMPARATIVE TRAINING")

    require(
        git("rev-parse", "--short", "HEAD")
        == "2f88daa",
        "Unexpected starting Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    require(not OUT.exists(), "Evidence already exists")

    require(
        not CHECKPOINT_DIR.exists(),
        "Checkpoint directory already exists"
    )

    available = (
        psutil.virtual_memory().available / GIB
    )

    print(
        "Initial available RAM GiB:",
        round(available, 2),
        flush=True
    )

    if available < 8.0:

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

    memory_guard = False
    peak_rss = 0.0
    minimum_available = available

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

            available = (
                psutil.virtual_memory().available / GIB
            )

            peak_rss = max(peak_rss, rss)

            minimum_available = min(
                minimum_available,
                available
            )

            if rss > 6.5 or available < 2.75:

                print(
                    "MEMORY GUARD: stopping worker",
                    f"RSS={rss:.2f} GiB",
                    f"Available={available:.2f} GiB",
                    flush=True
                )

                memory_guard = True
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
    print("Memory guard triggered:", memory_guard)
    print("Observed peak worker RSS GiB:", round(peak_rss, 3))
    print(
        "Minimum observed available RAM GiB:",
        round(minimum_available, 3)
    )

    if memory_guard or code != 0:

        print("COMPARATIVE EXPERIMENT NOT VERIFIED")
        return 1

    require(
        OUT.is_file()
        and CHECKPOINT_DIR.is_dir(),
        "Comparative artifacts missing"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "COMPARATIVE_OFFLINE_PILOT_COMPLETED"
        and report["total_optimizer_steps"] == 21,
        "Unexpected comparative evidence status"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Optimizer steps: 21")
    print("General training readiness: FALSE")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:

        worker()

    else:

        sys.exit(supervisor())
