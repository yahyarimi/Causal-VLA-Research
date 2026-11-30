"""Day 40 Block 3: exploratory reasoning-discriminative learning.

Matched factual and mismatched reasoning native-loss objective.
Seven additional optimizer updates from fresh initialization.
Offline TRAIN references only; no runtime authorization.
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
import tempfile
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
    "outputs/day40/13_reasoning_discriminative_training.json"
)

CHECKPOINT = (
    Path.home()
    / "msc_thesis/checkpoints/day40_offline_pilot"
    / "13_reasoning_discriminative_adapter.safetensors"
)

MARGIN = 0.02
LAMBDA = 0.25
GIB = 1024 ** 3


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
    require(not CHECKPOINT.exists(), "Checkpoint already exists")

    section("1. RECOVER MATCHED EXPERIMENTAL PROTOCOL")

    protocol_path = ROOT / (
        "outputs/day40/10_matched_reasoning_protocol.json"
    )

    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)

    historical = json.loads(
        (ROOT / (
            "outputs/day40/11_comparative_adapter_training.json"
        )).read_text()
    )

    interventions = json.loads(
        (ROOT / (
            "outputs/day40/12_within_adapter_interventions.json"
        )).read_text()
    )

    require(
        historical["status"]
        == "COMPARATIVE_OFFLINE_PILOT_COMPLETED",
        "Historical learning evidence missing"
    )

    require(
        interventions["status"]
        == "FIXED_ADAPTER_INTERVENTIONS_COMPLETED",
        "Intervention evidence missing"
    )

    require(
        hashlib.sha256(protocol_bytes).hexdigest()
        == historical["protocol_sha256"],
        "Protocol fingerprint mismatch"
    )

    require(
        protocol["optimizer"] == "SGD"
        and protocol["learning_rate"] == 1e-4
        and protocol["momentum"] == 0.0
        and protocol["weight_decay"] == 0.0
        and protocol["evaluation_split"] == "train",
        "Unexpected historical protocol"
    )

    configs = protocol["configurations"]
    schedule = protocol["training_schedule"]
    vocab_sizes = tuple(protocol["vocab_sizes"])

    packets = sorted(
        entry["packet_id"] for entry in schedule
    )

    require(
        len(packets) == len(set(packets)) == 7,
        "Unexpected TRAIN transition inventory"
    )

    require(
        [entry["step"] for entry in schedule]
        == list(range(1, 8)),
        "Invalid training schedule"
    )

    require(
        vocab_sizes == (5, 4, 5, 6, 5),
        "Unexpected vocabulary dimensions"
    )

    print("PASS: matched protocol recovered")
    print("Margin:", MARGIN)
    print("Discrimination weight:", LAMBDA)

    section("2. PREPARE FIRST-ACTION TRAIN BATCHES")

    dataset = first_action.FirstActionPilotDataset()

    samples = {}

    for packet in packets:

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
            and batch["action_is_pad"].shape == (1, 50)
            and not batch["action_is_pad"][0, 0].item()
            and batch["action_is_pad"][0, 1:].all().item()
            and batch["action"][:, 1:].count_nonzero().item() == 0,
            "Invalid temporal supervision"
        )

        require(
            configs["factual"]["reasoning_assignments"][packet]
            != configs["shuffled"]["reasoning_assignments"][packet],
            "Mismatched reference is identical to factual"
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
        backbone_before == historical["backbone_final"],
        "Pretrained fingerprint mismatch"
    )

    projection = policy.model.state_proj

    require(
        isinstance(projection, torch.nn.Linear)
        and projection.in_features == 32
        and projection.out_features == 960,
        "Unexpected projection dimensions"
    )

    frozen = list(policy.parameters())

    frozen_ids = {id(p) for p in frozen}

    frozen_storage = {
        p.untyped_storage().data_ptr()
        for p in frozen
        if p.numel()
    }

    print("PASS: pretrained model and fingerprint verified")

    section("4. LOAD FACTUAL-ONLY CONTROL CHECKPOINT")

    control_record = historical["results"]["factual"]

    control_path = Path(
        control_record["checkpoint_path"]
    )

    require(
        hashlib.sha256(
            control_path.read_bytes()
        ).hexdigest() == control_record["checkpoint_sha256"],
        "Factual control checkpoint hash mismatch"
    )

    control = ReasoningStateAdapter(
        vocab_sizes=vocab_sizes,
        hidden_size=960,
        embedding_dim=16
    ).cpu()

    control.load_state_dict(
        load_file(str(control_path), device="cpu"),
        strict=True
    )

    control.eval()
    control.requires_grad_(False)

    control_before = fingerprint(control)

    require(
        control_before
        == control_record["final_adapter_fingerprint"],
        "Factual control parameter mismatch"
    )

    print("PASS: previously learned factual adapter recovered")

    section("5. INITIALIZE REASONING-DISCRIMINATIVE ADAPTER")

    torch.manual_seed(
        protocol["adapter_initialization_seed"]
    )

    adapter = ReasoningStateAdapter(
        vocab_sizes=vocab_sizes,
        hidden_size=960,
        embedding_dim=16
    ).cpu()

    adapter.train()

    adapter_before = fingerprint(adapter)

    require(
        adapter_before
        == control_record["initial_adapter_fingerprint"],
        "Fresh initialization differs from historical control"
    )

    parameters = list(adapter.parameters())

    approved = {id(p) for p in parameters}

    require(
        len(approved) == len(parameters)
        and not approved.intersection(frozen_ids)
        and all(p.requires_grad for p in parameters)
        and sum(p.numel() for p in parameters) == 1000880,
        "Invalid optimizer parameter inventory"
    )

    require(
        not {
            p.untyped_storage().data_ptr()
            for p in parameters
            if p.numel()
        }.intersection(frozen_storage),
        "Shared pretrained parameter storage"
    )

    control_ids = {
        id(p) for p in control.parameters()
    }

    control_storage = {
        p.untyped_storage().data_ptr()
        for p in control.parameters()
        if p.numel()
    }

    require(
        not approved.intersection(control_ids)
        and not {
            p.untyped_storage().data_ptr()
            for p in parameters
            if p.numel()
        }.intersection(control_storage),
        "Control and candidate share parameters"
    )

    optimizer = torch.optim.SGD(
        parameters,
        lr=protocol["learning_rate"],
        momentum=0.0,
        weight_decay=0.0,
        foreach=False
    )

    actual_optimizer_parameters = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
    ]

    require(
        len(actual_optimizer_parameters) == len(parameters)
        and {
            id(p) for p in actual_optimizer_parameters
        } == approved,
        "Optimizer allowlist mismatch"
    )

    print("PASS: identical fresh initialization")
    print("PASS: optimizer exclusively owns new adapter")
    print("Trainable parameters: 1000880")

    @contextmanager
    def condition_projection(module, ids):

        require(
            not projection._forward_hooks,
            "Unexpected existing projection hook"
        )

        require(
            all(
                not p.requires_grad
                for p in projection.parameters()
            ),
            "Unfrozen pretrained projection"
        )

        calls = {"count": 0}

        def inject(layer, inputs, output):

            calls["count"] += 1

            delta = module(ids)

            require(
                delta.shape == output.shape == (1, 960)
                and torch.isfinite(delta).all().item(),
                "Invalid adapter conditioning"
            )

            return output + delta.to(
                device=output.device,
                dtype=output.dtype
            )

        handle = projection.register_forward_hook(inject)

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
            "Conditioning hook was not removed"
        )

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
            "Invalid reasoning IDs"
        )

        return torch.tensor([values], dtype=torch.long)

    forward_calls = 0

    def native_loss(entry, module=None, assignment=None):

        nonlocal forward_calls

        packet = entry["packet_id"]

        batch = clone_batch(samples[packet])

        prepared = policy.prepare_action(
            clone_batch(batch)
        )

        require(
            prepared.shape == (1, 50, 32),
            "Unexpected native action shape"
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

        t = torch.full(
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

            if module is None:

                loss, _ = policy.forward(
                    batch,
                    noise=noise,
                    time=t,
                    reduction="mean"
                )

            else:

                ids = get_ids(packet, assignment)

                with condition_projection(module, ids):

                    loss, _ = policy.forward(
                        batch,
                        noise=noise,
                        time=t,
                        reduction="mean"
                    )

        require(
            loss.ndim == 0
            and torch.isfinite(loss).item(),
            "Invalid native loss"
        )

        forward_calls += 1

        return loss

    section("6. EXECUTE PAIRED REASONING-DISCRIMINATIVE TRAINING")

    history = []

    for entry in schedule:

        optimizer.zero_grad(set_to_none=True)

        adapter.train()

        # Compute the negative-reference value without
        # retaining a second large backward graph.
        with torch.no_grad():

            negative_value = native_loss(
                entry, adapter, "shuffled"
            ).detach()

        with torch.enable_grad():

            factual = native_loss(
                entry, adapter, "factual"
            )

            require(
                factual.requires_grad,
                "Factual loss disconnected from adapter"
            )

            factual_value = float(factual.detach().item())
            shuffled_value = float(negative_value.item())

            margin_violation = (
                MARGIN + factual_value - shuffled_value
            )

            active = margin_violation > 0

            penalty = max(0.0, margin_violation)

            objective_value = (
                factual_value + LAMBDA * penalty
            )

            if entry["step"] == 1:

                require(
                    abs(factual_value - shuffled_value) <= 1e-6,
                    "Zero-initialization identity failed"
                )

                historical_first = control_record[
                    "training_history"
                ][0]["native_loss_before_update"]

                require(
                    abs(factual_value - historical_first) <= 1e-6,
                    "Historical initial loss not reproduced"
                )

            # Exact piecewise gradient of the hinge objective:
            # active: (1 + lambda) grad(L_F)
            #         - lambda grad(L_S)
            # inactive: grad(L_F)

            factual_weight = (
                1.0 + LAMBDA if active else 1.0
            )

            (factual_weight * factual).backward()

            del factual

            if active:

                shuffled = native_loss(
                    entry, adapter, "shuffled"
                )

                require(
                    shuffled.requires_grad,
                    "Shuffled loss disconnected from adapter"
                )

                require(
                    abs(
                        float(shuffled.detach().item())
                        - shuffled_value
                    ) <= 1e-6,
                    "Shuffled loss recomputation mismatch"
                )

                (-LAMBDA * shuffled).backward()

                del shuffled

        require(
            all(
                not p.requires_grad and p.grad is None
                for p in frozen
            ),
            "Pretrained parameter isolation failed"
        )

        gradient_squared = 0.0

        for name, parameter in adapter.named_parameters():

            if parameter.grad is None:

                continue

            require(
                torch.isfinite(parameter.grad).all().item(),
                "Nonfinite adapter gradient: " + name
            )

            gradient_squared += float(
                parameter.grad.detach()
                .float().square().sum().item()
            )

        gradient_norm = math.sqrt(gradient_squared)

        require(
            math.isfinite(gradient_norm) and gradient_norm > 0,
            "Missing or invalid candidate gradient"
        )

        optimizer.step()

        require(
            all(
                torch.isfinite(p).all().item()
                for p in parameters
            ),
            "Nonfinite learned parameters"
        )

        history.append({
            "step": entry["step"],
            "packet_id": entry["packet_id"],
            "noise_seed": entry["noise_seed"],
            "flow_matching_time": entry["flow_matching_time"],
            "factual_native_loss": factual_value,
            "shuffled_native_loss": shuffled_value,
            "shuffled_minus_factual":
                shuffled_value - factual_value,
            "margin_penalty": penalty,
            "margin_active": active,
            "total_objective": objective_value,
            "gradient_norm": gradient_norm,
        })

        print(
            f"STEP {entry['step']}/7",
            f"| F={factual_value:.8f}",
            f"| S={shuffled_value:.8f}",
            f"| Penalty={penalty:.8f}",
            f"| Total={objective_value:.8f}",
            f"| Grad={gradient_norm:.6f}",
            f"| Active={active}",
            flush=True
        )

    optimizer.zero_grad(set_to_none=True)

    require(
        len(history) == 7,
        "Unexpected optimizer step count"
    )

    adapter_after = fingerprint(adapter)

    require(
        adapter_after != adapter_before,
        "No actual candidate parameter changes"
    )

    adapter.eval()
    adapter.requires_grad_(False)

    print("PASS: seven genuine paired-objective optimizer updates")
    print(
        "Active margin steps:",
        sum(row["margin_active"] for row in history),
        "/ 7"
    )

    section("7. EVALUATE MATCHED NEW NOISE AND TIME CONDITIONS")

    evaluation = {}

    with torch.no_grad():

        for time_value in (0.5, 0.75):

            key = str(time_value)

            evaluation[key] = {}

            for index, packet in enumerate(packets):

                entry = {
                    "packet_id": packet,
                    "noise_seed": 401400 + index,
                    "flow_matching_time": time_value,
                }

                baseline_loss = float(
                    native_loss(entry).item()
                )

                record = {
                    **entry,
                    "baseline": baseline_loss,
                }

                for name, module in (
                    ("factual_only", control),
                    ("discriminative", adapter),
                ):

                    f = float(
                        native_loss(
                            entry, module, "factual"
                        ).item()
                    )

                    s = float(
                        native_loss(
                            entry, module, "shuffled"
                        ).item()
                    )

                    record[name] = {
                        "factual": f,
                        "shuffled": s,
                        "shuffled_minus_factual": s - f,
                        "margin_satisfied": s - f >= MARGIN,
                        "baseline_minus_factual": baseline_loss - f,
                    }

                    print(
                        f"TIME={time_value}",
                        "|", packet,
                        "|", name,
                        f"| F={f:.8f}",
                        f"| S={s:.8f}",
                        f"| Gap={s-f:+.8f}",
                        flush=True
                    )

                evaluation[key][packet] = record

    section("8. COMPARE FACTUAL LOSS AND REASONING SEPARATION")

    def summarize(records):

        summary = {
            "evaluation_cases": len(records),
            "baseline_mean": mean(
                r["baseline"] for r in records
            ),
        }

        for name in ("factual_only", "discriminative"):

            rows = [r[name] for r in records]

            factual_mean = mean(
                r["factual"] for r in rows
            )

            shuffled_mean = mean(
                r["shuffled"] for r in rows
            )

            summary[name] = {
                "mean_factual_loss": factual_mean,
                "mean_shuffled_loss": shuffled_mean,
                "mean_reasoning_gap":
                    shuffled_mean - factual_mean,
                "factual_beats_shuffled": sum(
                    r["shuffled_minus_factual"] > 0
                    for r in rows
                ),
                "margin_satisfied_count": sum(
                    r["margin_satisfied"] for r in rows
                ),
                "baseline_minus_factual":
                    summary["baseline_mean"] - factual_mean,
            }

        old = summary["factual_only"]
        new = summary["discriminative"]

        summary["factual_loss_improvement"] = (
            old["mean_factual_loss"]
            - new["mean_factual_loss"]
        )

        summary["shuffled_loss_increase"] = (
            new["mean_shuffled_loss"]
            - old["mean_shuffled_loss"]
        )

        summary["reasoning_gap_improvement"] = (
            new["mean_reasoning_gap"]
            - old["mean_reasoning_gap"]
        )

        return summary

    summaries = {}

    for key, records in evaluation.items():

        summaries[key] = summarize(
            list(records.values())
        )

    all_records = [
        record
        for records in evaluation.values()
        for record in records.values()
    ]

    summaries["pooled"] = summarize(all_records)

    for key, summary in summaries.items():

        print("\nEVALUATION:", key)

        print(
            "Baseline mean:",
            summary["baseline_mean"]
        )

        for name in ("factual_only", "discriminative"):

            result = summary[name]

            print(
                name.upper(),
                "| Factual:", result["mean_factual_loss"],
                "| Shuffled:", result["mean_shuffled_loss"],
                "| Gap:", result["mean_reasoning_gap"],
                "| F wins:", result["factual_beats_shuffled"],
                "/", summary["evaluation_cases"]
            )

        print(
            "Factual loss improvement:",
            summary["factual_loss_improvement"]
        )

        print(
            "Shuffled loss increase:",
            summary["shuffled_loss_increase"]
        )

        print(
            "Reasoning gap improvement:",
            summary["reasoning_gap_improvement"]
        )

    pooled = summaries["pooled"]

    gap_improved = (
        pooled["reasoning_gap_improvement"] > 0
    )

    factual_improved = (
        pooled["factual_loss_improvement"] > 0
    )

    print("\nReasoning gap improved:", gap_improved)
    print("Factual native loss improved:", factual_improved)

    section("9. VERIFY COMPLETE PARAMETER INTEGRITY")

    backbone_after = fingerprint(policy)

    require(
        backbone_after == backbone_before,
        "Pretrained parameter changes detected"
    )

    require(
        fingerprint(control) == control_before,
        "Historical factual control changed"
    )

    require(
        fingerprint(adapter) == adapter_after,
        "Candidate changed during evaluation"
    )

    require(
        all(
            p.grad is None and not p.requires_grad
            for module in (policy, control, adapter)
            for p in module.parameters()
        ),
        "Unexpected gradients after evaluation"
    )

    require(
        not projection._forward_hooks,
        "Residual projection hook"
    )

    print("PASS: pretrained parameters unchanged")
    print("PASS: historical factual checkpoint unchanged")
    print("PASS: candidate unchanged during evaluation")

    section("10. SAVE AND RELOAD LEARNED CANDIDATE")

    CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        dir=CHECKPOINT.parent
    ) as directory:

        path = Path(directory) / "adapter.safetensors"

        save_file(
            {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in adapter.state_dict().items()
            },
            str(path),
            metadata={
                "objective": "factual_native_plus_hinge",
                "lambda": str(LAMBDA),
                "margin": str(MARGIN),
                "optimizer_steps": "7",
                "scope": "offline_reference_pilot",
            }
        )

        restored = ReasoningStateAdapter(
            vocab_sizes=vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        restored.load_state_dict(
            load_file(str(path), device="cpu"),
            strict=True
        )

        restored.eval()

        require(
            fingerprint(restored) == adapter_after,
            "Learned candidate checkpoint mismatch"
        )

        with torch.no_grad():

            for packet in packets:

                for assignment in ("factual", "shuffled"):

                    ids = get_ids(packet, assignment)

                    require(
                        torch.equal(
                            adapter(ids),
                            restored(ids)
                        ),
                        "Reloaded candidate output mismatch"
                    )

        checkpoint_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        os.link(path, CHECKPOINT)

    print("PASS: learned candidate checkpoint verified")
    print("Checkpoint:", CHECKPOINT)
    print("Checkpoint SHA-256:", checkpoint_hash)

    section("11. PRESERVE EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 3,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "REASONING_DISCRIMINATIVE_PILOT_COMPLETED",
        "objective": "L_F + lambda * max(0, margin + L_F - L_S)",
        "lambda": LAMBDA,
        "margin": MARGIN,
        "protocol_sha256": hashlib.sha256(
            protocol_bytes
        ).hexdigest(),
        "vocabularies": protocol["vocabularies"],
        "optimizer": "SGD",
        "learning_rate": protocol["learning_rate"],
        "initialization_matched": True,
        "unique_train_transitions": 7,
        "evaluation_split": "train",
        "training_history": history,
        "evaluation_results": evaluation,
        "evaluation_summaries": summaries,
        "reasoning_gap_improved": gap_improved,
        "factual_native_loss_improved": factual_improved,
        "both_improved": gap_improved and factual_improved,
        "additional_optimizer_steps": len(history),
        "native_forward_calls": forward_calls,
        "backbone_before": backbone_before,
        "backbone_after": backbone_after,
        "control_fingerprint": control_before,
        "candidate_initial_fingerprint": adapter_before,
        "candidate_final_fingerprint": adapter_after,
        "checkpoint_path": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_reload_verified": True,
        "pretrained_parameters_unchanged": True,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "arc_evaluated": False,
        "cpsr_evaluated": False,
        "limitations": [
            "Exploratory objective selected after earlier results",
            "Seven shared TRAIN transitions",
            "One initialization and shuffled assignment",
            "New evaluation noise but no held-out observations",
            "Same evaluation noise across two flow-matching times",
            "Negative reasoning loss may be artificially increased",
            "No valid counterfactual action targets",
            "Offline reference reasoning only",
            "No action-space or task-success validation",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(
            report, f,
            indent=2,
            allow_nan=False
        )

        f.write("\n")

    print("PASS: discriminative experiment evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Native forward calls:", forward_calls)
    print("Additional optimizer updates: SEVEN")


def supervisor():

    section("DAY 40 BLOCK 3 — GUARDED DISCRIMINATIVE LEARNING")

    require(
        git("rev-parse", "--short", "HEAD") == "64e2576",
        "Unexpected starting Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    require(not OUT.exists(), "Evidence already exists")
    require(not CHECKPOINT.exists(), "Checkpoint already exists")

    available = psutil.virtual_memory().available / GIB

    print("Initial available RAM GiB:", round(available, 3))

    if available < 8.0:

        print("BLOCKED: insufficient RAM")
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

            available = (
                psutil.virtual_memory().available / GIB
            )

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

        print("DISCRIMINATIVE EXPERIMENT NOT VERIFIED")
        return 1

    require(
        OUT.is_file() and CHECKPOINT.is_file(),
        "Expected experimental artifacts missing"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "REASONING_DISCRIMINATIVE_PILOT_COMPLETED"
        and report["additional_optimizer_steps"] == 7,
        "Unexpected experimental evidence"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Additional optimizer updates: SEVEN")
    print("General training readiness: FALSE")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:
        worker()

    else:
        sys.exit(supervisor())
