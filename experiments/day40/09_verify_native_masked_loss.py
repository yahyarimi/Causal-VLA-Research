"""Day 40 Block 2: genuine native masked-loss verification.

Compare native loss reductions with an independent calculation
from the actual unreduced flow-matching loss tensor.

No adapter injection, backward pass, or optimizer update.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYTHONUNBUFFERED"] = "1"

from pathlib import Path
from unittest.mock import patch
import sys
import json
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
    "outputs/day40/09_verify_native_masked_loss.json"
)

PACKET = "task00_demo_0_slot1_t0019"

GIB = 1024 ** 3


def worker():

    import torch

    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    first_action = importlib.import_module(
        "08_first_action_supervision"
    )

    clone_batch = importlib.import_module(
        "03_native_preprocessor_integration"
    ).clone_batch

    torch.set_num_threads(2)

    require(not OUT.exists(), "Evidence already exists")

    section("1. RECOVER FIRST-ACTION SUPERVISION")

    dataset = first_action.FirstActionPilotDataset()

    sample = dataset.get_batch(PACKET)

    batch = sample["native_batch"]

    require(
        batch["action"].shape == (1, 50, 7),
        "Unexpected action shape"
    )

    mask = batch["action_is_pad"]

    require(
        mask.shape == (1, 50)
        and mask.dtype == torch.bool,
        "Invalid action mask"
    )

    require(
        not mask[0, 0].item()
        and mask[0, 1:].all().item(),
        "Incorrect first-action supervision mask"
    )

    require(
        torch.count_nonzero(
            batch["action"][:, 1:, :]
        ).item() == 0,
        "Nonzero masked action placeholders"
    )

    require(
        sample["training_input_approved"] is False
        and sample["inference_input_approved"] is False,
        "Unexpected authorization"
    )

    print("Packet:", PACKET)
    print("Action shape:", list(batch["action"].shape))
    print("Valid positions:", int((~mask).sum()))
    print("Masked positions:", int(mask.sum()))
    print("PASS: temporally restricted batch recovered")

    section("2. LOAD AND FREEZE PRETRAINED SMOLVLA")

    policy = SmolVLAPolicy.from_pretrained(
        str(previous.CHECKPOINT),
        config=dataset.config,
        local_files_only=True,
        strict=True
    )

    policy.eval()
    policy.requires_grad_(False)
    policy.zero_grad(set_to_none=True)

    require(
        all(
            not p.requires_grad
            for p in policy.parameters()
        ),
        "Unfrozen pretrained parameter"
    )

    backbone_before = fingerprint(policy)

    prior = json.loads(previous.OUT.read_text())

    require(
        backbone_before == prior["backbone_before"],
        "Pretrained parameter fingerprint mismatch"
    )

    print("PASS: genuine pretrained model loaded")
    print("PASS: pretrained parameter fingerprint verified")

    section("3. PREPARE MATCHED FLOW-MATCHING INPUTS")

    prepared = policy.prepare_action(
        clone_batch(batch)
    )

    require(
        prepared.shape == (1, 50, 32),
        "Unexpected padded action shape"
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(220709)

    noise = torch.randn(
        prepared.shape,
        dtype=prepared.dtype,
        device=prepared.device,
        generator=generator
    )

    time_tensor = torch.full(
        (1,),
        0.5,
        dtype=prepared.dtype,
        device=prepared.device
    )

    del prepared

    print("PASS: deterministic noise and flow-matching time")

    section("4. CAPTURE ACTUAL UNREDUCED NATIVE LOSSES")

    original_forward = policy.model.forward

    def run_native(reduction):

        captured = []

        def capture_forward(*args, **kwargs):

            losses = original_forward(*args, **kwargs)

            require(
                isinstance(losses, torch.Tensor),
                "Native model did not return a loss tensor"
            )

            captured.append(
                losses.detach().cpu().clone()
            )

            return losses

        # SmolVLAPolicy calls model.forward directly.
        # Temporarily capture that method's actual output.
        # The original method is restored on context exit.
        with patch.object(
            policy.model,
            "forward",
            new=capture_forward
        ):

            with torch.no_grad():

                with torch.autocast(
                    device_type="cpu",
                    dtype=torch.bfloat16
                ):

                    loss, details = policy.forward(
                        clone_batch(batch),
                        noise=noise.clone(),
                        time=time_tensor.clone(),
                        reduction=reduction
                    )

        require(
            len(captured) == 1,
            "Unexpected native forward call count"
        )

        raw = captured[0]

        require(
            raw.ndim == 3
            and raw.shape[:2] == (1, 50)
            and raw.shape[2] >= 7,
            "Unexpected native loss tensor dimensions"
        )

        require(
            torch.isfinite(raw).all().item(),
            "Nonfinite unreduced native losses"
        )

        require(
            torch.isfinite(loss).all().item(),
            "Nonfinite reduced native loss"
        )

        return loss.detach().cpu(), raw, details

    mean_loss, raw_mean, mean_details = run_native(
        "mean"
    )

    require(
        mean_loss.ndim == 0,
        "Mean reduction did not produce a scalar"
    )

    print("Raw native loss shape:", list(raw_mean.shape))
    print("Raw native loss dtype:", str(raw_mean.dtype))
    print("Native masked mean loss:", mean_loss.item())

    section("5. INDEPENDENTLY RECOMPUTE MASKED LOSS")

    # Only position 0 and the original seven action
    # components may contribute to the masked objective.
    first_losses = raw_mean[0, 0, :7]

    manual_first = float(
        first_losses.double().sum().item() / 7
    )

    full_placeholder_mean = float(
        raw_mean[0, :, :7].double().mean().item()
    )

    actual_mean = float(mean_loss.item())

    absolute_error = abs(
        actual_mean - manual_first
    )

    # Account for the precision of the native reduction.
    tolerance = max(
        1e-6,
        4 * torch.finfo(mean_loss.dtype).eps
        * abs(manual_first)
    )

    require(
        absolute_error <= tolerance,
        "Native masked mean disagrees with manual loss"
    )

    print("First-position component losses:")
    print(first_losses.tolist())

    print("Manual first-action loss:", manual_first)
    print("Native first-action loss:", actual_mean)
    print("Absolute calculation error:", absolute_error)
    print("Comparison tolerance:", tolerance)

    print(
        "Full placeholder-chunk diagnostic mean:",
        full_placeholder_mean
    )

    print("PASS: native denominator is seven")
    print("PASS: first-position loss independently verified")

    section("6. VERIFY NATIVE PER-SAMPLE REDUCTION")

    sample_loss, raw_none, none_details = run_native(
        "none"
    )

    require(
        sample_loss.shape == (1,),
        "Per-sample reduction shape mismatch"
    )

    require(
        raw_mean.dtype == raw_none.dtype
        and torch.equal(raw_mean, raw_none),
        "Repeated raw loss tensors differ"
    )

    require(
        abs(
            float(sample_loss[0].item())
            - manual_first
        ) <= tolerance,
        "Per-sample reduction disagrees with manual loss"
    )

    require(
        abs(
            float(sample_loss[0].item())
            - actual_mean
        ) <= tolerance,
        "Mean and per-sample reductions disagree"
    )

    print(
        "Native per-sample loss:",
        sample_loss.tolist()
    )

    print("PASS: exact repeated unreduced losses")
    print("PASS: native mean and none reductions agree")

    section("7. VERIFY PARAMETER INTEGRITY")

    backbone_after = fingerprint(policy)

    require(
        backbone_after == backbone_before,
        "Pretrained parameters changed"
    )

    require(
        all(
            p.grad is None
            for p in policy.parameters()
        ),
        "Unexpected pretrained gradients"
    )

    require(
        policy.model.forward == original_forward,
        "Temporary forward capture was not restored"
    )

    print("PASS: all pretrained parameters unchanged")
    print("PASS: no gradients accumulated")
    print("PASS: original native forward restored")

    section("8. SAVE EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 2,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "NATIVE_FIRST_ACTION_MASKED_LOSS_VERIFIED",
        "packet_id": PACKET,
        "compute_device": "cpu",
        "autocast_dtype": "bfloat16",
        "noise_seed": 220709,
        "flow_matching_time": 0.5,
        "raw_native_loss_shape": list(raw_mean.shape),
        "raw_native_loss_dtype": str(raw_mean.dtype),
        "valid_action_positions": 1,
        "masked_action_positions": 49,
        "supervised_action_components": 7,
        "first_position_component_losses":
            first_losses.tolist(),
        "manual_first_action_loss": manual_first,
        "native_masked_mean_loss": actual_mean,
        "native_per_sample_loss":
            float(sample_loss[0].item()),
        "absolute_calculation_error": absolute_error,
        "comparison_tolerance": tolerance,
        "full_placeholder_chunk_diagnostic_mean":
            full_placeholder_mean,
        "repeated_unreduced_loss_exact": True,
        "mean_and_none_reductions_verified": True,
        "backbone_before": backbone_before,
        "backbone_after": backbone_after,
        "pretrained_parameters_unchanged": True,
        "temporary_capture_restored": True,
        "future_expert_actions_supplied": False,
        "adapter_injection": False,
        "backward_executed": False,
        "optimizer_steps": 0,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "limitations": [
            "Single TRAIN sample",
            "Fixed noise and flow-matching time",
            "Masked placeholders can influence model computation",
            "No adapter learning or performance evaluation",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: native masked-loss evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Additional optimizer steps: ZERO")


def supervisor():

    section("DAY 40 BLOCK 2 — GUARDED NATIVE MASKED LOSS")

    require(
        git("rev-parse", "--short", "HEAD")
        == "04d962f",
        "Unexpected Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    require(not OUT.exists(), "Evidence already exists")

    available = (
        psutil.virtual_memory().available / GIB
    )

    print(
        "Initial available RAM GiB:",
        round(available, 2),
        flush=True
    )

    if available < 8.0:

        print("BLOCKED: insufficient initial RAM")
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

    if memory_guard or code != 0:

        print("EXPERIMENT NOT VERIFIED")
        return 1

    require(
        OUT.is_file(),
        "Experimental evidence missing"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "NATIVE_FIRST_ACTION_MASKED_LOSS_VERIFIED",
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
