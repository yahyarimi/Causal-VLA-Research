"""Day 40: real native-loss gradient verification.

Offline reference-conditioned feasibility experiment.
No optimizer, learned update, or runtime inference authorization.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYTHONUNBUFFERED"] = "1"

from pathlib import Path
import sys
import json
import hashlib
import importlib
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = ROOT / (
    "outputs/day40/05_real_semantic_native_gradient.json"
)

CHECKPOINT = (
    Path.home() / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    Path.home() / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    Path.home() / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

GIB = 1024 ** 3


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def section(title):

    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def parameter_fingerprint(module):

    """Hash parameter names, shapes, dtypes and raw bytes."""

    import torch

    digest = hashlib.sha256()
    tensors = 0
    elements = 0

    for name, parameter in sorted(
        module.named_parameters(),
        key=lambda item: item[0]
    ):

        tensor = parameter.detach().cpu().contiguous()

        metadata = json.dumps({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }, sort_keys=True).encode("utf-8")

        digest.update(metadata)
        digest.update(b"\x00")

        raw_bytes = (
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
        )

        digest.update(memoryview(raw_bytes))

        tensors += 1
        elements += tensor.numel()

    return {
        "sha256": digest.hexdigest(),
        "parameter_tensors": tensors,
        "parameter_elements": elements,
    }


def worker():

    import torch

    from lerobot.configs.policies import PreTrainedConfig

    from lerobot.policies.factory import (
        make_pre_post_processors,
    )

    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    interface = importlib.import_module(
        "04_offline_supervised_adapter_interface"
    )

    torch.set_num_threads(2)

    require(not OUT.exists(), "Evidence already exists")

    section("1. RECOVER VERIFIED OFFLINE REFERENCE")

    pilot = interface.OfflineReferencePilot()

    require(
        pilot.reasoning_ids.tolist()
        == [[3, 1, 3, 4, 2]],
        "Unexpected semantic IDs"
    )

    require(
        sum(
            p.numel()
            for p in pilot.adapter.parameters()
        ) == 1000880,
        "Unexpected adapter parameter count"
    )

    require(
        pilot.sample["training_input_approved"] is False
        and pilot.sample["inference_input_approved"] is False,
        "Unexpected general authorization"
    )

    print("Packet:", interface.PACKET)
    print("Semantic IDs:", pilot.reasoning_ids.tolist())
    print("PASS: bounded offline reference recovered")

    section("2. PREPARE REAL NATIVE SUPERVISION")

    config = PreTrainedConfig.from_pretrained(
        str(CHECKPOINT),
        local_files_only=True
    )

    config.device = "cpu"
    config.load_vlm_weights = False
    config.vlm_model_name = str(BACKBONE)

    require(
        int(config.chunk_size) == 50,
        "Incorrect action chunk size"
    )

    require(
        tuple(
            config.output_features["action"].shape
        ) == (7,),
        "Incorrect action dimension"
    )

    preprocessor, _ = make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME)
    )

    raw = {
        **pilot.sample["policy_inputs"],
        "action": pilot.sample[
            "supervision_targets"
        ]["action"].clone(),
    }

    batch = preprocessor(raw)

    batch["action_is_pad"] = pilot.sample[
        "supervision_targets"
    ]["action_is_pad"].clone()

    require(
        batch["action"].shape == (1, 50, 7),
        "Incorrect processed action shape"
    )

    require(
        batch["action_is_pad"].shape == (1, 50)
        and not batch["action_is_pad"].any().item(),
        "Unexpected action padding"
    )

    require(
        torch.isfinite(batch["action"]).all().item(),
        "Nonfinite expert targets"
    )

    require(
        not {
            "reasoning_ids",
            "reference_reasoning",
            "offline_gold_reasoning",
            "future_observations",
            "reward",
            "done",
        }.intersection(batch),
        "Unexpected native batch information"
    )

    print("PASS: native preprocessing")
    print("PASS: expert action targets [1, 50, 7]")
    print("PASS: reference reasoning remains separate")

    section("3. LOAD AND FREEZE REAL PRETRAINED SMOLVLA")

    policy = SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT),
        config=config,
        local_files_only=True,
        strict=True
    )

    policy.eval()
    policy.requires_grad_(False)
    policy.zero_grad(set_to_none=True)

    pilot.adapter.zero_grad(set_to_none=True)

    require(
        all(
            not p.requires_grad
            for p in policy.parameters()
        ),
        "Pretrained policy is not fully frozen"
    )

    require(
        sum(
            p.numel()
            for p in policy.parameters()
        ) == 604934176,
        "Unexpected pretrained parameter count"
    )

    backbone_ids = {
        id(p) for p in policy.parameters()
    }

    adapter_ids = {
        id(p) for p in pilot.adapter.parameters()
    }

    require(
        not backbone_ids.intersection(adapter_ids),
        "Shared parameter objects detected"
    )

    backbone_storage = {
        p.untyped_storage().data_ptr()
        for p in policy.parameters()
        if p.numel()
    }

    adapter_storage = {
        p.untyped_storage().data_ptr()
        for p in pilot.adapter.parameters()
        if p.numel()
    }

    require(
        not backbone_storage.intersection(adapter_storage),
        "Shared parameter storage detected"
    )

    projection = policy.model.state_proj

    require(
        projection.in_features == 32
        and projection.out_features == 960,
        "Unexpected real state-projection dimensions"
    )

    print("PASS: real pretrained model loaded")
    print("PASS: all pretrained parameters frozen")
    print("PASS: independent adapter parameter storage")

    section("4. RECORD INITIAL PARAMETER FINGERPRINTS")

    backbone_before = parameter_fingerprint(policy)

    adapter_before = parameter_fingerprint(
        pilot.adapter
    )

    print(
        "Pretrained parameter tensors:",
        backbone_before["parameter_tensors"]
    )

    print(
        "Pretrained parameter elements:",
        backbone_before["parameter_elements"]
    )

    print(
        "Pretrained SHA-256 before:",
        backbone_before["sha256"]
    )

    with torch.no_grad():

        delta = pilot.adapter(
            pilot.reasoning_ids
        )

        require(
            delta.shape == (1, 960),
            "Incorrect adapter output dimensions"
        )

        require(
            torch.count_nonzero(delta).item() == 0,
            "Adapter is not zero-initialized"
        )

    print("PASS: semantic adapter initially outputs zero")

    section("5. PREPARE DETERMINISTIC FLOW-MATCHING INPUTS")

    prepared = policy.prepare_action(batch)

    require(
        prepared.shape == (1, 50, 32),
        "Unexpected native padded action dimensions"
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

    print("PASS: native action padding")
    print("PASS: fixed flow-matching noise and time")

    section("6. REAL SEMANTIC-CONDITIONED NATIVE LOSS")

    hooks_before = len(projection._forward_hooks)

    require(
        hooks_before == 0,
        "Unexpected existing projection hooks"
    )

    with pilot.condition_projection(
        projection,
        purpose=interface.PURPOSE
    ) as calls:

        with torch.enable_grad():

            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16
            ):

                native_loss, _ = policy.forward(
                    batch,
                    noise=noise,
                    time=time_tensor,
                    reduction="mean"
                )

            require(
                native_loss.ndim == 0,
                "Native loss must be scalar"
            )

            require(
                native_loss.requires_grad,
                "Native loss is disconnected"
            )

            require(
                torch.isfinite(native_loss).item(),
                "Nonfinite native loss"
            )

            loss_value = float(
                native_loss.detach().item()
            )

            print("Native flow-matching loss:", loss_value)
            print("Executing native backward pass...")

            native_loss.backward()

    require(
        calls["count"] == 1,
        "Unexpected projection hook count"
    )

    require(
        len(projection._forward_hooks) == hooks_before,
        "Temporary hook not removed"
    )

    print("PASS: real native backward completed")
    print("PASS: temporary conditioning hook removed")

    section("7. VERIFY GRADIENT OWNERSHIP")

    require(
        all(
            p.grad is None
            for p in policy.parameters()
        ),
        "Frozen pretrained parameters received gradients"
    )

    gradients = {}

    for name, parameter in (
        pilot.adapter.named_parameters()
    ):

        grad = parameter.grad

        if grad is None:

            gradients[name] = {
                "present": False,
                "norm": None,
                "nonzero_elements": 0,
            }

            continue

        require(
            torch.isfinite(grad).all().item(),
            f"Nonfinite adapter gradient: {name}"
        )

        gradients[name] = {
            "present": True,
            "norm": float(
                grad.detach().float().norm().item()
            ),
            "nonzero_elements": int(
                torch.count_nonzero(grad).item()
            ),
        }

    final_weight = gradients["projector.3.weight"]
    final_bias = gradients["projector.3.bias"]

    require(
        final_weight["present"]
        and final_weight["norm"] > 0,
        "Missing nonzero final weight gradient"
    )

    require(
        final_bias["present"]
        and final_bias["norm"] > 0,
        "Missing nonzero final bias gradient"
    )

    upstream_nonzero = sum(
        result["nonzero_elements"]
        for name, result in gradients.items()
        if not name.startswith("projector.3.")
    )

    require(
        upstream_nonzero == 0,
        "Unexpected upstream gradient at zero initialization"
    )

    print(
        "Adapter final weight gradient norm:",
        final_weight["norm"]
    )

    print(
        "Adapter final bias gradient norm:",
        final_bias["norm"]
    )

    print(
        "Upstream nonzero gradient elements:",
        upstream_nonzero
    )

    print("PASS: native loss reaches semantic adapter")
    print("PASS: frozen policy gradients absent")
    print("PASS: expected zero-initialization gradient pattern")

    section("8. VERIFY COMPLETE PARAMETER INTEGRITY")

    backbone_after = parameter_fingerprint(policy)

    adapter_after = parameter_fingerprint(
        pilot.adapter
    )

    require(
        backbone_before == backbone_after,
        "Pretrained parameters changed"
    )

    require(
        adapter_before == adapter_after,
        "Adapter parameters changed without optimizer"
    )

    print(
        "Pretrained SHA-256 after:",
        backbone_after["sha256"]
    )

    print("PASS: complete pretrained parameter integrity")
    print("PASS: adapter weights unchanged")

    section("9. SAVE VERIFIED EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 1,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "REAL_SEMANTIC_NATIVE_GRADIENT_VERIFIED",
        "packet_id": interface.PACKET,
        "reasoning_ids": pilot.reasoning_ids.tolist()[0],
        "conditioning_source": "offline_gold_reference",
        "purpose": interface.PURPOSE,
        "compute_device": "cpu",
        "autocast_dtype": "bfloat16",
        "noise_seed": 220709,
        "flow_matching_time": 0.5,
        "native_loss": loss_value,
        "native_loss_executed": True,
        "native_backward_executed": True,
        "semantic_adapter_gradient_verified": True,
        "adapter_gradients": gradients,
        "upstream_nonzero_gradient_elements":
            upstream_nonzero,
        "backbone_gradients_absent": True,
        "backbone_before": backbone_before,
        "backbone_after": backbone_after,
        "adapter_before": adapter_before,
        "adapter_after": adapter_after,
        "pretrained_parameter_integrity_verified": True,
        "adapter_parameters_unchanged": True,
        "temporary_hook_removed": True,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "learned_training_performed": False,
        "runtime_inference_authorized": False,
        "general_training_authorized": False,
        "g5_status": "UNVERIFIED",
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: native gradient evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Optimizer steps: ZERO")
    print("G5: UNVERIFIED")
    print("Training readiness: FALSE")


def supervisor():

    section("DAY 40 — GUARDED REAL NATIVE GRADIENT TEST")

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

        print("BLOCKED: insufficient initial available RAM")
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

    stopped_for_memory = False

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

            free_ram = (
                psutil.virtual_memory().available / GIB
            )

            if rss > 6.5 or free_ram < 2.75:

                print(
                    "\nMEMORY GUARD: stopping worker",
                    f"RSS={rss:.2f} GiB",
                    f"Available RAM={free_ram:.2f} GiB",
                    flush=True
                )

                stopped_for_memory = True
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
    print("Memory guard triggered:", stopped_for_memory)

    if stopped_for_memory or code != 0:

        print("EXPERIMENT NOT VERIFIED")
        return 1

    require(
        OUT.is_file(),
        "Successful worker did not save evidence"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "REAL_SEMANTIC_NATIVE_GRADIENT_VERIFIED",
        "Unexpected evidence status"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Optimizer steps: ZERO")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:

        worker()

    else:

        sys.exit(supervisor())
