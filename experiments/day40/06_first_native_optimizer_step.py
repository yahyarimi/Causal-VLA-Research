"""Day 40: first bounded native-loss optimizer update.

Single-sample offline reference-conditioned feasibility pilot.
No runtime inference or general training authorization.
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
import tempfile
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
    "outputs/day40/06_first_native_optimizer_step.json"
)

CHECKPOINT_OUT = (
    Path.home()
    / "msc_thesis/checkpoints/day40_offline_pilot"
    / "06_single_step_adapter.safetensors"
)

LR = 1e-4
GIB = 1024 ** 3


def worker():

    import torch

    from safetensors.torch import save_file, load_file

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from src.reasoning.learned_state_adapter import ReasoningStateAdapter

    interface = importlib.import_module(
        "04_offline_supervised_adapter_interface"
    )

    clone_batch = importlib.import_module(
        "03_native_preprocessor_integration"
    ).clone_batch

    torch.set_num_threads(2)

    require(not OUT.exists(), "Evidence already exists")

    require(
        not CHECKPOINT_OUT.exists(),
        "Pilot checkpoint already exists"
    )

    section("1. RECOVER VERIFIED NATIVE GRADIENT EVIDENCE")

    prior = json.loads(
        previous.OUT.read_text()
    )

    require(
        prior["status"]
        == "REAL_SEMANTIC_NATIVE_GRADIENT_VERIFIED",
        "Previous native gradient test not verified"
    )

    require(
        prior["optimizer_steps"] == 0,
        "Unexpected previous optimizer updates"
    )

    pilot = interface.OfflineReferencePilot()

    adapter = pilot.adapter
    adapter.train()

    require(
        pilot.reasoning_ids.tolist()
        == [[3, 1, 3, 4, 2]],
        "Unexpected semantic reference"
    )

    require(
        pilot.sample["training_input_approved"] is False
        and pilot.sample["inference_input_approved"] is False,
        "Unexpected general authorization"
    )

    print("PASS: verified offline reference recovered")
    print("Packet:", interface.PACKET)
    print("Reasoning IDs:", pilot.reasoning_ids.tolist())

    section("2. PREPARE NATIVE SUPERVISION")

    config = PreTrainedConfig.from_pretrained(
        str(previous.CHECKPOINT),
        local_files_only=True
    )

    config.device = "cpu"
    config.load_vlm_weights = False
    config.vlm_model_name = str(previous.BACKBONE)

    require(
        int(config.chunk_size) == 50,
        "Unexpected chunk size"
    )

    require(
        tuple(config.output_features["action"].shape) == (7,),
        "Unexpected action dimension"
    )

    preprocessor, _ = make_pre_post_processors(
        config,
        pretrained_path=str(previous.RUNTIME)
    )

    raw = {
        **pilot.sample["policy_inputs"],
        "action": pilot.sample[
            "supervision_targets"
        ]["action"].clone(),
    }

    batch = preprocessor(clone_batch(raw))

    batch["action_is_pad"] = pilot.sample[
        "supervision_targets"
    ]["action_is_pad"].clone()

    require(
        batch["action"].shape == (1, 50, 7),
        "Unexpected supervision shape"
    )

    require(
        batch["action_is_pad"].shape == (1, 50)
        and batch["action_is_pad"].dtype == torch.bool
        and not batch["action_is_pad"].any().item(),
        "Unexpected padding mask"
    )

    require(
        torch.isfinite(batch["action"]).all().item(),
        "Nonfinite expert action targets"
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

    print("PASS: native supervision prepared")

    section("3. LOAD AND FREEZE REAL SMOLVLA")

    policy = SmolVLAPolicy.from_pretrained(
        str(previous.CHECKPOINT),
        config=config,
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
        "Pretrained policy not fully frozen"
    )

    projection = policy.model.state_proj

    backbone_before = fingerprint(policy)
    adapter_before = fingerprint(adapter)

    require(
        backbone_before == prior["backbone_before"],
        "Pretrained parameter fingerprint differs"
    )

    require(
        adapter_before == prior["adapter_before"],
        "Adapter initialization differs"
    )

    print("PASS: same pretrained parameter fingerprint")
    print("PASS: same initial adapter fingerprint")

    section("4. VERIFY OPTIMIZER PARAMETER OWNERSHIP")

    approved = list(adapter.parameters())

    approved_ids = {id(p) for p in approved}

    frozen_ids = {
        id(p) for p in policy.parameters()
    }

    frozen_storage = {
        p.untyped_storage().data_ptr()
        for p in policy.parameters()
        if p.numel()
    }

    require(
        len(approved_ids) == len(approved),
        "Duplicate adapter parameter objects"
    )

    require(
        sum(p.numel() for p in approved) == 1000880,
        "Unexpected approved parameter count"
    )

    def validate_optimizer_parameters(parameters):

        ids = [id(p) for p in parameters]

        require(
            len(ids) == len(set(ids)),
            "Duplicate optimizer parameter"
        )

        require(
            not set(ids).intersection(frozen_ids),
            "Frozen parameter included in optimizer"
        )

        require(
            set(ids) == approved_ids,
            "Optimizer parameter allowlist mismatch"
        )

        require(
            all(p.requires_grad for p in parameters),
            "Nontrainable optimizer parameter"
        )

        require(
            not {
                p.untyped_storage().data_ptr()
                for p in parameters
                if p.numel()
            }.intersection(frozen_storage),
            "Optimizer shares pretrained storage"
        )

    optimizer = torch.optim.SGD(
        approved,
        lr=LR,
        momentum=0.0,
        weight_decay=0.0,
        foreach=False
    )

    optimizer_parameters = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
    ]

    validate_optimizer_parameters(
        optimizer_parameters
    )

    controls = {}

    invalid_cases = {
        "frozen_parameter_rejected":
            approved + [next(policy.parameters())],
        "missing_parameter_rejected":
            approved[:-1],
        "duplicate_parameter_rejected":
            approved + [approved[0]],
        "unapproved_parameter_rejected":
            approved + [
                torch.nn.Parameter(torch.zeros(1))
            ],
    }

    for name, parameters in invalid_cases.items():

        try:

            validate_optimizer_parameters(parameters)

        except RuntimeError:

            controls[name] = True
            print("PASS:", name)

        else:

            raise RuntimeError(
                "Optimizer ownership control failed: " + name
            )

    print("PASS: optimizer exclusively owns adapter parameters")
    print("Optimizer parameters:", sum(
        p.numel() for p in optimizer_parameters
    ))

    section("5. PREPARE FIXED NATIVE LOSS INPUTS")

    prepared = policy.prepare_action(
        clone_batch(batch)
    )

    require(
        prepared.shape == (1, 50, 32),
        "Unexpected native padded action shape"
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

    def native_forward():

        with pilot.condition_projection(
            projection,
            purpose=interface.PURPOSE
        ) as calls:

            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16
            ):

                loss, _ = policy.forward(
                    clone_batch(batch),
                    noise=noise.clone(),
                    time=time_tensor.clone(),
                    reduction="mean"
                )

        require(
            calls["count"] == 1,
            "Unexpected projection call count"
        )

        require(
            not projection._forward_hooks,
            "Temporary hook not removed"
        )

        require(
            loss.ndim == 0
            and torch.isfinite(loss).item(),
            "Invalid native loss"
        )

        return loss

    section("6. COMPUTE INITIAL NATIVE LOSS AND GRADIENTS")

    optimizer.zero_grad(set_to_none=True)

    with torch.enable_grad():

        loss = native_forward()

        require(
            loss.requires_grad,
            "Disconnected native loss"
        )

        loss_before = float(loss.detach().item())

        require(
            abs(loss_before - prior["native_loss"]) <= 1e-6,
            "Initial loss differs from previous experiment"
        )

        print("Native loss before:", loss_before)

        loss.backward()

    del loss

    require(
        all(
            p.grad is None
            for p in policy.parameters()
        ),
        "Frozen pretrained gradients detected"
    )

    initial_parameters = {
        name: p.detach().clone()
        for name, p in adapter.named_parameters()
    }

    expected_parameters = {}
    gradient_norms = {}

    for name, parameter in adapter.named_parameters():

        grad = parameter.grad

        expected = initial_parameters[name].clone()

        if grad is not None:

            require(
                torch.isfinite(grad).all().item(),
                "Nonfinite gradient: " + name
            )

            gradient_norms[name] = float(
                grad.detach().float().norm().item()
            )

            expected.add_(grad.detach(), alpha=-LR)

            if not name.startswith("projector.3."):

                require(
                    torch.count_nonzero(grad).item() == 0,
                    "Unexpected initial upstream gradient"
                )

        else:

            gradient_norms[name] = None

        expected_parameters[name] = expected

    for name in (
        "projector.3.weight",
        "projector.3.bias"
    ):

        require(
            gradient_norms[name] is not None
            and gradient_norms[name] > 0,
            "Missing final-layer gradient: " + name
        )

    print("PASS: initial native loss reproduced")
    print("PASS: finite and correctly isolated gradients")
    print(
        "Final weight gradient norm:",
        gradient_norms["projector.3.weight"]
    )
    print(
        "Final bias gradient norm:",
        gradient_norms["projector.3.bias"]
    )

    section("7. EXECUTE EXACTLY ONE SGD UPDATE")

    validate_optimizer_parameters(
        optimizer_parameters
    )

    optimizer.step()

    optimizer_steps = 1

    changed = []
    update_norms = {}
    update_errors = {}

    for name, parameter in adapter.named_parameters():

        current = parameter.detach()

        require(
            torch.isfinite(current).all().item(),
            "Nonfinite updated parameter"
        )

        difference = current - initial_parameters[name]

        update_norms[name] = float(
            difference.float().norm().item()
        )

        update_errors[name] = float(
            (
                current - expected_parameters[name]
            ).abs().max().item()
        )

        require(
            torch.allclose(
                current,
                expected_parameters[name],
                atol=1e-8,
                rtol=1e-6
            ),
            "SGD update equation mismatch: " + name
        )

        if not torch.equal(
            current,
            initial_parameters[name]
        ):

            changed.append(name)

    require(
        set(changed) == {
            "projector.3.weight",
            "projector.3.bias",
        },
        "Unexpected updated parameter set"
    )

    adapter_after = fingerprint(adapter)

    require(
        adapter_after != adapter_before,
        "No actual adapter parameter update"
    )

    backbone_after_step = fingerprint(policy)

    require(
        backbone_after_step == backbone_before,
        "Pretrained parameters changed during optimization"
    )

    print("PASS: exactly one genuine optimizer update")
    print("Changed parameter tensors:", changed)
    print("Weight update norm:", update_norms["projector.3.weight"])
    print("Bias update norm:", update_norms["projector.3.bias"])
    print("PASS: SGD update equation independently verified")
    print("PASS: all pretrained parameters unchanged")

    section("8. MEASURE MATCHED POST-UPDATE NATIVE LOSS")

    optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():

        loss_after = float(
            native_forward().item()
        )

        delta_after = adapter(
            pilot.reasoning_ids
        ).detach().clone()

    require(
        torch.isfinite(delta_after).all().item(),
        "Nonfinite learned conditioning"
    )

    require(
        torch.count_nonzero(delta_after).item() > 0,
        "Updated adapter still outputs zero"
    )

    loss_change = loss_after - loss_before

    print("Loss before:", loss_before)
    print("Loss after:", loss_after)
    print("Signed loss change:", loss_change)
    print(
        "Learned conditioning L2 norm:",
        float(delta_after.norm().item())
    )

    print("PASS: matched post-update loss measured")

    section("9. SAVE AND RELOAD UPDATED ADAPTER")

    CHECKPOINT_OUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        dir=CHECKPOINT_OUT.parent
    ) as directory:

        temporary = Path(directory) / "adapter.safetensors"

        save_file(
            {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in adapter.state_dict().items()
            },
            str(temporary)
        )

        restored = ReasoningStateAdapter(
            vocab_sizes=adapter.vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        restored.load_state_dict(
            load_file(str(temporary), device="cpu"),
            strict=True
        )

        restored.eval()

        require(
            fingerprint(restored) == adapter_after,
            "Updated checkpoint parameter mismatch"
        )

        with torch.no_grad():

            restored_delta = restored(
                pilot.reasoning_ids
            )

        require(
            torch.equal(
                delta_after,
                restored_delta
            ),
            "Reloaded adapter output mismatch"
        )

        checkpoint_sha256 = hashlib.sha256(
            temporary.read_bytes()
        ).hexdigest()

        backbone_final = fingerprint(policy)

        require(
            backbone_final == backbone_before,
            "Final pretrained parameter integrity failed"
        )

        require(
            all(
                p.grad is None
                for p in policy.parameters()
            ),
            "Unexpected pretrained gradients"
        )

        require(
            not projection._forward_hooks,
            "Unexpected remaining projection hooks"
        )

        # Preserve the learned pilot artifact without
        # overwriting any previous checkpoint.
        os.link(temporary, CHECKPOINT_OUT)

    print("PASS: actual updated checkpoint saved")
    print("PASS: exact checkpoint reload")
    print("PASS: exact learned conditioning output")
    print("Checkpoint:", CHECKPOINT_OUT)
    print("Checkpoint SHA-256:", checkpoint_sha256)

    section("10. SAVE EXPERIMENTAL EVIDENCE")

    report = {
        "day": 40,
        "block": 1,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "SINGLE_NATIVE_OPTIMIZER_STEP_VERIFIED",
        "packet_id": interface.PACKET,
        "reasoning_ids": pilot.reasoning_ids.tolist()[0],
        "conditioning_source": "offline_gold_reference",
        "vocabularies": pilot.vocabularies,
        "compute_device": "cpu",
        "autocast_dtype": "bfloat16",
        "optimizer": "SGD",
        "learning_rate": LR,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "optimizer_steps": optimizer_steps,
        "optimizer_parameter_count": 1000880,
        "optimizer_ownership_controls": controls,
        "noise_seed": 220709,
        "flow_matching_time": 0.5,
        "native_loss_before": loss_before,
        "native_loss_after": loss_after,
        "native_loss_change": loss_change,
        "gradient_norms": gradient_norms,
        "parameter_update_norms": update_norms,
        "sgd_update_max_absolute_errors": update_errors,
        "changed_adapter_tensors": changed,
        "adapter_before": adapter_before,
        "adapter_after": adapter_after,
        "backbone_before": backbone_before,
        "backbone_after_step": backbone_after_step,
        "backbone_final": backbone_final,
        "pretrained_parameters_unchanged": True,
        "learned_conditioning_norm": float(
            delta_after.norm().item()
        ),
        "checkpoint_path": str(CHECKPOINT_OUT),
        "checkpoint_sha256": checkpoint_sha256,
        "learned_checkpoint_reload_verified": True,
        "learned_checkpoint_output_exact": True,
        "single_sample_pilot_update_performed": True,
        "full_training_completed": False,
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "generalization_verified": False,
        "causal_faithfulness_improvement_verified": False,
        "g5_status": "PENDING_INDEPENDENT_REVIEW",
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: optimizer experiment evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Optimizer steps: ONE")
    print("G5: PENDING INDEPENDENT REVIEW")
    print("General training readiness: FALSE")


def supervisor():

    section("DAY 40 — GUARDED FIRST NATIVE OPTIMIZER STEP")

    require(
        git("rev-parse", "--short", "HEAD") == "3c0ae27",
        "Unexpected starting Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    require(not OUT.exists(), "Evidence already exists")

    require(
        not CHECKPOINT_OUT.exists(),
        "Checkpoint already exists"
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

            available = (
                psutil.virtual_memory().available / GIB
            )

            if rss > 6.5 or available < 2.75:

                print(
                    "MEMORY GUARD: stopping worker",
                    f"RSS={rss:.2f} GiB",
                    f"Available RAM={available:.2f} GiB",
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
        OUT.is_file() and CHECKPOINT_OUT.is_file(),
        "Successful worker did not preserve artifacts"
    )

    report = json.loads(OUT.read_text())

    require(
        report["status"]
        == "SINGLE_NATIVE_OPTIMIZER_STEP_VERIFIED"
        and report["optimizer_steps"] == 1,
        "Unexpected evidence status"
    )

    print("FINAL EXPERIMENT STATUS: PASS")
    print("Optimizer steps: ONE")

    return 0


if __name__ == "__main__":

    if "--worker" in sys.argv:

        worker()

    else:

        sys.exit(supervisor())
