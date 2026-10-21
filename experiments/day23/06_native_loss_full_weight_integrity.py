"""Day 23 Block 3: guarded real native-loss adapter gradient test.

No optimizer step. No learned training. No policy-action inference.
The historical adapter IDs are diagnostic, not approved annotations.
"""

from pathlib import Path
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
import subprocess
import time

import psutil

OUT = ROOT / "outputs/day23"
OUT.mkdir(parents=True, exist_ok=True)

LOG = OUT / "06_native_loss_full_weight_integrity.log"
RESULT = OUT / "06_native_loss_full_weight_integrity.json"

GIB = 1024 ** 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def section(title):
    print("\n" + "=" * 72)
    print(title, flush=True)
    print("=" * 72, flush=True)


def worker():
    import gc
    import h5py
    import numpy as np
    import torch
    import torch.nn.functional as F

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from src.reasoning.learned_state_adapter import (
        ReasoningStateAdapter,
        inject_reasoning_at_state_projection,
    )
    from src.causal_vla.reasoning_loss import (
        FiveFieldReasoningHead,
        ReasoningHeadSizes,
    )
    from src.causal_vla.parameter_isolation import (
        configure_isolation,
        validate_isolation,
    )

    torch.set_num_threads(2)

    import hashlib

    def parameter_fingerprint(model):
        """Hash every pretrained parameter without cloning model weights."""
        digest = hashlib.sha256()
        tensor_count = 0
        element_count = 0

        for name, parameter in model.named_parameters():
            value = parameter.detach()

            require(
                value.device.type == "cpu",
                "Fingerprint expected CPU parameter: " + name,
            )

            require(
                value.is_contiguous(),
                "Noncontiguous parameter requires separate audit: " + name,
            )

            require(
                parameter.grad is None,
                "Pretrained parameter unexpectedly has gradient: " + name,
            )

            digest.update(name.encode("utf-8"))
            digest.update(b"\\0")
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(b"\\0")
            digest.update(
                repr(tuple(value.shape)).encode("ascii")
            )
            digest.update(b"\\0")

            # Reshape is a view for the verified contiguous tensors.
            # Reinterpreting bytes does not numerically modify values.
            raw_bytes = (
                value.reshape(-1)
                .view(torch.uint8)
                .numpy()
            )

            digest.update(memoryview(raw_bytes))

            tensor_count += 1
            element_count += parameter.numel()

        return digest.hexdigest(), tensor_count, element_count


    CHECKPOINT = (
        Path.home() / "msc_thesis/checkpoints/smolvla_libero"
    )
    BACKBONE = (
        Path.home() / "msc_thesis/checkpoints/smolvlm_backbone_assets"
    )
    RUNTIME = (
        Path.home() / "msc_thesis/checkpoints/smolvla_cpu_processors"
    )
    DATA = (
        Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"
    )

    PACKET = "task00_demo_0_slot1_t0019"

    section("1. VERIFY SELECTED TRAIN ANNOTATION")

    accepted = json.loads(
        (ROOT / "outputs/day20/07_accepted_ground_truth_annotations.json")
        .read_text()
    )
    split = json.loads(
        (ROOT / "outputs/day21/03_episode_level_split_manifest.json")
        .read_text()
    )
    contract = json.loads(
        (ROOT / "outputs/day22/03_reasoning_loss_integration_contract.json")
        .read_text()
    )

    matches = [
        a for a in accepted["accepted_annotations"]
        if a["packet_id"] == PACKET
    ]

    require(len(matches) == 1, "Expected one accepted annotation")
    ann = matches[0]

    assignments = {
        x["global_episode_id"]: x["split"]
        for x in split["assignments"]
    }

    gid = f"{ann['task_file']}::{ann['episode_id']}"

    require(assignments[gid] == "train", "Not a TRAIN episode")
    require(ann["accepted_ground_truth"] is True,
            "Ground truth not accepted")
    require(
        ann["researcher_approval"]["approval_confirmed"] is True,
        "Researcher approval missing"
    )

    t = int(ann["t"])

    print("PASS: approved TRAIN transition", flush=True)
    print("Packet:", PACKET, flush=True)

    section("2. LOAD REAL CURRENT-TIME LIBERO INPUTS")

    with h5py.File(DATA / ann["task_file"], "r") as f:
        episode = f["data"][ann["episode_id"]]

        require(
            t + 50 <= episode["actions"].shape[0],
            "Incomplete expert action chunk"
        )

        agentview_np = episode["obs/agentview_rgb"][t].astype(np.uint8)
        wrist_np = episode["obs/eye_in_hand_rgb"][t].astype(np.uint8)
        ee_states = episode["obs/ee_states"][t].astype(np.float32)
        gripper = episode["obs/gripper_states"][t].astype(np.float32)
        actions = episode["actions"][t:t+50].astype(np.float32)

    require(agentview_np.shape == (128, 128, 3), "Agentview mismatch")
    require(wrist_np.shape == (128, 128, 3), "Wrist mismatch")
    require(ee_states.shape == (6,), "EE state mismatch")
    require(gripper.shape == (2,), "Gripper state mismatch")
    require(actions.shape == (50, 7), "Expert actions mismatch")

    state = np.concatenate([ee_states, gripper]).astype(np.float32)

    def prepare_image(array):
        x = (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float() / 255.0
        )
        x = F.interpolate(
            x, size=(256, 256),
            mode="bilinear", align_corners=False
        )
        return torch.flip(x, dims=[2, 3]).contiguous()

    raw = {
        "observation.images.image": prepare_image(agentview_np),
        "observation.images.image2": prepare_image(wrist_np),
        "observation.state": torch.from_numpy(state).unsqueeze(0),
        "task": [ann["language_instruction"]],
        "action": torch.from_numpy(actions).unsqueeze(0),
    }

    print("PASS: real current-time observation prepared", flush=True)
    print("PASS: expert action chunk [50,7]", flush=True)
    print("PASS: no future observation/reward/done loaded", flush=True)

    section("3. LOAD VERIFIED OFFLINE CONFIGURATION")

    config = PreTrainedConfig.from_pretrained(
        str(CHECKPOINT), local_files_only=True
    )
    config.device = "cpu"
    config.load_vlm_weights = False
    config.vlm_model_name = str(BACKBONE)

    require(int(config.chunk_size) == 50, "Chunk size mismatch")
    require(
        tuple(config.output_features["action"].shape) == (7,),
        "Action dimension mismatch"
    )

    preprocessor, _ = make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME)
    )

    batch = preprocessor(raw)

    require(tuple(batch["action"].shape) == (1, 50, 7),
            "Processed action mismatch")

    batch["action_is_pad"] = torch.zeros(
        (1, 50), dtype=torch.bool
    )

    print("PASS: verified offline processor", flush=True)

    section("4. LOAD AND FREEZE PRETRAINED SMOLVLA")

    policy = SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT),
        config=config,
        local_files_only=True,
        strict=True
    )

    policy.eval()
    policy.requires_grad_(False)

    base_total = sum(p.numel() for p in policy.parameters())
    require(base_total == 604934176, "Backbone parameter mismatch")


    section("4A. FINGERPRINT ALL PRETRAINED PARAMETERS BEFORE BACKWARD")

    (
        fingerprint_before,
        tensor_count_before,
        parameter_count_before,
    ) = parameter_fingerprint(policy)

    require(
        parameter_count_before == base_total,
        "Incomplete pretrained parameter fingerprint",
    )

    print(
        "PASS: all pretrained parameter tensors fingerprinted",
        flush=True,
    )
    print(
        "Parameter tensors:", tensor_count_before,
        flush=True,
    )
    print(
        "Fingerprint before:", fingerprint_before,
        flush=True,
    )

    print("PASS: real pretrained SmolVLA loaded", flush=True)
    print("PASS: all backbone parameters frozen", flush=True)

    section("5. CONFIGURE DIAGNOSTIC ADAPTER")

    v = contract["vocabularies"]

    sizes = ReasoningHeadSizes(
        q=len(v["q"]),
        e=len(v["e_train_only"]),
        rho_subject=len(v["rho_subject_train_only"]),
        rho_relation=len(v["rho_relation"]),
        rho_reference=len(v["rho_reference_train_only"]),
        u_arm=len(v["u_arm"]),
        u_gripper=len(v["u_gripper"]),
        g=len(v["g"]),
    )

    torch.manual_seed(2305)

    head = FiveFieldReasoningHead(
        hidden_size=960, sizes=sizes
    )

    adapter = ReasoningStateAdapter(
        vocab_sizes=(2, 3, 2, 3, 2),
        hidden_size=960,
        embedding_dim=16
    )

    approved = configure_isolation(
        policy, head, adapter, include_adapter=True
    )

    require(
        sum(p.numel() for p in approved.values()) == 1044878,
        "Diagnostic allowlist mismatch"
    )

    # Mechanism-only IDs, not approved reasoning annotations.
    reasoning_ids = torch.zeros((1, 5), dtype=torch.long)

    with torch.no_grad():
        require(
            torch.count_nonzero(adapter(reasoning_ids)).item() == 0,
            "Adapter not identity-preserving"
        )

    print("PASS: frozen backbone", flush=True)
    print("PASS: zero-initialized diagnostic adapter", flush=True)
    print("PASS: unsupported gripper subhead frozen", flush=True)

    section("6. PREPARE NATIVE FLOW-MATCHING INPUTS")

    prepared = policy.prepare_action(batch)
    require(tuple(prepared.shape) == (1, 50, 32),
            "Native action padding mismatch")

    torch.manual_seed(220709)
    noise = torch.randn_like(prepared)
    time_tensor = torch.full(
        (1,), 0.5,
        dtype=prepared.dtype,
        device=prepared.device
    )

    projection_before = (
        policy.model.state_proj.weight.detach().clone()
    )

    print("PASS: genuine native flow-matching inputs", flush=True)
    print("PASS: deterministic noise and time", flush=True)

    section("7. REAL NATIVE-LOSS BACKWARD — NO OPTIMIZER")

    adapter.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)

    hook_count_before = len(policy.model.state_proj._forward_hooks)

    with inject_reasoning_at_state_projection(
        policy.model.state_proj,
        adapter,
        reasoning_ids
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

            require(native_loss.ndim == 0, "Loss not scalar")
            require(native_loss.requires_grad,
                    "Native loss has no autograd connection")
            require(torch.isfinite(native_loss).item(),
                    "Native loss nonfinite")

            print(
                "Native flow-matching loss:",
                float(native_loss.detach().item()),
                flush=True
            )

            native_loss.backward()

    require(calls["count"] == 1, "Unexpected hook call count")
    require(
        len(policy.model.state_proj._forward_hooks) == hook_count_before,
        "Temporary hook not removed"
    )

    section("8. VERIFY ACTUAL GRADIENT OWNERSHIP")

    final = adapter.projector[-1]

    require(final.weight.grad is not None,
            "Adapter final weight gradient missing")
    require(final.bias.grad is not None,
            "Adapter final bias gradient missing")

    weight_norm = float(final.weight.grad.float().norm().item())
    bias_norm = float(final.bias.grad.float().norm().item())

    require(np.isfinite(weight_norm) and np.isfinite(bias_norm),
            "Nonfinite adapter gradient norm")

    require(weight_norm > 0, "Zero native-loss adapter weight gradient")
    require(bias_norm > 0, "Zero native-loss adapter bias gradient")

    require(
        all(p.grad is None for p in policy.parameters()),
        "Frozen pretrained backbone received gradients"
    )
    require(
        all(p.grad is None for p in head.parameters()),
        "Unconnected auxiliary head received gradients"
    )

    upstream_nonzero = sum(
        int(torch.count_nonzero(p.grad).item())
        for name, p in adapter.named_parameters()
        if not name.startswith("projector.3.")
        and p.grad is not None
    )

    require(
        upstream_nonzero == 0,
        "Unexpected upstream adapter gradient at zero initialization"
    )

    require(
        torch.equal(
            policy.model.state_proj.weight.detach(),
            projection_before
        ),
        "Pretrained projection weight changed"
    )

    validate_isolation(policy, head, adapter, include_adapter=True)

    section("8A. COMPLETE PRETRAINED PARAMETER INTEGRITY")

    (
        fingerprint_after,
        tensor_count_after,
        parameter_count_after,
    ) = parameter_fingerprint(policy)

    require(
        tensor_count_after == tensor_count_before,
        "Pretrained parameter tensor count changed",
    )

    require(
        parameter_count_after == parameter_count_before,
        "Pretrained parameter element count changed",
    )

    require(
        fingerprint_after == fingerprint_before,
        "Pretrained backbone parameters changed after backward",
    )

    print(
        "PASS: all pretrained parameters unchanged",
        flush=True,
    )
    print(
        "Verified parameter elements:", parameter_count_after,
        flush=True,
    )
    print(
        "Fingerprint after:", fingerprint_after,
        flush=True,
    )
    print(
        "PASS: complete in-memory pretrained weight integrity",
        flush=True,
    )


    print("PASS: native action loss reaches adapter", flush=True)
    print("Adapter final weight grad norm:", weight_norm, flush=True)
    print("Adapter final bias grad norm:", bias_norm, flush=True)
    print("PASS: frozen pretrained parameters have no gradients", flush=True)
    print("PASS: unsupported reasoning head has no gradients", flush=True)
    print("PASS: state-projection weight unchanged", flush=True)
    print("PASS: temporary hook removed", flush=True)

    evidence = {
        "day": 23,
        "block": 3,
        "starting_commit": "c7857b1",
        "status": "PASSED",
        "packet_id": PACKET,
        "selected_split": "train",
        "native_loss_used": True,
        "native_loss": float(native_loss.detach().item()),
        "native_loss_adapter_grad_verified": True,
        "adapter_weight_gradient_norm": weight_norm,
        "adapter_bias_gradient_norm": bias_norm,
        "upstream_nonzero_gradient_elements": upstream_nonzero,
        "backbone_total": base_total,
        "backbone_gradients_absent": True,
        "diagnostic_reasoning_ids_only": True,
        "real_annotation_adapter_mapping_verified": False,
        "full_backbone_weight_integrity_verified": True,
        "parameter_fingerprint_algorithm": "SHA256",
        "fingerprint_scope": "all_named_pretrained_parameters",
        "parameter_tensors_hashed": tensor_count_after,
        "parameter_elements_hashed": parameter_count_after,
        "fingerprint_before": fingerprint_before,
        "fingerprint_after": fingerprint_after,
        "fingerprints_identical": True,
        "optimizer_created": False,
        "optimizer_step_executed": False,
        "training_executed": False,
        "g5_status": "UNVERIFIED",
        "training_readiness": False,
    }

    RESULT.write_text(
        json.dumps(evidence, indent=2) + "\n",
        encoding="utf-8"
    )

    print("PASS: real native-loss evidence saved", flush=True)
    print("Optimizer step: NONE", flush=True)
    print("Training: NONE", flush=True)
    print("G5: UNVERIFIED", flush=True)

    del policy
    gc.collect()


def supervisor():
    section("DAY 23 BLOCK 3 — GUARDED NATIVE GRADIENT TEST")

    require(git("rev-parse", "--short", "HEAD") == "c7857b1",
            "Unexpected Git baseline")
    require(git("branch", "--show-current") == "main",
            "Unexpected branch")
    require(git("rev-parse", "HEAD") ==
            git("rev-parse", "origin/main"),
            "Remote-tracking baseline mismatch")

    available = psutil.virtual_memory().available / GIB
    print("Initial available RAM GiB:", round(available, 2))

    if available < 8.0:
        print("BLOCKED: insufficient initial RAM for guarded test")
        return 2

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    if RESULT.exists():
        RESULT.unlink()

    with LOG.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__)), "--worker"],
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
        )

        last_position = 0
        stopped_for_memory = False

        while process.poll() is None:
            time.sleep(1)

            with LOG.open("r", encoding="utf-8") as reader:
                reader.seek(last_position)
                new_text = reader.read()
                last_position = reader.tell()

            if new_text:
                print(new_text, end="", flush=True)

            try:
                rss = psutil.Process(process.pid).memory_info().rss / GIB
            except psutil.NoSuchProcess:
                break

            free_ram = psutil.virtual_memory().available / GIB

            if rss > 6.5 or free_ram < 2.75:
                print(
                    "\nMEMORY GUARD: stopping worker",
                    f"(RSS={rss:.2f} GiB, available={free_ram:.2f} GiB)",
                    flush=True
                )
                stopped_for_memory = True
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                break

        code = process.wait()

    with LOG.open("r", encoding="utf-8") as reader:
        reader.seek(last_position)
        remainder = reader.read()

    if remainder:
        print(remainder, end="", flush=True)

    if stopped_for_memory:
        RESULT.write_text(
            json.dumps({
                "status": "BLOCKED_MEMORY",
                "native_loss_adapter_grad_verified": False,
                "optimizer_step_executed": False,
                "training_executed": False,
                "g5_status": "UNVERIFIED",
                "training_readiness": False,
            }, indent=2) + "\n"
        )

    print("\nWorker return code:", code)
    print("Memory guard triggered:", stopped_for_memory)
    print("Log:", LOG.relative_to(ROOT))

    if RESULT.is_file():
        result = json.loads(RESULT.read_text())
        print("Result status:", result.get("status"))
        print(
            "Native gradient verified:",
            result.get("native_loss_adapter_grad_verified")
        )
    else:
        print("Result status: NOT VERIFIED")

    print("No optimizer step was requested.")
    print("G5 remains UNVERIFIED.")

    return 0 if code == 0 and not stopped_for_memory else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker()
    else:
        sys.exit(supervisor())
