"""Day 40: bounded offline reference-conditioning interface.

Experiment-specific interface for an optimization feasibility pilot.
Not an inference interface or general training authorization.

Existing production/diagnostic authorization boundaries remain unchanged.
This test uses a surrogate projection, not the full SmolVLA policy.
"""

from pathlib import Path
from contextlib import contextmanager
import sys
import json
import importlib

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.adapter_authorization import AdapterAuthorizationBoundary

OfflinePilotDataset = importlib.import_module(
    "02_offline_pilot_data_loader"
).OfflinePilotDataset

OUT = ROOT / (
    "outputs/day40/04_offline_supervised_adapter_interface.json"
)

PACKET = "task00_demo_0_slot1_t0019"

PURPOSE = "offline_reference_optimization_feasibility"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(relative):
    return json.loads((ROOT / relative).read_text())


class OfflineReferencePilot:

    """Single-packet experimental interface; CPU pilot only."""

    def __init__(self):

        dataset = OfflinePilotDataset()

        pilot = load(
            "outputs/day40/02_offline_pilot_data_loader.json"
        )

        native = load(
            "outputs/day40/03_native_preprocessor_integration.json"
        )

        require(
            native["status"]
            == "NATIVE_PREPROCESSOR_INTEGRATION_VERIFIED",
            "Native preprocessing evidence missing"
        )

        matches = [
            r for r in pilot["records"]
            if r["packet_id"] == PACKET
        ]

        require(
            len(matches) == 1,
            "Expected one verified pilot packet"
        )

        require(
            sum(
                r["packet_id"] == PACKET
                for r in native["records"]
            ) == 1,
            "Packet lacks native preprocessing evidence"
        )

        self.sample = dataset.get_batch(PACKET)

        reference = self.sample["reference_reasoning"]

        self.reasoning_ids = (
            reference["reasoning_ids"].clone()
        )

        self.vocabularies = dataset.encoder.vocabularies

        require(
            self.reasoning_ids.tolist()[0]
            == matches[0]["reasoning_ids"],
            "Reference encoding differs from verified evidence"
        )

        require(
            reference["component_masks"]
            == matches[0]["component_masks"],
            "Semantic supervision masks differ"
        )

        require(
            reference["offline_gold_reference_only"] is True,
            "Offline reference declaration missing"
        )

        require(
            self.sample["training_input_approved"] is False
            and self.sample["inference_input_approved"] is False,
            "Unexpected general authorization"
        )

        require(
            reference["component_masks"]["u_gripper"] is False,
            "Unsupported gripper reasoning"
        )

        torch.manual_seed(4004)

        self.adapter = ReasoningStateAdapter(
            vocab_sizes=dataset.encoder.vocab_sizes,
            hidden_size=960,
            embedding_dim=16
        ).cpu()

        self.adapter.requires_grad_(True)

    @contextmanager
    def condition_projection(
        self,
        projection,
        *,
        purpose
    ):

        if purpose != PURPOSE:
            raise PermissionError(
                "Only offline reference feasibility is permitted"
            )

        require(
            isinstance(projection, nn.Linear),
            "Expected linear state projection"
        )

        require(
            projection.in_features == 32
            and projection.out_features == 960,
            "Unexpected projection dimensions"
        )

        if any(
            p.requires_grad or p.grad is not None
            for p in projection.parameters()
        ):
            raise PermissionError(
                "Projection must be frozen and gradient-free"
            )

        require(
            all(
                p.device.type == "cpu"
                for p in projection.parameters()
            ),
            "Pilot projection must be on CPU"
        )

        require(
            all(
                p.device.type == "cpu"
                for p in self.adapter.parameters()
            ),
            "Pilot adapter must be on CPU"
        )

        require(
            len(projection._forward_hooks) == 0,
            "Existing projection hooks are not permitted"
        )

        calls = {"count": 0}

        def conditioning_hook(module, inputs, output):

            require(
                isinstance(output, torch.Tensor)
                and output.shape == (1, 960),
                "Unexpected state projection output"
            )

            require(
                calls["count"] == 0,
                "Projection invoked more than once"
            )

            delta = self.adapter(self.reasoning_ids)

            require(
                delta.shape == output.shape,
                "Conditioning dimension mismatch"
            )

            require(
                torch.isfinite(delta).all().item(),
                "Nonfinite reasoning conditioning"
            )

            calls["count"] += 1

            return output + delta.to(
                device=output.device,
                dtype=output.dtype
            )

        handle = projection.register_forward_hook(
            conditioning_hook
        )

        try:
            yield calls

            require(
                calls["count"] == 1,
                "Expected exactly one projection call"
            )

        finally:
            handle.remove()


def main():

    print("=" * 68)
    print("DAY 40 — OFFLINE SUPERVISED ADAPTER INTERFACE")
    print("=" * 68)

    require(not OUT.exists(), "Evidence already exists")

    torch.set_num_threads(2)

    pilot = OfflineReferencePilot()

    print("\n1. RECOVER VERIFIED REFERENCE CONDITION")

    print("Packet:", PACKET)
    print("Reasoning IDs:", pilot.reasoning_ids.tolist())
    print("Purpose:", PURPOSE)

    parameters = sum(
        p.numel() for p in pilot.adapter.parameters()
    )

    print("Adapter parameters:", parameters)

    print("\n2. VERIFY ZERO-ADAPTER IDENTITY")

    projection = nn.Linear(32, 960).cpu()
    projection.requires_grad_(False)

    projection_before = {
        k: v.detach().clone()
        for k, v in projection.state_dict().items()
    }

    generator = torch.Generator().manual_seed(4014)

    state = torch.randn(
        (1, 32),
        generator=generator
    )

    with torch.no_grad():

        baseline = projection(state)

        with pilot.condition_projection(
            projection,
            purpose=PURPOSE
        ) as calls:

            conditioned = projection(state)

    require(
        torch.equal(baseline, conditioned),
        "Zero adapter changed baseline"
    )

    require(calls["count"] == 1, "Incorrect hook count")
    require(not projection._forward_hooks, "Hook not removed")

    print("PASS: exact baseline identity")
    print("PASS: temporary hook removed")

    print("\n3. VERIFY NONZERO CONDITIONING MECHANISM")

    final_bias = pilot.adapter.projector[-1].bias

    with torch.no_grad():

        original_bias = final_bias.clone()

        try:

            final_bias.fill_(0.125)

            with pilot.condition_projection(
                projection,
                purpose=PURPOSE
            ):

                modified = projection(state)

            require(
                torch.equal(modified, baseline + 0.125),
                "Nonzero conditioning mismatch"
            )

        finally:
            final_bias.copy_(original_bias)

    print("PASS: known synthetic conditioning applied")
    print("PASS: synthetic modification restored")

    print("\n4. VERIFY EXCLUSION AND CLEANUP CONTROLS")

    controls = {}

    try:

        with pilot.condition_projection(
            projection,
            purpose="runtime_inference"
        ):
            pass

    except PermissionError:
        controls["runtime_purpose_rejected"] = True

    else:
        raise RuntimeError("Runtime purpose was admitted")

    projection.requires_grad_(True)

    try:

        with pilot.condition_projection(
            projection,
            purpose=PURPOSE
        ):
            pass

    except PermissionError:
        controls["unfrozen_projection_rejected"] = True

    else:
        raise RuntimeError("Unfrozen projection admitted")

    finally:
        projection.requires_grad_(False)

    existing_hook = projection.register_forward_hook(
        lambda module, inputs, output: output
    )

    try:

        try:

            with pilot.condition_projection(
                projection,
                purpose=PURPOSE
            ):
                pass

        except RuntimeError as error:

            require(
                str(error)
                == "Existing projection hooks are not permitted",
                "Unexpected rejection reason"
            )

            controls["existing_hook_rejected"] = True

        else:
            raise RuntimeError("Existing hook admitted")

    finally:
        existing_hook.remove()

    class DeliberateFailure(Exception):
        pass

    try:

        with pilot.condition_projection(
            projection,
            purpose=PURPOSE
        ):
            raise DeliberateFailure()

    except DeliberateFailure:

        require(
            not projection._forward_hooks,
            "Hook survived exception"
        )

        controls["exception_cleanup_verified"] = True

    try:

        AdapterAuthorizationBoundary.require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=projection,
            adapter=pilot.adapter,
            reasoning_ids=pilot.reasoning_ids
        )

    except PermissionError:
        controls["historical_injection_still_denied"] = True

    else:
        raise RuntimeError("Historical restriction changed")

    require(
        len(controls) == 5 and all(controls.values()),
        "Incomplete exclusion controls"
    )

    for key, value in controls.items():
        print("PASS:", key)

    print("\n5. VERIFY FINAL PARAMETER INTEGRITY")

    for key, value in projection.state_dict().items():

        require(
            torch.equal(value, projection_before[key]),
            f"Frozen projection changed: {key}"
        )

    with torch.no_grad():

        require(
            torch.count_nonzero(
                pilot.adapter(pilot.reasoning_ids)
            ).item() == 0,
            "Adapter identity not restored"
        )

    require(
        not projection._forward_hooks,
        "Unexpected remaining hooks"
    )

    print("PASS: frozen surrogate parameters unchanged")
    print("PASS: adapter zero output restored")

    report = {
        "day": 40,
        "block": 1,
        "status": "OFFLINE_INTERFACE_MECHANISM_VERIFIED",
        "purpose": PURPOSE,
        "packet_id": PACKET,
        "reasoning_ids": pilot.reasoning_ids.tolist()[0],
        "vocabularies": pilot.vocabularies,
        "adapter_parameters": parameters,
        "compute_device": "cpu",
        "zero_adapter_identity": True,
        "synthetic_conditioning_verified": True,
        "synthetic_modification_restored": True,
        "surrogate_projection_unchanged": True,
        "controls": controls,
        "controls_passed": len(controls),
        "full_policy_loaded": False,
        "native_loss_executed": False,
        "runtime_inference_authorized": False,
        "general_training_authorized": False,
        "optimizer_steps": 0,
        "training_performed": False,
        "g5_status": "UNVERIFIED",
        "training_readiness": False,
    }

    with OUT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print("\nPASS: offline interface evidence saved")
    print("Output:", OUT.relative_to(ROOT))
    print("Optimizer steps: ZERO")
    print("G5: UNVERIFIED")
    print("Training readiness: FALSE")


if __name__ == "__main__":
    main()
