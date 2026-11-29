"""Day 40: independent G5 pilot evidence reconciliation.

Independently inspect the actual updated adapter checkpoint.
No full policy loading, additional optimization, or inference.
"""

from pathlib import Path
import sys
import json
import math
import hashlib
import subprocess
import importlib

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from safetensors.torch import load_file

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
)

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)

interface = importlib.import_module(
    "04_offline_supervised_adapter_interface"
)

OUT = ROOT / (
    "outputs/day40/07_independent_g5_review.json"
)

CHECKPOINT = (
    Path.home()
    / "msc_thesis/checkpoints/day40_offline_pilot"
    / "06_single_step_adapter.safetensors"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def section(title):

    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True
    ).strip()


def load_committed(relative):

    path = ROOT / relative

    content = path.read_bytes()

    committed = subprocess.check_output(
        ["git", "show", f"HEAD:{relative}"],
        cwd=ROOT
    )

    require(
        content == committed,
        "Evidence differs from committed version: "
        + relative
    )

    return (
        json.loads(content),
        hashlib.sha256(content).hexdigest()
    )


def fingerprint(module):

    digest = hashlib.sha256()

    count = 0
    elements = 0

    for name, parameter in sorted(
        module.named_parameters(),
        key=lambda item: item[0]
    ):

        tensor = (
            parameter.detach()
            .cpu()
            .contiguous()
        )

        metadata = json.dumps({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }, sort_keys=True).encode("utf-8")

        digest.update(metadata)
        digest.update(b"\x00")

        digest.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

        count += 1
        elements += tensor.numel()

    return {
        "sha256": digest.hexdigest(),
        "parameter_tensors": count,
        "parameter_elements": elements,
    }


def close(a, b):

    return math.isclose(
        a, b,
        rel_tol=2e-6,
        abs_tol=1e-8
    )


def main():

    torch.set_num_threads(2)

    section("DAY 40 — INDEPENDENT G5 PILOT REVIEW")

    require(not OUT.exists(), "Evidence already exists")

    require(
        git("rev-parse", "--short", "HEAD")
        == "f054f83",
        "Unexpected Git checkpoint"
    )

    require(
        git("rev-parse", "HEAD")
        == git("rev-parse", "origin/main"),
        "Remote-tracking checkpoint mismatch"
    )

    print("PASS: committed optimization baseline")

    section("1. RECONCILE COMMITTED EXPERIMENTAL EVIDENCE")

    gradient, gradient_sha = load_committed(
        "outputs/day40/"
        "05_real_semantic_native_gradient.json"
    )

    update, update_sha = load_committed(
        "outputs/day40/"
        "06_first_native_optimizer_step.json"
    )

    require(
        gradient["status"]
        == "REAL_SEMANTIC_NATIVE_GRADIENT_VERIFIED",
        "Native gradient evidence invalid"
    )

    require(
        update["status"]
        == "SINGLE_NATIVE_OPTIMIZER_STEP_VERIFIED",
        "Optimization evidence invalid"
    )

    require(
        gradient["optimizer_steps"] == 0
        and update["optimizer_steps"] == 1,
        "Incorrect optimizer step count"
    )

    require(
        gradient["packet_id"]
        == update["packet_id"]
        == interface.PACKET,
        "Training packet mismatch"
    )

    require(
        gradient["reasoning_ids"]
        == update["reasoning_ids"]
        == [3, 1, 3, 4, 2],
        "Semantic reference mismatch"
    )

    require(
        update["optimizer"] == "SGD"
        and update["learning_rate"] == 1e-4
        and update["momentum"] == 0.0
        and update["weight_decay"] == 0.0,
        "Unexpected optimizer configuration"
    )

    require(
        update["optimizer_parameter_count"] == 1000880,
        "Incorrect optimizer parameter count"
    )

    expected_controls = {
        "frozen_parameter_rejected",
        "missing_parameter_rejected",
        "duplicate_parameter_rejected",
        "unapproved_parameter_rejected",
    }

    controls = update["optimizer_ownership_controls"]

    require(
        set(controls) == expected_controls
        and all(value is True for value in controls.values()),
        "Optimizer exclusion controls incomplete"
    )

    print("PASS: committed native-gradient evidence")
    print("PASS: committed optimizer evidence")
    print("PASS: semantic and optimizer configuration agreement")

    section("2. VERIFY ACTUAL LEARNED CHECKPOINT FILE")

    require(
        CHECKPOINT.is_file(),
        "Learned checkpoint missing"
    )

    require(
        Path(update["checkpoint_path"]).resolve()
        == CHECKPOINT.resolve(),
        "Checkpoint path mismatch"
    )

    checkpoint_sha = hashlib.sha256(
        CHECKPOINT.read_bytes()
    ).hexdigest()

    require(
        checkpoint_sha == update["checkpoint_sha256"],
        "Checkpoint SHA-256 mismatch"
    )

    print("PASS: actual checkpoint file verified")
    print("Checkpoint SHA-256:", checkpoint_sha)

    section("3. RECONSTRUCT INITIAL ADAPTER")

    pilot = interface.OfflineReferencePilot()

    initial = pilot.adapter

    initial_fingerprint = fingerprint(initial)

    require(
        initial_fingerprint
        == gradient["adapter_before"]
        == update["adapter_before"],
        "Initial adapter reconstruction mismatch"
    )

    with torch.no_grad():

        initial_output = initial(
            pilot.reasoning_ids
        )

    require(
        torch.count_nonzero(initial_output).item() == 0,
        "Initial adapter output is not zero"
    )

    print("PASS: independently reconstructed initialization")
    print("PASS: exact initial adapter fingerprint")

    section("4. RELOAD AND VERIFY UPDATED PARAMETERS")

    restored = ReasoningStateAdapter(
        vocab_sizes=initial.vocab_sizes,
        hidden_size=960,
        embedding_dim=16
    ).cpu()

    restored.load_state_dict(
        load_file(str(CHECKPOINT), device="cpu"),
        strict=True
    )

    restored.eval()

    restored_fingerprint = fingerprint(restored)

    require(
        restored_fingerprint == update["adapter_after"],
        "Updated adapter fingerprint mismatch"
    )

    require(
        restored_fingerprint != initial_fingerprint,
        "No parameter changes detected"
    )

    before = dict(initial.named_parameters())
    after = dict(restored.named_parameters())

    require(
        set(before) == set(after),
        "Adapter parameter names differ"
    )

    changed = []
    measured_updates = {}

    for name in sorted(before):

        p0 = before[name].detach()
        p1 = after[name].detach()

        require(
            p0.shape == p1.shape
            and p0.dtype == p1.dtype,
            "Parameter schema mismatch: " + name
        )

        require(
            torch.isfinite(p1).all().item(),
            "Nonfinite learned parameter: " + name
        )

        difference = p1 - p0

        norm = float(
            difference.float().norm().item()
        )

        measured_updates[name] = norm

        require(
            close(
                norm,
                update["parameter_update_norms"][name]
            ),
            "Recorded update norm mismatch: " + name
        )

        if not torch.equal(p0, p1):

            changed.append(name)

            expected_norm = (
                update["learning_rate"]
                * update["gradient_norms"][name]
            )

            require(
                close(norm, expected_norm),
                "SGD update norm inconsistent: " + name
            )

            print(
                "UPDATED:", name,
                "| L2 update:", norm
            )

    require(
        set(changed) == {
            "projector.3.weight",
            "projector.3.bias",
        },
        "Unexpected changed parameter tensors"
    )

    require(
        set(changed)
        == set(update["changed_adapter_tensors"]),
        "Recorded changed tensors mismatch"
    )

    print("PASS: independently verified changed parameters")
    print("PASS: all earlier adapter parameters unchanged")
    print("PASS: SGD update magnitudes verified")

    section("5. VERIFY LEARNED CONDITIONING OUTPUT")

    with torch.no_grad():

        delta = restored(
            pilot.reasoning_ids
        )

    require(
        delta.shape == (1, 960),
        "Incorrect learned output shape"
    )

    require(
        torch.isfinite(delta).all().item(),
        "Nonfinite learned conditioning"
    )

    delta_norm = float(delta.norm().item())

    require(
        delta_norm > 0
        and close(
            delta_norm,
            update["learned_conditioning_norm"]
        ),
        "Learned conditioning norm mismatch"
    )

    print("Learned conditioning norm:", delta_norm)
    print("PASS: actual learned output reproduced")

    section("6. RECONCILE PRETRAINED PARAMETER INTEGRITY")

    backbone = gradient["backbone_before"]

    require(
        backbone["parameter_tensors"] == 788
        and backbone["parameter_elements"] == 604934176,
        "Unexpected pretrained parameter inventory"
    )

    require(
        backbone
        == gradient["backbone_after"]
        == update["backbone_before"]
        == update["backbone_after_step"]
        == update["backbone_final"],
        "Pretrained fingerprints disagree"
    )

    require(
        gradient["backbone_gradients_absent"] is True
        and update["pretrained_parameters_unchanged"] is True,
        "Frozen backbone evidence incomplete"
    )

    print("PASS: all recorded pretrained fingerprints agree")
    print("Pretrained fingerprint:", backbone["sha256"])

    print(
        "LIMITATION: pretrained model was not "
        "reloaded in this independent review"
    )

    section("7. RECOMPUTE MATCHED NATIVE LOSS CHANGE")

    before_loss = update["native_loss_before"]
    after_loss = update["native_loss_after"]

    require(
        math.isfinite(before_loss)
        and math.isfinite(after_loss)
        and before_loss > 0,
        "Invalid native loss values"
    )

    require(
        close(before_loss, gradient["native_loss"]),
        "Initial native loss differs"
    )

    change = after_loss - before_loss

    require(
        close(change, update["native_loss_change"]),
        "Recorded loss change mismatch"
    )

    relative_reduction = (
        100.0 * (before_loss - after_loss)
        / before_loss
    )

    print("Native loss before:", before_loss)
    print("Native loss after:", after_loss)
    print("Signed loss change:", change)
    print(
        "Relative loss reduction (%):",
        relative_reduction
    )

    print("PASS: recorded loss-change arithmetic")

    section("8. VERIFY EXISTING INFERENCE RESTRICTIONS")

    surrogate = torch.nn.Linear(32, 960)

    denied = []

    for entrypoint in sorted(
        AdapterAuthorizationBoundary.ENTRYPOINTS
    ):

        try:

            AdapterAuthorizationBoundary.require_authorized_injection(
                entrypoint=entrypoint,
                state_projection=surrogate,
                adapter=restored,
                reasoning_ids=pilot.reasoning_ids
            )

        except PermissionError:

            denied.append(entrypoint)

        else:

            raise RuntimeError(
                "Existing inference restriction failed: "
                + entrypoint
            )

    require(
        len(denied) == 3,
        "Incomplete inference restriction checks"
    )

    for entrypoint in denied:

        print("PASS: denied", entrypoint)

    require(
        update["general_training_authorized"] is False
        and update["runtime_inference_authorized"] is False
        and update["training_readiness"] is False,
        "Unexpected broader authorization"
    )

    section("9. RECORD SCOPED G5 DECISION")

    report = {
        "day": 40,
        "block": 1,
        "starting_commit": git("rev-parse", "HEAD"),
        "status": "G5_OFFLINE_PILOT_REVIEW_PASSED",
        "packet_id": interface.PACKET,
        "conditioning_source": "offline_gold_reference",
        "gradient_evidence_sha256": gradient_sha,
        "optimizer_evidence_sha256": update_sha,
        "checkpoint_sha256": checkpoint_sha,
        "initial_adapter_fingerprint": initial_fingerprint,
        "updated_adapter_fingerprint": restored_fingerprint,
        "independently_verified_changed_tensors": changed,
        "independently_measured_update_norms": measured_updates,
        "learned_conditioning_norm": delta_norm,
        "recorded_backbone_fingerprints_agree": True,
        "backbone_independently_reloaded": False,
        "native_loss_independently_reexecuted": False,
        "native_loss_before": before_loss,
        "native_loss_after": after_loss,
        "native_loss_change": change,
        "relative_loss_reduction_percent": relative_reduction,
        "historical_optimizer_steps_verified": 1,
        "additional_optimizer_steps": 0,
        "denied_injection_entrypoints": denied,
        "g5_parameter_isolation_pilot_scope": "VERIFIED",
        "g5_general_training_scope": "UNVERIFIED",
        "g6_status": "UNVERIFIED",
        "g7_status": "UNVERIFIED",
        "general_training_authorized": False,
        "runtime_inference_authorized": False,
        "training_readiness": False,
        "generalization_verified": False,
        "reasoning_specific_learning_verified": False,
        "arc_evaluated": False,
        "cpsr_evaluated": False,
        "limitations": [
            "Single TRAIN reference and one optimizer update",
            "Offline gold-reference conditioning only",
            "No independently rerun native-loss computation",
            "No full-horizon semantic validity established",
            "No validated non-oracle reasoning generator",
            "No held-out policy performance established",
        ],
    }

    with OUT.open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)
        f.write("\n")

    print("PASS: independent G5 pilot evidence saved")
    print("Output:", OUT.relative_to(ROOT))

    print("\nG5 parameter isolation, offline pilot: VERIFIED")
    print("G5 general training scope: UNVERIFIED")
    print("G6: UNVERIFIED")
    print("G7: UNVERIFIED")
    print("Additional optimizer steps: ZERO")
    print("General training readiness: FALSE")

    print("\nFINAL REVIEW STATUS: PASS")


if __name__ == "__main__":
    main()
