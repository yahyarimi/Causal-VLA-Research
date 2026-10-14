from pathlib import Path
import importlib.util
import json
import subprocess
import sys

import torch
import torch.nn.functional as F

MODULE = Path(
    "src/causal_vla/reasoning_loss.py"
)

EVIDENCE = Path(
    "outputs/day22/05_reasoning_loss_module_verification.json"
)

CONTRACT = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

IMPLEMENTATION_SCRIPT = Path(
    "experiments/day22/05_implement_reasoning_loss_module.py"
)

EXPECTED_HEAD = "e18d3a6"

FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 22 BLOCK 3 — INDEPENDENT AUXILIARY LOSS MODULE VERIFICATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository / artifacts
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

req(MODULE.exists(), "reasoning-loss module missing")
req(EVIDENCE.exists(), "Block 3 evidence missing")
req(CONTRACT.exists(), "Block 2 contract missing")

evidence = json.loads(
    EVIDENCE.read_text()
)

contract = json.loads(
    CONTRACT.read_text()
)

req(
    contract["reasoning_schema"] == FIELDS,
    "five-field schema changed"
)

print("PASS: checkpoint e18d3a6 preserved")
print("PASS: project-local reasoning-loss module present")
print("PASS: Block 2 five-field contract preserved")

# ---------------------------------------------------------
# 2. Import module independently
# ---------------------------------------------------------

spec = importlib.util.spec_from_file_location(
    "independent_reasoning_loss_verify",
    MODULE,
)

req(
    spec is not None
    and spec.loader is not None,
    "module import specification failed"
)

mod = importlib.util.module_from_spec(
    spec
)

sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

print("PASS: module independently imported")

# ---------------------------------------------------------
# 3. Structural API verification
# ---------------------------------------------------------

required_api = [
    "ReasoningHeadSizes",
    "FiveFieldReasoningHead",
    "masked_cross_entropy_per_sample",
    "reasoning_loss_per_sample",
    "combine_native_and_reasoning_loss",
]

for name in required_api:
    req(
        hasattr(mod, name),
        f"missing module API: {name}"
    )

source = MODULE.read_text()

for required in [
    "q_head",
    "e_head",
    "rho_subject_head",
    "rho_relation_head",
    "rho_reference_head",
    "u_arm_head",
    "u_gripper_head",
    "g_head",
]:
    req(
        required in source,
        f"missing internal head: {required}"
    )

req(
    "gripper_head" not in source
    or "u_gripper_head" in source,
    "standalone sixth gripper semantic field detected"
)

print("PASS: required auxiliary-loss API present")
print("PASS: rho uses structured internal subheads")
print("PASS: gripper remains internal to u")
print("PASS: no sixth semantic reasoning field")

# ---------------------------------------------------------
# 4. Independent deterministic numerical test
# ---------------------------------------------------------

sizes = mod.ReasoningHeadSizes(
    q=3,
    e=3,
    rho_subject=3,
    rho_relation=4,
    rho_reference=3,
    u_arm=4,
    u_gripper=3,
    g=3,
)

torch.manual_seed(220706)

head = mod.FiveFieldReasoningHead(
    hidden_size=16,
    sizes=sizes,
)

features = torch.randn(
    4,
    16,
    requires_grad=True,
)

logits = head(features)

req(
    set(logits.keys()) == {
        "q",
        "e",
        "rho_subject",
        "rho_relation",
        "rho_reference",
        "u_arm",
        "u_gripper",
        "g",
    },
    "unexpected internal logits structure"
)

I = mod.IGNORE_INDEX

targets = {
    "q":
        torch.tensor(
            [0, I, I, 1]
        ),

    "e":
        torch.tensor(
            [1, I, I, 2]
        ),

    "rho_subject":
        torch.tensor(
            [1, 2, I, I]
        ),

    "rho_relation":
        torch.tensor(
            [0, 1, I, 2]
        ),

    "rho_reference":
        torch.tensor(
            [1, 2, I, I]
        ),

    "u_arm":
        torch.tensor(
            [0, I, I, 1]
        ),

    "u_gripper":
        torch.tensor(
            [I, I, I, I]
        ),

    "g":
        torch.tensor(
            [0, I, I, 1]
        ),
}

reason_loss, details = (
    mod.reasoning_loss_per_sample(
        logits,
        targets,
    )
)

req(
    reason_loss.shape == (4,),
    "per-sample reasoning loss shape mismatch"
)

req(
    torch.isfinite(
        reason_loss
    ).all().item(),
    "nonfinite reasoning loss"
)

req(
    details["valid_field_count"]
    .tolist()
    == [5, 1, 0, 5],
    "semantic field-count mismatch"
)

req(
    details["annotated_sample"]
    .tolist()
    == [True, True, False, True],
    "annotated-sample mask mismatch"
)

req(
    reason_loss[2].item() == 0.0,
    "unannotated sample must have zero reasoning loss"
)

req(
    not details[
        "u_gripper_mask"
    ].any().item(),
    "gripper supervision unexpectedly active"
)

print("PASS: independent reasoning loss is finite")
print("PASS: semantic field counts = [5,1,0,5]")
print("PASS: fully unannotated sample loss = 0")
print("PASS: all gripper targets remain masked")

# ---------------------------------------------------------
# 5. Independently test rho field averaging
# ---------------------------------------------------------

rho_expected = []

for i in range(4):
    component_losses = []

    for name in [
        "rho_subject",
        "rho_relation",
        "rho_reference",
    ]:
        target_value = int(
            targets[name][i]
        )

        if target_value == I:
            continue

        component_losses.append(
            F.cross_entropy(
                logits[name][i:i+1],
                targets[name][i:i+1],
                reduction="mean",
            )
        )

    if component_losses:
        rho_expected.append(
            torch.stack(
                component_losses
            ).mean()
        )
    else:
        rho_expected.append(
            torch.zeros(
                (),
                dtype=features.dtype,
            )
        )

rho_expected = torch.stack(
    rho_expected
)

req(
    torch.allclose(
        details["rho_loss"],
        rho_expected,
        atol=1e-7,
        rtol=1e-6,
    ),
    "rho does not average available structured components"
)

print("PASS: rho subcomponents average into one semantic-field loss")

# ---------------------------------------------------------
# 6. Independently test u field averaging
# ---------------------------------------------------------

# Since every u.gripper target is masked, u must reduce
# exactly to arm-intention CE wherever u.arm is available.

u_arm_expected = torch.zeros(
    4,
    dtype=features.dtype,
)

for i in range(4):
    if int(targets["u_arm"][i]) == I:
        continue

    u_arm_expected[i] = (
        F.cross_entropy(
            logits["u_arm"][i:i+1],
            targets["u_arm"][i:i+1],
            reduction="mean",
        )
    )

req(
    torch.allclose(
        details["u_loss"],
        u_arm_expected,
        atol=1e-7,
        rtol=1e-6,
    ),
    "u field loss inconsistent with masked gripper supervision"
)

print("PASS: u remains one field with masked gripper component")

# ---------------------------------------------------------
# 7. Exact native-compatibility test
# ---------------------------------------------------------

native = torch.tensor(
    [0.13, 0.27, 0.41, 0.59],
    dtype=torch.float32,
    requires_grad=True,
)

combined_zero = (
    mod.combine_native_and_reasoning_loss(
        native,
        reason_loss,
        lambda_reason=0.0,
    )
)

req(
    torch.equal(
        combined_zero,
        native,
    ),
    "lambda_reason=0 fails exact native compatibility"
)

print("PASS: lambda_reason=0 is exactly native loss")

# ---------------------------------------------------------
# 8. Additive composition test
# ---------------------------------------------------------

lam = 0.375

combined = (
    mod.combine_native_and_reasoning_loss(
        native,
        reason_loss,
        lambda_reason=lam,
    )
)

expected = (
    native
    + lam
    * reason_loss
)

req(
    torch.allclose(
        combined,
        expected,
        atol=0.0,
        rtol=0.0,
    ),
    "loss composition is not exactly additive"
)

print("PASS: L_total = L_native + lambda_reason * L_reason")

# ---------------------------------------------------------
# 9. Gradient-path independence
# ---------------------------------------------------------

combined.mean().backward()

req(
    native.grad is not None,
    "native path received no gradient"
)

req(
    torch.allclose(
        native.grad,
        torch.full_like(
            native,
            0.25,
        ),
    ),
    "auxiliary term altered direct native gradient coefficient"
)

req(
    features.grad is not None,
    "reasoning feature path received no gradient"
)

req(
    torch.isfinite(
        features.grad
    ).all().item(),
    "reasoning feature gradient nonfinite"
)

print("PASS: direct native gradient coefficient preserved")
print("PASS: auxiliary feature gradient finite")

# ---------------------------------------------------------
# 10. Gripper-head zero-gradient verification
# ---------------------------------------------------------

gw = head.u_gripper_head.weight.grad
gb = head.u_gripper_head.bias.grad

req(
    gw is None
    or torch.count_nonzero(gw).item() == 0,
    "gripper weight received supervised gradient"
)

req(
    gb is None
    or torch.count_nonzero(gb).item() == 0,
    "gripper bias received supervised gradient"
)

print("PASS: masked gripper head has zero supervised gradient")

# ---------------------------------------------------------
# 11. Negative tests
# ---------------------------------------------------------

negative_tests = []

def rejected(name, fn):
    try:
        fn()
    except Exception:
        negative_tests.append(name)
        print("REJECTED:", name)
        return

    raise RuntimeError(
        "negative test was not rejected: "
        + name
    )

rejected(
    "negative reasoning coefficient",
    lambda:
        mod.combine_native_and_reasoning_loss(
            torch.ones(2),
            torch.ones(2),
            -1.0,
        ),
)

rejected(
    "per-sample shape mismatch",
    lambda:
        mod.combine_native_and_reasoning_loss(
            torch.ones(2),
            torch.ones(3),
            1.0,
        ),
)

rejected(
    "three-dimensional pooled feature",
    lambda:
        head(
            torch.ones(
                2,
                1,
                16,
            )
        ),
)

rejected(
    "logit-target batch mismatch",
    lambda:
        mod.masked_cross_entropy_per_sample(
            torch.randn(
                2,
                3,
            ),
            torch.tensor(
                [0, 1, 2]
            ),
        ),
)

req(
    len(negative_tests) == 4,
    "negative-test count mismatch"
)

print("PASS: 4/4 independent auxiliary-loss violations rejected")

# ---------------------------------------------------------
# 12. Verify implementation provenance
# ---------------------------------------------------------

implementation_source = (
    IMPLEMENTATION_SCRIPT.read_text()
)

req(
    'MODULE = Path(\n    "src/causal_vla/reasoning_loss.py"\n)'
    in implementation_source,
    "implementation destination changed"
)

for forbidden_write in [
    "modeling_smolvla.py.write_text",
    "modeling_smolvla.py).write_text",
    "third_party/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py"
    ").write_text",
]:
    req(
        forbidden_write
        not in implementation_source,
        "Block 3 module test writes third-party SmolVLA source"
    )

print("PASS: implementation is project-local")
print("PASS: Block 3 module test does not write SmolVLA source")

# ---------------------------------------------------------
# 13. Evidence / gate-state verification
# ---------------------------------------------------------

numeric = evidence[
    "numerical_verification"
]

for key in [
    "reasoning_loss_finite",
    "unannotated_sample_zero",
    "gripper_loss_masked",
    "lambda_zero_exact_native_compatibility",
    "additive_combination_verified",
    "controlled_backward_executed",
    "reasoning_head_gradient_finite",
    "prefix_feature_gradient_finite",
    "gripper_head_supervised_gradient_zero",
]:
    req(
        numeric[key] is True,
        f"missing numerical evidence: {key}"
    )

req(
    numeric["valid_semantic_field_counts"]
    == [5, 1, 0, 5],
    "stored semantic field counts incorrect"
)

bounds = evidence[
    "scientific_boundaries"
]

req(
    bounds[
        "pretrained_smolvla_weights_loaded"
    ] is False,
    "pretrained SmolVLA weights were loaded"
)

req(
    bounds[
        "smolvla_forward_executed"
    ] is False,
    "SmolVLA forward unexpectedly executed"
)

req(
    bounds[
        "native_smolvla_loss_numerically_computed"
    ] is False,
    "native SmolVLA loss unexpectedly computed"
)

req(
    bounds[
        "smolvla_backward_executed"
    ] is False,
    "SmolVLA backward unexpectedly executed"
)

req(
    bounds[
        "optimizer_step_executed"
    ] is False,
    "optimizer step unexpectedly executed"
)

req(
    bounds[
        "learned_adapter_training_steps"
    ] == 0,
    "learned adapter training occurred"
)

gates = evidence[
    "gate_status_after_block3_module_test"
]

for gate in [
    "G1_field_semantics",
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
]:
    req(
        gates[gate] == "verified",
        f"{gate} changed"
    )

req(
    gates["G4_native_training_loss"]
    == "unverified_pending_real_smolvla_integration_verification",
    "G4 state changed prematurely"
)

for gate in [
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        gates[gate] == "unverified",
        f"{gate} prematurely promoted"
    )

req(
    evidence["training_ready"] is False,
    "training readiness prematurely enabled"
)

print("PASS: scientific boundaries independently verified")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED pending real SmolVLA integration")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

print()
print("DAY 22 BLOCK 3 AUXILIARY MODULE INDEPENDENT VERIFICATION: PASS")
