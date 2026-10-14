from pathlib import Path
import ast
import json
import math
import subprocess

EVIDENCE = Path(
    "outputs/day22/09_real_smolvla_native_reasoning_forward.json"
)

TEXT = Path(
    "outputs/day22/09_real_smolvla_native_reasoning_forward.txt"
)

SCRIPT = Path(
    "experiments/day22/09_real_smolvla_native_reasoning_forward.py"
)

OUT = Path(
    "outputs/day22/10_real_native_reasoning_forward_audit.txt"
)

EXPECTED_HEAD = "65821c8"

EXPECTED_NATIVE = 0.45086414
EXPECTED_REASON = 1.96704161
EXPECTED_COMBINED = 0.94262457

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 22 BLOCK 3 — INDEPENDENT REAL-FORWARD EVIDENCE AUDIT")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD")
    == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main")
    == EXPECTED_HEAD,
    "unexpected origin/main"
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    ).splitlines()
))

allowed = {
    "?? experiments/day22/09_real_smolvla_native_reasoning_forward.py",
    "?? experiments/day22/10_audit_real_native_reasoning_forward.py",
    "?? notes/day22_block3_real_native_reasoning_forward.md",
    "?? outputs/day22/09_real_smolvla_native_reasoning_forward.json",
    "?? outputs/day22/09_real_smolvla_native_reasoning_forward.txt",
    "?? outputs/day22/10_real_native_reasoning_forward_audit.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 65821c8")
print("PASS: only expected real-forward artifacts present")

# ---------------------------------------------------------
# 2. Load evidence
# ---------------------------------------------------------

req(EVIDENCE.exists(), "real-forward JSON missing")
req(TEXT.exists(), "real-forward text missing")
req(SCRIPT.exists(), "real-forward experiment missing")

doc = json.loads(
    EVIDENCE.read_text()
)

text = TEXT.read_text()

print("PASS: real-forward evidence artifacts loaded")

# ---------------------------------------------------------
# 3. Genuine pretrained checkpoint
# ---------------------------------------------------------

checkpoint = doc["checkpoint"]

req(
    checkpoint["path"]
    == "/home/abbayahayya/msc_thesis/checkpoints/smolvla_libero",
    "unexpected checkpoint path"
)

req(
    checkpoint["weights_loaded"] is True,
    "pretrained weights were not loaded"
)

req(
    checkpoint["device"] == "cpu",
    "unexpected execution device"
)

req(
    checkpoint["local_files_only"] is True,
    "checkpoint loading was not local-only"
)

print("PASS: genuine local pretrained SmolVLA checkpoint used")

# ---------------------------------------------------------
# 4. Real source transition and leakage boundary
# ---------------------------------------------------------

src = doc["real_source_transition"]

req(
    src["packet_id"]
    == "task00_demo_0_slot1_t0019",
    "unexpected source packet"
)

req(
    src["split"] == "train",
    "accepted supervision is not TRAIN split"
)

req(
    src["episode_id"] == "demo_0",
    "unexpected episode"
)

req(
    src["t"] == 19,
    "unexpected transition timestep"
)

req(
    src["future_observation_loaded"] is False,
    "future observation leakage detected"
)

req(
    src["reward_loaded"] is False,
    "reward leakage detected"
)

req(
    src["done_loaded"] is False,
    "done leakage detected"
)

print("PASS: accepted supervision comes from TRAIN split")
print("PASS: no observation_(t+1), reward, or done used")

# ---------------------------------------------------------
# 5. Real batch dimensions
# ---------------------------------------------------------

batch = doc["real_batch"]

req(
    batch["stored_agentview_shape"]
    == [128, 128, 3],
    "stored agentview shape mismatch"
)

req(
    batch["stored_wrist_shape"]
    == [128, 128, 3],
    "stored wrist shape mismatch"
)

req(
    batch["policy_agentview_shape"]
    == [1, 3, 256, 256],
    "policy agentview shape mismatch"
)

req(
    batch["policy_wrist_shape"]
    == [1, 3, 256, 256],
    "policy wrist shape mismatch"
)

req(
    batch["raw_state_shape"] == [8],
    "real state shape mismatch"
)

req(
    batch["raw_action_chunk_shape"]
    == [50, 7],
    "real expert chunk shape mismatch"
)

req(
    batch["processed_action_shape"]
    == [1, 50, 7],
    "processed action shape mismatch"
)

req(
    batch["native_padded_action_shape"]
    == [1, 50, 32],
    "native padded action shape mismatch"
)

req(
    batch["action_padding_count"] == 0,
    "unexpected episode action padding"
)

req(
    batch["exact_original_pretraining_resize_claimed"]
    is False,
    "unsupported exact-resize claim"
)

print("PASS: real observation/action dimensions verified")
print("PASS: complete 50-step real expert target chunk verified")
print("PASS: image-resize claim remains appropriately limited")

# ---------------------------------------------------------
# 6. Native forward
# ---------------------------------------------------------

native = doc["native_forward"]

req(
    native["executed"] is True,
    "native forward not executed"
)

req(
    native["loss_finite"] is True,
    "native loss not finite"
)

native_loss = float(
    native["native_loss"]
)

req(
    math.isfinite(native_loss),
    "stored native loss nonfinite"
)

req(
    abs(
        native_loss
        - EXPECTED_NATIVE
    ) < 1e-6,
    "native loss differs from recorded run"
)

req(
    native["fixed_seed"] == 220709,
    "fixed noise seed mismatch"
)

req(
    abs(
        float(native["fixed_time"])
        - 0.5
    ) < 1e-12,
    "fixed flow time mismatch"
)

req(
    native["prefix_out_shape"]
    == [1, 149, 960],
    "real prefix shape mismatch"
)

req(
    native["optimal_pooling_claimed"] is False,
    "unsupported optimal-pooling claim"
)

print(
    f"PASS: genuine native loss = "
    f"{native_loss:.8f}"
)

print("PASS: real contextualized prefix shape = [1,149,960]")

# ---------------------------------------------------------
# 7. Reasoning integration
# ---------------------------------------------------------

reason = doc[
    "reasoning_integration"
]

req(
    reason["semantic_fields"]
    == ["q", "e", "rho", "u", "g"],
    "five-field schema changed"
)

req(
    reason["accepted_train_annotation_used"]
    is True,
    "accepted train annotation not used"
)

req(
    reason["validation_annotation_used"]
    is False,
    "validation annotation leaked"
)

req(
    reason["test_annotation_used"]
    is False,
    "test annotation leaked"
)

req(
    reason["real_prefix_used"] is True,
    "real prefix representation not used"
)

req(
    reason["action_suffix_used_as_reasoning_input"]
    is False,
    "action suffix leaked into reasoning input"
)

req(
    reason["future_observation_used"] is False,
    "future observation leaked into reasoning input"
)

req(
    reason["valid_semantic_field_count"] == 5,
    "expected five active semantic fields"
)

req(
    reason["gripper_target_masked"] is True,
    "uncertain gripper target not masked"
)

reason_loss = float(
    reason["reasoning_loss"]
)

combined_loss = float(
    reason["combined_loss"]
)

lam = float(
    reason["lambda_reason"]
)

req(
    abs(
        reason_loss
        - EXPECTED_REASON
    ) < 1e-6,
    "reasoning loss differs from recorded run"
)

req(
    abs(
        combined_loss
        - EXPECTED_COMBINED
    ) < 1e-6,
    "combined loss differs from recorded run"
)

req(
    reason[
        "lambda_zero_exact_native_compatibility"
    ] is True,
    "lambda=0 native compatibility missing"
)

req(
    reason[
        "additive_equation_verified"
    ] is True,
    "additive equation not verified"
)

expected_combined = (
    native_loss
    + lam * reason_loss
)

req(
    abs(
        combined_loss
        - expected_combined
    ) < 1e-6,
    (
        "stored combined loss does not equal "
        "native + lambda*reasoning"
    )
)

print(
    f"PASS: reasoning loss = "
    f"{reason_loss:.8f}"
)

print(
    f"PASS: combined loss = "
    f"{combined_loss:.8f}"
)

print("PASS: L_total = L_native + lambda_reason * L_reason")
print("PASS: lambda_reason=0 native compatibility recorded")
print("PASS: exact five-field schema preserved")
print("PASS: uncertain gripper remains masked inside u")

# ---------------------------------------------------------
# 8. Gradient boundary
# ---------------------------------------------------------

grad = doc[
    "gradient_verification"
]

req(
    grad["backward_executed"] is True,
    "controlled backward missing"
)

req(
    grad["backward_scope"]
    == "project-local reasoning head only",
    "backward scope changed"
)

req(
    grad[
        "reasoning_head_gradients_finite"
    ] is True,
    "reasoning gradients not finite"
)

req(
    grad[
        "masked_gripper_gradient_zero"
    ] is True,
    "masked gripper received gradient"
)

req(
    grad[
        "pretrained_smolvla_parameters_frozen"
    ] is True,
    "pretrained model not frozen"
)

req(
    grad[
        "pretrained_smolvla_parameter_grad_count"
    ] == 0,
    "pretrained model accumulated gradients"
)

req(
    grad[
        "optimizer_step_executed"
    ] is False,
    "optimizer step unexpectedly executed"
)

print("PASS: controlled reasoning-head backward verified")
print("PASS: pretrained SmolVLA gradient count = 0")
print("PASS: no optimizer step executed")

# ---------------------------------------------------------
# 9. Scientific activity boundary
# ---------------------------------------------------------

bounds = doc[
    "scientific_boundaries"
]

req(
    bounds[
        "native_smolvla_training_forward_executed"
    ] is True,
    "native training forward evidence missing"
)

req(
    bounds[
        "native_smolvla_loss_numerically_computed"
    ] is True,
    "native numerical loss evidence missing"
)

for key in [
    "policy_action_inference_executed",
    "simulator_action_executed",
    "optimizer_step_executed",
    "pretrained_parameter_update_executed",
    "full_training_run_executed",
    "third_party_smolvla_source_modified",
]:
    req(
        bounds[key] is False,
        f"unexpected activity: {key}"
    )

req(
    bounds["learned_adapter_training_steps"]
    == 0,
    "learned adapter training occurred"
)

print("PASS: no policy action inference")
print("PASS: no simulator action")
print("PASS: no parameter update or training run")
print("PASS: no third-party SmolVLA source modification")

# ---------------------------------------------------------
# 10. AST audit of experiment script
# ---------------------------------------------------------

tree = ast.parse(
    SCRIPT.read_text()
)

optimizer_step_calls = 0
select_action_calls = 0
predict_chunk_calls = 0

for node in ast.walk(tree):

    if isinstance(
        node,
        ast.Call,
    ):
        fn = node.func

        if isinstance(
            fn,
            ast.Attribute,
        ):
            if fn.attr == "step":
                optimizer_step_calls += 1

            if fn.attr == "select_action":
                select_action_calls += 1

            if fn.attr == "predict_action_chunk":
                predict_chunk_calls += 1

req(
    optimizer_step_calls == 0,
    "experiment contains optimizer .step() call"
)

req(
    select_action_calls == 0,
    "experiment contains select_action() call"
)

req(
    predict_chunk_calls == 0,
    "experiment contains predict_action_chunk() call"
)

print("PASS: AST confirms zero optimizer.step() calls")
print("PASS: AST confirms zero select_action() calls")
print("PASS: AST confirms zero predict_action_chunk() calls")

# ---------------------------------------------------------
# 11. Runtime output evidence
# ---------------------------------------------------------

required_lines = [
    "PASS: genuine tensor prefix_out captured",
    "PASS: original vlm_with_expert.forward restored after native forward",
    "PASS: genuine native SmolVLA forward completed",
    "PASS: native flow-matching loss = 0.45086414",
    "PASS: real contextualized prefix_out shape = [1, 149, 960]",
    "PASS: real-prefix reasoning loss = 1.96704161",
    "PASS: q/e/rho/u/g = 5 active semantic fields",
    "PASS: u.gripper remains masked inside u",
    "PASS: lambda_reason=0 exactly recovers genuine native SmolVLA loss",
    "PASS: combined controlled loss = 0.94262457",
    "PASS: controlled backward executed through reasoning head",
    "PASS: frozen pretrained SmolVLA accumulated zero gradients",
    "PASS: no optimizer step",
    "PASS: no policy action inference",
    "PASS: no simulator action",
    "DAY 22 BLOCK 3 REAL NATIVE + REASONING FORWARD: PASS",
]

for line in required_lines:
    req(
        line in text,
        f"runtime evidence missing: {line}"
    )

print("PASS: runtime text independently matches stored evidence")

# ---------------------------------------------------------
# 12. Gate state must remain conservative
# ---------------------------------------------------------

gates = doc[
    "gate_status_after_real_forward"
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
    == "unverified_pending_independent_real_forward_audit",
    "G4 was prematurely promoted"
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
    doc["training_ready"] is False,
    "training readiness prematurely enabled"
)

print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED for Block 4 decision")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

print()
print("DAY 22 BLOCK 3 INDEPENDENT REAL-FORWARD AUDIT: PASS")
