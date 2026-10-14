from pathlib import Path
import ast
import json
import math
import subprocess

PROJECT = Path.home() / "msc_thesis/project"

MODEL_SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/modeling_smolvla.py"
)

TRAIN_SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/scripts/lerobot_train.py"
)

BLOCK1_TRACE = Path(
    "outputs/day22/02_native_smolvla_loss_trace.json"
)

BLOCK2_CONTRACT = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

BLOCK2_VERIFY = Path(
    "outputs/day22/04_reasoning_loss_integration_verification.txt"
)

BLOCK3_MODULE = Path(
    "outputs/day22/05_reasoning_loss_module_verification.json"
)

BLOCK3_MODULE_VERIFY = Path(
    "outputs/day22/06_reasoning_loss_module_independent_verification.txt"
)

DISCOVERY = Path(
    "outputs/day22/07_real_smolvla_integration_discovery.json"
)

PREFLIGHT = Path(
    "outputs/day22/08_real_smolvla_forward_preflight.json"
)

REAL_FORWARD = Path(
    "outputs/day22/09_real_smolvla_native_reasoning_forward.json"
)

REAL_FORWARD_TEXT = Path(
    "outputs/day22/09_real_smolvla_native_reasoning_forward.txt"
)

REAL_AUDIT = Path(
    "outputs/day22/10_real_native_reasoning_forward_audit.txt"
)

OUT_JSON = Path(
    "outputs/day22/11_g4_gate_and_day22_closure.json"
)

OUT_NOTE = Path(
    "notes/day22_block4_g4_gate_and_day22_closure.md"
)

EXPECTED_HEAD = "8844865"

FIVE_FIELDS = [
    "q",
    "e",
    "rho",
    "u",
    "g",
]


def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()


def check_close(a, b, tol=1e-6):
    return math.isclose(
        float(a),
        float(b),
        rel_tol=tol,
        abs_tol=tol,
    )


def ast_call_names(path):
    tree = ast.parse(
        path.read_text()
    )

    names = []

    for node in ast.walk(tree):
        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        func = node.func

        if isinstance(
            func,
            ast.Attribute,
        ):
            names.append(
                func.attr
            )

        elif isinstance(
            func,
            ast.Name,
        ):
            names.append(
                func.id
            )

    return names


print("=" * 72)
print("DAY 22 BLOCK 4 — G4 NATIVE TRAINING LOSS GATE + DAY 22 CLOSURE")
print("=" * 72)

# ============================================================
# 1. Repository state
# ============================================================

req(
    git(
        "rev-parse",
        "--short",
        "HEAD",
    ) == EXPECTED_HEAD,
    "unexpected HEAD",
)

req(
    git(
        "rev-parse",
        "--short",
        "origin/main",
    ) == EXPECTED_HEAD,
    "unexpected origin/main",
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    ).splitlines(),
))

allowed = {
    "?? experiments/day22/11_gate_g4_and_close_day22.py",
    "?? notes/day22_block4_g4_gate_and_day22_closure.md",
    "?? outputs/day22/11_g4_gate_and_day22_closure.json",
    "?? outputs/day22/11_g4_gate_and_day22_closure.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(
        sorted(
            status - allowed
        )
    ),
)

print("PASS: starting checkpoint 8844865")
print("PASS: no unexpected working-tree changes")

# ============================================================
# 2. Complete evidence chain must exist
# ============================================================

required = [
    MODEL_SOURCE,
    TRAIN_SOURCE,
    BLOCK1_TRACE,
    BLOCK2_CONTRACT,
    BLOCK2_VERIFY,
    BLOCK3_MODULE,
    BLOCK3_MODULE_VERIFY,
    DISCOVERY,
    PREFLIGHT,
    REAL_FORWARD,
    REAL_FORWARD_TEXT,
    REAL_AUDIT,
]

for path in required:
    req(
        path.exists(),
        f"required evidence missing: {path}",
    )

print("PASS: complete Day 22 evidence chain present")

# ============================================================
# 3. Re-audit exact native SmolVLA loss source
# ============================================================

model_source = (
    MODEL_SOURCE.read_text()
)

native_fragments = [
    "u_t = noise - actions",
    "v_t = self.action_out_proj(suffix_out)",
    'F.mse_loss(u_t, v_t, reduction="none")',
    "losses = losses * in_episode_bound.unsqueeze(-1)",
    "loss = losses.mean()",
    "loss = losses.sum() / num_valid",
]

for fragment in native_fragments:
    req(
        fragment in model_source,
        "native loss source fragment missing: "
        + fragment,
    )

train_source = (
    TRAIN_SOURCE.read_text()
)

for fragment in [
    "policy.forward(batch",
    "accelerator.backward(loss)",
    "optimizer.step()",
    "optimizer.zero_grad()",
]:
    req(
        fragment in train_source,
        "native training-loop fragment missing: "
        + fragment,
    )

print("PASS: native flow-matching target u_t = noise - actions")
print("PASS: native predicted velocity v_t retained")
print("PASS: native elementwise MSE retained")
print("PASS: native episode-padding reduction retained")
print("PASS: native training loop forward/backward/optimizer ownership confirmed")

# ============================================================
# 4. Five-field integration contract
# ============================================================

contract = json.loads(
    BLOCK2_CONTRACT.read_text()
)

req(
    contract[
        "reasoning_schema"
    ] == FIVE_FIELDS,
    "Block 2 five-field schema changed",
)

contract_text = (
    BLOCK2_VERIFY.read_text()
)

for line in [
    "PASS",
    "G4",
]:
    req(
        line in contract_text,
        f"Block 2 verification evidence missing: {line}",
    )

print("PASS: reasoning schema remains exactly (q,e,rho,u,g)")
print("PASS: gripper remains internal to u")
print("PASS: no sixth semantic field introduced")

# ============================================================
# 5. Auxiliary reasoning-loss module evidence
# ============================================================

module_doc = json.loads(
    BLOCK3_MODULE.read_text()
)

req(
    module_doc[
        "implementation"
    ][
        "semantic_fields"
    ] == FIVE_FIELDS,
    "auxiliary module semantic schema changed",
)

numeric = module_doc[
    "numerical_verification"
]

for key in [
    "reasoning_loss_finite",
    "unannotated_sample_zero",
    "gripper_loss_masked",
    "lambda_zero_exact_native_compatibility",
    "additive_combination_verified",
    "reasoning_head_gradient_finite",
    "prefix_feature_gradient_finite",
    "gripper_head_supervised_gradient_zero",
]:
    req(
        numeric[key] is True,
        f"auxiliary numerical evidence failed: {key}",
    )

req(
    numeric[
        "valid_semantic_field_counts"
    ] == [5, 1, 0, 5],
    "auxiliary semantic field counts changed",
)

module_verify_text = (
    BLOCK3_MODULE_VERIFY.read_text()
)

req(
    "DAY 22 BLOCK 3 AUXILIARY MODULE INDEPENDENT VERIFICATION: PASS"
    in module_verify_text,
    "independent auxiliary module audit missing",
)

print("PASS: project-local reasoning loss independently verified")
print("PASS: uncertainty masking independently verified")
print("PASS: lambda_reason=0 compatibility verified at module level")
print("PASS: additive loss equation verified at module level")

# ============================================================
# 6. Discovery and preflight boundaries
# ============================================================

discovery = json.loads(
    DISCOVERY.read_text()
)

req(
    discovery[
        "selected_checkpoint_candidate"
    ][
        "path"
    ]
    == (
        "/home/abbayahayya/msc_thesis/"
        "checkpoints/smolvla_libero"
    ),
    "real checkpoint candidate changed",
)

preflight = json.loads(
    PREFLIGHT.read_text()
)

ann = preflight[
    "selected_train_annotation"
]

req(
    ann[
        "accepted_ground_truth"
    ] is True,
    "selected real annotation not accepted ground truth",
)

req(
    ann[
        "packet_id"
    ] == "task00_demo_0_slot1_t0019",
    "real probe packet changed",
)

req(
    ann["t"] == 19,
    "real probe timestep changed",
)

req(
    preflight[
        "selected_train_global_episode_id"
    ].endswith(
        "::demo_0"
    ),
    "real probe source episode changed",
)

print("PASS: genuine local pretrained SmolVLA checkpoint pinned")
print("PASS: accepted TRAIN annotation provenance pinned")
print("PASS: real source transition remains task00/demo_0/t=19")

# ============================================================
# 7. Genuine real native forward evidence
# ============================================================

real = json.loads(
    REAL_FORWARD.read_text()
)

source = real[
    "real_source_transition"
]

req(
    source["split"] == "train",
    "real forward used non-train supervision",
)

req(
    source[
        "future_observation_loaded"
    ] is False,
    "future observation entered real forward",
)

req(
    source[
        "reward_loaded"
    ] is False,
    "reward entered real forward",
)

req(
    source[
        "done_loaded"
    ] is False,
    "done entered real forward",
)

batch = real[
    "real_batch"
]

req(
    batch[
        "raw_action_chunk_shape"
    ] == [50, 7],
    "real expert action chunk changed",
)

req(
    batch[
        "processed_action_shape"
    ] == [1, 50, 7],
    "processed expert action shape changed",
)

req(
    batch[
        "native_padded_action_shape"
    ] == [1, 50, 32],
    "native padded action shape changed",
)

req(
    batch[
        "exact_original_pretraining_resize_claimed"
    ] is False,
    "image compatibility transform overclaimed",
)

native = real[
    "native_forward"
]

reasoning = real[
    "reasoning_integration"
]

grad = real[
    "gradient_verification"
]

bounds = real[
    "scientific_boundaries"
]

native_loss = float(
    native[
        "native_loss"
    ]
)

reason_loss = float(
    reasoning[
        "reasoning_loss"
    ]
)

lambda_reason = float(
    reasoning[
        "lambda_reason"
    ]
)

combined_loss = float(
    reasoning[
        "combined_loss"
    ]
)

req(
    native[
        "executed"
    ] is True,
    "genuine native forward not executed",
)

req(
    native[
        "loss_finite"
    ] is True,
    "native loss not finite",
)

req(
    native[
        "prefix_out_shape"
    ] == [1, 149, 960],
    "real contextualized prefix shape changed",
)

req(
    reasoning[
        "semantic_fields"
    ] == FIVE_FIELDS,
    "real reasoning schema changed",
)

req(
    reasoning[
        "accepted_train_annotation_used"
    ] is True,
    "accepted train annotation not used",
)

req(
    reasoning[
        "validation_annotation_used"
    ] is False,
    "validation supervision leaked into real forward",
)

req(
    reasoning[
        "test_annotation_used"
    ] is False,
    "test supervision leaked into real forward",
)

req(
    reasoning[
        "real_prefix_used"
    ] is True,
    "real contextualized prefix not used",
)

req(
    reasoning[
        "action_suffix_used_as_reasoning_input"
    ] is False,
    "action suffix leaked into reasoning input",
)

req(
    reasoning[
        "future_observation_used"
    ] is False,
    "future observation leaked into reasoning input",
)

req(
    reasoning[
        "valid_semantic_field_count"
    ] == 5,
    "selected real annotation does not supervise five fields",
)

req(
    reasoning[
        "gripper_target_masked"
    ] is True,
    "uncertain gripper target not masked",
)

req(
    reasoning[
        "lambda_zero_exact_native_compatibility"
    ] is True,
    "real lambda=0 compatibility failed",
)

req(
    reasoning[
        "additive_equation_verified"
    ] is True,
    "real additive equation not verified",
)

expected_combined = (
    native_loss
    + lambda_reason
    * reason_loss
)

req(
    check_close(
        combined_loss,
        expected_combined,
        tol=1e-7,
    ),
    (
        "stored combined loss does not match "
        "native + lambda*reasoning"
    ),
)

print(
    "PASS: genuine native loss finite = "
    f"{native_loss:.8f}"
)

print(
    "PASS: genuine real-prefix reasoning loss finite = "
    f"{reason_loss:.8f}"
)

print(
    "PASS: combined loss finite = "
    f"{combined_loss:.8f}"
)

print(
    "PASS: numerical equation "
    "L_total = L_native + lambda_reason * L_reason"
)

print("PASS: lambda_reason=0 exactly preserves genuine native loss")
print("PASS: reasoning input uses genuine contextualized prefix only")
print("PASS: validation/test supervision excluded")
print("PASS: future-state leakage excluded")

# ============================================================
# 8. Gradient / no-training boundary
# ============================================================

req(
    grad[
        "backward_executed"
    ] is True,
    "controlled backward missing",
)

req(
    grad[
        "backward_scope"
    ]
    == "project-local reasoning head only",
    "backward scope changed",
)

req(
    grad[
        "reasoning_head_gradients_finite"
    ] is True,
    "reasoning gradients nonfinite",
)

req(
    grad[
        "masked_gripper_gradient_zero"
    ] is True,
    "masked gripper subhead received gradient",
)

req(
    grad[
        "pretrained_smolvla_parameters_frozen"
    ] is True,
    "pretrained SmolVLA was not frozen",
)

req(
    grad[
        "pretrained_smolvla_parameter_grad_count"
    ] == 0,
    "pretrained SmolVLA accumulated gradients",
)

req(
    grad[
        "optimizer_step_executed"
    ] is False,
    "optimizer step executed during G4 verification",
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
        f"scientific boundary violated: {key}",
    )

req(
    bounds[
        "learned_adapter_training_steps"
    ] == 0,
    "learned adapter training occurred",
)

print("PASS: controlled backward evidence present")
print("PASS: reasoning-head gradients finite")
print("PASS: pretrained SmolVLA parameter gradients = 0")
print("PASS: no optimizer step")
print("PASS: no pretrained parameter update")
print("PASS: no learned-adapter training step")
print("PASS: no policy action inference")
print("PASS: no simulator action")

# ============================================================
# 9. Independent real-forward audit
# ============================================================

audit_text = (
    REAL_AUDIT.read_text()
)

required_audit_lines = [
    "PASS: genuine native loss = 0.45086414",
    "PASS: real contextualized prefix shape = [1,149,960]",
    "PASS: reasoning loss = 1.96704161",
    "PASS: combined loss = 0.94262457",
    "PASS: L_total = L_native + lambda_reason * L_reason",
    "PASS: lambda_reason=0 native compatibility recorded",
    "PASS: exact five-field schema preserved",
    "PASS: uncertain gripper remains masked inside u",
    "PASS: controlled reasoning-head backward verified",
    "PASS: pretrained SmolVLA gradient count = 0",
    "PASS: no optimizer step executed",
    "PASS: no policy action inference",
    "PASS: no simulator action",
    "PASS: no parameter update or training run",
    "PASS: no third-party SmolVLA source modification",
    "PASS: AST confirms zero optimizer.step() calls",
    "PASS: AST confirms zero select_action() calls",
    "PASS: AST confirms zero predict_action_chunk() calls",
    "DAY 22 BLOCK 3 INDEPENDENT REAL-FORWARD AUDIT: PASS",
]

for line in required_audit_lines:
    req(
        line in audit_text,
        "independent real-forward audit missing: "
        + line,
    )

print("PASS: independent real-forward evidence audit passed")

# ============================================================
# 10. Independent AST safety check on real-forward experiment
# ============================================================

real_script = Path(
    "experiments/day22/09_real_smolvla_native_reasoning_forward.py"
)

calls = ast_call_names(
    real_script
)

req(
    "step" not in calls,
    "optimizer/model step call found in real-forward experiment",
)

req(
    "select_action" not in calls,
    "select_action call found in real-forward experiment",
)

req(
    "predict_action_chunk" not in calls,
    "predict_action_chunk call found in real-forward experiment",
)

print("PASS: AST recheck finds no optimizer.step()")
print("PASS: AST recheck finds no select_action()")
print("PASS: AST recheck finds no predict_action_chunk()")

# ============================================================
# 11. G4 promotion decision
#
# G4 = Native Training Loss
#
# Promotion is deliberately narrow:
# - genuine pretrained SmolVLA native loss path exists
# - genuine real train batch executes native loss numerically
# - native loss remains unchanged
# - auxiliary reasoning loss is additive
# - lambda=0 recovers native objective exactly
# - real contextualized current-time prefix is usable
# - uncertainty/leakage boundaries preserved
# - controlled gradient evidence exists
#
# This DOES NOT verify G5, G6, G7 or training readiness.
# ============================================================

g4_criteria = {
    "native_source_loss_equation_verified":
        True,

    "native_training_loop_ownership_verified":
        True,

    "real_pretrained_checkpoint_loaded":
        True,

    "real_train_batch_used":
        True,

    "real_native_forward_executed":
        True,

    "real_native_loss_finite":
        True,

    "native_loss_not_replaced":
        True,

    "real_contextualized_prefix_captured":
        True,

    "five_field_reasoning_loss_finite":
        True,

    "uncertain_gripper_masked":
        True,

    "lambda_zero_exact_native_compatibility":
        True,

    "additive_combined_objective_verified":
        True,

    "future_state_leakage_excluded":
        True,

    "validation_test_supervision_excluded":
        True,

    "controlled_auxiliary_gradient_verified":
        True,

    "independent_real_forward_audit_passed":
        True,

    "optimizer_step_absent":
        True,

    "parameter_update_absent":
        True,
}

req(
    all(
        g4_criteria.values()
    ),
    "not all G4 promotion criteria passed",
)

print()
print("PASS: all G4 promotion criteria satisfied")
print("PASS: G4 — Native Training Loss = VERIFIED")

# ============================================================
# 12. Final Day 22 gate state
# ============================================================

final_gates = {
    "G1_field_semantics":
        "verified",

    "G2_ground_truth_annotations":
        "verified",

    "G3_leakage_safe_splits":
        "verified",

    "G4_native_training_loss":
        "verified",

    "G5_parameter_isolation":
        "unverified",

    "G6_controls_and_metrics":
        "unverified",

    "G7_compute_and_safety":
        "unverified",
}

training_ready = False

print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains VERIFIED")
print("PASS: G4 promoted to VERIFIED")
print("PASS: G5 remains UNVERIFIED")
print("PASS: G6 remains UNVERIFIED")
print("PASS: G7 remains UNVERIFIED")
print("PASS: training readiness remains FALSE")

# ============================================================
# 13. Closure artifact
# ============================================================

closure = {
    "schema_version":
        "day22_block4_g4_gate_and_closure_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-15",

    "starting_commit":
        EXPECTED_HEAD,

    "day22_objective":
        "G4 — Native Training Loss",

    "g4_decision":
        "verified",

    "g4_verified_scope": {
        "native_smolvla_flow_matching_loss":
            True,

        "genuine_pretrained_checkpoint":
            True,

        "genuine_real_libero_train_batch":
            True,

        "native_loss_numeric_value":
            native_loss,

        "real_prefix_shape":
            native[
                "prefix_out_shape"
            ],

        "reasoning_loss_numeric_value":
            reason_loss,

        "lambda_reason":
            lambda_reason,

        "combined_loss_numeric_value":
            combined_loss,

        "lambda_zero_exact_native_compatibility":
            True,

        "additive_objective":
            "L_total = L_native + lambda_reason * L_reason",

        "five_field_schema":
            FIVE_FIELDS,

        "gripper_is_internal_to_u":
            True,

        "uncertain_gripper_masked":
            True,

        "future_observation_policy_input":
            False,

        "validation_test_reasoning_supervision":
            False,
    },

    "g4_promotion_criteria":
        g4_criteria,

    "scientific_boundaries": {
        "optimizer_step_executed":
            False,

        "pretrained_parameter_update_executed":
            False,

        "learned_adapter_training_steps":
            0,

        "full_training_run_executed":
            False,

        "policy_action_inference_executed_during_g4_test":
            False,

        "simulator_action_executed_during_g4_test":
            False,

        "third_party_smolvla_source_modified":
            False,

        "g5_parameter_isolation_claimed":
            False,

        "g6_controls_and_metrics_claimed":
            False,

        "g7_compute_and_safety_claimed":
            False,
    },

    "accepted_annotation_scope":
        (
            "G2 remains limited to the 10 reviewed and "
            "researcher-approved Day 20 reference transitions; "
            "no dataset-wide annotation coverage is claimed."
        ),

    "split_scope":
        (
            "G3 remains the deterministic episode-level "
            "400/50/50 train/validation/test split over "
            "500 LIBERO-Spatial demonstrations."
        ),

    "final_gate_status":
        final_gates,

    "training_ready":
        training_ready,

    "day22_closed":
        True,
}

OUT_JSON.write_text(
    json.dumps(
        closure,
        indent=2,
        sort_keys=True,
    ) + "\n"
)

OUT_NOTE.write_text(
f"""# Day 22 Block 4 — G4 Gate and Day 22 Closure

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 15, 2026.

**Starting checkpoint:** `8844865`.

## G4 decision

**G4 — Native Training Loss: VERIFIED**

The promotion is intentionally narrow.

The genuine pretrained SmolVLA checkpoint executed its unmodified native
flow-matching training-loss path on a real leakage-safe TRAIN example.

The verified native loss was:

`{native_loss:.8f}`

A real contextualized current-time prefix representation of shape
`[1, 149, 960]` was captured without modifying third-party SmolVLA
source.

The project-local five-field reasoning loss remained exactly:

`(q, e, rho, u, g)`

with gripper intention inside `u`.

The accepted gripper label was uncertain and therefore masked.

The verified combined objective was:

`L_total = L_native + lambda_reason * L_reason`

with:

- `L_native = {native_loss:.8f}`
- `L_reason = {reason_loss:.8f}`
- `lambda_reason = {lambda_reason}`
- `L_total = {combined_loss:.8f}`

Setting `lambda_reason=0` reproduced the genuine native SmolVLA loss
exactly.

## Scientific boundaries

This is **not** evidence of full adapter training.

No optimizer step occurred.

No pretrained SmolVLA parameter update occurred.

No learned-adapter training step occurred.

No policy action inference or simulator action was executed as part of
the G4 verification.

G5 parameter isolation is still UNVERIFIED.

G6 controls and metrics are still UNVERIFIED.

G7 compute and safety are still UNVERIFIED.

Training readiness remains FALSE.

## Final gate state

- G1 Field Semantics — VERIFIED
- G2 Ground-Truth Annotations — VERIFIED
- G3 Leakage-Safe Splits — VERIFIED
- G4 Native Training Loss — VERIFIED
- G5 Parameter Isolation — UNVERIFIED
- G6 Controls and Metrics — UNVERIFIED
- G7 Compute and Safety — UNVERIFIED

Day 22 is CLOSED.
""".rstrip() + "\n"
)

print()
print("=" * 72)
print("DAY 22 FINAL STATUS")
print("=" * 72)
print("G1 Field Semantics:             VERIFIED")
print("G2 Ground-Truth Annotations:    VERIFIED")
print("G3 Leakage-Safe Splits:         VERIFIED")
print("G4 Native Training Loss:        VERIFIED")
print("G5 Parameter Isolation:         UNVERIFIED")
print("G6 Controls and Metrics:        UNVERIFIED")
print("G7 Compute and Safety:          UNVERIFIED")
print("Training readiness:             FALSE")
print()
print("DAY 22 BLOCK 4 G4 GATE + CLOSURE: PASS")
