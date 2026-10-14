from pathlib import Path
import json
import subprocess

import torch

CONTRACT = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/modeling_smolvla.py"
)

MASK_SOURCE = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/common/vla_utils.py"
)

EXPECTED_HEAD = "1028668"

FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 22 BLOCK 2 — INDEPENDENT REASONING-LOSS CONTRACT VERIFICATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

doc = json.loads(
    CONTRACT.read_text()
)

req(
    doc["reasoning_schema"] == FIELDS,
    "reasoning schema changed"
)

print("PASS: exact reasoning schema = (q,e,rho,u,g)")

# ---------------------------------------------------------
# 2. Split boundary
# ---------------------------------------------------------

req(
    doc["annotation_split_counts"] == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    "accepted annotation split mismatch"
)

encoded = doc[
    "encoded_annotation_targets"
]

req(
    len(encoded) == 10,
    "expected 10 encoded annotations"
)

train_rows = [
    x for x in encoded
    if x["split"] == "train"
]

val_rows = [
    x for x in encoded
    if x["split"] == "validation"
]

test_rows = [
    x for x in encoded
    if x["split"] == "test"
]

req(len(train_rows) == 8, "expected 8 train labels")
req(len(val_rows) == 1, "expected 1 validation label")
req(len(test_rows) == 1, "expected 1 test label")

req(
    all(
        x["training_supervision_allowed"] is True
        for x in train_rows
    ),
    "train supervision not enabled"
)

req(
    all(
        x["training_supervision_allowed"] is False
        for x in val_rows + test_rows
    ),
    "validation/test labels leaked into training supervision"
)

print("PASS: reasoning supervision restricted to 8 train annotations")
print("PASS: validation annotation excluded from training loss")
print("PASS: test annotation excluded from training loss")

# ---------------------------------------------------------
# 3. Uncertainty masking
# ---------------------------------------------------------

counts = doc[
    "train_supervision_counts"
]

req(
    counts["q"] == 7,
    "q supervision count mismatch"
)

req(
    counts["e"] == 7,
    "e supervision count mismatch"
)

req(
    counts["rho_subject"] == 8,
    "rho.subject supervision count mismatch"
)

req(
    counts["rho_relation"] == 8,
    "rho.relation supervision count mismatch"
)

req(
    counts["rho_reference"] == 8,
    "rho.reference supervision count mismatch"
)

req(
    counts["u_arm"] == 7,
    "u.arm supervision count mismatch"
)

req(
    counts["u_gripper"] == 0,
    "u.gripper must remain unsupervised"
)

req(
    counts["g"] == 7,
    "g supervision count mismatch"
)

contract = doc["loss_contract"]

req(
    contract["uncertainty_policy"]
    ["uncertain_is_a_trainable_class"] is False,
    "uncertain incorrectly treated as semantic class"
)

req(
    contract["uncertainty_policy"]
    ["uncertain_target_id"] == -100,
    "uncertain target ID mismatch"
)

req(
    contract["uncertainty_policy"]
    ["unannotated_real_transition_reasoning_loss"] == 0.0,
    "unannotated transitions should contribute zero reasoning loss"
)

print("PASS: uncertain labels are masked")
print("PASS: unannotated samples contribute zero reasoning loss")
print("PASS: u.gripper has 0/8 supervised train targets")

# ---------------------------------------------------------
# 4. No sixth semantic field
# ---------------------------------------------------------

heads = contract[
    "reasoning_heads"
]

req(
    set(heads.keys()) == {
        "q",
        "e",
        "rho",
        "u",
        "g",
    },
    "reasoning-head structure introduced extra field"
)

req(
    heads["rho"]["semantic_field_count"] == 1,
    "rho must remain one semantic field"
)

req(
    heads["u"]["semantic_field_count"] == 1,
    "u must remain one semantic field"
)

req(
    heads["u"]["internal_subheads"]
    == [
        "arm_intention",
        "gripper_intention",
    ],
    "u internal structure changed"
)

print("PASS: no sixth gripper field exists")
print("PASS: rho remains one structured field")
print("PASS: u remains one structured field")

# ---------------------------------------------------------
# 5. Native-loss preservation
# ---------------------------------------------------------

native = contract[
    "native_action_loss"
]

total = contract[
    "total_loss"
]

req(
    native["status"]
    == "preserve_exact_native_path",
    "native action path not preserved"
)

req(
    native["may_be_replaced"] is False,
    "native loss may not be replaced"
)

req(
    total["native_action_loss_may_be_removed"] is False,
    "native action loss may not be removed"
)

req(
    total["equation"]
    == "L_total = L_action_native + lambda_reason * L_reason",
    "total loss equation changed"
)

req(
    total["native_compatibility_mode"]
    == "lambda_reason = 0 reproduces native action-loss objective",
    "native compatibility contract changed"
)

req(
    total["optimal_lambda_claimed"] is False,
    "unsupported optimal lambda claim"
)

print("PASS: native SmolVLA action loss remains mandatory")
print("PASS: auxiliary reasoning loss is additive")
print("PASS: lambda_reason=0 preserves native objective")
print("PASS: no optimal lambda_reason claimed")

# ---------------------------------------------------------
# 6. Current-time input boundary
# ---------------------------------------------------------

feature = contract[
    "reasoning_feature_source_candidate"
]

req(
    feature["source"] == "prefix_out",
    "unexpected reasoning feature candidate"
)

req(
    feature["inputs"] == [
        "current images",
        "current robot state",
        "task language tokens",
    ],
    "reasoning input contract changed"
)

for forbidden in [
    "observation_(t+1)",
    "future frames",
    "validation labels as training targets",
    "test labels as training targets",
]:
    req(
        forbidden in feature["must_not_use"],
        f"missing forbidden input: {forbidden}"
    )

req(
    feature[
        "suffix_or_action_conditioning_allowed"
    ] is False,
    "action-conditioned reasoning feature incorrectly allowed"
)

print("PASS: reasoning input limited to current-time prefix evidence")
print("PASS: future observation prohibited")
print("PASS: action-conditioned suffix prohibited")

# ---------------------------------------------------------
# 7. Independently verify prefix cannot attend to suffix
#
# Actual helper semantics:
# cumsum(key) <= cumsum(query)
#
# Representative structure:
# image/lang prefix = 0
# state boundary       = 1
# suffix actions       = 1,1,1,...
#
# Therefore each suffix action advances the cumulative
# attention block beyond all prefix queries.
# ---------------------------------------------------------

mask_source_text = MASK_SOURCE.read_text()

req(
    "cumsum = torch.cumsum(att_masks, dim=1)"
    in mask_source_text,
    "actual cumulative mask implementation missing"
)

req(
    "cumsum[:, None, :] <= cumsum[:, :, None]"
    in mask_source_text,
    "actual attention-direction equation missing"
)

model_text = SOURCE.read_text()

req(
    "att_masks += [0] * num_lang_embs"
    in model_text,
    "language prefix mask construction missing"
)

req(
    "att_masks += [1] * (states_seq_len)"
    in model_text,
    "state boundary mask construction missing"
)

req(
    "att_masks += [1] * self.config.chunk_size"
    in model_text,
    "action suffix mask construction missing"
)

# Minimal representative prefix:
# 2 image/lang tokens, 1 state token.
# Minimal suffix:
# 3 action tokens.
att_masks = torch.tensor(
    [[0, 0, 1, 1, 1, 1]],
    dtype=torch.bool,
)

pad_masks = torch.ones_like(
    att_masks,
    dtype=torch.bool,
)

cumsum = torch.cumsum(
    att_masks,
    dim=1,
)

att_2d = (
    cumsum[:, None, :]
    <= cumsum[:, :, None]
)

pad_2d = (
    pad_masks[:, None, :]
    * pad_masks[:, :, None]
)

mask = att_2d & pad_2d

prefix_len = 3

prefix_to_suffix = mask[
    0,
    :prefix_len,
    prefix_len:,
]

suffix_to_prefix = mask[
    0,
    prefix_len:,
    :prefix_len,
]

req(
    not bool(
        prefix_to_suffix.any().item()
    ),
    "prefix queries can attend to action suffix"
)

req(
    bool(
        suffix_to_prefix.any().item()
    ),
    "suffix should be able to condition on prefix"
)

print("PASS: independent attention-mask reconstruction completed")
print("PASS: prefix queries cannot attend to action suffix")
print("PASS: action suffix can attend to permitted prefix context")

# ---------------------------------------------------------
# 8. Train-only open vocabularies
# ---------------------------------------------------------

vocabs = doc[
    "vocabularies"
]

req(
    vocabs["e_train_only"]
    == [
        "<unk>",
        "black_bowl",
        "plate",
    ],
    "train-only entity vocabulary mismatch"
)

req(
    vocabs["rho_subject_train_only"]
    == [
        "<unk>",
        "black_bowl",
        "end_effector",
    ],
    "rho subject vocabulary mismatch"
)

req(
    vocabs["rho_reference_train_only"]
    == [
        "<unk>",
        "black_bowl",
        "plate",
    ],
    "rho reference vocabulary mismatch"
)

print("PASS: open semantic vocabularies derived from train labels only")
print("PASS: <unk> reserved for unseen validation/test semantics")

# ---------------------------------------------------------
# 9. No implementation/training yet
# ---------------------------------------------------------

bounds = doc[
    "implementation_boundaries"
]

for key in [
    "smolvla_source_modified_in_block2",
    "reasoning_head_implemented",
    "numerical_forward_executed",
    "numerical_loss_computed",
    "backward_executed",
    "optimizer_step_executed",
    "g4_verified",
]:
    req(
        bounds[key] is False,
        f"{key} unexpectedly true"
    )

req(
    bounds["training_steps"] == 0,
    "training steps unexpectedly nonzero"
)

req(
    bounds["model_inferences"] == 0,
    "model inference unexpectedly nonzero"
)

req(
    bounds["simulator_actions"] == 0,
    "simulator actions unexpectedly nonzero"
)

gates = doc[
    "gate_status_after_block2_design"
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

for gate in [
    "G4_native_training_loss",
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
    "training readiness prematurely true"
)

print("PASS: no SmolVLA implementation change occurred")
print("PASS: zero forward/loss/backward/optimizer execution")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

print()
print("DAY 22 BLOCK 2 INDEPENDENT CONTRACT VERIFICATION: PASS")
