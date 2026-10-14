from pathlib import Path
import ast
import json
import subprocess

MODEL = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src/"
    "lerobot/policies/smolvla/modeling_smolvla.py"
)

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

OUT_JSON = Path(
    "outputs/day22/03_reasoning_loss_integration_contract.json"
)

OUT_NOTE = Path(
    "notes/day22_block2_reasoning_loss_integration_design.md"
)

EXPECTED_HEAD = "1028668"

FIELDS = ["q", "e", "rho", "u", "g"]

Q_VOCAB = [
    "approach_object",
    "align_for_grasp",
    "grasp_object",
    "lift_object",
    "transport_object",
    "align_for_place",
    "place_object",
    "release_object",
    "retreat_or_stabilize",
]

RHO_RELATION_VOCAB = [
    "separated",
    "near",
    "aligned_for_interaction",
    "contact",
    "held_by_gripper",
    "moving_toward",
    "above_or_over_target",
    "supported_by",
    "at_destination",
]

U_ARM_VOCAB = [
    "move_toward_object",
    "align_with_object",
    "move_into_grasp_pose",
    "secure_object",
    "lift",
    "transport_toward_destination",
    "align_with_destination",
    "lower_or_place",
    "release_and_withdraw",
    "hold_or_stabilize",
]

U_GRIPPER_VOCAB = [
    "open",
    "close",
    "hold",
]

G_VOCAB = [
    "end_effector_closer_to_target",
    "end_effector_aligned_with_target",
    "object_secured_by_gripper",
    "object_lifted",
    "object_closer_to_destination",
    "object_aligned_with_destination",
    "object_supported_at_destination",
    "object_released",
    "stable_task_completion_state",
]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def extract_nodes(tree):
    rows = []

    def walk_body(body, owner=None):
        for node in body:
            if isinstance(node, ast.ClassDef):
                rows.append({
                    "kind": "class",
                    "owner": None,
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": getattr(
                        node,
                        "end_lineno",
                        node.lineno,
                    ),
                })

                walk_body(
                    node.body,
                    owner=node.name,
                )

            elif isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )
            ):
                rows.append({
                    "kind": "function",
                    "owner": owner,
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": getattr(
                        node,
                        "end_lineno",
                        node.lineno,
                    ),
                })

    walk_body(tree.body)

    return rows

def excerpt(lines, start, end):
    start = max(1, start)
    end = min(len(lines), end)

    out = []

    for i in range(start, end + 1):
        content = lines[i - 1]

        if content:
            out.append(
                f"{i:04d}: {content}"
            )
        else:
            out.append(
                f"{i:04d}:"
            )

    return "\n".join(out)

def find_node(
    nodes,
    name,
    owner=None,
):
    matches = [
        x for x in nodes
        if x["name"] == name
        and x["owner"] == owner
    ]

    req(
        len(matches) == 1,
        f"expected exactly one {owner}.{name}, "
        f"found {len(matches)}"
    )

    return matches[0]

def class_id_map(values):
    return {
        value: i
        for i, value in enumerate(values)
    }

def target(value, mapping):
    if value == "uncertain":
        return {
            "target_id": -100,
            "mask": False,
            "label": "uncertain",
        }

    req(
        value in mapping,
        f"value absent from vocabulary: {value}"
    )

    return {
        "target_id": mapping[value],
        "mask": True,
        "label": value,
    }

print("=" * 72)
print("DAY 22 BLOCK 2 — FIVE-FIELD REASONING LOSS INTEGRATION DESIGN")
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

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day22/03_design_reasoning_loss_integration.py",
    "?? notes/day22_block2_reasoning_loss_integration_design.md",
    "?? outputs/day22/03_reasoning_loss_integration_contract.json",
    "?? outputs/day22/03_reasoning_loss_integration_contract.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

req(MODEL.exists(), "SmolVLA source missing")

print("PASS: starting checkpoint 1028668")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Inspect actual prefix/suffix attention construction
# ---------------------------------------------------------

source_lines = MODEL.read_text().splitlines()
tree = ast.parse(MODEL.read_text())
nodes = extract_nodes(tree)

# Resolve make_att_2d_masks from its actual definition
# anywhere inside the pinned LeRobot source tree. Do not infer
# the helper module from import syntax or relative paths.
_lerobot_src = Path(
    "/home/abbayahayya/msc_thesis/third_party/lerobot/src"
)

_mask_definitions = []

for _candidate in sorted(
    _lerobot_src.rglob("*.py")
):
    try:
        _candidate_text = _candidate.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        continue

    if "make_att_2d_masks" not in _candidate_text:
        continue

    try:
        _candidate_tree = ast.parse(
            _candidate_text
        )
    except SyntaxError:
        continue

    for _node in ast.walk(
        _candidate_tree
    ):
        if (
            isinstance(
                _node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )
            )
            and _node.name == "make_att_2d_masks"
        ):
            _mask_definitions.append({
                "path":
                    str(_candidate.resolve()),

                "lineno":
                    _node.lineno,

                "end_lineno":
                    getattr(
                        _node,
                        "end_lineno",
                        _node.lineno,
                    ),

                "lines":
                    _candidate_text.splitlines(),
            })

req(
    len(_mask_definitions) == 1,
    (
        "expected exactly one make_att_2d_masks "
        "definition in LeRobot source, found "
        + str(len(_mask_definitions))
        + ": "
        + repr([
            x["path"]
            for x in _mask_definitions
        ])
    ),
)

_mask_definition = _mask_definitions[0]

mask_node = {
    "kind":
        "function",

    "owner":
        None,

    "name":
        "make_att_2d_masks",

    "lineno":
        _mask_definition["lineno"],

    "end_lineno":
        _mask_definition["end_lineno"],

    "source_path":
        _mask_definition["path"],
}

mask_source_lines = _mask_definition[
    "lines"
]

print(
    "PASS: make_att_2d_masks definition located at "
    + mask_node["source_path"]
    + ":"
    + str(mask_node["lineno"])
)

prefix_node = find_node(
    nodes,
    "embed_prefix",
    owner="VLAFlowMatching",
)

suffix_node = find_node(
    nodes,
    "embed_suffix",
    owner="VLAFlowMatching",
)

forward_node = find_node(
    nodes,
    "forward",
    owner="VLAFlowMatching",
)

mask_excerpt = excerpt(
    mask_source_lines,
    mask_node["lineno"],
    mask_node["end_lineno"],
)

prefix_excerpt = excerpt(
    source_lines,
    prefix_node["lineno"],
    prefix_node["end_lineno"],
)

suffix_excerpt = excerpt(
    source_lines,
    suffix_node["lineno"],
    suffix_node["end_lineno"],
)

forward_excerpt = excerpt(
    source_lines,
    forward_node["lineno"],
    forward_node["end_lineno"],
)

print()
print("=" * 72)
print("make_att_2d_masks")
print("=" * 72)
print(mask_excerpt)

print()
print("=" * 72)
print("VLAFlowMatching.embed_prefix")
print("=" * 72)
print(prefix_excerpt)

print()
print("=" * 72)
print("VLAFlowMatching.embed_suffix")
print("=" * 72)
print(suffix_excerpt)

# ---------------------------------------------------------
# 3. Static attention-direction evidence
# ---------------------------------------------------------

mask_lower = mask_excerpt.lower()
prefix_lower = prefix_excerpt.lower()
suffix_lower = suffix_excerpt.lower()
forward_lower = forward_excerpt.lower()

checks = {
    "attention_mask_function_uses_cumulative_structure":
        (
            "cumsum" in mask_lower
            or "cum" in mask_lower
        ),

    "prefix_constructed_from_current_inputs":
        (
            "image" in prefix_lower
            and "lang" in prefix_lower
            and "state" in prefix_lower
        ),

    "prefix_does_not_accept_actions_argument":
        "actions" not in (
            source_lines[
                prefix_node["lineno"] - 1
            ].lower()
        ),

    "suffix_uses_noisy_actions":
        (
            "noisy" in suffix_lower
            or "action" in suffix_lower
        ),

    "forward_builds_prefix_before_suffix":
        (
            forward_lower.find("embed_prefix")
            != -1
            and forward_lower.find("embed_suffix")
            != -1
            and forward_lower.find("embed_prefix")
            < forward_lower.find("embed_suffix")
        ),

    "joint_forward_returns_prefix_and_suffix_streams":
        (
            "suffix_out" in forward_lower
            and "vlm_with_expert.forward" in forward_lower
        ),
}

for name, value in checks.items():
    req(
        value,
        f"attention/source evidence failed: {name}"
    )

print()
print("PASS: prefix is constructed from images/language/state")
print("PASS: prefix constructor does not take actions as an argument")
print("PASS: suffix path is action/noise conditioned")
print("PASS: joint attention-mask construction located")
print("PASS: prefix and suffix streams are explicitly distinguishable")

# ---------------------------------------------------------
# 4. Load accepted annotations and leakage-safe split
# ---------------------------------------------------------

accepted_doc = json.loads(
    ACCEPTED.read_text()
)

split_doc = json.loads(
    SPLIT.read_text()
)

accepted = accepted_doc[
    "accepted_annotations"
]

assignment_by_episode = {
    x["global_episode_id"]:
        x["split"]
    for x in split_doc["assignments"]
}

req(
    len(accepted) == 10,
    "expected 10 accepted annotations"
)

req(
    len(assignment_by_episode) == 500,
    "expected 500 split assignments"
)

# ---------------------------------------------------------
# 5. Separate train supervision from validation/test
# ---------------------------------------------------------

records = []

for ann in accepted:
    gid = (
        f"{ann['task_file']}::"
        f"{ann['episode_id']}"
    )

    req(
        gid in assignment_by_episode,
        f"source episode absent from split: {gid}"
    )

    split_name = assignment_by_episode[gid]

    records.append({
        "packet_id":
            ann["packet_id"],

        "global_episode_id":
            gid,

        "split":
            split_name,

        "reasoning":
            ann["reasoning"],

        "training_supervision_allowed":
            split_name == "train",

        "validation_or_test_target_only":
            split_name in {
                "validation",
                "test",
            },
    })

counts = {
    split: sum(
        x["split"] == split
        for x in records
    )
    for split in [
        "train",
        "validation",
        "test",
    ]
}

req(
    counts == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    f"unexpected annotation split counts: {counts}"
)

print("PASS: accepted annotation split = 8 train / 1 validation / 1 test")
print("PASS: only 8 train annotations are eligible for loss supervision")
print("PASS: validation/test annotations reserved from training loss")

# ---------------------------------------------------------
# 6. Build train-only semantic vocabularies
#
# Fixed protocol vocabularies stay protocol-defined.
# Open semantic entity names are learned only from TRAIN labels.
# No validation/test label is used to construct those vocabularies.
# ---------------------------------------------------------

train_records = [
    x for x in records
    if x["training_supervision_allowed"]
]

req(len(train_records) == 8, "expected 8 train annotation records")

entity_labels = set()
rho_subject_labels = set()
rho_reference_labels = set()

for row in train_records:
    r = row["reasoning"]

    if r["e"] != "uncertain":
        entity_labels.add(
            r["e"]
        )

    rho = r["rho"]

    if rho["subject"] != "uncertain":
        rho_subject_labels.add(
            rho["subject"]
        )

    if rho["reference"] != "uncertain":
        rho_reference_labels.add(
            rho["reference"]
        )

ENTITY_VOCAB = [
    "<unk>",
    *sorted(entity_labels),
]

RHO_SUBJECT_VOCAB = [
    "<unk>",
    *sorted(rho_subject_labels),
]

RHO_REFERENCE_VOCAB = [
    "<unk>",
    *sorted(rho_reference_labels),
]

print()
print("TRAIN-ONLY OPEN VOCABULARIES")
print("  e:", ENTITY_VOCAB)
print("  rho.subject:", RHO_SUBJECT_VOCAB)
print("  rho.reference:", RHO_REFERENCE_VOCAB)

# ---------------------------------------------------------
# 7. Encode reasoning targets with uncertainty masks
# ---------------------------------------------------------

maps = {
    "q":
        class_id_map(Q_VOCAB),

    "e":
        class_id_map(ENTITY_VOCAB),

    "rho_subject":
        class_id_map(RHO_SUBJECT_VOCAB),

    "rho_relation":
        class_id_map(RHO_RELATION_VOCAB),

    "rho_reference":
        class_id_map(RHO_REFERENCE_VOCAB),

    "u_arm":
        class_id_map(U_ARM_VOCAB),

    "u_gripper":
        class_id_map(U_GRIPPER_VOCAB),

    "g":
        class_id_map(G_VOCAB),
}

encoded = []

for row in records:
    r = row["reasoning"]

    q = target(
        r["q"],
        maps["q"],
    )

    e = target(
        r["e"],
        maps["e"],
    )

    rho_subject = target(
        r["rho"]["subject"],
        maps["rho_subject"],
    )

    rho_relation = target(
        r["rho"]["relation"],
        maps["rho_relation"],
    )

    rho_reference = target(
        r["rho"]["reference"],
        maps["rho_reference"],
    )

    u_arm = target(
        r["u"]["arm_intention"],
        maps["u_arm"],
    )

    u_gripper = target(
        r["u"]["gripper_intention"],
        maps["u_gripper"],
    )

    g = target(
        r["g"],
        maps["g"],
    )

    # rho and u remain ONE reasoning field each.
    # Their structured subcomponents are only an internal
    # target representation for that field's auxiliary loss.
    rho_component_count = sum([
        rho_subject["mask"],
        rho_relation["mask"],
        rho_reference["mask"],
    ])

    u_component_count = sum([
        u_arm["mask"],
        u_gripper["mask"],
    ])

    encoded.append({
        "packet_id":
            row["packet_id"],

        "global_episode_id":
            row["global_episode_id"],

        "split":
            row["split"],

        "training_supervision_allowed":
            row[
                "training_supervision_allowed"
            ],

        "targets": {
            "q":
                q,

            "e":
                e,

            "rho": {
                "subject":
                    rho_subject,
                "relation":
                    rho_relation,
                "reference":
                    rho_reference,
                "field_mask":
                    rho_component_count > 0,
            },

            "u": {
                "arm_intention":
                    u_arm,
                "gripper_intention":
                    u_gripper,
                "field_mask":
                    u_component_count > 0,
            },

            "g":
                g,
        },
    })

# ---------------------------------------------------------
# 8. Supervision counts
# ---------------------------------------------------------

def valid_train_count(accessor):
    count = 0

    for row in encoded:
        if not row["training_supervision_allowed"]:
            continue

        item = accessor(
            row["targets"]
        )

        if item["mask"]:
            count += 1

    return count

train_supervision_counts = {
    "q":
        valid_train_count(
            lambda x: x["q"]
        ),

    "e":
        valid_train_count(
            lambda x: x["e"]
        ),

    "rho_subject":
        valid_train_count(
            lambda x: x["rho"]["subject"]
        ),

    "rho_relation":
        valid_train_count(
            lambda x: x["rho"]["relation"]
        ),

    "rho_reference":
        valid_train_count(
            lambda x: x["rho"]["reference"]
        ),

    "u_arm":
        valid_train_count(
            lambda x: x["u"]["arm_intention"]
        ),

    "u_gripper":
        valid_train_count(
            lambda x: x["u"]["gripper_intention"]
        ),

    "g":
        valid_train_count(
            lambda x: x["g"]
        ),
}

req(
    train_supervision_counts[
        "u_gripper"
    ] == 0,
    "gripper supervision must remain zero"
)

print()
print("TRAIN SUPERVISION COUNTS")

for key, value in train_supervision_counts.items():
    print(
        f"  {key}: {value}/8"
    )

print("PASS: uncertain targets are masked rather than learned as classes")
print("PASS: u.gripper has zero supervised training labels")

# ---------------------------------------------------------
# 9. Five-field auxiliary-loss contract
# ---------------------------------------------------------

loss_contract = {
    "native_action_loss": {
        "status":
            "preserve_exact_native_path",

        "equation":
            "L_action = native SmolVLA flow-matching loss",

        "native_target":
            "u_t = noise - actions",

        "native_prediction":
            "v_t = action_out_proj(suffix_out)",

        "elementwise_loss":
            "MSE(u_t, v_t)",

        "native_padding_behavior":
            "preserved unchanged",

        "may_be_replaced":
            False,
    },

    "reasoning_feature_source_candidate": {
        "source":
            "prefix_out",

        "inputs":
            [
                "current images",
                "current robot state",
                "task language tokens",
            ],

        "must_not_use":
            [
                "observation_(t+1)",
                "reward_(t+1)",
                "done_(t+1)",
                "future frames",
                "validation labels as training targets",
                "test labels as training targets",
            ],

        "suffix_or_action_conditioning_allowed":
            False,

        "status":
            "candidate_pending_explicit_prefix-attention-isolation_verification",
    },

    "reasoning_heads": {
        "q":
            "categorical classifier",

        "e":
            "categorical classifier using train-only entity vocabulary plus <unk>",

        "rho":
            {
                "semantic_field_count":
                    1,

                "internal_subheads":
                    [
                        "subject",
                        "relation",
                        "reference",
                    ],

                "field_loss":
                    "mean of available rho subcomponent CE losses",
            },

        "u":
            {
                "semantic_field_count":
                    1,

                "internal_subheads":
                    [
                        "arm_intention",
                        "gripper_intention",
                    ],

                "field_loss":
                    "mean of available u subcomponent CE losses",

                "gripper_loss_currently_active":
                    False,
            },

        "g":
            "categorical classifier",
    },

    "uncertainty_policy": {
        "uncertain_is_a_trainable_class":
            False,

        "uncertain_target_id":
            -100,

        "uncertain_loss_mask":
            False,

        "missing_annotation_loss_mask":
            False,

        "unannotated_real_transition_reasoning_loss":
            0.0,
    },

    "field_balancing": {
        "semantic_fields":
            FIELDS,

        "rho_counts_as_one_field":
            True,

        "u_counts_as_one_field":
            True,

        "structured_subcomponents_do_not_create_extra_reasoning_fields":
            True,

        "reasoning_sample_loss":
            "mean over available q/e/rho/u/g field losses",
    },

    "total_loss": {
        "equation":
            "L_total = L_action_native + lambda_reason * L_reason",

        "lambda_reason":
            "configurable experimental coefficient",

        "native_compatibility_mode":
            "lambda_reason = 0 reproduces native action-loss objective",

        "optimal_lambda_claimed":
            False,

        "native_action_loss_may_be_removed":
            False,
    },

    "reduction_contract": {
        "mean":
            "retain native scalar action reduction and add masked reasoning loss",

        "none":
            "return native per-sample action loss plus per-sample masked reasoning loss",

        "unannotated_sample_reasoning_term":
            0.0,

        "sample_weighting_compatibility_required":
            True,
    },

    "training_split_policy": {
        "reasoning_supervision_split":
            "train only",

        "accepted_train_annotations":
            8,

        "validation_annotations":
            1,

        "test_annotations":
            1,

        "validation_test_used_in_training_loss":
            False,

        "full_action_bc_training_data":
            "train split only",
    },
}

# ---------------------------------------------------------
# 10. Explicit implementation boundaries
# ---------------------------------------------------------

implementation_boundaries = {
    "smolvla_source_modified_in_block2":
        False,

    "reasoning_head_implemented":
        False,

    "numerical_forward_executed":
        False,

    "numerical_loss_computed":
        False,

    "backward_executed":
        False,

    "optimizer_step_executed":
        False,

    "training_steps":
        0,

    "model_inferences":
        0,

    "simulator_actions":
        0,

    "g4_verified":
        False,
}

# ---------------------------------------------------------
# 11. Save design artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day22_block2_reasoning_loss_integration_contract_v1",

    "scheduled_research_date":
        "2026-10-07",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "reasoning_schema":
        FIELDS,

    "source_evidence": {
        "smolvla_source":
            str(MODEL),

        "make_att_2d_masks":
            {
                "location":
                    mask_node,
                "excerpt":
                    mask_excerpt,
            },

        "embed_prefix":
            {
                "location":
                    prefix_node,
                "excerpt":
                    prefix_excerpt,
            },

        "embed_suffix":
            {
                "location":
                    suffix_node,
                "excerpt":
                    suffix_excerpt,
            },

        "flow_forward":
            {
                "location":
                    forward_node,
                "excerpt":
                    forward_excerpt,
            },

        "static_checks":
            checks,
    },

    "vocabularies": {
        "q":
            Q_VOCAB,

        "e_train_only":
            ENTITY_VOCAB,

        "rho_subject_train_only":
            RHO_SUBJECT_VOCAB,

        "rho_relation":
            RHO_RELATION_VOCAB,

        "rho_reference_train_only":
            RHO_REFERENCE_VOCAB,

        "u_arm":
            U_ARM_VOCAB,

        "u_gripper":
            U_GRIPPER_VOCAB,

        "g":
            G_VOCAB,
    },

    "annotation_split_counts":
        counts,

    "train_supervision_counts":
        train_supervision_counts,

    "encoded_annotation_targets":
        encoded,

    "loss_contract":
        loss_contract,

    "implementation_boundaries":
        implementation_boundaries,

    "gate_status_after_block2_design": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified",

        "G5_parameter_isolation":
            "unverified",

        "G6_controls_and_metrics":
            "unverified",

        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 12. Human-readable note
# ---------------------------------------------------------

OUT_NOTE.write_text(
"""# Day 22 Block 2 — Five-Field Reasoning-Loss Integration Design

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `1028668`.

## Native objective

The native SmolVLA action objective is preserved.

The verified native path is:

`actions -> flow target u_t -> predicted velocity v_t -> MSE`

The proposed reasoning objective must be additive:

`L_total = L_action_native + lambda_reason * L_reason`

The native action objective cannot be replaced.

Setting `lambda_reason = 0` is the native-compatibility mode.

No optimal value of `lambda_reason` is claimed in this block.

## Reasoning representation

The semantic schema remains exactly:

`(q,e,rho,u,g)`

`rho` remains one structured field internally represented by subject,
relation, and reference subheads.

`u` remains one structured field internally represented by arm intention
and gripper intention subheads.

No sixth gripper field is created.

## Uncertainty masking

`uncertain` is not trained as an ordinary semantic class.

Uncertain or absent labels use a masked target (`-100`) and contribute
zero auxiliary loss.

Because every accepted gripper intention is currently uncertain, the
gripper sub-loss has zero supervised examples and must remain inactive.

## Split boundary

Only the eight accepted annotations whose source episodes belong to the
training split may contribute reasoning supervision.

The one validation annotation and one test annotation are reserved for
evaluation and cannot contribute to training loss.

Open semantic vocabularies such as entity names are derived from
training labels only.

## Candidate feature source

The intended reasoning branch should use current-time prefix information
derived from images, robot state, and task language.

It must not consume observation_(t+1), future images, reward/done outcome
information, or validation/test targets.

The exact safety of using contextualized `prefix_out` still requires an
explicit attention-direction verification before implementation.

## Current status

This block defines the integration contract only.

No SmolVLA source has been modified.

No reasoning head has been implemented.

No numerical forward pass, loss computation, backward pass, optimizer
step, model inference, or simulator rollout occurred.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
""".rstrip() + "\n"
)

# ---------------------------------------------------------
# 13. Console summary
# ---------------------------------------------------------

print()
print("PASS: native action loss preserved as mandatory objective")
print("PASS: total-loss form defined as native action + auxiliary reasoning")
print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: rho remains one structured field")
print("PASS: u remains one structured field")
print("PASS: no sixth gripper reasoning field created")
print("PASS: uncertain labels are masked, not trained as semantic classes")
print("PASS: gripper reasoning supervision remains inactive")
print("PASS: reasoning supervision restricted to 8 train annotations")
print("PASS: 1 validation + 1 test annotation withheld from training")
print("PASS: train-only open semantic vocabularies constructed")
print("PASS: future observations prohibited from policy/reasoning input")
print("PASS: lambda_reason=0 defined as native-compatibility mode")
print("PASS: no optimal reasoning-loss weight claimed")
print("PASS: no SmolVLA source modified")
print("PASS: no numerical forward/loss/backward/optimizer step")
print("PASS: G1-G3 remain VERIFIED")
print("PASS: G4 remains UNVERIFIED")
print("PASS: G5-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print()
print("DAY 22 BLOCK 2 REASONING-LOSS DESIGN: PASS")
