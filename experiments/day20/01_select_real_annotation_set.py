from pathlib import Path
import hashlib
import json
import subprocess

import h5py
import numpy as np

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

PILOT_MANIFEST = Path(
    "outputs/day19/05_protocol_validation_pilot_manifest.json"
)

DAY19_CLOSURE = Path(
    "outputs/day19/09_day19_closure.json"
)

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

OUT_JSON = Path(
    "outputs/day20/01_real_annotation_selection.json"
)

OUT_NOTE = Path(
    "notes/day20_block1_annotation_selection.md"
)

EXPECTED_HEAD = "56d04d3"
FIELDS = ["q", "e", "rho", "u", "g"]

# One selected transition per task.
# Balanced temporal coverage:
# early = 3, middle = 4, late = 3.
FRACTION_PLAN = [
    0.2,
    0.5,
    0.8,
    0.2,
    0.5,
    0.8,
    0.2,
    0.5,
    0.8,
    0.5,
]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def numeric_equal(a, b):
    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        rtol=0,
        atol=1e-12,
    )

print("=" * 72)
print("DAY 20 BLOCK 1 — REAL ANNOTATION SET SELECTION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository checkpoint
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
    "?? experiments/day20/01_select_real_annotation_set.py",
    "?? notes/day20_block1_annotation_selection.md",
    "?? outputs/day20/01_real_annotation_selection.json",
    "?? outputs/day20/01_real_annotation_selection.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 56d04d3")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Day 19 scientific state
# ---------------------------------------------------------

closure = json.loads(DAY19_CLOSURE.read_text())
protocol = json.loads(PROTOCOL.read_text())
pilot = json.loads(PILOT_MANIFEST.read_text())

req(
    closure["gate_status"]["G1_field_semantics"] == "verified",
    "G1 must already be verified"
)

for gate in [
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        closure["gate_status"][gate] == "unverified",
        f"{gate} unexpectedly promoted"
    )

req(
    closure["day19_pilot"]
    ["accepted_real_reasoning_annotations"] == 0,
    "accepted annotations already exist"
)

req(
    closure["training_ready"] is False,
    "training unexpectedly ready"
)

req(
    protocol["global_rules"]["reasoning_fields"] == FIELDS,
    "reasoning schema changed"
)

req(
    pilot["pilot_counts"]["real_transition_evidence_packets"] == 30,
    "expected 30 Day 19 pilot packets"
)

req(
    pilot["pilot_counts"]["candidate_reasoning_annotations"] == 0,
    "candidate annotations already exist"
)

req(
    pilot["pilot_counts"]["accepted_reasoning_annotations"] == 0,
    "accepted annotations already exist"
)

print("PASS: Day 19 G1 VERIFIED state loaded")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: zero candidate/accepted real annotations")

# ---------------------------------------------------------
# 3. Organize 30 verified pilot packets by task
# ---------------------------------------------------------

packets = pilot["packets"]

req(len(packets) == 30, "expected 30 pilot packets")

task_files = sorted({
    x["task_file"]
    for x in packets
})

req(len(task_files) == 10, "expected 10 unique tasks")
req(len(FRACTION_PLAN) == 10, "selection plan mismatch")

selected = []

for task_index, (task_file, target_fraction) in enumerate(
    zip(task_files, FRACTION_PLAN)
):
    matches = [
        x for x in packets
        if x["task_file"] == task_file
        and abs(
            float(x["temporal_fraction"])
            - target_fraction
        ) < 1e-12
    ]

    req(
        len(matches) == 1,
        f"expected exactly one packet for "
        f"{task_file} @ {target_fraction}"
    )

    record = matches[0]

    packet_path = Path(record["packet_json"])

    req(
        packet_path.exists(),
        f"missing packet JSON: {packet_path}"
    )

    req(
        sha256_file(packet_path)
        == record["packet_json_sha256"],
        f"packet hash mismatch: {record['packet_id']}"
    )

    packet = json.loads(packet_path.read_text())

    # No annotation may already exist.
    req(
        set(packet["reasoning_annotation"].keys())
        == set(FIELDS),
        "packet schema changed"
    )

    req(
        all(
            packet["reasoning_annotation"][f] is None
            for f in FIELDS
        ),
        "packet already contains reasoning labels"
    )

    req(
        packet["annotation_status"]
        == "evidence_packet_only_not_annotated",
        "packet status unexpectedly changed"
    )

    req(
        packet["accepted_ground_truth"] is False,
        "packet already marked ground truth"
    )

    # -----------------------------------------------------
    # 4. Re-verify selected transition against source HDF5
    # -----------------------------------------------------

    source_path = DATA / task_file

    req(
        source_path.exists(),
        f"missing source HDF5: {task_file}"
    )

    with h5py.File(source_path, "r") as f:
        data = f["data"]
        demo = data[packet["episode_id"]]

        info = json.loads(
            data.attrs["problem_info"]
        )

        t = int(packet["t"])
        t1 = int(packet["t_plus_1"])
        T = demo["actions"].shape[0]

        req(t1 == t + 1, "transition is not adjacent")
        req(0 <= t < T - 1, "invalid transition index")

        req(
            info["language_instruction"]
            == packet["language_instruction"],
            "language instruction mismatch"
        )

        req(
            numeric_equal(
                demo["actions"][t],
                packet["expert_action_t"]["values"]
            ),
            "expert action mismatch"
        )

        for key in [
            "ee_pos",
            "ee_ori",
            "ee_states",
            "gripper_states",
            "joint_states",
        ]:
            req(
                numeric_equal(
                    demo["obs"][key][t],
                    packet[
                        "current_observation_t"
                    ]["numeric"][key]
                ),
                f"current {key} mismatch"
            )

            req(
                numeric_equal(
                    demo["obs"][key][t1],
                    packet[
                        "next_observation_t_plus_1"
                    ]["numeric"][key]
                ),
                f"next {key} mismatch"
            )

        req(
            int(demo["rewards"][t])
            == packet["outcome"]["reward_t"],
            "reward mismatch"
        )

        req(
            int(demo["dones"][t])
            == packet["outcome"]["done_t"],
            "done mismatch"
        )

        # Bounded evidence windows for later annotation.
        past_context = list(
            range(max(0, t - 2), t)
        )

        review_future = [t1]

    selected.append({
        "selection_index":
            task_index,

        "packet_id":
            record["packet_id"],

        "task_file":
            task_file,

        "language_instruction":
            record["instruction"],

        "episode_id":
            record["episode_id"],

        "t":
            record["t"],

        "t_plus_1":
            record["t_plus_1"],

        "temporal_fraction":
            record["temporal_fraction"],

        "temporal_fraction_role":
            "selection coverage only; not a semantic stage label",

        "packet_json":
            str(packet_path),

        "packet_json_sha256":
            record["packet_json_sha256"],

        "source_hdf5":
            str(source_path),

        "source_hdf5_sha256":
            sha256_file(source_path),

        "allowed_annotation_generation_evidence": {
            "task_context": [
                "language_instruction"
            ],

            "current_observation": [
                "agentview_rgb_t",
                "eye_in_hand_rgb_t",
                "ee_pos_t",
                "ee_ori_t",
                "ee_states_t",
                "gripper_states_t",
                "joint_states_t",
            ],

            "expert_action": [
                "action_t[0:7]"
            ],

            "bounded_past_same_episode_context":
                past_context,
        },

        "offline_review_only_evidence": {
            "next_observation_index":
                review_future,
            "reward_t":
                True,
            "done_t":
                True,
        },

        "prohibited_annotation_shortcuts": [
            "task filename as timestep reasoning label",
            "full task instruction copied as q",
            "BDDL goal treated as timestep reasoning",
            "temporal sampling fraction treated as semantic stage",
            "raw action[6] sign mapped to open/close without verification",
            "observation_(t+1) exposed as current-time policy input",
            "sixth gripper reasoning field",
        ],

        "reasoning_annotation_status":
            "unassigned",

        "candidate_annotation_created":
            False,

        "accepted_ground_truth":
            False,
    })

# ---------------------------------------------------------
# 5. Selection integrity
# ---------------------------------------------------------

req(len(selected) == 10, "expected 10 selected transitions")

req(
    len({
        x["task_file"]
        for x in selected
    }) == 10,
    "all ten tasks not represented"
)

req(
    len({
        x["packet_id"]
        for x in selected
    }) == 10,
    "duplicate packet selection"
)

fraction_counts = {
    "early_0.2": sum(
        abs(float(x["temporal_fraction"]) - 0.2) < 1e-12
        for x in selected
    ),
    "middle_0.5": sum(
        abs(float(x["temporal_fraction"]) - 0.5) < 1e-12
        for x in selected
    ),
    "late_0.8": sum(
        abs(float(x["temporal_fraction"]) - 0.8) < 1e-12
        for x in selected
    ),
}

req(
    fraction_counts == {
        "early_0.2": 3,
        "middle_0.5": 4,
        "late_0.8": 3,
    },
    "temporal coverage balance mismatch"
)

# ---------------------------------------------------------
# 6. Block 1 manifest
# ---------------------------------------------------------

result = {
    "schema_version":
        "day20_block1_real_annotation_selection_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_catchup_execution_date":
        "2026-10-13",

    "starting_commit":
        EXPECTED_HEAD,

    "purpose":
        "select and independently re-verify a controlled real "
        "transition set for first five-field candidate annotation",

    "selection_design": {
        "source_pool":
            "30 independently verified Day 19 pilot transitions",

        "selected_transition_count":
            10,

        "task_count":
            10,

        "transitions_per_task":
            1,

        "temporal_coverage_counts":
            fraction_counts,

        "temporal_fraction_semantic_status":
            "not a stage label",

        "selection_is_training_split":
            False,
    },

    "reasoning_schema":
        FIELDS,

    "evidence_policy": {
        "generation_may_use": [
            "task language instruction as context",
            "observation_t",
            "expert action_t",
            "bounded same-episode past context",
        ],

        "offline_review_only": [
            "observation_(t+1)",
            "reward_t",
            "done_t",
        ],

        "future_observation_policy_input_allowed":
            False,

        "raw_gripper_sign_semantics_verified":
            False,

        "gripper_intention_field":
            "u",

        "sixth_gripper_field_allowed":
            False,
    },

    "annotation_counts": {
        "selected_real_transitions":
            10,
        "candidate_real_annotations":
            0,
        "accepted_real_annotations":
            0,
        "rejected_real_annotations":
            0,
    },

    "gate_status_after_block1": {
        "G1_field_semantics":
            "verified",
        "G2_ground_truth_annotations":
            "unverified",
        "G3_leakage_safe_splits":
            "unverified",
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

    "activity": {
        "model_inferences":
            0,
        "training_steps":
            0,
        "simulator_actions":
            0,
    },

    "selected_transitions":
        selected,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 7. Human-readable note
# ---------------------------------------------------------

lines = [
    "# Day 20 Block 1 — Real Annotation Set Selection",
    "",
    "**Scheduled research date:** October 5, 2026.",
    "",
    "**Actual catch-up execution:** October 13, 2026.",
    "",
    "**Starting checkpoint:** `56d04d3`.",
    "",
    "## Purpose",
    "",
    "Select a small, controlled and independently verified set of real",
    "LIBERO transitions for the first candidate `(q,e,rho,u,g)` annotations.",
    "",
    "No reasoning annotation is created in this block.",
    "",
    "## Selection",
    "",
    "- source pool: 30 verified Day 19 real transition packets;",
    "- selected transitions: 10;",
    "- represented tasks: 10/10;",
    "- one selected transition per task;",
    "- temporal coverage: 3 early, 4 middle, 3 late.",
    "",
    "The 0.2/0.5/0.8 temporal fractions are sampling coverage only.",
    "They are not semantic manipulation-stage labels.",
    "",
    "## Annotation-generation evidence",
    "",
    "Candidate annotation may use:",
    "",
    "- task instruction as task-level context;",
    "- current observation at t;",
    "- recorded expert action at t;",
    "- at most two preceding states from the same episode.",
    "",
    "The next observation, reward and done values are reserved for",
    "offline review and consistency checking.",
    "",
    "They must not become current-time policy input.",
    "",
    "## Gripper constraint",
    "",
    "Gripper intention remains inside `u`.",
    "",
    "There is no sixth reasoning field.",
    "",
    "The raw action[6] `-1/+1` open-close sign convention remains",
    "unverified and cannot be used to guess semantic gripper intention.",
    "",
    "## Annotation state",
    "",
    "Selected transitions: **10**.",
    "",
    "Candidate annotations: **0**.",
    "",
    "Accepted annotations: **0**.",
    "",
    "## Gate state",
    "",
    "G1 Field Semantics: **VERIFIED**.",
    "",
    "G2-G7: **UNVERIFIED**.",
    "",
    "Training readiness: **FALSE**.",
    "",
    "No model inference, training, or simulator rollout occurred.",
    "",
    "## Selected packets",
    "",
]

for x in selected:
    lines.append(
        f"- `{x['packet_id']}` — "
        f"coverage={x['temporal_fraction']} — "
        f"{x['language_instruction']}"
    )

OUT_NOTE.write_text(
    "\n".join(lines) + "\n"
)

print("PASS: Day 19 G1 VERIFIED checkpoint loaded")
print("PASS: source pool contains 30 verified real transitions")
print("PASS: 10/10 LIBERO-Spatial tasks represented")
print("PASS: exactly one real transition selected per task")
print("PASS: temporal coverage balanced 3 early / 4 middle / 3 late")
print("PASS: all 10 packet hashes verified")
print("PASS: all 10 selected transitions re-verified against HDF5")
print("PASS: annotation-generation evidence boundary defined")
print("PASS: future observation restricted to offline review")
print("PASS: gripper sign convention remains unresolved")
print("PASS: exact schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: zero candidate real annotations")
print("PASS: zero accepted real annotations")
print("PASS: G1 remains VERIFIED")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("SELECTED REAL TRANSITIONS")

for i, x in enumerate(selected, 1):
    print(
        f"{i:02d}. {x['packet_id']} | "
        f"coverage={x['temporal_fraction']}"
    )

print()
print("DAY 20 BLOCK 1 REAL ANNOTATION SELECTION: PASS")
