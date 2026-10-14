from pathlib import Path
import hashlib
import json
import subprocess

INVENTORY = Path(
    "outputs/day21/01_episode_inventory_and_split_constraints.json"
)

DAY20_ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

OUT_JSON = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

OUT_NOTE = Path(
    "notes/day21_block2_episode_level_split.md"
)

EXPECTED_HEAD = "c7660aa"

SPLIT_SEED = "day21-g3-libero-spatial-v1-20261006"

TARGET_PER_TASK = {
    "train": 40,
    "validation": 5,
    "test": 5,
}

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def rank_key(global_episode_id):
    payload = (
        SPLIT_SEED
        + "|"
        + global_episode_id
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()

print("=" * 72)
print("DAY 21 BLOCK 2 — DETERMINISTIC EPISODE-LEVEL SPLIT")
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
    "?? experiments/day21/03_create_episode_level_split.py",
    "?? notes/day21_block2_episode_level_split.md",
    "?? outputs/day21/03_episode_level_split_manifest.json",
    "?? outputs/day21/03_episode_level_split.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint c7660aa")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Load verified Block 1 inventory
# ---------------------------------------------------------

inventory = json.loads(
    INVENTORY.read_text()
)

accepted_doc = json.loads(
    DAY20_ACCEPTED.read_text()
)

episodes = inventory["episodes"]
tasks = inventory["task_summary"]

req(len(episodes) == 500, "expected 500 episodes")
req(len(tasks) == 10, "expected 10 tasks")

req(
    inventory["real_dataset_inventory"]
    ["valid_within_episode_transition_count"] == 61750,
    "transition count mismatch"
)

req(
    inventory["gate_status_after_block1"]
    ["G1_field_semantics"] == "verified",
    "G1 must remain VERIFIED"
)

req(
    inventory["gate_status_after_block1"]
    ["G2_ground_truth_annotations"] == "verified",
    "G2 must remain VERIFIED"
)

req(
    inventory["gate_status_after_block1"]
    ["G3_leakage_safe_splits"] == "unverified",
    "G3 must remain UNVERIFIED before verification"
)

req(
    inventory["split_status"]["split_manifest_created"] is False,
    "split already exists"
)

req(
    len(accepted_doc["accepted_annotations"]) == 10,
    "expected 10 accepted annotations"
)

print("PASS: verified 500-episode inventory loaded")
print("PASS: G1/G2 remain VERIFIED")
print("PASS: G3 remains UNVERIFIED before split construction")

# ---------------------------------------------------------
# 3. Group episodes by task
# ---------------------------------------------------------

by_task = {}

for episode in episodes:
    task_file = episode["task_file"]

    by_task.setdefault(
        task_file,
        []
    ).append(episode)

req(len(by_task) == 10, "expected 10 task groups")

for task_file, rows in by_task.items():
    req(
        len(rows) == 50,
        f"{task_file}: expected 50 episodes"
    )

# ---------------------------------------------------------
# 4. Deterministic stratified episode assignment
#
# For each task:
# - compute SHA256(seed | global_episode_id)
# - sort by hash
# - first 40 -> train
# - next 5  -> validation
# - final 5 -> test
#
# No label/annotation information influences assignment.
# ---------------------------------------------------------

assignments = []

for task_file in sorted(by_task):
    rows = by_task[task_file]

    ranked = sorted(
        rows,
        key=lambda x: (
            rank_key(x["global_episode_id"]),
            x["global_episode_id"],
        )
    )

    req(len(ranked) == 50, "task ranking count mismatch")

    for position, episode in enumerate(ranked):
        if position < 40:
            split = "train"

        elif position < 45:
            split = "validation"

        else:
            split = "test"

        assignments.append({
            "global_episode_id":
                episode["global_episode_id"],

            "task_file":
                episode["task_file"],

            "task_index":
                episode["task_index"],

            "episode_id":
                episode["episode_id"],

            "episode_numeric_id":
                episode["episode_numeric_id"],

            "timestep_count":
                episode["timestep_count"],

            "valid_transition_count":
                episode["valid_transition_count"],

            "split":
                split,

            "deterministic_rank_hash":
                rank_key(
                    episode["global_episode_id"]
                ),

            "rank_position_within_task":
                position,
        })

req(len(assignments) == 500, "assignment count mismatch")

# ---------------------------------------------------------
# 5. Split exclusivity
# ---------------------------------------------------------

episode_ids = [
    x["global_episode_id"]
    for x in assignments
]

req(
    len(episode_ids) == 500,
    "expected 500 assigned episodes"
)

req(
    len(set(episode_ids)) == 500,
    "episode duplicated across assignments"
)

allowed_splits = {
    "train",
    "validation",
    "test",
}

req(
    all(
        x["split"] in allowed_splits
        for x in assignments
    ),
    "invalid split name"
)

# ---------------------------------------------------------
# 6. Global split statistics
# ---------------------------------------------------------

split_summary = {}

for split in [
    "train",
    "validation",
    "test",
]:
    rows = [
        x for x in assignments
        if x["split"] == split
    ]

    split_summary[split] = {
        "episode_count":
            len(rows),

        "timestep_count":
            sum(
                x["timestep_count"]
                for x in rows
            ),

        "valid_transition_count":
            sum(
                x["valid_transition_count"]
                for x in rows
            ),

        "task_count":
            len({
                x["task_file"]
                for x in rows
            }),

        "global_episode_ids":
            [
                x["global_episode_id"]
                for x in rows
            ],
    }

req(
    split_summary["train"]["episode_count"] == 400,
    "train episode count mismatch"
)

req(
    split_summary["validation"]["episode_count"] == 50,
    "validation episode count mismatch"
)

req(
    split_summary["test"]["episode_count"] == 50,
    "test episode count mismatch"
)

for split in split_summary:
    req(
        split_summary[split]["task_count"] == 10,
        f"{split}: all 10 tasks not represented"
    )

# ---------------------------------------------------------
# 7. Exact per-task split counts
# ---------------------------------------------------------

task_split_summary = []

for task_file in sorted(by_task):
    task_rows = [
        x for x in assignments
        if x["task_file"] == task_file
    ]

    counts = {
        split: sum(
            x["split"] == split
            for x in task_rows
        )
        for split in TARGET_PER_TASK
    }

    req(
        counts == TARGET_PER_TASK,
        f"{task_file}: split counts mismatch {counts}"
    )

    task_split_summary.append({
        "task_file":
            task_file,

        "episode_count":
            len(task_rows),

        "split_episode_counts":
            counts,

        "train_transition_count":
            sum(
                x["valid_transition_count"]
                for x in task_rows
                if x["split"] == "train"
            ),

        "validation_transition_count":
            sum(
                x["valid_transition_count"]
                for x in task_rows
                if x["split"] == "validation"
            ),

        "test_transition_count":
            sum(
                x["valid_transition_count"]
                for x in task_rows
                if x["split"] == "test"
            ),
    })

print("PASS: each task split exactly 40 train / 5 validation / 5 test")

# ---------------------------------------------------------
# 8. Completeness
# ---------------------------------------------------------

assigned_timesteps = sum(
    x["timestep_count"]
    for x in assignments
)

assigned_transitions = sum(
    x["valid_transition_count"]
    for x in assignments
)

req(
    assigned_timesteps == 62250,
    f"assigned timestep count mismatch: {assigned_timesteps}"
)

req(
    assigned_transitions == 61750,
    f"assigned transition count mismatch: {assigned_transitions}"
)

req(
    sum(
        split_summary[s]["episode_count"]
        for s in split_summary
    ) == 500,
    "split episode totals do not sum to 500"
)

req(
    sum(
        split_summary[s]["timestep_count"]
        for s in split_summary
    ) == 62250,
    "split timestep totals do not sum to 62250"
)

req(
    sum(
        split_summary[s]["valid_transition_count"]
        for s in split_summary
    ) == 61750,
    "split transition totals do not sum to 61750"
)

print("PASS: all 500 episodes assigned exactly once")
print("PASS: all 62,250 timesteps accounted for exactly once")
print("PASS: all 61,750 transitions accounted for exactly once")

# ---------------------------------------------------------
# 9. Explicit pairwise disjointness
# ---------------------------------------------------------

train_ids = set(
    split_summary["train"]["global_episode_ids"]
)

val_ids = set(
    split_summary["validation"]["global_episode_ids"]
)

test_ids = set(
    split_summary["test"]["global_episode_ids"]
)

req(
    train_ids.isdisjoint(val_ids),
    "train/validation episode overlap"
)

req(
    train_ids.isdisjoint(test_ids),
    "train/test episode overlap"
)

req(
    val_ids.isdisjoint(test_ids),
    "validation/test episode overlap"
)

req(
    len(
        train_ids
        | val_ids
        | test_ids
    ) == 500,
    "episode union mismatch"
)

print("PASS: train/validation episode sets disjoint")
print("PASS: train/test episode sets disjoint")
print("PASS: validation/test episode sets disjoint")

# ---------------------------------------------------------
# 10. Map accepted annotations to inherited episode split
# ---------------------------------------------------------

assignment_by_episode = {
    x["global_episode_id"]: x
    for x in assignments
}

accepted_annotation_split_mapping = []

for ann in accepted_doc["accepted_annotations"]:
    global_episode_id = (
        f"{ann['task_file']}::{ann['episode_id']}"
    )

    req(
        global_episode_id in assignment_by_episode,
        f"accepted annotation episode absent: "
        f"{global_episode_id}"
    )

    assignment = assignment_by_episode[
        global_episode_id
    ]

    accepted_annotation_split_mapping.append({
        "packet_id":
            ann["packet_id"],

        "global_episode_id":
            global_episode_id,

        "task_file":
            ann["task_file"],

        "episode_id":
            ann["episode_id"],

        "t":
            ann["t"],

        "t_plus_1":
            ann["t_plus_1"],

        "inherited_split":
            assignment["split"],

        "assignment_source":
            "complete source episode deterministic assignment",

        "episode_moved_for_annotation_balance":
            False,
    })

req(
    len(accepted_annotation_split_mapping) == 10,
    "accepted annotation mapping count mismatch"
)

accepted_split_counts = {
    split: sum(
        x["inherited_split"] == split
        for x in accepted_annotation_split_mapping
    )
    for split in [
        "train",
        "validation",
        "test",
    ]
}

req(
    sum(accepted_split_counts.values()) == 10,
    "accepted annotation split mapping incomplete"
)

req(
    all(
        x["episode_moved_for_annotation_balance"]
        is False
        for x in accepted_annotation_split_mapping
    ),
    "accepted annotation episodes were manipulated"
)

print("PASS: 10 accepted annotations inherited source-episode splits")
print(
    "PASS: accepted annotation distribution "
    f"train={accepted_split_counts['train']} "
    f"validation={accepted_split_counts['validation']} "
    f"test={accepted_split_counts['test']}"
)
print("PASS: no episode moved to balance accepted annotations")

# ---------------------------------------------------------
# 11. Determinism reproducibility check
# ---------------------------------------------------------

second_pass = []

for task_file in sorted(by_task):
    ranked = sorted(
        by_task[task_file],
        key=lambda x: (
            rank_key(x["global_episode_id"]),
            x["global_episode_id"],
        )
    )

    for position, episode in enumerate(ranked):
        if position < 40:
            split = "train"
        elif position < 45:
            split = "validation"
        else:
            split = "test"

        second_pass.append(
            (
                episode["global_episode_id"],
                split,
                rank_key(
                    episode["global_episode_id"]
                ),
            )
        )

first_pass = sorted(
    (
        x["global_episode_id"],
        x["split"],
        x["deterministic_rank_hash"],
    )
    for x in assignments
)

req(
    first_pass == sorted(second_pass),
    "deterministic regeneration mismatch"
)

print("PASS: deterministic split reproduced exactly")

# ---------------------------------------------------------
# 12. Split manifest
# ---------------------------------------------------------

manifest = {
    "schema_version":
        "day21_block2_episode_level_split_v1",

    "scheduled_research_date":
        "2026-10-06",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "split_method": {
        "atomic_unit":
            "complete demonstration episode",

        "stratification_unit":
            "task_file",

        "tasks":
            10,

        "episodes_per_task":
            50,

        "target_episode_counts_per_task":
            TARGET_PER_TASK,

        "overall_target_ratio":
            {
                "train": 0.80,
                "validation": 0.10,
                "test": 0.10,
            },

        "ranking_algorithm":
            "SHA256(seed|global_episode_id)",

        "seed":
            SPLIT_SEED,

        "global_episode_id_format":
            "<task_file>::<demo_N>",

        "label_information_used_for_assignment":
            False,

        "accepted_annotation_information_used_for_assignment":
            False,
    },

    "split_summary":
        split_summary,

    "task_split_summary":
        task_split_summary,

    "completeness": {
        "source_episode_count":
            500,

        "assigned_episode_count":
            500,

        "source_timestep_count":
            62250,

        "assigned_timestep_count":
            assigned_timesteps,

        "source_valid_transition_count":
            61750,

        "assigned_valid_transition_count":
            assigned_transitions,
    },

    "leakage_constraints": {
        "train_validation_episode_overlap":
            0,

        "train_test_episode_overlap":
            0,

        "validation_test_episode_overlap":
            0,

        "episode_fragmentation":
            False,

        "frame_level_random_split":
            False,

        "transition_level_random_split":
            False,

        "cross_episode_transition":
            False,

        "all_transitions_inherit_episode_split":
            True,
    },

    "accepted_annotation_split_mapping":
        accepted_annotation_split_mapping,

    "accepted_annotation_split_counts":
        accepted_split_counts,

    "gate_status_after_split_construction": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "unverified_pending_independent_verification",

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

    "assignments":
        assignments,
}

OUT_JSON.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 13. Human-readable note
# ---------------------------------------------------------

note = f"""# Day 21 Block 2 — Deterministic Episode-Level Split

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `c7660aa`.

## Purpose

Create the first real LIBERO-Spatial train/validation/test split while
preserving complete demonstration episodes as indivisible units.

## Deterministic method

Global episode identity:

`<task_file>::<demo_N>`

Ranking key:

`SHA256(seed | global_episode_id)`

Pinned seed:

`{SPLIT_SEED}`

Episodes are ranked independently inside each task.

Each of the 10 tasks contains 50 episodes and is assigned:

- train: 40 episodes;
- validation: 5 episodes;
- test: 5 episodes.

This gives an exact episode-level 80/10/10 split per task.

## Global episode counts

- train: **{split_summary['train']['episode_count']}**
- validation: **{split_summary['validation']['episode_count']}**
- test: **{split_summary['test']['episode_count']}**
- total: **500**

## Global timestep counts

- train: **{split_summary['train']['timestep_count']}**
- validation: **{split_summary['validation']['timestep_count']}**
- test: **{split_summary['test']['timestep_count']}**
- total: **62,250**

## Global valid-transition counts

- train: **{split_summary['train']['valid_transition_count']}**
- validation: **{split_summary['validation']['valid_transition_count']}**
- test: **{split_summary['test']['valid_transition_count']}**
- total: **61,750**

The timestep and transition proportions need not equal exactly
80/10/10 because complete episodes have different lengths.

## Leakage rules satisfied during construction

- each episode has one split assignment;
- train/validation/test episode sets are pairwise disjoint;
- all transitions inherit their source episode's split;
- no episode fragmentation occurs;
- no frame-level random split occurs;
- no transition-level random split occurs;
- all 500 episodes are assigned exactly once;
- all 61,750 valid transitions are accounted for exactly once.

Independent verification is still required before G3 can be promoted.

## Accepted Day 20 annotations

The 10 accepted annotations inherit the split of their complete source
episodes.

Distribution:

- train: **{accepted_split_counts['train']}**
- validation: **{accepted_split_counts['validation']}**
- test: **{accepted_split_counts['test']}**

No episode was moved to obtain a preferred accepted-annotation
distribution.

## Gate state

G1: **VERIFIED**.

G2: **VERIFIED**.

G3: **UNVERIFIED pending independent verification**.

G4-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, adapter training, or simulator rollout occurred.
"""

OUT_NOTE.write_text(
    note.rstrip() + "\n"
)

# ---------------------------------------------------------
# 14. Console summary
# ---------------------------------------------------------

print("PASS: deterministic SHA256 episode ranking pinned")
print("PASS: exact per-task split = 40 train / 5 validation / 5 test")
print("PASS: global split = 400 train / 50 validation / 50 test")
print("PASS: all 10 tasks represented in every split")
print(
    "PASS: transition totals "
    f"train={split_summary['train']['valid_transition_count']} "
    f"validation={split_summary['validation']['valid_transition_count']} "
    f"test={split_summary['test']['valid_transition_count']}"
)
print("PASS: pairwise episode overlap = 0")
print("PASS: episode fragmentation = FALSE")
print("PASS: frame-level random splitting = FALSE")
print("PASS: transition-level random splitting = FALSE")
print("PASS: deterministic regeneration matched exactly")
print("PASS: accepted annotation split inherited from source episodes")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains UNVERIFIED pending independent verification")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print()
print("DAY 21 BLOCK 2 EPISODE-LEVEL SPLIT CONSTRUCTION: PASS")
