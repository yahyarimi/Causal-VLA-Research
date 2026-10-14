from pathlib import Path
import copy
import hashlib
import json
import subprocess

import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

OUT_JSON = Path(
    "outputs/day21/05_exhaustive_leakage_audit.json"
)

OUT_NOTE = Path(
    "notes/day21_block3_exhaustive_leakage_audit.md"
)

EXPECTED_HEAD = "43c2643"

ALLOWED_SPLITS = {
    "train",
    "validation",
    "test",
}

EXPECTED_GLOBAL_COUNTS = {
    "train": 400,
    "validation": 50,
    "test": 50,
}

EXPECTED_PER_TASK = {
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

def transition_id(global_episode_id, t):
    return f"{global_episode_id}::t={t}"

print("=" * 72)
print("DAY 21 BLOCK 3 — EXHAUSTIVE LEAKAGE & REPRODUCIBILITY AUDIT")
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
    "?? experiments/day21/05_run_exhaustive_leakage_audit.py",
    "?? notes/day21_block3_exhaustive_leakage_audit.md",
    "?? outputs/day21/05_exhaustive_leakage_audit.json",
    "?? outputs/day21/05_exhaustive_leakage_audit.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 43c2643")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Load split / accepted annotation artifacts
# ---------------------------------------------------------

split_doc = json.loads(
    SPLIT.read_text()
)

accepted_doc = json.loads(
    ACCEPTED.read_text()
)

assignments = split_doc["assignments"]

req(len(assignments) == 500, "expected 500 assignments")

req(
    split_doc[
        "gate_status_after_split_construction"
    ]["G1_field_semantics"] == "verified",
    "G1 must remain VERIFIED"
)

req(
    split_doc[
        "gate_status_after_split_construction"
    ]["G2_ground_truth_annotations"] == "verified",
    "G2 must remain VERIFIED"
)

req(
    split_doc[
        "gate_status_after_split_construction"
    ]["G3_leakage_safe_splits"]
    == "unverified_pending_independent_verification",
    "unexpected pre-Block-3 G3 state"
)

req(
    split_doc["training_ready"] is False,
    "training unexpectedly ready"
)

seed = split_doc["split_method"]["seed"]

req(
    split_doc["split_method"]["ranking_algorithm"]
    == "SHA256(seed|global_episode_id)",
    "split algorithm changed"
)

print("PASS: Block 2 split manifest loaded")
print("PASS: G1/G2 remain VERIFIED")
print("PASS: G3 remains UNVERIFIED before Block 4")

# ---------------------------------------------------------
# 3. Independently reconstruct source episode inventory
# ---------------------------------------------------------

source = {}

files = sorted(DATA.glob("*.hdf5"))

req(len(files) == 10, "expected 10 task files")

for task_file in files:
    with h5py.File(task_file, "r") as f:
        data = f["data"]

        demos = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        req(
            len(demos) == 50,
            f"{task_file.name}: expected 50 demos"
        )

        for demo_name in demos:
            g = data[demo_name]

            T = int(g["actions"].shape[0])

            gid = (
                f"{task_file.name}::{demo_name}"
            )

            req(gid not in source, f"duplicate source episode {gid}")

            source[gid] = {
                "task_file":
                    task_file.name,
                "episode_id":
                    demo_name,
                "timestep_count":
                    T,
                "transition_count":
                    T - 1,
            }

req(len(source) == 500, "expected 500 source episodes")

source_transition_count = sum(
    x["transition_count"]
    for x in source.values()
)

source_timestep_count = sum(
    x["timestep_count"]
    for x in source.values()
)

req(
    source_timestep_count == 62250,
    "source timestep count mismatch"
)

req(
    source_transition_count == 61750,
    "source transition count mismatch"
)

print("PASS: independently reconstructed 500 source episodes")
print("PASS: independently reconstructed 62,250 timesteps")
print("PASS: independently reconstructed 61,750 valid transitions")

# ---------------------------------------------------------
# 4. Core validation function
# ---------------------------------------------------------

def validate_assignment_rows(rows, seed_value):
    req(
        len(rows) == 500,
        "assignment row count must equal 500"
    )

    ids = [
        x["global_episode_id"]
        for x in rows
    ]

    req(
        len(set(ids)) == 500,
        "episode assignments are not unique"
    )

    req(
        set(ids) == set(source.keys()),
        "assignment/source episode sets differ"
    )

    req(
        all(
            x["split"] in ALLOWED_SPLITS
            for x in rows
        ),
        "invalid split name"
    )

    by_gid = {
        x["global_episode_id"]: x
        for x in rows
    }

    # Source metadata equality.
    for gid, src in source.items():
        row = by_gid[gid]

        req(
            row["task_file"] == src["task_file"],
            f"{gid}: task mismatch"
        )

        req(
            int(row["timestep_count"])
            == src["timestep_count"],
            f"{gid}: timestep mismatch"
        )

        req(
            int(row["valid_transition_count"])
            == src["transition_count"],
            f"{gid}: transition mismatch"
        )

    # Global counts.
    global_counts = {
        split: sum(
            x["split"] == split
            for x in rows
        )
        for split in ALLOWED_SPLITS
    }

    req(
        global_counts == EXPECTED_GLOBAL_COUNTS,
        f"global split counts wrong: {global_counts}"
    )

    # Per-task counts.
    task_files = sorted({
        x["task_file"]
        for x in rows
    })

    req(len(task_files) == 10, "expected 10 tasks")

    for task_file in task_files:
        task_rows = [
            x for x in rows
            if x["task_file"] == task_file
        ]

        counts = {
            split: sum(
                x["split"] == split
                for x in task_rows
            )
            for split in ALLOWED_SPLITS
        }

        req(
            counts == EXPECTED_PER_TASK,
            f"{task_file}: per-task counts wrong {counts}"
        )

    # Independent deterministic regeneration.
    expected_assignment = {}

    for task_file in task_files:
        task_gids = sorted(
            [
                gid
                for gid, src in source.items()
                if src["task_file"] == task_file
            ],
            key=lambda gid: (
                hashlib.sha256(
                    (
                        seed_value
                        + "|"
                        + gid
                    ).encode("utf-8")
                ).hexdigest(),
                gid,
            )
        )

        req(
            len(task_gids) == 50,
            f"{task_file}: deterministic source count wrong"
        )

        for pos, gid in enumerate(task_gids):
            if pos < 40:
                split_name = "train"
            elif pos < 45:
                split_name = "validation"
            else:
                split_name = "test"

            expected_assignment[gid] = split_name

    req(
        len(expected_assignment) == 500,
        "deterministic assignment incomplete"
    )

    for gid, expected_split in expected_assignment.items():
        req(
            by_gid[gid]["split"] == expected_split,
            f"{gid}: deterministic split mismatch"
        )

    return by_gid

assignment_by_gid = validate_assignment_rows(
    assignments,
    seed,
)

print("PASS: all 500 manifest assignments match source HDF5")
print("PASS: exact 400/50/50 episode totals independently verified")
print("PASS: every task independently verified at 40/5/5")
print("PASS: SHA256 split regenerated independently from pinned seed")

# ---------------------------------------------------------
# 5. Exhaustive transition partition
# ---------------------------------------------------------

transition_sets = {
    "train": set(),
    "validation": set(),
    "test": set(),
}

for gid, src in source.items():
    split_name = assignment_by_gid[gid]["split"]

    for t in range(src["transition_count"]):
        tid = transition_id(gid, t)

        req(
            tid not in transition_sets[split_name],
            f"duplicate transition in {split_name}: {tid}"
        )

        transition_sets[split_name].add(tid)

train_t = transition_sets["train"]
val_t = transition_sets["validation"]
test_t = transition_sets["test"]

req(
    len(train_t) == 49510,
    f"train transition count wrong: {len(train_t)}"
)

req(
    len(val_t) == 6167,
    f"validation transition count wrong: {len(val_t)}"
)

req(
    len(test_t) == 6073,
    f"test transition count wrong: {len(test_t)}"
)

req(
    train_t.isdisjoint(val_t),
    "train/validation transition leakage"
)

req(
    train_t.isdisjoint(test_t),
    "train/test transition leakage"
)

req(
    val_t.isdisjoint(test_t),
    "validation/test transition leakage"
)

all_transitions = (
    train_t
    | val_t
    | test_t
)

req(
    len(all_transitions) == 61750,
    "transition union incomplete"
)

print("PASS: exhaustive transition identities generated")
print("PASS: train transitions = 49,510")
print("PASS: validation transitions = 6,167")
print("PASS: test transitions = 6,073")
print("PASS: transition intersection train/validation = 0")
print("PASS: transition intersection train/test = 0")
print("PASS: transition intersection validation/test = 0")
print("PASS: transition union = 61,750 exactly once")

# ---------------------------------------------------------
# 6. Episode-level pairwise disjointness
# ---------------------------------------------------------

episode_sets = {
    split: {
        x["global_episode_id"]
        for x in assignments
        if x["split"] == split
    }
    for split in ALLOWED_SPLITS
}

req(
    episode_sets["train"].isdisjoint(
        episode_sets["validation"]
    ),
    "train/validation episode overlap"
)

req(
    episode_sets["train"].isdisjoint(
        episode_sets["test"]
    ),
    "train/test episode overlap"
)

req(
    episode_sets["validation"].isdisjoint(
        episode_sets["test"]
    ),
    "validation/test episode overlap"
)

req(
    len(
        episode_sets["train"]
        | episode_sets["validation"]
        | episode_sets["test"]
    ) == 500,
    "episode union incomplete"
)

print("PASS: pairwise episode intersections = 0")
print("PASS: episode union = 500 exactly once")

# ---------------------------------------------------------
# 7. Accepted annotation inheritance
# ---------------------------------------------------------

accepted = accepted_doc["accepted_annotations"]

req(len(accepted) == 10, "expected 10 accepted annotations")

expected_annotation_mapping = {}

for ann in accepted:
    gid = f"{ann['task_file']}::{ann['episode_id']}"

    req(
        gid in assignment_by_gid,
        f"accepted annotation episode absent: {gid}"
    )

    expected_annotation_mapping[
        ann["packet_id"]
    ] = assignment_by_gid[gid]["split"]

manifest_mapping = {
    x["packet_id"]: x["inherited_split"]
    for x in split_doc[
        "accepted_annotation_split_mapping"
    ]
}

req(
    expected_annotation_mapping == manifest_mapping,
    "accepted annotation split mapping mismatch"
)

accepted_counts = {
    split: sum(
        s == split
        for s in expected_annotation_mapping.values()
    )
    for split in ALLOWED_SPLITS
}

req(
    accepted_counts == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    f"accepted annotation distribution changed: {accepted_counts}"
)

print("PASS: all accepted annotations inherit source episode membership")
print("PASS: accepted annotation distribution remains 8/1/1")
print("PASS: no annotation-specific episode reassignment detected")

# ---------------------------------------------------------
# 8. Construction safeguards
# ---------------------------------------------------------

constraints = split_doc["leakage_constraints"]

req(
    constraints["episode_fragmentation"] is False,
    "episode fragmentation enabled"
)

req(
    constraints["frame_level_random_split"] is False,
    "frame-level splitting enabled"
)

req(
    constraints["transition_level_random_split"] is False,
    "transition-level splitting enabled"
)

req(
    constraints["cross_episode_transition"] is False,
    "cross-episode transitions enabled"
)

req(
    constraints["all_transitions_inherit_episode_split"] is True,
    "transition inheritance disabled"
)

print("PASS: episode fragmentation remains prohibited")
print("PASS: frame-level random splitting remains prohibited")
print("PASS: transition-level random splitting remains prohibited")
print("PASS: cross-episode transition construction prohibited")

# ---------------------------------------------------------
# 9. Negative integrity tests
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
        "negative test was NOT rejected: " + name
    )

# 1. Duplicate episode assignment.
def test_duplicate_episode():
    rows = copy.deepcopy(assignments)
    rows.append(copy.deepcopy(rows[0]))
    validate_assignment_rows(rows, seed)

rejected(
    "duplicate episode assignment",
    test_duplicate_episode,
)

# 2. Missing episode.
def test_missing_episode():
    rows = copy.deepcopy(assignments[:-1])
    validate_assignment_rows(rows, seed)

rejected(
    "missing episode assignment",
    test_missing_episode,
)

# 3. Unknown episode.
def test_unknown_episode():
    rows = copy.deepcopy(assignments)

    rows[0]["global_episode_id"] = (
        "nonexistent_task.hdf5::demo_999"
    )

    validate_assignment_rows(rows, seed)

rejected(
    "unknown episode injected",
    test_unknown_episode,
)

# 4. Wrong split for a real episode.
def test_change_episode_split():
    rows = copy.deepcopy(assignments)

    original = rows[0]["split"]

    rows[0]["split"] = (
        "validation"
        if original != "validation"
        else "test"
    )

    validate_assignment_rows(rows, seed)

rejected(
    "single episode reassigned",
    test_change_episode_split,
)

# 5. Wrong deterministic seed.
def test_wrong_seed():
    validate_assignment_rows(
        copy.deepcopy(assignments),
        seed + "-corrupted",
    )

rejected(
    "deterministic seed altered",
    test_wrong_seed,
)

# 6. Transition leakage injected.
def test_transition_leakage():
    fake = {
        k: set(v)
        for k, v in transition_sets.items()
    }

    tid = next(iter(fake["train"]))

    fake["validation"].add(tid)

    req(
        fake["train"].isdisjoint(
            fake["validation"]
        ),
        "transition appears in train and validation"
    )

rejected(
    "same transition placed in train and validation",
    test_transition_leakage,
)

# 7. Episode fragmentation declaration.
def test_episode_fragmentation():
    x = copy.deepcopy(split_doc)

    x["leakage_constraints"][
        "episode_fragmentation"
    ] = True

    req(
        x["leakage_constraints"][
            "episode_fragmentation"
        ] is False,
        "episode fragmentation enabled"
    )

rejected(
    "episode fragmentation enabled",
    test_episode_fragmentation,
)

# 8. Frame-level split enabled.
def test_frame_split():
    x = copy.deepcopy(split_doc)

    x["leakage_constraints"][
        "frame_level_random_split"
    ] = True

    req(
        x["leakage_constraints"][
            "frame_level_random_split"
        ] is False,
        "frame-level random split enabled"
    )

rejected(
    "frame-level random split enabled",
    test_frame_split,
)

# 9. Transition-level split enabled.
def test_transition_split():
    x = copy.deepcopy(split_doc)

    x["leakage_constraints"][
        "transition_level_random_split"
    ] = True

    req(
        x["leakage_constraints"][
            "transition_level_random_split"
        ] is False,
        "transition-level random split enabled"
    )

rejected(
    "transition-level random split enabled",
    test_transition_split,
)

# 10. Accepted annotation mapping corrupted.
def test_annotation_mapping():
    corrupted = dict(manifest_mapping)

    packet_id = next(iter(corrupted))

    original = corrupted[packet_id]

    corrupted[packet_id] = (
        "test"
        if original != "test"
        else "validation"
    )

    req(
        corrupted == expected_annotation_mapping,
        "accepted annotation split mapping corrupted"
    )

rejected(
    "accepted annotation episode mapping altered",
    test_annotation_mapping,
)

# 11. Premature G3 promotion.
def test_promote_g3():
    x = copy.deepcopy(split_doc)

    x[
        "gate_status_after_split_construction"
    ]["G3_leakage_safe_splits"] = "verified"

    req(
        x[
            "gate_status_after_split_construction"
        ]["G3_leakage_safe_splits"]
        == "unverified_pending_independent_verification",
        "G3 promoted before Day 21 Block 4"
    )

rejected(
    "premature G3 promotion",
    test_promote_g3,
)

# 12. Training prematurely ready.
def test_training_ready():
    x = copy.deepcopy(split_doc)

    x["training_ready"] = True

    req(
        x["training_ready"] is False,
        "training prematurely ready"
    )

rejected(
    "declare training ready",
    test_training_ready,
)

req(
    len(negative_tests) == 12,
    "expected 12 rejected negative tests"
)

print()
print("PASS: 12/12 leakage/integrity violations rejected")

# ---------------------------------------------------------
# 10. Audit result
# ---------------------------------------------------------

result = {
    "schema_version":
        "day21_block3_exhaustive_leakage_audit_v1",

    "scheduled_research_date":
        "2026-10-06",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "source_reconstruction": {
        "task_count":
            10,
        "episode_count":
            500,
        "timestep_count":
            62250,
        "transition_count":
            61750,
    },

    "verified_split": {
        "train_episode_count":
            400,
        "validation_episode_count":
            50,
        "test_episode_count":
            50,

        "train_transition_count":
            49510,
        "validation_transition_count":
            6167,
        "test_transition_count":
            6073,

        "task_split_counts":
            EXPECTED_PER_TASK,

        "deterministic_seed":
            seed,

        "deterministic_method":
            "SHA256(seed|global_episode_id)",
    },

    "leakage_results": {
        "train_validation_episode_overlap":
            0,
        "train_test_episode_overlap":
            0,
        "validation_test_episode_overlap":
            0,

        "train_validation_transition_overlap":
            0,
        "train_test_transition_overlap":
            0,
        "validation_test_transition_overlap":
            0,

        "missing_episodes":
            0,
        "duplicate_episodes":
            0,
        "unknown_episodes":
            0,
        "unassigned_transitions":
            0,
        "duplicate_transition_memberships":
            0,
    },

    "accepted_annotation_mapping": {
        "count":
            10,
        "train":
            8,
        "validation":
            1,
        "test":
            1,
        "mapping_verified":
            True,
        "annotation_specific_reassignment":
            False,
    },

    "negative_integrity_tests": {
        "count":
            12,
        "rejected":
            12,
        "tests":
            negative_tests,
    },

    "gate_status_after_block3": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "unverified_pending_block4_promotion_gate",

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
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 11. Human-readable note
# ---------------------------------------------------------

OUT_NOTE.write_text(
f"""# Day 21 Block 3 — Exhaustive Leakage & Reproducibility Audit

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `43c2643`.

## Source reconstruction

The real LIBERO-Spatial HDF5 files were independently reconstructed:

- tasks: 10;
- episodes: 500;
- timesteps: 62,250;
- valid transitions: 61,750.

## Episode partition

The deterministic Block 2 split was regenerated independently using:

`SHA256(seed | global_episode_id)`

with pinned seed:

`{seed}`

Verified episode counts:

- train: 400;
- validation: 50;
- test: 50.

Every task contains exactly:

- 40 train episodes;
- 5 validation episodes;
- 5 test episodes.

## Transition partition

Every valid transition identity was enumerated.

Verified:

- train transitions: 49,510;
- validation transitions: 6,167;
- test transitions: 6,073;
- total: 61,750.

Pairwise transition overlap is zero.

Pairwise episode overlap is zero.

No episode is fragmented.

## Accepted annotations

The 10 accepted Day 20 annotations inherit the deterministic split of
their complete source episodes:

- train: 8;
- validation: 1;
- test: 1.

No annotation-specific episode reassignment occurred.

## Negative integrity tests

Twelve deliberate corruption/leakage scenarios were injected and all
twelve were rejected.

These include:

- duplicate episode assignment;
- missing episode;
- unknown episode;
- episode reassignment;
- altered deterministic seed;
- transition overlap;
- episode fragmentation;
- frame-level splitting;
- transition-level splitting;
- accepted-annotation mapping corruption;
- premature G3 promotion;
- premature training readiness.

## Current gate state

G1: VERIFIED.

G2: VERIFIED.

G3: UNVERIFIED pending Block 4 promotion gate.

G4-G7: UNVERIFIED.

Training readiness: FALSE.

No model inference, adapter training, or simulator rollout occurred.
""".rstrip() + "\n"
)

print()
print("PASS: exhaustive source/split audit complete")
print("PASS: deterministic split independently regenerated")
print("PASS: all 500 episodes accounted for exactly once")
print("PASS: all 61,750 transitions accounted for exactly once")
print("PASS: episode leakage = 0")
print("PASS: transition leakage = 0")
print("PASS: 12/12 negative integrity tests rejected")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains UNVERIFIED pending Block 4 promotion")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print()
print("DAY 21 BLOCK 3 EXHAUSTIVE LEAKAGE AUDIT: PASS")
