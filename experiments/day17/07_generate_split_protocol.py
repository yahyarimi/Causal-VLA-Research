"""
Day 17 Block 3 — Synthetic trajectory split protocol.

Scheduled: 2026-10-02
Actual catch-up: 2026-10-05

Produces artificial grouping metadata and a proposed
leakage-control protocol.

NOT a LIBERO demonstration dataset or trained model.
No real data split, inference, training, or simulation.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

FIXTURE = Path(
    "examples/day17/synthetic_episode_groups_v1.json"
)
NOTE = Path(
    "notes/day17_block3_trajectory_split_protocol.md"
)
MANIFEST = Path(
    "outputs/day17/07_split_design_manifest.json"
)

SOURCES = [
    "schemas/reasoning/day17_annotation_v1.schema.json",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "reports/datasets/day17_libero_annotation_feasibility.md",
    "notes/day17_block2_libero_feasibility_interpretation.md",
    "outputs/day16/10_catchup_closure_manifest.json",
]

SALT = "day17_synthetic_split_design_v1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def load(path):
    return json.loads(
        (ROOT / path).read_text(encoding="utf-8")
    )


def emit(path, content):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        require(
            target.read_text(encoding="utf-8") == content,
            f"Existing deliverable differs: {path}",
        )
        print("Already correct:", path)
    else:
        target.write_text(content, encoding="utf-8")
        print("Created:", path)


print("=" * 72)
print("DAY 17 BLOCK 3 — SYNTHETIC SPLIT PROTOCOL GENERATION")
print("=" * 72)

# --------------------------------------------------
# 1. Exact starting checkpoint.
# --------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "f11cf88",
    "Unexpected starting checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "f11cf88",
    "Remote-tracking commit differs",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"], cwd=ROOT
    ).returncode == 0,
    "Tracked files modified unexpectedly",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"], cwd=ROOT
    ).returncode == 0,
    "Unexpected staged files",
)

allowed = {
    "experiments/day17/07_generate_split_protocol.py",
    str(FIXTURE),
    str(NOTE),
    str(MANIFEST),
    "outputs/day17/07_split_design_generation.txt",
}

untracked = {
    item.decode()
    for item in git(
        "ls-files", "--others",
        "--exclude-standard", "-z"
    ).split(b"\0")
    if item
}

require(
    untracked <= allowed,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed)),
)

audit = load(
    "outputs/day17/04_libero_feasibility_audit.json"
)

closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

require(
    audit["expert_demonstrations_verified"] is False
    and audit["real_semantic_annotations_verified"] is False
    and audit["episode_safe_splits_verified"] is False,
    "Previous research boundaries changed",
)

require(
    audit["real_annotations_accepted"] == 0,
    "Unsupported real annotations",
)

gates = audit["training_readiness_gates"]

require(
    len(gates) == 7
    and all(x == "unverified" for x in gates.values()),
    "Training readiness promoted without evidence",
)

form = Path(closure["original_form_path"])

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC Word form changed",
)

source_hashes = {}

for relative in SOURCES:
    require(
        (ROOT / relative).is_file(),
        "Missing research source: " + relative,
    )
    source_hashes[relative] = sha(relative)

print("PASS: correct Block 2 checkpoint")
print("PASS: six protected source fingerprints")
print("PASS: real-data readiness remains unverified")

# --------------------------------------------------
# 2. Generate synthetic episode/frame metadata.
# --------------------------------------------------

records = []

for root_index in range(18):
    task_id = f"synthetic_task_{root_index % 3:02d}"

    # Four roots have a second, explicitly related
    # synthetic episode.
    copies = 2 if root_index % 5 == 0 else 1

    base_episode = (
        f"synthetic_episode_{root_index:02d}_0"
    )

    # Root pairs 0/3 share a duplicate-data family,
    # while 1/4 share task-local initialization.
    # These deliberately test cross-lineage grouping.
    if root_index in (0, 3):
        duplicate_family = "duplicate_family_00_03"
    else:
        duplicate_family = f"duplicate_family_{root_index:02d}"

    if root_index in (1, 4):
        initial_state_key = "shared_task01_initial_state"
    else:
        initial_state_key = f"initial_state_{root_index:02d}"

    for copy_index in range(copies):
        episode_id = (
            f"synthetic_episode_"
            f"{root_index:02d}_{copy_index}"
        )

        augmentation_parent = (
            base_episode if copy_index > 0 else None
        )

        for time_index in range(3):
            records.append({
                "record_id": (
                    f"synthetic_record_"
                    f"{root_index:02d}_"
                    f"{copy_index}_{time_index}"
                ),
                "dataset_id": "synthetic_split_only",
                "task_id": task_id,
                "episode_id": episode_id,
                "time_index": time_index,
                "source_lineage_id": (
                    f"source_lineage_{root_index:02d}"
                ),
                "initial_state_key": initial_state_key,
                "duplicate_family_id": duplicate_family,
                "augmentation_parent_episode_id":
                    augmentation_parent,
                "seed": 1000 + root_index,
            })

require(
    len(records) == 66,
    "Incorrect synthetic record count",
)

episodes = sorted({
    row["episode_id"] for row in records
})

require(
    len(episodes) == 22,
    "Incorrect synthetic episode count",
)

require(
    len({r["record_id"] for r in records})
    == len(records),
    "Duplicate synthetic record identifiers",
)

require(
    len({
        (r["episode_id"], r["time_index"])
        for r in records
    }) == len(records),
    "Duplicate episode/time pair",
)

require(
    all(
        r["dataset_id"] == "synthetic_split_only"
        and r["time_index"] in (0, 1, 2)
        for r in records
    ),
    "Unexpected real-data record or timestep",
)

# --------------------------------------------------
# 3. Union linked records into indivisible groups.
# --------------------------------------------------

parent = list(range(len(records)))


def find(index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def union(a, b):
    x, y = find(a), find(b)
    if x != y:
        parent[max(x, y)] = min(x, y)


all_episode_tokens = {
    (r["dataset_id"], r["episode_id"])
    for r in records
}

token_owner = {}

for i, row in enumerate(records):
    dataset = row["dataset_id"]

    parent_id = row[
        "augmentation_parent_episode_id"
    ]

    if parent_id is not None:
        require(
            (dataset, parent_id) in all_episode_tokens,
            "Synthetic augmentation parent not found",
        )

    tokens = [
        ("episode", dataset, row["episode_id"]),
        ("lineage", dataset, row["source_lineage_id"]),
        (
            "initial_state",
            dataset,
            row["task_id"],
            row["initial_state_key"],
        ),
        (
            "duplicate_family",
            dataset,
            row["duplicate_family_id"],
        ),
    ]

    if parent_id is not None:
        tokens.append(
            ("episode", dataset, parent_id)
        )

    for token in tokens:
        if token in token_owner:
            union(i, token_owner[token])
        else:
            token_owner[token] = i

components = defaultdict(list)

for i, row in enumerate(records):
    components[find(i)].append(row)

groups = []

for members in components.values():
    member_episodes = sorted({
        row["episode_id"] for row in members
    })
    member_records = sorted(
        row["record_id"] for row in members
    )

    group_id = (
        "synthetic_group_"
        + hashlib.sha256(
            "|".join(member_episodes).encode("utf-8")
        ).hexdigest()[:12]
    )

    groups.append({
        "group_id": group_id,
        "episode_ids": member_episodes,
        "record_ids": member_records,
        "task_ids": sorted({
            row["task_id"] for row in members
        }),
    })

groups.sort(key=lambda x: x["group_id"])

require(
    len(groups) == 16,
    "Unexpected number of linked groups",
)

require(
    len({g["group_id"] for g in groups})
    == len(groups),
    "Synthetic group-hash collision",
)

# --------------------------------------------------
# 4. Deterministic grouped split example.
# --------------------------------------------------

ordered = sorted(
    groups,
    key=lambda group: hashlib.sha256(
        (SALT + "|" + group["group_id"])
        .encode("utf-8")
    ).hexdigest(),
)

# Illustrative group quotas, not a statistically
# validated real dataset partition.
train_count = 11
val_count = 2
test_count = 3

require(
    train_count + val_count + test_count
    == len(ordered),
    "Synthetic quotas do not match group count",
)

assignments = {}

for index, group in enumerate(ordered):
    if index < train_count:
        split = "train"
    elif index < train_count + val_count:
        split = "validation"
    else:
        split = "test"

    assignments[group["group_id"]] = split

record_to_split = {}
episode_to_split = {}

for group in groups:
    split = assignments[group["group_id"]]

    for record_id in group["record_ids"]:
        require(
            record_id not in record_to_split,
            "Synthetic record assigned repeatedly",
        )
        record_to_split[record_id] = split

    for episode_id in group["episode_ids"]:
        require(
            episode_id not in episode_to_split,
            "Synthetic episode assigned repeatedly",
        )
        episode_to_split[episode_id] = split

require(
    len(record_to_split) == 66
    and len(episode_to_split) == 22,
    "Synthetic assignment coverage incomplete",
)

require(
    set(assignments.values())
    == {"train", "validation", "test"},
    "Synthetic example missing split",
)

# Explicit controls for unrelated lineages linked
# by duplicate families / shared initial state.
for a, b in ((0, 3), (1, 4)):
    first = f"synthetic_episode_{a:02d}_0"
    second = f"synthetic_episode_{b:02d}_0"

    require(
        episode_to_split[first]
        == episode_to_split[second],
        "Linked synthetic episodes crossed splits",
    )

for root_index in (0, 5, 10, 15):
    require(
        episode_to_split[
            f"synthetic_episode_{root_index:02d}_0"
        ]
        == episode_to_split[
            f"synthetic_episode_{root_index:02d}_1"
        ],
        "Augmentation pair crossed splits",
    )

# No individual timestep from any episode is
# allowed to occur in a different partition.
for episode_id in episodes:
    assigned = {
        record_to_split[row["record_id"]]
        for row in records
        if row["episode_id"] == episode_id
    }
    require(
        len(assigned) == 1,
        "Episode crosses synthetic splits",
    )

group_counts = {
    name: sum(
        split == name for split in assignments.values()
    )
    for name in ("train", "validation", "test")
}

require(
    group_counts == {
        "train": 11,
        "validation": 2,
        "test": 3,
    },
    "Unexpected synthetic grouped split sizes",
)

# --------------------------------------------------
# 5. Research protocol.
# --------------------------------------------------

protocol = """# Day 17 Block 3 — Trajectory-Safe Split Protocol

**Scheduled research date:** October 2, 2026.

**Actual catch-up preparation:** October 5, 2026.

**Starting commit:** `f11cf88`.

## Objective

Design a reproducible grouped partitioning procedure
for a future, validated expert-demonstration dataset.

This block uses only synthetic metadata to test
the design; it does not partition LIBERO expert data.

## Proposed partition unit

A source-related group is indivisible.

Link records transitively by:

1. Original episode identity.
2. Source rollout or recording lineage.
3. Shared task-specific initialization identity.
4. A declared duplicate-data family.
5. Augmentation ancestry.

The transitive closure of these links is the
partition unit. Grouping by initialization can be
overly conservative for independent real rollouts
and must be reviewed for the actual dataset.

A linked group must never cross train, validation,
and test partitions.

## Identity and provenance requirements

Real data must provide verified dataset, task,
source episode and timestep identifiers.

If lineage, duplication or initialization metadata
is missing or ambiguous, quarantine affected
records instead of presuming independence.

A shared numeric seed does not, by itself,
prove duplicate episodes; record its exact
relationship to the simulator initialization
and rollout lineage.

## Illustrative deterministic allocation

Synthetic groups are ordered by SHA-256 of a
versioned salt and stable group identifier.

Only the synthetic example uses fixed group quotas:

- Training: 11 groups.
- Validation: 2 groups.
- Test: 3 groups.

These quotas do not define recommended statistical
proportions for the eventual real dataset.

Grouped assignment does not guarantee class,
task, scene or difficulty balance.

For task-held-out evaluation, enforce task
exclusivity separately and check interactions
with lineage/duplicate groups.

## Temporal and annotation leakage

No adjacent frames or actions from a single
source episode may cross partitions.

Reasoning labels for timestep t must distinguish
decision-time evidence from retrospective
outcomes that occur after t.

Future states can be outcome-supervision targets
under a carefully specified training protocol,
but must not be presented as already observed
decision-time inputs.

All annotation vocabulary and object grounding
rules remain subject to human review.

## Synthetic fixture

The fixture contains 66 artificial timestep rows,
22 artificial episodes, and 16 linked groups.

It deliberately includes cloned source episodes,
shared-initialization pairs and duplicate-family
pairs to exercise grouping logic.

There are no RGB pixels, expert actions, success
labels, or accepted reasoning annotations in
the synthetic metadata.

The assigned train/validation/test labels are
unit-test outputs only, not real dataset splits.

## Scientific boundaries

The inspected LIBERO dataset directory contained
no demonstration files at the Block 2 audit.

We have not verified a complete expert
trajectory dataset or episode metadata.

G1–G7 remain unverified, including G3.

No model inference, adapter training,
or simulator execution occurred.

The original UESTC Word form remains unchanged.

**Status:** Proposed synthetic split protocol;
independent verification pending.
"""

emit(NOTE, protocol)

fixture = {
    "schema_version": "day17_synthetic_episode_metadata_v1",
    "source_kind": "synthetic_unit_test_metadata",
    "is_real_libero_demonstration": False,
    "contains_expert_actions": False,
    "contains_observation_pixels": False,
    "contains_reviewed_reasoning_labels": False,
    "records": records,
    "linked_groups": groups,
    "synthetic_group_assignments": assignments,
    "synthetic_group_quotas": group_counts,
}

emit(
    FIXTURE,
    json.dumps(
        fixture, indent=2, sort_keys=True
    ) + "\n",
)

manifest = {
    "schema_version": "day17_block3_split_design_manifest_v1",
    "scheduled_research_date": "2026-10-02",
    "actual_preparation_date": "2026-10-05",
    "starting_commit": "f11cf88",
    "source_file_sha256": source_hashes,
    "fixture_path": str(FIXTURE),
    "fixture_sha256": sha(FIXTURE),
    "protocol_path": str(NOTE),
    "protocol_sha256": sha(NOTE),
    "synthetic_timestep_records": len(records),
    "synthetic_episode_count": len(episodes),
    "synthetic_linked_group_count": len(groups),
    "synthetic_group_quotas": group_counts,
    "actual_dataset_split_created": False,
    "expert_demonstrations_verified": False,
    "real_reasoning_annotations_accepted": 0,
    "episode_safe_splits_verified": False,
    "training_readiness_gates": gates,
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
    "independent_verification_completed": False,
}

emit(
    MANIFEST,
    json.dumps(
        manifest, indent=2, sort_keys=True
    ) + "\n",
)

# Final research-source preservation.
for path, expected in source_hashes.items():
    require(
        sha(path) == expected,
        "Research source changed: " + path,
    )

require(
    sha(form) == closure["original_form_sha256"],
    "Original university form changed",
)

print()
print("PASS: 66 artificial timestep records")
print("PASS: 22 artificial episodes")
print("PASS: 16 transitive source-related groups")
print("PASS: synthetic group quotas 11/2/3")
print("PASS: linked episodes do not cross splits")
print("PASS: no real demonstration partition claimed")
print("PASS: six research-source fingerprints")
print("PASS: all seven readiness gates remain unverified")
print("PASS: original UESTC form unchanged")
print("PASS: zero inference, training or simulation")
print("DAY 17 BLOCK 3 SPLIT PROTOCOL GENERATION: PASS")
