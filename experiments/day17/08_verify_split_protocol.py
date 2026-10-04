"""
Day 17 Block 3 — Independent synthetic split verification.

Scheduled date: 2026-10-02
Actual catch-up: 2026-10-05

Independent graph reconstruction and negative tests.
No real LIBERO partitioning, policy inference, training
or simulator execution.
"""

import copy
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FIXTURE = "examples/day17/synthetic_episode_groups_v1.json"
PROTOCOL = "notes/day17_block3_trajectory_split_protocol.md"
MANIFEST = "outputs/day17/07_split_design_manifest.json"
GEN_LOG = "outputs/day17/07_split_design_generation.txt"

SOURCES = {
    "schemas/reasoning/day17_annotation_v1.schema.json",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "reports/datasets/day17_libero_annotation_feasibility.md",
    "notes/day17_block2_libero_feasibility_interpretation.md",
    "outputs/day16/10_catchup_closure_manifest.json",
}

RECORD_KEYS = {
    "record_id",
    "dataset_id",
    "task_id",
    "episode_id",
    "time_index",
    "source_lineage_id",
    "initial_state_key",
    "duplicate_family_id",
    "augmentation_parent_episode_id",
    "seed",
}

FIXTURE_KEYS = {
    "schema_version",
    "source_kind",
    "is_real_libero_demonstration",
    "contains_expert_actions",
    "contains_observation_pixels",
    "contains_reviewed_reasoning_labels",
    "records",
    "linked_groups",
    "synthetic_group_assignments",
    "synthetic_group_quotas",
}

SPLITS = ("train", "validation", "test")
SALT = "day17_synthetic_split_design_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


print("=" * 74)
print("DAY 17 BLOCK 3 — INDEPENDENT SPLIT VERIFICATION")
print("=" * 74)

# --------------------------------------------------
# 1. Verify original checkpoint and working files.
# --------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected branch",
)

for reference in ("HEAD", "origin/main"):
    require(
        git("rev-parse", "--short", reference)
        .decode().strip() == "f11cf88",
        "Unexpected Git checkpoint: " + reference,
    )

require(
    subprocess.run(
        ["git", "diff", "--quiet"], cwd=ROOT
    ).returncode == 0,
    "Tracked research files modified",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"], cwd=ROOT
    ).returncode == 0,
    "Unexpected staged files",
)

allowed = {
    "experiments/day17/07_generate_split_protocol.py",
    "experiments/day17/08_verify_split_protocol.py",
    FIXTURE,
    PROTOCOL,
    MANIFEST,
    GEN_LOG,
    "outputs/day17/08_split_design_verification.txt",
}

untracked = {
    x.decode()
    for x in git(
        "ls-files", "--others", "--exclude-standard", "-z"
    ).split(b"\0")
    if x
}

require(
    untracked <= allowed,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed)),
)

print("PASS: clean committed Block 2 baseline")

# --------------------------------------------------
# 2. Independently reconstruct linked components.
# --------------------------------------------------

def validate_fixture(candidate):
    require(
        set(candidate) == FIXTURE_KEYS,
        "Missing or unexpected fixture field",
    )

    require(
        candidate["schema_version"]
        == "day17_synthetic_episode_metadata_v1",
        "Incorrect fixture version",
    )

    require(
        candidate["source_kind"]
        == "synthetic_unit_test_metadata",
        "Incorrect synthetic provenance",
    )

    for key in (
        "is_real_libero_demonstration",
        "contains_expert_actions",
        "contains_observation_pixels",
        "contains_reviewed_reasoning_labels",
    ):
        require(
            candidate[key] is False,
            "Fabricated real-data content: " + key,
        )

    rows = candidate["records"]

    require(
        isinstance(rows, list) and len(rows) == 66,
        "Incorrect synthetic record count",
    )

    records_by_id = {}
    episodes = defaultdict(list)

    for row in rows:
        require(
            isinstance(row, dict)
            and set(row) == RECORD_KEYS,
            "Invalid record structure",
        )

        for key in (
            "record_id", "dataset_id",
            "task_id", "episode_id",
            "source_lineage_id",
            "initial_state_key",
            "duplicate_family_id",
        ):
            require(
                isinstance(row[key], str)
                and bool(row[key].strip()),
                "Missing record identifier: " + key,
            )

        require(
            row["dataset_id"] == "synthetic_split_only",
            "Real-data provenance incorrectly asserted",
        )

        require(
            re.fullmatch(
                r"synthetic_record_\d{2}_[01]_[012]",
                row["record_id"],
            ) is not None,
            "Incorrect synthetic record ID",
        )

        require(
            re.fullmatch(
                r"synthetic_episode_\d{2}_[01]",
                row["episode_id"],
            ) is not None,
            "Incorrect synthetic episode ID",
        )

        require(
            row["task_id"].startswith("synthetic_task_"),
            "Unexpected task namespace",
        )

        require(
            type(row["time_index"]) is int
            and row["time_index"] in (0, 1, 2),
            "Invalid timestep",
        )

        require(
            type(row["seed"]) is int
            and row["seed"] >= 0,
            "Invalid seed",
        )

        parent = row["augmentation_parent_episode_id"]

        require(
            parent is None or (
                isinstance(parent, str)
                and parent != row["episode_id"]
            ),
            "Invalid or self-referencing augmentation parent",
        )

        rid = row["record_id"]

        require(
            rid not in records_by_id,
            "Repeated record ID",
        )

        records_by_id[rid] = row
        episodes[row["episode_id"]].append(row)

    require(
        len(episodes) == 22,
        "Incorrect synthetic episode count",
    )

    # An episode must have three ordered timesteps
    # and consistent identity and lineage metadata.
    constant_fields = (
        "dataset_id",
        "task_id",
        "source_lineage_id",
        "initial_state_key",
        "duplicate_family_id",
        "augmentation_parent_episode_id",
        "seed",
    )

    for episode_id, members in episodes.items():
        require(
            len(members) == 3,
            "Episode has incorrect number of frames",
        )

        require(
            {x["time_index"] for x in members}
            == {0, 1, 2},
            "Episode has duplicate or missing timestep",
        )

        for field in constant_fields:
            require(
                len({
                    x[field] for x in members
                }) == 1,
                "Inconsistent episode metadata: " + field,
            )

    episode_ids = set(episodes)

    for row in rows:
        parent = row["augmentation_parent_episode_id"]

        require(
            parent is None or parent in episode_ids,
            "Unresolved augmentation ancestry",
        )

    # Independent implementation:
    # construct an undirected graph using common
    # provenance tokens, then traverse it with DFS.
    tokens_by_record = {}

    for row in rows:
        dataset = row["dataset_id"]

        tokens = {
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
        }

        if row["augmentation_parent_episode_id"] is not None:
            tokens.add((
                "episode",
                dataset,
                row["augmentation_parent_episode_id"],
            ))

        tokens_by_record[row["record_id"]] = tokens

    ids = sorted(records_by_id)
    adjacency = {rid: set() for rid in ids}

    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            if (
                tokens_by_record[first]
                & tokens_by_record[second]
            ):
                adjacency[first].add(second)
                adjacency[second].add(first)

    visited = set()
    reconstructed = {}

    for starting_record in ids:
        if starting_record in visited:
            continue

        stack = [starting_record]
        members = []

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            members.append(current)
            stack.extend(
                sorted(adjacency[current] - visited)
            )

        member_episodes = sorted({
            records_by_id[rid]["episode_id"]
            for rid in members
        })

        group_id = (
            "synthetic_group_"
            + hashlib.sha256(
                "|".join(member_episodes).encode()
            ).hexdigest()[:12]
        )

        require(
            group_id not in reconstructed,
            "Group identifier collision",
        )

        reconstructed[group_id] = {
            "group_id": group_id,
            "episode_ids": member_episodes,
            "record_ids": sorted(members),
            "task_ids": sorted({
                records_by_id[rid]["task_id"]
                for rid in members
            }),
        }

    require(
        len(visited) == 66
        and len(reconstructed) == 16,
        "Incorrect connected-component reconstruction",
    )

    supplied_groups = candidate["linked_groups"]

    require(
        isinstance(supplied_groups, list)
        and len(supplied_groups) == 16,
        "Incorrect declared group count",
    )

    declared = {}

    for group in supplied_groups:
        require(
            isinstance(group, dict)
            and set(group)
            == {
                "group_id",
                "episode_ids",
                "record_ids",
                "task_ids",
            },
            "Malformed linked group",
        )

        gid = group["group_id"]

        require(
            isinstance(gid, str)
            and gid not in declared,
            "Duplicate or invalid group ID",
        )

        declared[gid] = group

    require(
        declared == reconstructed,
        "Declared groups differ from independent graph",
    )

    # Recompute the deterministic quota-based
    # illustrative assignment independently.
    assignment = candidate["synthetic_group_assignments"]

    require(
        isinstance(assignment, dict)
        and set(assignment) == set(reconstructed),
        "Missing or unexpected group assignment",
    )

    ordered = sorted(
        reconstructed,
        key=lambda gid: hashlib.sha256(
            (SALT + "|" + gid).encode()
        ).hexdigest(),
    )

    expected_assignment = {}

    for index, gid in enumerate(ordered):
        expected_assignment[gid] = (
            "train" if index < 11
            else "validation" if index < 13
            else "test"
        )

    require(
        assignment == expected_assignment,
        "Non-reproducible group assignment",
    )

    quotas = {
        split: sum(
            s == split for s in assignment.values()
        )
        for split in SPLITS
    }

    require(
        quotas == {
            "train": 11,
            "validation": 2,
            "test": 3,
        },
        "Incorrect synthetic group quotas",
    )

    require(
        candidate["synthetic_group_quotas"]
        == quotas,
        "Recorded split quotas do not match",
    )

    episode_assignment = {}

    for gid, group in reconstructed.items():
        for eid in group["episode_ids"]:
            require(
                eid not in episode_assignment,
                "Episode assigned to multiple groups",
            )
            episode_assignment[eid] = assignment[gid]

    require(
        set(episode_assignment) == episode_ids,
        "Missing assigned episodes",
    )

    # Explicitly assert cross-lineage controls.
    for a, b in ((0, 3), (1, 4)):
        require(
            episode_assignment[
                f"synthetic_episode_{a:02d}_0"
            ]
            == episode_assignment[
                f"synthetic_episode_{b:02d}_0"
            ],
            "Duplicate/initial-state pair crossed splits",
        )

    for index in (0, 5, 10, 15):
        require(
            episode_assignment[
                f"synthetic_episode_{index:02d}_0"
            ]
            == episode_assignment[
                f"synthetic_episode_{index:02d}_1"
            ],
            "Augmentation parent crossed splits",
        )

    return reconstructed


fixture = load(FIXTURE)

groups = validate_fixture(fixture)

print("PASS: independent graph reconstructed 16 groups")
print("PASS: all 66 records and 22 episodes assigned")
print("PASS: duplicate and initialization relationships")
print("PASS: augmentation pairs stay together")
print("PASS: deterministic illustrative quotas 11/2/3")

# Order changes should not change the result.
reordered = copy.deepcopy(fixture)
reordered["records"].reverse()
reordered["linked_groups"].reverse()

validate_fixture(reordered)

print("PASS: reconstruction independent of row order")

# --------------------------------------------------
# 3. Validate the provenance manifest independently.
# --------------------------------------------------

closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)
audit = load(
    "outputs/day17/04_libero_feasibility_audit.json"
)

form = closure["original_form_path"]

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC Word form changed",
)


def validate_manifest(candidate):

    require(
        candidate["schema_version"]
        == "day17_block3_split_design_manifest_v1",
        "Incorrect split manifest version",
    )

    require(
        candidate["scheduled_research_date"]
        == "2026-10-02"
        and candidate["actual_preparation_date"]
        == "2026-10-05",
        "Incorrect research chronology",
    )

    require(
        candidate["starting_commit"] == "f11cf88",
        "Incorrect source checkpoint",
    )

    sources = candidate["source_file_sha256"]

    require(
        isinstance(sources, dict)
        and set(sources) == SOURCES,
        "Incorrect source inventory",
    )

    for name, fingerprint in sources.items():
        require(
            fingerprint == sha(name),
            "Source fingerprint mismatch: " + name,
        )

    require(
        candidate["fixture_path"] == FIXTURE
        and candidate["fixture_sha256"] == sha(FIXTURE),
        "Synthetic fixture provenance mismatch",
    )

    require(
        candidate["protocol_path"] == PROTOCOL
        and candidate["protocol_sha256"] == sha(PROTOCOL),
        "Research protocol fingerprint mismatch",
    )

    require(
        type(candidate["synthetic_timestep_records"]) is int
        and candidate["synthetic_timestep_records"] == 66,
        "Incorrect synthetic record count",
    )

    require(
        type(candidate["synthetic_episode_count"]) is int
        and candidate["synthetic_episode_count"] == 22,
        "Incorrect synthetic episode count",
    )

    require(
        type(candidate["synthetic_linked_group_count"]) is int
        and candidate["synthetic_linked_group_count"] == 16,
        "Incorrect linked group count",
    )

    require(
        candidate["synthetic_group_quotas"]
        == {"train": 11, "validation": 2, "test": 3},
        "Incorrect synthetic quotas",
    )

    for key in (
        "actual_dataset_split_created",
        "expert_demonstrations_verified",
        "episode_safe_splits_verified",
        "independent_verification_completed",
    ):
        require(
            candidate[key] is False,
            "Unsupported real-data claim: " + key,
        )

    require(
        type(candidate["real_reasoning_annotations_accepted"])
        is int
        and candidate["real_reasoning_annotations_accepted"] == 0,
        "Unsupported real labels",
    )

    require(
        candidate["training_readiness_gates"]
        == audit["training_readiness_gates"]
        == closure["training_readiness_gates"],
        "Readiness gate mismatch",
    )

    require(
        len(candidate["training_readiness_gates"]) == 7
        and all(
            status == "unverified"
            for status in candidate[
                "training_readiness_gates"
            ].values()
        ),
        "Training gates prematurely verified",
    )

    for key in (
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(candidate[key]) is int
            and candidate[key] == 0,
            "Unsupported experimental activity",
        )

    return True


manifest = load(MANIFEST)
validate_manifest(manifest)

require(
    audit["expert_demonstrations_verified"] is False,
    "Block 2 demonstration status unexpectedly changed",
)

require(
    audit["episode_safe_splits_verified"] is False,
    "Block 2 real split status unexpectedly changed",
)

require(
    "DAY 17 BLOCK 3 SPLIT PROTOCOL GENERATION: PASS"
    in read(GEN_LOG),
    "Original generation did not complete",
)

protocol = read(PROTOCOL)

for required in (
    "66 artificial timestep rows",
    "22 artificial episodes",
    "16 linked groups",
    "not real dataset splits",
    "G1–G7 remain unverified",
):
    require(
        required in protocol,
        "Required scientific limitation missing: "
        + required,
    )

print("PASS: six source fingerprints")
print("PASS: protocol and fixture fingerprints")
print("PASS: real-data claims remain unverified")
print("PASS: original university form unchanged")

# --------------------------------------------------
# 4. Deliberate corrupted metadata and manifests.
# --------------------------------------------------

negative_cases = []


def corrupt_fixture(label, fn):
    candidate = copy.deepcopy(fixture)
    fn(candidate)
    negative_cases.append(
        (label, "fixture", candidate)
    )


def corrupt_manifest(label, fn):
    candidate = copy.deepcopy(manifest)
    fn(candidate)
    negative_cases.append(
        (label, "manifest", candidate)
    )


corrupt_fixture(
    "wrong synthetic schema",
    lambda x: x.update(schema_version="v999"),
)

corrupt_fixture(
    "real LIBERO demonstrations falsely claimed",
    lambda x: x.update(
        is_real_libero_demonstration=True
    ),
)

corrupt_fixture(
    "invented expert actions",
    lambda x: x.update(contains_expert_actions=True),
)

corrupt_fixture(
    "invented image pixels",
    lambda x: x.update(contains_observation_pixels=True),
)

corrupt_fixture(
    "invented reviewed labels",
    lambda x: x.update(
        contains_reviewed_reasoning_labels=True
    ),
)

corrupt_fixture(
    "incorrect provenance type",
    lambda x: x.update(source_kind="human_reviewed"),
)

corrupt_fixture(
    "invented top-level field",
    lambda x: x.update(real_success=1),
)

corrupt_fixture(
    "missing synthetic record",
    lambda x: x["records"].pop(),
)

corrupt_fixture(
    "duplicate record ID",
    lambda x: x["records"][1].update(
        record_id=x["records"][0]["record_id"]
    ),
)

corrupt_fixture(
    "duplicate episode timestep",
    lambda x: x["records"][1].update(time_index=0),
)

corrupt_fixture(
    "negative timestep",
    lambda x: x["records"][0].update(time_index=-1),
)

corrupt_fixture(
    "boolean timestep",
    lambda x: x["records"][0].update(time_index=True),
)

corrupt_fixture(
    "fake dataset provenance",
    lambda x: x["records"][0].update(
        dataset_id="libero_real"
    ),
)

corrupt_fixture(
    "missing source lineage",
    lambda x: x["records"][0].update(
        source_lineage_id=""
    ),
)

corrupt_fixture(
    "inconsistent episode lineage",
    lambda x: x["records"][1].update(
        source_lineage_id="another_lineage"
    ),
)

corrupt_fixture(
    "inconsistent episode task",
    lambda x: x["records"][1].update(
        task_id="synthetic_task_99"
    ),
)

corrupt_fixture(
    "inconsistent initialization",
    lambda x: x["records"][1].update(
        initial_state_key="different_initial_state"
    ),
)

corrupt_fixture(
    "inconsistent duplicate family",
    lambda x: x["records"][1].update(
        duplicate_family_id="different_family"
    ),
)

corrupt_fixture(
    "inconsistent episode seed",
    lambda x: x["records"][1].update(seed=9999),
)

corrupt_fixture(
    "unresolved augmentation parent",
    lambda x: x["records"][3].update(
        augmentation_parent_episode_id="missing_parent"
    ),
)

corrupt_fixture(
    "self-referencing augmentation",
    lambda x: x["records"][3].update(
        augmentation_parent_episode_id=
        x["records"][3]["episode_id"]
    ),
)

corrupt_fixture(
    "invented action on metadata record",
    lambda x: x["records"][0].update(
        expert_action=[0, 0, 0]
    ),
)


def cross_link_unrelated(candidate):
    for row in candidate["records"]:
        if row["episode_id"] == "synthetic_episode_02_0":
            row["duplicate_family_id"] = (
                "duplicate_family_07"
            )


corrupt_fixture(
    "cross-group duplicate-family collision",
    cross_link_unrelated,
)

corrupt_fixture(
    "missing linked group",
    lambda x: x["linked_groups"].pop(),
)

corrupt_fixture(
    "duplicate linked group",
    lambda x: x["linked_groups"].append(
        copy.deepcopy(x["linked_groups"][0])
    ),
)

corrupt_fixture(
    "modified connected group hash",
    lambda x: x["linked_groups"][0].update(
        group_id="synthetic_group_forged"
    ),
)

corrupt_fixture(
    "removed group record",
    lambda x: x["linked_groups"][0][
        "record_ids"
    ].pop(),
)

corrupt_fixture(
    "removed group episode",
    lambda x: x["linked_groups"][0][
        "episode_ids"
    ].pop(),
)

corrupt_fixture(
    "fake group task identity",
    lambda x: x["linked_groups"][0].update(
        task_ids=["synthetic_task_99"]
    ),
)

corrupt_fixture(
    "missing group assignment",
    lambda x: x[
        "synthetic_group_assignments"
    ].pop(next(iter(x["synthetic_group_assignments"]))),
)

corrupt_fixture(
    "invented assignment group",
    lambda x: x[
        "synthetic_group_assignments"
    ].update({"forged_group": "train"}),
)

corrupt_fixture(
    "invalid assignment label",
    lambda x: x[
        "synthetic_group_assignments"
    ].update({
        next(iter(x["synthetic_group_assignments"])):
        "development"
    }),
)


def swap_train_test(candidate):
    assignment = candidate[
        "synthetic_group_assignments"
    ]
    train = next(
        k for k, v in assignment.items()
        if v == "train"
    )
    test = next(
        k for k, v in assignment.items()
        if v == "test"
    )
    assignment[train], assignment[test] = (
        assignment[test], assignment[train]
    )


corrupt_fixture(
    "non-deterministic reassignment with same quotas",
    swap_train_test,
)

corrupt_fixture(
    "fabricated split quotas",
    lambda x: x[
        "synthetic_group_quotas"
    ].update(train=12),
)

corrupt_manifest(
    "wrong manifest version",
    lambda x: x.update(schema_version="wrong"),
)

corrupt_manifest(
    "wrong source checkpoint",
    lambda x: x.update(starting_commit="0000000"),
)

corrupt_manifest(
    "incorrect execution date",
    lambda x: x.update(
        actual_preparation_date="2026-10-02"
    ),
)

corrupt_manifest(
    "missing historical source",
    lambda x: x["source_file_sha256"].pop(
        next(iter(x["source_file_sha256"]))
    ),
)

corrupt_manifest(
    "corrupted source fingerprint",
    lambda x: x["source_file_sha256"].update({
        next(iter(x["source_file_sha256"])):
        "0" * 64
    }),
)

corrupt_manifest(
    "changed fixture fingerprint",
    lambda x: x.update(fixture_sha256="0" * 64),
)

corrupt_manifest(
    "changed protocol fingerprint",
    lambda x: x.update(protocol_sha256="0" * 64),
)

corrupt_manifest(
    "invented synthetic records",
    lambda x: x.update(synthetic_timestep_records=67),
)

corrupt_manifest(
    "invented extra episode",
    lambda x: x.update(synthetic_episode_count=23),
)

corrupt_manifest(
    "invented extra linked group",
    lambda x: x.update(
        synthetic_linked_group_count=17
    ),
)

corrupt_manifest(
    "fabricated real split completion",
    lambda x: x.update(
        actual_dataset_split_created=True
    ),
)

corrupt_manifest(
    "fabricated expert dataset",
    lambda x: x.update(
        expert_demonstrations_verified=True
    ),
)

corrupt_manifest(
    "fabricated real labels",
    lambda x: x.update(
        real_reasoning_annotations_accepted=10
    ),
)

corrupt_manifest(
    "premature G3 verification",
    lambda x: x.update(
        episode_safe_splits_verified=True
    ),
)

corrupt_manifest(
    "readiness gate promoted",
    lambda x: x["training_readiness_gates"].update(
        G3_leakage_safe_splits="verified"
    ),
)

corrupt_manifest(
    "fabricated inference",
    lambda x: x.update(
        additional_model_inferences=1
    ),
)

corrupt_manifest(
    "fabricated training",
    lambda x: x.update(
        additional_adapter_training_steps=1
    ),
)

corrupt_manifest(
    "fabricated simulator actions",
    lambda x: x.update(
        additional_simulator_actions=1
    ),
)

corrupt_manifest(
    "premature independent verification status",
    lambda x: x.update(
        independent_verification_completed=True
    ),
)

for label, kind, candidate in negative_cases:
    try:
        if kind == "fixture":
            validate_fixture(candidate)
        else:
            validate_manifest(candidate)

    except (ValueError, KeyError, TypeError):
        print("PASS rejected:", label)

    else:
        raise AssertionError(
            "CORRUPTED CASE WAS ACCEPTED: " + label
        )

# --------------------------------------------------
# 5. Final independent integrity checks.
# --------------------------------------------------

validate_fixture(fixture)
validate_manifest(manifest)

require(
    sha(form) == closure["original_form_sha256"],
    "University Word form changed during verification",
)

for path, expected in manifest[
    "source_file_sha256"
].items():
    require(
        sha(path) == expected,
        "Source changed during independent verification",
    )

require(
    subprocess.run(
        ["git", "diff", "--quiet"], cwd=ROOT
    ).returncode == 0,
    "Tracked research files changed",
)

print()
print("Synthetic timestep records: 66/66 PASS")
print("Synthetic episode identities: 22/22 PASS")
print("Independent connected groups: 16/16 PASS")
print("Deterministic group quotas: 11/2/3 PASS")
print("Row-order independence: PASS")
print(
    "Independent negative tests:",
    f"{len(negative_cases)}/{len(negative_cases)} PASS"
)
print("Protected source fingerprints: 6/6 PASS")
print("Actual LIBERO demonstration splits created: 0")
print("Accepted real annotations: 0")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Additional inference/training/simulator actions: 0")
print("Original UESTC Word form: unchanged")
print("DAY 17 BLOCK 3 INDEPENDENT VERIFICATION: PASS")
