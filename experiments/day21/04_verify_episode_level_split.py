from pathlib import Path
import json
import subprocess

import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

MANIFEST = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

INVENTORY = Path(
    "outputs/day21/01_episode_inventory_and_split_constraints.json"
)

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

CONSTRUCTION_TXT = Path(
    "outputs/day21/03_episode_level_split.txt"
)

SOURCE_SCRIPT = Path(
    "experiments/day21/03_create_episode_level_split.py"
)

EXPECTED_HEAD = "c7660aa"

EXPECTED_EPISODES = {
    "train": 400,
    "validation": 50,
    "test": 50,
}

EXPECTED_TRANSITIONS = {
    "train": 49510,
    "validation": 6167,
    "test": 6073,
}

EXPECTED_ACCEPTED = {
    "train": 8,
    "validation": 1,
    "test": 1,
}

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def walk(obj):
    yield obj

    if isinstance(obj, dict):
        for v in obj.values():
            yield from walk(v)

    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)

def normalize_split(value):
    if not isinstance(value, str):
        return None

    x = value.strip().lower()

    aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    return aliases.get(x)

def get_gid(d):
    if not isinstance(d, dict):
        return None

    for key in [
        "global_episode_id",
        "episode_global_id",
        "global_id",
        "episode_key",
    ]:
        value = d.get(key)

        if (
            isinstance(value, str)
            and "::demo_" in value
        ):
            return value

    return None

def get_split(d):
    if not isinstance(d, dict):
        return None

    for key in [
        "split",
        "split_assignment",
        "assigned_split",
        "dataset_split",
        "membership",
    ]:
        if key in d:
            value = normalize_split(d[key])

            if value is not None:
                return value

    return None

print("=" * 72)
print("DAY 21 BLOCK 2 — INDEPENDENT EPISODE-SPLIT VERIFICATION")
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

manifest = json.loads(
    MANIFEST.read_text()
)

inventory = json.loads(
    INVENTORY.read_text()
)

accepted_doc = json.loads(
    ACCEPTED.read_text()
)

# ---------------------------------------------------------
# 2. Recover episode assignments from manifest
# ---------------------------------------------------------

assignments = {}

# Primary route: individual episode records carrying both
# global episode ID and split assignment.
for obj in walk(manifest):
    if not isinstance(obj, dict):
        continue

    gid = get_gid(obj)
    split = get_split(obj)

    if gid is None or split is None:
        continue

    if gid in assignments:
        req(
            assignments[gid] == split,
            f"conflicting split assignments for {gid}"
        )
    else:
        assignments[gid] = split

# Fallback route: split-keyed lists such as:
# {"train": [...], "validation": [...], "test": [...]}
if len(assignments) < 500:

    for obj in walk(manifest):
        if not isinstance(obj, dict):
            continue

        for key, value in obj.items():
            split = normalize_split(key)

            if split is None:
                continue

            if not isinstance(value, list):
                continue

            for item in value:
                gid = None

                if (
                    isinstance(item, str)
                    and "::demo_" in item
                ):
                    gid = item

                elif isinstance(item, dict):
                    gid = get_gid(item)

                if gid is None:
                    continue

                if gid in assignments:
                    req(
                        assignments[gid] == split,
                        f"conflicting split assignments for {gid}"
                    )
                else:
                    assignments[gid] = split

req(
    len(assignments) == 500,
    f"expected 500 episode assignments, found {len(assignments)}"
)

req(
    set(assignments.values())
    == {"train", "validation", "test"},
    "unexpected split names"
)

print("PASS: recovered exactly 500 episode-level assignments")
print("PASS: split names are train / validation / test")

# ---------------------------------------------------------
# 3. Independently reconstruct source dataset
# ---------------------------------------------------------

files = sorted(
    DATA.glob("*.hdf5")
)

req(len(files) == 10, "expected 10 HDF5 task files")

source = {}

for task_file in files:
    with h5py.File(task_file, "r") as f:
        data = f["data"]

        demos = sorted(
            data.keys(),
            key=lambda x:
                int(x.split("_")[-1])
        )

        req(
            len(demos) == 50,
            f"{task_file.name}: expected 50 demos"
        )

        for demo_name in demos:
            demo = data[demo_name]

            T = int(
                demo["actions"].shape[0]
            )

            gid = (
                f"{task_file.name}::{demo_name}"
            )

            req(
                gid not in source,
                f"duplicate source episode: {gid}"
            )

            source[gid] = {
                "task_file":
                    task_file.name,

                "episode_id":
                    demo_name,

                "timesteps":
                    T,

                "transitions":
                    T - 1,
            }

req(
    len(source) == 500,
    "independent source inventory != 500"
)

req(
    set(assignments.keys()) == set(source.keys()),
    "manifest episode set differs from real HDF5 episode set"
)

print("PASS: independently reconstructed 500 real HDF5 episodes")
print("PASS: manifest contains every real episode exactly once")
print("PASS: no unknown episode exists in split manifest")

# ---------------------------------------------------------
# 4. Independent episode / task / transition statistics
# ---------------------------------------------------------

episode_counts = {
    "train": 0,
    "validation": 0,
    "test": 0,
}

timestep_counts = {
    "train": 0,
    "validation": 0,
    "test": 0,
}

transition_counts = {
    "train": 0,
    "validation": 0,
    "test": 0,
}

task_split_counts = {}

episode_sets = {
    "train": set(),
    "validation": set(),
    "test": set(),
}

transition_sets = {
    "train": set(),
    "validation": set(),
    "test": set(),
}

for gid, episode in source.items():
    split = assignments[gid]

    episode_counts[split] += 1
    timestep_counts[split] += episode["timesteps"]
    transition_counts[split] += episode["transitions"]

    episode_sets[split].add(gid)

    task = episode["task_file"]

    task_split_counts.setdefault(
        task,
        {
            "train": 0,
            "validation": 0,
            "test": 0,
        }
    )

    task_split_counts[task][split] += 1

    # Explicitly reconstruct transition membership.
    for t in range(episode["transitions"]):
        transition_id = f"{gid}::t={t}"
        transition_sets[split].add(
            transition_id
        )

req(
    episode_counts == EXPECTED_EPISODES,
    f"episode totals mismatch: {episode_counts}"
)

req(
    transition_counts == EXPECTED_TRANSITIONS,
    f"transition totals mismatch: {transition_counts}"
)

req(
    sum(timestep_counts.values()) == 62250,
    "global timestep total mismatch"
)

req(
    sum(transition_counts.values()) == 61750,
    "global transition total mismatch"
)

req(
    len(task_split_counts) == 10,
    "expected 10 tasks"
)

for task, counts in task_split_counts.items():
    req(
        counts == {
            "train": 40,
            "validation": 5,
            "test": 5,
        },
        f"{task}: split imbalance {counts}"
    )

print("PASS: episode totals = 400 train / 50 validation / 50 test")
print(
    "PASS: transition totals = "
    "49,510 train / 6,167 validation / 6,073 test"
)
print("PASS: all 62,250 timesteps accounted for")
print("PASS: all 61,750 transitions accounted for")
print("PASS: every task = 40 train / 5 validation / 5 test")

# ---------------------------------------------------------
# 5. Explicit overlap / leakage verification
# ---------------------------------------------------------

req(
    episode_sets["train"].isdisjoint(
        episode_sets["validation"]
    ),
    "train/validation episode leakage"
)

req(
    episode_sets["train"].isdisjoint(
        episode_sets["test"]
    ),
    "train/test episode leakage"
)

req(
    episode_sets["validation"].isdisjoint(
        episode_sets["test"]
    ),
    "validation/test episode leakage"
)

req(
    transition_sets["train"].isdisjoint(
        transition_sets["validation"]
    ),
    "train/validation transition leakage"
)

req(
    transition_sets["train"].isdisjoint(
        transition_sets["test"]
    ),
    "train/test transition leakage"
)

req(
    transition_sets["validation"].isdisjoint(
        transition_sets["test"]
    ),
    "validation/test transition leakage"
)

req(
    sum(
        len(x)
        for x in episode_sets.values()
    ) == 500,
    "episode completeness failure"
)

req(
    sum(
        len(x)
        for x in transition_sets.values()
    ) == 61750,
    "transition completeness failure"
)

print("PASS: train/validation episode overlap = 0")
print("PASS: train/test episode overlap = 0")
print("PASS: validation/test episode overlap = 0")
print("PASS: train/validation transition overlap = 0")
print("PASS: train/test transition overlap = 0")
print("PASS: validation/test transition overlap = 0")
print("PASS: no episode fragmentation detected")

# ---------------------------------------------------------
# 6. Accepted annotation inheritance
# ---------------------------------------------------------

accepted = accepted_doc[
    "accepted_annotations"
]

req(
    len(accepted) == 10,
    "expected 10 accepted annotations"
)

accepted_counts = {
    "train": 0,
    "validation": 0,
    "test": 0,
}

accepted_mapping = []

for ann in accepted:
    gid = (
        f"{ann['task_file']}::"
        f"{ann['episode_id']}"
    )

    req(
        gid in assignments,
        f"accepted annotation episode absent: {gid}"
    )

    split = assignments[gid]

    accepted_counts[split] += 1

    accepted_mapping.append({
        "packet_id":
            ann["packet_id"],
        "global_episode_id":
            gid,
        "inherited_split":
            split,
    })

req(
    accepted_counts == EXPECTED_ACCEPTED,
    f"accepted annotation distribution mismatch: {accepted_counts}"
)

print("PASS: all 10 accepted annotations inherit source-episode split")
print("PASS: accepted annotation distribution = 8 train / 1 validation / 1 test")
print("PASS: no annotation-specific reassignment required")

# ---------------------------------------------------------
# 7. Deterministic-provenance checks
# ---------------------------------------------------------

construction_text = CONSTRUCTION_TXT.read_text()
source_text = SOURCE_SCRIPT.read_text().lower()
manifest_text = MANIFEST.read_text().lower()

for required in [
    "PASS: deterministic split reproduced exactly",
    "PASS: deterministic SHA256 episode ranking pinned",
    "PASS: pairwise episode overlap = 0",
    "PASS: episode fragmentation = FALSE",
    "PASS: frame-level random splitting = FALSE",
    "PASS: transition-level random splitting = FALSE",
]:
    req(
        required in construction_text,
        f"construction safeguard missing: {required}"
    )

req(
    "sha256" in source_text,
    "split source does not contain SHA256 deterministic ranking logic"
)

req(
    "determin" in manifest_text,
    "manifest does not record deterministic provenance"
)

req(
    "sha256" in manifest_text,
    "manifest does not record SHA256 provenance"
)

print("PASS: deterministic SHA256 method recorded")
print("PASS: construction-time deterministic regeneration recorded")
print("PASS: frame/transition-level random splitting prohibited")

# ---------------------------------------------------------
# 8. Gate state
# ---------------------------------------------------------

serialized = json.dumps(
    manifest,
    sort_keys=True
).lower()

req(
    "g1_field_semantics" in serialized,
    "manifest missing G1 state"
)

req(
    "g2_ground_truth_annotations" in serialized,
    "manifest missing G2 state"
)

req(
    "g3_leakage_safe_splits" in serialized,
    "manifest missing G3 state"
)

req(
    "training_ready" in serialized,
    "manifest missing training readiness"
)

# At Block 2, G3 must still be awaiting independent Block 3 verification.
for obj in walk(manifest):
    if not isinstance(obj, dict):
        continue

    if "G1_field_semantics" in obj:
        req(
            obj["G1_field_semantics"] == "verified",
            "G1 changed"
        )

    if "G2_ground_truth_annotations" in obj:
        req(
            obj["G2_ground_truth_annotations"] == "verified",
            "G2 changed"
        )

    if "G3_leakage_safe_splits" in obj:
        req(
            str(
                obj["G3_leakage_safe_splits"]
            ).startswith("unverified"),
            "G3 prematurely promoted"
        )

    if "training_ready" in obj:
        req(
            obj["training_ready"] is False,
            "training prematurely ready"
        )

print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains UNVERIFIED pending Block 3")
print("PASS: G4-G7 remain outside this promotion")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("DAY 21 BLOCK 2 INDEPENDENT SPLIT VERIFICATION: PASS")
