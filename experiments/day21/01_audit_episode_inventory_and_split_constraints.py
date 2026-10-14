from pathlib import Path
import json
import subprocess

import h5py
import numpy as np

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

DAY20_ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

DAY20_CLOSURE = Path(
    "outputs/day20/08_day20_closure.json"
)

OUT_JSON = Path(
    "outputs/day21/01_episode_inventory_and_split_constraints.json"
)

OUT_NOTE = Path(
    "notes/day21_block1_episode_inventory_and_split_constraints.md"
)

EXPECTED_HEAD = "67644dc"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 21 BLOCK 1 — REAL EPISODE INVENTORY & SPLIT-CONSTRAINT AUDIT")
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
    "?? experiments/day21/01_audit_episode_inventory_and_split_constraints.py",
    "?? notes/day21_block1_episode_inventory_and_split_constraints.md",
    "?? outputs/day21/01_episode_inventory_and_split_constraints.json",
    "?? outputs/day21/01_episode_inventory_and_split_constraints.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 67644dc")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Load Day 20 verified scientific state
# ---------------------------------------------------------

accepted_doc = json.loads(
    DAY20_ACCEPTED.read_text()
)

closure = json.loads(
    DAY20_CLOSURE.read_text()
)

req(
    closure["gate_status"]["G1_field_semantics"] == "verified",
    "G1 must be VERIFIED"
)

req(
    closure["gate_status"]["G2_ground_truth_annotations"] == "verified",
    "G2 must be VERIFIED"
)

for gate in [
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
    closure["annotation_pipeline"]
    ["accepted_project_ground_truth"] == 10,
    "expected 10 accepted annotations"
)

req(
    accepted_doc["reasoning_schema"] == FIELDS,
    "accepted annotation schema changed"
)

req(
    len(accepted_doc["accepted_annotations"]) == 10,
    "expected 10 accepted annotations"
)

req(
    closure["training_ready"] is False,
    "training unexpectedly ready"
)

print("PASS: Day 20 G1 VERIFIED state loaded")
print("PASS: Day 20 G2 VERIFIED state loaded")
print("PASS: 10 accepted real annotations loaded")
print("PASS: G3-G7 remain UNVERIFIED")

# ---------------------------------------------------------
# 3. Reconstruct complete real episode inventory
# ---------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))

req(
    len(files) == 10,
    "expected 10 LIBERO-Spatial HDF5 files"
)

episodes = []
task_summary = []

total_timesteps = 0
total_transitions = 0
terminal_reward_success = 0
terminal_done_success = 0

for task_index, path in enumerate(files):
    with h5py.File(path, "r") as f:
        req("data" in f, f"{path.name}: missing /data")

        data = f["data"]

        problem_info = json.loads(
            data.attrs["problem_info"]
        )

        env_args = json.loads(
            data.attrs["env_args"]
        )

        demos = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        req(
            len(demos) == 50,
            f"{path.name}: expected 50 demonstrations"
        )

        task_timesteps = 0
        task_transitions = 0

        for demo_name in demos:
            g = data[demo_name]

            actions = g["actions"]
            rewards = g["rewards"]
            dones = g["dones"]

            T = int(actions.shape[0])

            req(T >= 2, f"{path.name}/{demo_name}: T < 2")

            req(
                actions.shape == (T, 7),
                f"{path.name}/{demo_name}: invalid action shape"
            )

            req(
                rewards.shape[0] == T,
                f"{path.name}/{demo_name}: reward length mismatch"
            )

            req(
                dones.shape[0] == T,
                f"{path.name}/{demo_name}: done length mismatch"
            )

            valid_transition_count = T - 1

            final_reward = int(rewards[-1])
            final_done = int(dones[-1])

            if final_reward == 1:
                terminal_reward_success += 1

            if final_done == 1:
                terminal_done_success += 1

            global_episode_id = (
                f"{path.name}::{demo_name}"
            )

            episodes.append({
                "global_episode_id":
                    global_episode_id,

                "task_index":
                    task_index,

                "task_file":
                    path.name,

                "task_language_instruction":
                    problem_info["language_instruction"],

                "episode_id":
                    demo_name,

                "episode_numeric_id":
                    int(demo_name.split("_")[-1]),

                "timestep_count":
                    T,

                "valid_transition_count":
                    valid_transition_count,

                "valid_transition_range":
                    {
                        "first_t":
                            0,
                        "last_t":
                            T - 2,
                    },

                "terminal_reward":
                    final_reward,

                "terminal_done":
                    final_done,

                "action_dimension":
                    7,

                "controller_type":
                    env_args["env_kwargs"]
                    ["controller_configs"]["type"],

                "future_split_assignment":
                    None,
            })

            task_timesteps += T
            task_transitions += valid_transition_count

        total_timesteps += task_timesteps
        total_transitions += task_transitions

        task_summary.append({
            "task_index":
                task_index,

            "task_file":
                path.name,

            "language_instruction":
                problem_info["language_instruction"],

            "episode_count":
                len(demos),

            "timestep_count":
                task_timesteps,

            "valid_transition_count":
                task_transitions,

            "future_split_assignment":
                "episode-level only",
        })

# ---------------------------------------------------------
# 4. Inventory integrity
# ---------------------------------------------------------

req(len(episodes) == 500, "expected 500 episodes")

req(
    len({
        x["global_episode_id"]
        for x in episodes
    }) == 500,
    "global episode IDs are not unique"
)

req(
    total_timesteps == 62250,
    f"expected 62250 timesteps, got {total_timesteps}"
)

req(
    total_transitions == 61750,
    f"expected 61750 transitions, got {total_transitions}"
)

req(
    terminal_reward_success == 500,
    "expected final reward=1 for all 500 episodes"
)

req(
    terminal_done_success == 500,
    "expected final done=1 for all 500 episodes"
)

req(
    len(task_summary) == 10,
    "expected 10 task summaries"
)

req(
    all(
        x["episode_count"] == 50
        for x in task_summary
    ),
    "each task must contain exactly 50 episodes"
)

print("PASS: 10 LIBERO-Spatial task files inventoried")
print("PASS: 500/500 real episodes reconstructed")
print("PASS: 500 unique global episode IDs")
print("PASS: 62,250 total timesteps")
print("PASS: 61,750 valid within-episode transitions")
print("PASS: all 500 terminal rewards = 1")
print("PASS: all 500 terminal dones = 1")
print("PASS: each task contains exactly 50 episodes")

# ---------------------------------------------------------
# 5. Map the 10 accepted annotations to source episodes
# ---------------------------------------------------------

inventory_by_id = {
    x["global_episode_id"]: x
    for x in episodes
}

accepted_episode_mapping = []

for ann in accepted_doc["accepted_annotations"]:
    global_episode_id = (
        f"{ann['task_file']}::{ann['episode_id']}"
    )

    req(
        global_episode_id in inventory_by_id,
        f"accepted annotation source episode missing: "
        f"{global_episode_id}"
    )

    episode = inventory_by_id[global_episode_id]

    t = int(ann["t"])
    t1 = int(ann["t_plus_1"])

    req(
        t1 == t + 1,
        f"{ann['packet_id']}: non-adjacent transition"
    )

    req(
        0 <= t <= episode["valid_transition_range"]["last_t"],
        f"{ann['packet_id']}: transition outside source episode"
    )

    accepted_episode_mapping.append({
        "packet_id":
            ann["packet_id"],

        "global_episode_id":
            global_episode_id,

        "task_file":
            ann["task_file"],

        "episode_id":
            ann["episode_id"],

        "t":
            t,

        "t_plus_1":
            t1,

        "accepted_ground_truth":
            True,

        "future_split_assignment":
            None,

        "split_assignment_rule":
            "must inherit the split of its complete source episode",
    })

req(
    len(accepted_episode_mapping) == 10,
    "expected 10 accepted annotation mappings"
)

req(
    len({
        x["global_episode_id"]
        for x in accepted_episode_mapping
    }) == 10,
    "expected accepted annotations to originate from 10 unique episodes"
)

req(
    len({
        x["task_file"]
        for x in accepted_episode_mapping
    }) == 10,
    "accepted annotations must span 10 tasks"
)

print("PASS: 10/10 accepted annotations mapped to source episodes")
print("PASS: accepted annotations originate from 10 unique episodes")
print("PASS: accepted annotation episodes span 10/10 tasks")

# ---------------------------------------------------------
# 6. Formal leakage-safe split constraints
# ---------------------------------------------------------

split_constraints = {
    "atomic_split_unit":
        "complete demonstration episode",

    "global_episode_identity":
        "<task_file>::<demo_N>",

    "why_task_file_is_required":
        "demo_N is reused across different task files, so demo_N alone "
        "is not globally unique",

    "allowed_split_names": [
        "train",
        "validation",
        "test",
    ],

    "episode_exclusivity_rule":
        "each global_episode_id must appear in exactly one split",

    "transition_inheritance_rule":
        "every valid transition t in an episode inherits that episode's split",

    "transition_domain":
        "0 <= t < T-1",

    "cross_episode_transition_rule":
        "no transition may connect observations/actions from different episodes",

    "frame_level_random_split_allowed":
        False,

    "transition_level_random_split_allowed":
        False,

    "episode_fragmentation_allowed":
        False,

    "accepted_annotation_rule":
        "accepted Day 20 annotations inherit their source episode's split; "
        "episodes must not be moved merely to improve annotation distribution",

    "task_stratification_rule":
        "Block 2 should preserve representation from each of the 10 tasks "
        "within each split using episode-level assignment",

    "determinism_rule":
        "Block 2 must use a fixed documented deterministic procedure",

    "completeness_rule":
        "all 500 episodes and all 61,750 valid transitions must be accounted "
        "for exactly once across train/validation/test",

    "future_state_rule":
        "observation_(t+1) remains part of the same episode/split and cannot "
        "be used as current-time policy input",

    "duplicate_identity_rule":
        "split overlap checks must use global_episode_id, not demo_N alone",
}

# ---------------------------------------------------------
# 7. Explicit prohibited designs
# ---------------------------------------------------------

prohibited_split_designs = [
    "randomly split individual timesteps from the same episode",
    "randomly split individual transitions from the same episode",
    "place observation_t in one split and observation_(t+1) in another",
    "reuse the same global episode in train and validation",
    "reuse the same global episode in train and test",
    "reuse the same global episode in validation and test",
    "treat demo_0 from different task files as the same global episode",
    "move accepted-annotation episodes to preferred splits merely to balance labels",
    "create a split before recording deterministic provenance",
    "claim G3 verification before independent overlap/completeness checks",
]

# ---------------------------------------------------------
# 8. Block 1 result
# ---------------------------------------------------------

result = {
    "schema_version":
        "day21_block1_episode_inventory_and_split_constraints_v1",

    "scheduled_research_date":
        "2026-10-06",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "real_dataset_inventory": {
        "task_file_count":
            10,

        "episode_count":
            500,

        "timestep_count":
            total_timesteps,

        "valid_within_episode_transition_count":
            total_transitions,

        "terminal_reward_1_episode_count":
            terminal_reward_success,

        "terminal_done_1_episode_count":
            terminal_done_success,
    },

    "episode_identity": {
        "format":
            "<task_file>::<demo_N>",

        "unique_global_episode_ids":
            500,

        "demo_id_alone_is_globally_unique":
            False,
    },

    "accepted_annotation_mapping": {
        "accepted_annotation_count":
            10,

        "unique_source_episode_count":
            10,

        "task_count":
            10,

        "split_assignment_created":
            False,

        "mapping":
            accepted_episode_mapping,
    },

    "split_constraints":
        split_constraints,

    "prohibited_split_designs":
        prohibited_split_designs,

    "split_status": {
        "train_episode_count":
            0,
        "validation_episode_count":
            0,
        "test_episode_count":
            0,
        "split_manifest_created":
            False,
        "split_verified":
            False,
    },

    "gate_status_after_block1": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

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

    "task_summary":
        task_summary,

    "episodes":
        episodes,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 9. Human-readable note
# ---------------------------------------------------------

note = f"""# Day 21 Block 1 — Real Episode Inventory & Split Constraints

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `67644dc`.

## Purpose

Reconstruct the complete real LIBERO-Spatial episode inventory and define
the leakage rules that must be satisfied before creating a real
train/validation/test split.

No split is created in this block.

## Real-data inventory

Verified:

- task files: **10**;
- real demonstration episodes: **500**;
- timesteps: **62,250**;
- valid within-episode one-step transitions: **61,750**;
- terminal reward = 1: **500/500 episodes**;
- terminal done = 1: **500/500 episodes**;
- episodes per task: **50**.

## Episode identity

The global episode identifier is:

`<task_file>::<demo_N>`

This is required because identifiers such as `demo_0` are reused in
different task files.

Therefore `demo_N` alone cannot be used for cross-split overlap checking.

## Atomic split unit

The only permitted split unit is the **complete demonstration episode**.

If an episode is assigned to train, validation, or test, every valid
transition from that episode must remain in the same split.

For an episode of length `T`, valid transitions are:

`0 <= t < T-1`

Frame-level or transition-level random splitting is prohibited.

## Accepted Day 20 annotations

The 10 accepted Day 20 annotations were mapped back to their real source
episodes.

They originate from **10 unique episodes spanning all 10 tasks**.

Their future split membership must be inherited from their complete source
episode.

These episodes must not be moved simply to obtain a preferred annotation
distribution.

## Required Block 2 properties

The real split must:

- use complete episodes;
- be deterministic and reproducible;
- represent all 10 tasks;
- contain no episode overlap;
- contain no transition leakage;
- account for all 500 episodes exactly once;
- account for all 61,750 valid transitions exactly once.

## Current gate state

G1 Field Semantics: **VERIFIED**.

G2 Ground-Truth Annotations: **VERIFIED**.

G3 Leakage-Safe Splits: **UNVERIFIED**.

G4-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No train/validation/test split has yet been created.

No model inference, training, or simulator rollout occurred.
"""

OUT_NOTE.write_text(
    note.rstrip() + "\n"
)

# ---------------------------------------------------------
# 10. Console summary
# ---------------------------------------------------------

print("PASS: complete real episode inventory reconstructed")
print("PASS: exact episode split unit defined")
print("PASS: global episode identity pinned as <task_file>::<demo_N>")
print("PASS: frame-level random splitting prohibited")
print("PASS: transition-level random splitting prohibited")
print("PASS: episode fragmentation prohibited")
print("PASS: all 61,750 transitions must inherit episode membership")
print("PASS: 10 accepted annotations mapped to 10 source episodes")
print("PASS: accepted annotation episodes span 10/10 tasks")
print("PASS: no train/validation/test split created yet")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains UNVERIFIED")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("DAY 21 BLOCK 1 EPISODE INVENTORY & SPLIT-CONSTRAINT AUDIT: PASS")
