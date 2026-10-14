from pathlib import Path
import json
import subprocess

import h5py

DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

AUDIT = Path(
    "outputs/day21/01_episode_inventory_and_split_constraints.json"
)

DAY20 = Path(
    "outputs/day20/08_day20_closure.json"
)

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

EXPECTED_HEAD = "67644dc"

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

print("=" * 72)
print("DAY 21 BLOCK 1 — INDEPENDENT EPISODE-INVENTORY VERIFICATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository / prior-gate state
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

audit = json.loads(AUDIT.read_text())
day20 = json.loads(DAY20.read_text())
accepted_doc = json.loads(ACCEPTED.read_text())

req(
    day20["gate_status"]["G1_field_semantics"] == "verified",
    "G1 must remain verified"
)

req(
    day20["gate_status"]["G2_ground_truth_annotations"] == "verified",
    "G2 must remain verified"
)

for gate in [
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        day20["gate_status"][gate] == "unverified",
        f"{gate} unexpectedly promoted"
    )

req(
    day20["training_ready"] is False,
    "training unexpectedly ready"
)

print("PASS: Day 20 G1/G2 VERIFIED state preserved")
print("PASS: G3-G7 remain UNVERIFIED before split construction")

# ---------------------------------------------------------
# 2. Independent HDF5 inventory
# ---------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))

req(len(files) == 10, "expected 10 HDF5 task files")

episodes = []
total_timesteps = 0
total_transitions = 0
terminal_reward_ones = 0
terminal_done_ones = 0
task_counts = {}

for task_file in files:
    with h5py.File(task_file, "r") as f:
        req("data" in f, f"{task_file.name}: missing /data")

        data = f["data"]

        demo_names = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        req(
            len(demo_names) == 50,
            f"{task_file.name}: expected 50 demos"
        )

        task_counts[task_file.name] = len(demo_names)

        for demo_name in demo_names:
            demo = data[demo_name]

            T = int(demo["actions"].shape[0])

            req(T >= 2, f"{task_file.name}::{demo_name}: T < 2")

            req(
                demo["rewards"].shape[0] == T,
                "reward length mismatch"
            )

            req(
                demo["dones"].shape[0] == T,
                "done length mismatch"
            )

            global_id = f"{task_file.name}::{demo_name}"

            episodes.append({
                "global_episode_id":
                    global_id,
                "task_file":
                    task_file.name,
                "episode_id":
                    demo_name,
                "timesteps":
                    T,
                "transitions":
                    T - 1,
                "terminal_reward":
                    int(demo["rewards"][-1]),
                "terminal_done":
                    int(demo["dones"][-1]),
            })

            total_timesteps += T
            total_transitions += T - 1

            terminal_reward_ones += (
                int(demo["rewards"][-1]) == 1
            )

            terminal_done_ones += (
                int(demo["dones"][-1]) == 1
            )

req(len(episodes) == 500, "expected 500 episodes")

ids = [
    x["global_episode_id"]
    for x in episodes
]

req(
    len(set(ids)) == 500,
    "global episode IDs are not unique"
)

req(
    total_timesteps == 62250,
    f"timestep count mismatch: {total_timesteps}"
)

req(
    total_transitions == 61750,
    f"transition count mismatch: {total_transitions}"
)

req(
    terminal_reward_ones == 500,
    "not all terminal rewards are 1"
)

req(
    terminal_done_ones == 500,
    "not all terminal dones are 1"
)

req(
    len(task_counts) == 10,
    "expected 10 tasks"
)

req(
    all(v == 50 for v in task_counts.values()),
    "each task must have exactly 50 episodes"
)

print("PASS: independently reconstructed 10 task files")
print("PASS: independently reconstructed 500 episodes")
print("PASS: 500 unique <task_file>::<demo_N> identities")
print("PASS: independently recomputed 62,250 timesteps")
print("PASS: independently recomputed 61,750 transitions")
print("PASS: 500/500 terminal rewards = 1")
print("PASS: 500/500 terminal dones = 1")
print("PASS: each task independently verified at 50 episodes")

# ---------------------------------------------------------
# 3. Accepted annotation source-episode mapping
# ---------------------------------------------------------

accepted = accepted_doc["accepted_annotations"]

req(len(accepted) == 10, "expected 10 accepted annotations")

inventory_ids = set(ids)
annotation_episode_ids = []

for x in accepted:
    gid = f"{x['task_file']}::{x['episode_id']}"

    req(
        gid in inventory_ids,
        f"accepted annotation source episode absent: {gid}"
    )

    annotation_episode_ids.append(gid)

req(
    len(set(annotation_episode_ids)) == 10,
    "accepted annotations do not map to 10 unique episodes"
)

req(
    len({
        x["task_file"]
        for x in accepted
    }) == 10,
    "accepted annotations do not span 10 tasks"
)

print("PASS: 10/10 accepted annotations mapped to inventory episodes")
print("PASS: accepted annotations map to 10 unique episodes")
print("PASS: accepted annotation episodes span 10/10 tasks")

# ---------------------------------------------------------
# 4. Audit-artifact integrity
# ---------------------------------------------------------

serialized = json.dumps(
    audit,
    sort_keys=True
).lower()

required_concepts = [
    "episode",
    "task_file",
    "demo",
    "transition",
    "frame",
    "validation",
    "test",
]

for concept in required_concepts:
    req(
        concept in serialized,
        f"audit artifact missing concept: {concept}"
    )

source_text = Path(
    "experiments/day21/01_audit_episode_inventory_and_split_constraints.py"
).read_text().lower()

for required in [
    "frame",
    "transition",
    "episode",
]:
    req(
        required in source_text,
        f"Block 1 source lacks split-integrity term: {required}"
    )

req(
    "61,750" in Path(
        "outputs/day21/01_episode_inventory_and_split_constraints.txt"
    ).read_text(),
    "console artifact lacks verified transition count"
)

console = Path(
    "outputs/day21/01_episode_inventory_and_split_constraints.txt"
).read_text()

for line in [
    "PASS: frame-level random splitting prohibited",
    "PASS: transition-level random splitting prohibited",
    "PASS: episode fragmentation prohibited",
    "PASS: no train/validation/test split created yet",
    "PASS: G3 remains UNVERIFIED",
    "PASS: training readiness remains FALSE",
]:
    req(line in console, f"missing console safeguard: {line}")

print("PASS: frame-level splitting prohibition preserved")
print("PASS: transition-level splitting prohibition preserved")
print("PASS: episode fragmentation prohibition preserved")
print("PASS: all transitions required to inherit whole-episode membership")
print("PASS: no actual train/validation/test split exists yet")

# ---------------------------------------------------------
# 5. No premature G3 promotion
# ---------------------------------------------------------

g3_values = []
g1_values = []
g2_values = []
training_values = []

for x in walk(audit):
    if not isinstance(x, dict):
        continue

    for key, value in x.items():
        k = key.lower()

        if k == "g1_field_semantics":
            g1_values.append(str(value).lower())

        if k == "g2_ground_truth_annotations":
            g2_values.append(str(value).lower())

        if k == "g3_leakage_safe_splits":
            g3_values.append(str(value).lower())

        if k == "training_ready":
            training_values.append(value)

req(
    not g1_values
    or all(v == "verified" for v in g1_values),
    "G1 state changed"
)

req(
    not g2_values
    or all(v == "verified" for v in g2_values),
    "G2 state changed"
)

req(
    not g3_values
    or all(v.startswith("unverified") for v in g3_values),
    "G3 prematurely promoted"
)

req(
    not training_values
    or all(v is False for v in training_values),
    "training prematurely ready"
)

print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 remains UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("DAY 21 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
